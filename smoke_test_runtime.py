"""
End-to-end smoke test of:
1. safetensors uint16/uint8/fp16 save/load round-trip
2. Qwen4Tokenizer (tiktoken.model + tokenization_qwen4.py) on EN + RU text
3. Full Qwen4MoeForCausalLM + E8Linear + E8Embedding + E8NgramEmbedding + E8MoEExperts
   prefill + cached decode via model.generate() on RTX 4080 GPU!
"""
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer
from transformers.models.qwen4_moe import Qwen4MoeConfig, Qwen4MoeForCausalLM
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextNGramEmbedding,
    Qwen4MoeTextRotaryEmbedding,
    _build_layer_multipliers,
)

from e8_codec import E8GPUContext, fwht_last_dim
from qwen4_e8_runtime import E8Embedding, E8Linear, E8MoEExperts, E8NgramEmbedding, GPUExpertLRUCache, load_qwen4_tokenizer


def test_safetensors_int16():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "t.safetensors"
        a = torch.randint(-32768, 32768, (1024, 16), dtype=torch.int16)
        b = torch.randint(0, 256, (1024, 16), dtype=torch.uint8)
        s = torch.randn(1024, 2, dtype=torch.float16)
        save_file({"a": a, "b": b, "s": s}, str(p))
        d = load_file(str(p))
        assert d["a"].dtype == torch.int16 and torch.equal(d["a"], a)
        assert d["b"].dtype == torch.uint8 and torch.equal(d["b"], b)
        assert d["s"].dtype == torch.float16 and torch.equal(d["s"], s)
    print("[PASS] safetensors int16/uint8/fp16 round-trip!")


def test_tokenizer():
    meta_dir = Path(__file__).resolve().parent / "model_meta"
    tok = load_qwen4_tokenizer(meta_dir)
    sample = "<|im_start|>user\nПривет! Объясни решётку E8.<|im_end|>\n<|im_start|>assistant\n"
    ids = tok.encode(sample)
    back = tok.decode(ids)
    assert "решётку E8" in back and len(ids) > 5, f"Tokenizer mismatch: {back}"
    chat_ids = tok.apply_chat_template(
        [{"role": "user", "content": "Привет! Объясни решётку E8."}],
        add_generation_prompt=True, tokenize=True, enable_thinking=False, reasoning_effort="off"
    )
    print(f"[PASS] Qwen4Tokenizer OK! ({len(ids)} raw / {len(chat_ids)} chat tokens, vocab={len(tok)})")
    return tok


@torch.no_grad()
def test_tiny_qwen4_e8_generate():
    t0 = time.time()
    meta_dir = Path(__file__).resolve().parent / "model_meta"
    raw_cfg = json.loads((meta_dir / "config.json").read_text(encoding="utf-8"))
    # Shrink ONLY layer count / expert count / vocab / ngram size while keeping exact dims & architecture!
    tc = dict(raw_cfg["text_config"])
    tc["num_hidden_layers"] = 4
    tc["layer_types"] = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    tc["num_experts"] = 16
    tc["vocab_size"] = 2048
    tc["ngram_vocab_size_base"] = 1024  # tiny ngram table for smoke test!
    tc["make_ngram_vocab_size_divisible_by"] = 64
    raw_cfg["text_config"] = tc

    full_cfg = Qwen4MoeConfig(**raw_cfg)
    text_cfg = full_cfg.text_config
    text_cfg._attn_implementation = "sdpa"

    ctx = E8GPUContext("cuda")
    lru = GPUExpertLRUCache(capacity=64)

    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(text_cfg)

    def make_e8_lin(out_f, in_f, mode="e8_vor4"):
        W = torch.randn(out_f, in_f, device="cuda") * 0.02
        out = ctx.quantize_tensor_rotated(fwht_last_dim(W), mode=mode)
        return E8Linear(out["c1"], out["scales"], ctx, mode, out["gamma"], out.get("c2"), dequant_resident=True)

    # Materialize every parameter/module
    for name, mod in list(model.named_modules()):
        if isinstance(mod, torch.nn.Linear):
            if mod.in_features >= 64 and (mod.in_features & (mod.in_features - 1)) == 0 and mod.out_features >= 64:
                new_m = make_e8_lin(mod.out_features, mod.in_features, "e8_vor4")
                parts = name.split(".")
                parent = model
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                setattr(parent, parts[-1], new_m)
            else:
                mod.weight = torch.nn.Parameter(torch.randn(mod.out_features, mod.in_features, device="cuda", dtype=torch.bfloat16) * 0.02, requires_grad=False)
        elif isinstance(mod, torch.nn.Embedding) and name == "model.embed_tokens":
            W = torch.randn(mod.num_embeddings, mod.embedding_dim, device="cuda") * 0.02
            out = ctx.quantize_tensor_rotated(fwht_last_dim(W), mode="e8_vor4")
            model.model.embed_tokens = E8Embedding(out["c1"], out["scales"], ctx, "e8_vor4", out["gamma"], out.get("c2"))

    # Replace MoE experts with E8MoEExperts
    for L in range(text_cfg.num_hidden_layers):
        gu_W = torch.randn(text_cfg.num_experts, 2 * text_cfg.moe_intermediate_size, text_cfg.hidden_size, device="cuda") * 0.02
        dn_W = torch.randn(text_cfg.num_experts, text_cfg.hidden_size, text_cfg.moe_intermediate_size, device="cuda") * 0.02
        gu_o = ctx.quantize_tensor_rotated(fwht_last_dim(gu_W), mode="e8_3bit")
        dn_o = ctx.quantize_tensor_rotated(fwht_last_dim(dn_W), mode="e8_3bit")
        model.model.layers[L].mlp.experts = E8MoEExperts(
            layer_idx=L,
            gu_dict={"c1": gu_o["c1"].cpu(), "scales": gu_o["scales"].cpu(), "c2": gu_o["c2"].cpu()},
            dn_dict={"c1": dn_o["c1"].cpu(), "scales": dn_o["scales"].cpu(), "c2": dn_o["c2"].cpu()},
            gu_meta={"mode": "e8_3bit", "gamma": gu_o["gamma"]},
            dn_meta={"mode": "e8_3bit", "gamma": dn_o["gamma"]},
            ctx=ctx,
            lru_cache=lru,
            pin_cpu=True,
        )

    # Replace N-gram embedding with E8NgramEmbedding backed by temp memmap
    ple_emb: Qwen4MoeTextNGramEmbedding = model.model.layers[1].ple.ple_embedding
    ng_rows = ple_emb.ngram_embedding.num_embeddings
    ng_dim = ple_emb.ngram_embedding.embedding_dim
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        mm_c1 = np.memmap(td_p / "ngram_c1.bin", dtype=np.int16, mode="w+", shape=(ng_rows, ng_dim // 8))
        mm_sc = np.memmap(td_p / "ngram_scales.bin", dtype=np.float16, mode="w+", shape=(ng_rows, ng_dim // 64))
        mm_c1[:] = 0
        mm_sc[:] = 0.01
        mm_c1.flush()
        mm_sc.flush()
        ple_emb.ngram_embedding = E8NgramEmbedding(td_p, ng_rows, ng_dim, 64, "e8_2bit", 0.0, ctx)

        # Materialize remaining meta params (norms, routers, conv1d, A_log, dt_bias)
        for name, p in list(model.named_parameters()):
            if p.device.type == "meta":
                val = torch.zeros(p.shape, device="cuda", dtype=torch.bfloat16)
                if "A_log" in name:
                    val = torch.ones(p.shape, device="cuda", dtype=torch.bfloat16) * 0.5
                elif "router" in name or "gate.weight" in name or "conv1d" in name:
                    val = torch.randn(p.shape, device="cuda", dtype=torch.bfloat16) * 0.02
                parts = name.split(".")
                parent = model
                for pt in parts[:-1]:
                    parent = getattr(parent, pt)
                setattr(parent, parts[-1], torch.nn.Parameter(val, requires_grad=False))

        # Materialize non-persistent buffers
        rot = model.model.rotary_emb
        inv_freq, attn_scale = Qwen4MoeTextRotaryEmbedding.compute_default_rope_parameters(text_cfg)
        rot.inv_freq = inv_freq.to("cuda")
        rot.original_inv_freq = inv_freq.clone().to("cuda")
        rot.attention_scaling = attn_scale

        ple_emb.layer_multipliers = _build_layer_multipliers(
            ple_emb.unigram_vocab_size, ple_emb.ngram_size, ple_emb.ple_layer_index, ple_emb.seed
        ).to("cuda")
        ple_emb.ngram_heads_vocab_sizes = torch.tensor(ple_emb.head_vocab_sizes, dtype=torch.long, device="cuda")
        ple_emb.ngram_heads_offsets = torch.tensor(ple_emb.head_offsets, dtype=torch.long, device="cuda")

        meta_left = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
        assert not meta_left, f"Meta left: {meta_left}"

        model.eval()
        inp = torch.randint(10, 500, (1, 12), device="cuda", dtype=torch.long)
        mask = torch.ones_like(inp)
        out = model.generate(input_ids=inp, attention_mask=mask, max_new_tokens=6, do_sample=False)
        assert out.shape == (1, 18), f"Unexpected generate shape: {out.shape}"
        print(f"[PASS] Full Qwen4MoeForCausalLM + E8 prefill + 6-token cached generate() succeeded in {time.time()-t0:.1f}s! LRU hits={lru.hits}, misses={lru.misses}")


if __name__ == "__main__":
    test_safetensors_int16()
    test_tokenizer()
    test_tiny_qwen4_e8_generate()
