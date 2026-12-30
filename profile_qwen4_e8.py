"""
Exact millisecond-level breakdown of single-token decode latency on Qwen4-35B-A3B E8 (RTX 4080).
Profiles every component across 10 cached decode tokens after warmup!
"""
import collections
import time
import torch
from qwen4_e8_runtime import load_qwen4_e8, E8MoEExperts, E8Linear

from pathlib import Path
MODEL_DIR = str(Path(__file__).resolve().parent / "qwen4_35b_e8_3bit")


@torch.no_grad()
def main():
    model, tokenizer, lru = load_qwen4_e8(MODEL_DIR, lru_experts=3000, quality_mode="3bit", dequant_backbone=True)
    timers = collections.defaultdict(float)
    counts = collections.defaultdict(int)

    def wrap(mod, tag):
        orig = mod.forward
        def timed(*args, **kwargs):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = orig(*args, **kwargs)
            torch.cuda.synchronize()
            timers[tag] += (time.perf_counter() - t0) * 1000.0
            counts[tag] += 1
            return out
        mod.forward = timed

    # Instrument key blocks
    wrap(model.model.embed_tokens, "embed_tokens")
    wrap(model.model.hyper_connection_mixer, "hc_mixer")
    wrap(model.lm_head, "lm_head")
    for L, layer in enumerate(model.model.layers):
        if layer.ple is not None:
            wrap(layer.ple, "ple_ngram")
        wrap(layer.attn_hyper_connection, "hc_attn_mlp")
        wrap(layer.mlp_hyper_connection, "hc_attn_mlp")
        if hasattr(layer, "linear_attn"):
            wrap(layer.linear_attn, "deltanet_30L")
        if hasattr(layer, "self_attn"):
            wrap(layer.self_attn, "full_attn_10L")
        wrap(layer.mlp.gate, "moe_router_40L")
        wrap(layer.mlp.shared_expert, "shared_expert_40L")

        # Fine-grained split inside E8MoEExperts!
        exp: E8MoEExperts = layer.mlp.experts
        def make_moe_timed(e_mod):
            def moe_fwd(hidden_states, top_k_index, top_k_weights):
                orig_dtype = hidden_states.dtype
                from e8_codec import fwht_last_dim
                import torch.nn.functional as F
                if hidden_states.shape[0] != 1:
                    return E8MoEExperts.forward(e_mod, hidden_states, top_k_index, top_k_weights)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                x_rot = fwht_last_dim(hidden_states.to(e_mod.compute_dtype))
                eids = top_k_index[0].tolist()
                packs = [e_mod._fetch_expert_gpu(e) for e in eids]
                gu_c1 = torch.stack([p[0] for p in packs], dim=0)
                gu_sc = torch.stack([p[1] for p in packs], dim=0)
                gu_c2 = torch.stack([p[2] for p in packs], dim=0) if packs[0][2] is not None else None
                dn_c1 = torch.stack([p[3] for p in packs], dim=0)
                dn_sc = torch.stack([p[4] for p in packs], dim=0)
                dn_c2 = torch.stack([p[5] for p in packs], dim=0) if packs[0][5] is not None else None
                torch.cuda.synchronize()
                t1 = time.perf_counter()

                w_gu = e_mod.ctx.decode_rotated(gu_c1, gu_sc, gu_c2, e_mod.gu_gamma, e_mod.gu_mode, out_dtype=e_mod.compute_dtype)
                torch.cuda.synchronize()
                t2 = time.perf_counter()

                gu_out = torch.matmul(w_gu, x_rot[0].unsqueeze(-1)).squeeze(-1)
                gate, up = gu_out.chunk(2, dim=-1)
                h_rot = fwht_last_dim(F.silu(gate) * up)
                torch.cuda.synchronize()
                t3 = time.perf_counter()

                w_dn = e_mod.ctx.decode_rotated(dn_c1, dn_sc, dn_c2, e_mod.dn_gamma, e_mod.dn_mode, out_dtype=e_mod.compute_dtype)
                torch.cuda.synchronize()
                t4 = time.perf_counter()

                dn_out = torch.bmm(w_dn, h_rot.unsqueeze(-1)).squeeze(-1)
                out = (dn_out * top_k_weights[0].to(e_mod.compute_dtype).unsqueeze(-1)).sum(dim=0, keepdim=True).to(orig_dtype)
                torch.cuda.synchronize()
                t5 = time.perf_counter()

                timers["moe_fetch_stack"] += (t1 - t0) * 1000.0
                timers["moe_decode_gu"] += (t2 - t1) * 1000.0
                timers["moe_gemv_gu_act"] += (t3 - t2) * 1000.0
                timers["moe_decode_dn"] += (t4 - t3) * 1000.0
                timers["moe_gemv_dn"] += (t5 - t4) * 1000.0
                counts["moe_calls"] += 1
                return out
            return moe_fwd
        exp.forward = make_moe_timed(exp)

    prompt = "Explain in detail why the E8 lattice achieves the densest sphere packing in 8 dimensions."
    batch = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True, tokenize=True, return_tensors="pt", return_dict=True,
        enable_thinking=False, reasoning_effort="off",
    )
    input_ids = batch["input_ids"].to("cuda")
    attn_mask = batch["attention_mask"].to("cuda")

    # Warmup 20 tokens so LRU cache fills nicely!
    print("Warming up 25 tokens...", flush=True)
    _ = model.generate(input_ids=input_ids, attention_mask=attn_mask, max_new_tokens=25, do_sample=False, eos_token_id=[248046, 248044], pad_token_id=248044)

    # Now profile 12 clean cached single-token steps!
    timers.clear()
    counts.clear()
    lru_h0, lru_m0 = lru.hits, lru.misses

    from transformers.cache_utils import DynamicCache
    cache = DynamicCache(config=model.config)
    out = model(input_ids=input_ids, attention_mask=attn_mask, cache=cache, use_cache=True)
    next_tok = out.logits[:, -1:, :].argmax(dim=-1)
    # Reset timers after prefill!
    timers.clear()
    counts.clear()
    lru_h0, lru_m0 = lru.hits, lru.misses

    N_STEPS = 12
    torch.cuda.synchronize()
    t_all = time.perf_counter()
    for step in range(N_STEPS):
        attn_mask = torch.cat([attn_mask, torch.ones((1, 1), dtype=attn_mask.dtype, device="cuda")], dim=1)
        out = model(input_ids=next_tok, attention_mask=attn_mask, cache=cache, use_cache=True)
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
    torch.cuda.synchronize()
    total_ms = (time.perf_counter() - t_all) * 1000.0 / N_STEPS

    dh = lru.hits - lru_h0
    dm = lru.misses - lru_m0
    print(f"\n=== SINGLE-TOKEN DECODE PROFILE (avg over {N_STEPS} tokens, LRU hit={100*dh/max(dh+dm,1):.1f}%) ===")
    print(f"TOTAL wall time / token: {total_ms:6.2f} ms ({1000.0/total_ms:.2f} tok/s)")
    sum_parts = 0.0
    for k, v in sorted(timers.items(), key=lambda kv: -kv[1]):
        ms = v / N_STEPS
        sum_parts += ms
        print(f"  {k:22s}: {ms:7.2f} ms  ({100*ms/total_ms:5.1f}%)")
    print(f"  {'other/overhead':22s}: {total_ms - sum_parts:7.2f} ms  ({100*(total_ms-sum_parts)/total_ms:5.1f}%)")


if __name__ == "__main__":
    main()
