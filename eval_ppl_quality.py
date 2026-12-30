"""
Fast, reproducible WikiText-2 (raw) Perplexity + 4-Prompt Quality & Speed Evaluator
for FWHT + E8 compressed Qwen4-35B-A3B.

Supports testing:
  - Standard modes: 3bit (22.95 GB), hybrid (20.39 GB), 2bit (16.36 GB)
  - 1.125-bit Conway-Sloane E8 N-gram (real compressed file OR live simulated on-the-fly)
  - FP8 e4m3 MoE scales simulation (-0.50 GB)
  - Custom MoE directory (e.g. Hessian-LDLQ 2-bit MoE or Router-Zipf Mixed-Bit MoE!)
"""

import argparse
import gc
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from qwen4_e8_runtime import fast_decode_generate, load_qwen4_e8

DEFAULT_PROMPTS = [
    "Explain in 3 concise sentences why the E8 lattice achieves the densest sphere packing in 8 dimensions.",
    "Объясни простыми словами, что такое преобразование Адамара и зачем оно нужно при сжатии весов нейросетей.",
    "Реши задачу пошагово: в комнате 3 лампочки и 3 выключателя снаружи. Как за один заход определить, какой выключатель к какой лампочке?",
    "Write a clean Python function `is_prime(n)` and briefly explain its time complexity.",
]


@torch.no_grad()
def quantize_e8_256unit_1bit_sim(X_rot: torch.Tensor, scale_mode: str = "fp16_128") -> torch.Tensor:
    """
    Exact O(8) analytical 256-point unit-sphere E8 codebook simulation in FWHT-128 domain:
      - 112 Type-A roots: +-1/sqrt(2) at 2 coords
      - 128 Type-B roots: +-1/sqrt(8) at all 8 coords (even neg parity)
      - 16  Type-C axes:  +-1.0 at 1 coord (covers spiky 8D outliers!)
    All 256 points have EXACT unit norm 1.0 -> 1 byte per 8 weights + scale!
      scale_mode='fp16_128': 1 FP16 scale per 128 dims -> 1.125 bpp = 2.880 GB
      scale_mode='fp8_64':   2 FP8_e4m3 scales per 64 dims -> 1.125 bpp = 2.880 GB
      scale_mode='fp16_64':  2 FP16 scales per 64 dims -> 1.250 bpp = 3.200 GB
    """
    orig_shape = X_rot.shape
    orig_dtype = X_rot.dtype
    X = X_rot.float().reshape(-1, 128)
    N = X.shape[0]
    V = X.view(-1, 8)
    absV = V.abs()

    # Type-A: top-2 abs coords
    top2_val, top2_idx = torch.topk(absV, k=2, dim=1)
    inv_s2 = 0.7071067811865475
    inv_s8 = 0.3535533905932738
    score_a = (top2_val[:, 0] + top2_val[:, 1]) * inv_s2

    # Type-B: all 8 coords with even negative parity
    sum_abs = absV.sum(dim=1)
    min_abs, min_idx = absV.min(dim=1)
    neg_mask = V < 0
    neg_odd = (neg_mask.sum(dim=1) & 1).bool()
    score_b = torch.where(neg_odd, sum_abs - 2.0 * min_abs, sum_abs) * inv_s8

    # Type-C: top-1 axis +-1.0
    score_c = top2_val[:, 0]

    # Pick winner in {A, B, C}
    use_c = (score_c >= score_a) & (score_c >= score_b)
    use_a = (~use_c) & (score_a >= score_b)

    # Reconstruct winning unit vectors
    sgn = torch.where(neg_mask, -1.0, 1.0)
    # Type-B vector (flip min_idx sign if odd)
    vec_b = sgn * inv_s8
    if neg_odd.any():
        odd_rows = neg_odd.nonzero(as_tuple=False).squeeze(-1)
        vec_b[odd_rows, min_idx[odd_rows]] *= -1.0

    # Type-A vector
    vec_a = torch.zeros_like(V)
    rows_all = torch.arange(V.shape[0], device=V.device)
    vec_a[rows_all, top2_idx[:, 0]] = sgn[rows_all, top2_idx[:, 0]] * inv_s2
    vec_a[rows_all, top2_idx[:, 1]] = sgn[rows_all, top2_idx[:, 1]] * inv_s2

    # Type-C vector
    vec_c = torch.zeros_like(V)
    vec_c[rows_all, top2_idx[:, 0]] = sgn[rows_all, top2_idx[:, 0]]

    q_vec = torch.where(use_c.unsqueeze(1), vec_c, torch.where(use_a.unsqueeze(1), vec_a, vec_b))
    best_dot = torch.where(use_c, score_c, torch.where(use_a, score_a, score_b))

    if scale_mode == "fp16_128":
        d = best_dot.view(N, 16).mean(dim=1, keepdim=True).to(torch.float16).to(torch.float32)
        out = q_vec.view(N, 128) * d
    elif scale_mode == "fp8_64":
        d = best_dot.view(N, 2, 8).mean(dim=2, keepdim=True).to(torch.float8_e4m3fn).to(torch.float32)
        out = (q_vec.view(N, 2, 64) * d).view(N, 128)
    elif scale_mode == "fp16_64":
        d = best_dot.view(N, 2, 8).mean(dim=2, keepdim=True).to(torch.float16).to(torch.float32)
        out = (q_vec.view(N, 2, 64) * d).view(N, 128)
    else:
        raise ValueError(scale_mode)

    return out.reshape(orig_shape).to(orig_dtype)


@torch.no_grad()
def eval_wikitext2_ppl(
    model,
    tokenizer,
    wiki_path: Path,
    seq_len: int = 512,
    n_chunks: int = 32,
    batch_size: int = 8,
) -> tuple[float, int, float]:
    """Compute exact non-overlapping WikiText-2 Perplexity using batched forward + chunked lm_head (8x faster!)."""
    text = wiki_path.read_text(encoding="utf-8")
    enc = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    ids = enc["input_ids"][0]
    total_avail = ids.numel() // seq_len
    chunks_to_run = min(n_chunks, total_avail)

    slab = model.model.layers[0].mlp.experts.slab
    slab.flush_async_promotions()

    nll_sum = 0.0
    tok_count = 0
    t0 = time.perf_counter()

    for st in range(0, chunks_to_run, batch_size):
        en = min(st + batch_size, chunks_to_run)
        bsz = en - st
        batch_ids = ids[st * seq_len : en * seq_len].view(bsz, seq_len).to("cuda")
        # Run backbone model without full [B, S, 248320] logits alloc!
        base_out = model.model(input_ids=batch_ids, use_cache=False)
        h_all = base_out.last_hidden_state  # [B, S, 2048]
        # Compute exact lm_head + cross_entropy 1 sequence at a time (only 0.25 GB peak!)
        for bi in range(bsz):
            logits = model.lm_head(h_all[bi : bi + 1, :-1, :]).float()
            targets = batch_ids[bi : bi + 1, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
            nll_sum += float(loss.item())
            tok_count += int(targets.numel())
        del base_out, h_all
        cur_ppl = math.exp(nll_sum / max(tok_count, 1))
        dt = time.perf_counter() - t0
        print(
            f"  [WikiText-2] chunks {en:3d}/{chunks_to_run} | {tok_count:,} tok | "
            f"running PPL = {cur_ppl:.4f} | {dt:.1f}s ({tok_count/max(dt,1e-3):.0f} tok/s)",
            flush=True,
        )

    dt = time.perf_counter() - t0
    ppl = math.exp(nll_sum / max(tok_count, 1))
    return ppl, tok_count, dt


@torch.no_grad()
def run_eval():
    repo_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=str, default=str(repo_dir / "qwen4_35b_e8_3bit"))
    p.add_argument("--wiki-path", type=str, default=str(repo_dir / "calib_data" / "wiki.test.raw"))
    p.add_argument("--quality-mode", type=str, default="3bit")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--n-chunks", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--sim-ngram-1bit", type=str, default="", choices=["", "fp16_128", "fp8_64", "fp16_64"])
    p.add_argument("--sim-moe-fp8-scales", action="store_true")
    p.add_argument("--sweep", action="store_true", help="Sweep 3bit / hybrid / 17.5GB / 17.0GB / 2bit / 13.5GB in one load!")
    p.add_argument("--eval-ldlq-suite", action="store_true", help="Evaluate Hessian-LDLQ 2-bit MoE across 1.125b / 2b / 3b N-gram + Zipf 30% mixed-bit!")
    p.add_argument("--skip-gen", action="store_true")
    p.add_argument("--max-tokens", type=int, default=140)
    p.add_argument("--no-prewarm", action="store_true")
    args = p.parse_args()

    if args.eval_ldlq_suite:
        import numpy as np
        from safetensors.torch import load_file
        model, tokenizer, slab = load_qwen4_e8(
            args.model_dir,
            lru_experts=512,
            quality_mode="13gb",
            prewarm_ngram=not args.no_prewarm,
            backbone_w8=True,
            reserve_mtp=False,
        )
        model_dir = Path(args.model_dir)
        ng_mod = model.model.layers[1].ple.ple_embedding.ngram_embedding
        orig_1b_fwd = ng_mod.forward
        import json as _json
        man = _json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
        ng_rows = int(man["ngram_total_rows"])
        ng_gamma = float(man["ngram_gamma"])
        c1_mm = np.memmap(model_dir / "ngram_c1.bin", dtype=np.int16, mode="r", shape=(ng_rows, 16))
        sc_mm = np.memmap(model_dir / "ngram_scales.bin", dtype=np.float16, mode="r", shape=(ng_rows, 2))
        c2_mm = np.memmap(model_dir / "ngram_c2.bin", dtype=np.uint8, mode="r", shape=(ng_rows, 16))

        def make_ng_fwd(use_c2: bool):
            mode_s = "e8_3bit" if use_c2 else "e8_2bit"
            g_s = ng_gamma if use_c2 else 0.0
            def _fwd(ngram_ids: torch.Tensor) -> torch.Tensor:
                ids_np = ngram_ids.detach().cpu().numpy()
                c1_t = torch.from_numpy(np.array(c1_mm[ids_np], copy=True)).to(ng_mod.ctx.device, non_blocking=True)
                sc_t = torch.from_numpy(np.array(sc_mm[ids_np], copy=True)).to(ng_mod.ctx.device, non_blocking=True)
                c2_t = torch.from_numpy(np.array(c2_mm[ids_np], copy=True)).to(ng_mod.ctx.device, non_blocking=True) if use_c2 else None
                w_rot = ng_mod.ctx.decode_rotated(c1_t, sc_t, c2_t, g_s, mode_s, out_dtype=ng_mod.compute_dtype)
                return ng_mod.ker.fwht_bf16(w_rot)
            return _fwd

        results = []
        # 1. 13.48 GB: LDLQ 2-bit MoE + 1.125-bit E8 N-gram
        print(f"\n{'='*72}\nTesting: LDLQ 2b MoE + 1.125b E8 NG (13.48 GB)\n{'='*72}", flush=True)
        ppl1, _, dt1 = eval_wikitext2_ppl(model, tokenizer, Path(args.wiki_path), seq_len=args.seq_len, n_chunks=args.n_chunks, batch_size=args.batch_size)
        results.append(("LDLQ 2b MoE + 1.125b E8 NG (13.48 GB)", ppl1, dt1))

        # 2. 12.98 GB: LDLQ 2-bit MoE (FP8 scales) + 1.125-bit E8 N-gram
        # Save exact scales first, test FP8 scales at the end so 16.36/18.92 stay exact!
        # 3. 16.36 GB: LDLQ 2-bit MoE + 2-bit E8 N-gram
        print(f"\n{'='*72}\nTesting: LDLQ 2b MoE + 2b E8 NG (16.36 GB)\n{'='*72}", flush=True)
        ng_mod.forward = make_ng_fwd(False)
        ppl2, _, dt2 = eval_wikitext2_ppl(model, tokenizer, Path(args.wiki_path), seq_len=args.seq_len, n_chunks=args.n_chunks, batch_size=args.batch_size)
        results.append(("LDLQ 2b MoE + 2b E8 NG     (16.36 GB)", ppl2, dt2))

        # 4. 18.92 GB: LDLQ 2-bit MoE + 3-bit E8 N-gram
        print(f"\n{'='*72}\nTesting: LDLQ 2b MoE + 3b E8 NG (18.92 GB)\n{'='*72}", flush=True)
        ng_mod.forward = make_ng_fwd(True)
        ppl3, _, dt3 = eval_wikitext2_ppl(model, tokenizer, Path(args.wiki_path), seq_len=args.seq_len, n_chunks=args.n_chunks, batch_size=args.batch_size)
        results.append(("LDLQ 2b MoE + 3b E8 NG     (18.92 GB)", ppl3, dt3))

        # 5. 12.98 GB: LDLQ 2-bit MoE (FP8 scales!) + 1.125-bit E8 N-gram
        print(f"\n{'='*72}\nTesting: LDLQ 2b MoE (FP8sc) + 1.125b NG (12.98 GB)\n{'='*72}", flush=True)
        ng_mod.forward = orig_1b_fwd
        for layer in model.model.layers:
            em = layer.mlp.experts
            em.gu_sc.copy_(em.gu_sc.to(torch.float8_e4m3fn).to(torch.float16))
            em.dn_sc.copy_(em.dn_sc.to(torch.float8_e4m3fn).to(torch.float16))
        slab.gu_sc.copy_(slab.gu_sc.to(torch.float8_e4m3fn).to(torch.float16))
        slab.dn_sc.copy_(slab.dn_sc.to(torch.float8_e4m3fn).to(torch.float16))
        ppl4, _, dt4 = eval_wikitext2_ppl(model, tokenizer, Path(args.wiki_path), seq_len=args.seq_len, n_chunks=args.n_chunks, batch_size=args.batch_size)
        results.append(("LDLQ 2b MoE (FP8sc) + 1.125b NG (12.98 GB)", ppl4, dt4))

        print(f"\n{'='*72}\nHESSIAN-LDLQ 2-BIT WIKITEXT-2 RAW PPL SUMMARY ({args.n_chunks} x {args.seq_len} tok)\n{'='*72}", flush=True)
        for label, ppl, dt in results:
            print(f"  {label:<46s} | PPL = {ppl:7.4f} (vs 3bit 9.5262: {ppl - 9.5262:+.4f}) | {dt:.1f}s", flush=True)
        return

    model, tokenizer, slab = load_qwen4_e8(
        args.model_dir,
        lru_experts=512 if (args.sweep or args.skip_gen) else 0,
        quality_mode="3bit" if args.sweep else args.quality_mode,
        prewarm_ngram=not args.no_prewarm,
        backbone_w8=True,
        reserve_mtp=(not args.skip_gen) and (not args.sweep),
    )

    if args.sweep:
        import numpy as np
        ng_mod = model.model.layers[1].ple.ple_embedding.ngram_embedding
        orig_ng_fwd = ng_mod.forward
        orig_ng_gamma = ng_mod.gamma
        orig_moe_gammas = [(l.mlp.experts.gu_gamma, l.mlp.experts.dn_gamma) for l in model.model.layers]

        def set_ng_mode(mode_kind: str):
            if mode_kind == "3bit":
                ng_mod.mode = "e8_3bit"
                ng_mod.gamma = orig_ng_gamma
                ng_mod.forward = orig_ng_fwd
            elif mode_kind == "2bit":
                ng_mod.mode = "e8_2bit"
                ng_mod.gamma = 0.0
                ng_mod.forward = orig_ng_fwd
            elif mode_kind.startswith("1bit_"):
                smode = mode_kind[5:]
                def sim_fwd(ngram_ids: torch.Tensor) -> torch.Tensor:
                    ids_np = ngram_ids.detach().cpu().numpy()
                    c1_t = torch.from_numpy(np.array(ng_mod.c1_mm[ids_np], copy=True)).to(ng_mod.ctx.device, non_blocking=True)
                    sc_t = torch.from_numpy(np.array(ng_mod.sc_mm[ids_np], copy=True)).to(ng_mod.ctx.device, non_blocking=True)
                    c2_t = torch.from_numpy(np.array(ng_mod.c2_mm[ids_np], copy=True)).to(ng_mod.ctx.device, non_blocking=True)
                    w_rot = ng_mod.ctx.decode_rotated(c1_t, sc_t, c2_t, orig_ng_gamma, "e8_3bit", out_dtype=ng_mod.compute_dtype)
                    w_rot_1b = quantize_e8_256unit_1bit_sim(w_rot, scale_mode=smode)
                    return ng_mod.ker.fwht_bf16(w_rot_1b)
                ng_mod.forward = sim_fwd

        def set_moe_bits(use_3bit: bool):
            for L, layer in enumerate(model.model.layers):
                em = layer.mlp.experts
                em.use_3bit = use_3bit
                em.gu_mode = "e8_3bit" if use_3bit else "e8_2bit"
                em.dn_mode = "e8_3bit" if use_3bit else "e8_2bit"
                em.gu_gamma = orig_moe_gammas[L][0] if use_3bit else 0.0
                em.dn_gamma = orig_moe_gammas[L][1] if use_3bit else 0.0

        configs = [
            ("3bit baseline (22.95 GB)", True, "3bit", False),
            ("hybrid 3b MoE + 2b NG (20.39 GB)", True, "2bit", False),
            ("Stage1A: 3b MoE + 1.125b NG fp16/128 (17.51 GB)", True, "1bit_fp16_128", False),
            ("Stage1B: 3b MoE + 1.125b NG fp8/64   (17.51 GB)", True, "1bit_fp8_64", False),
            ("2bit baseline (16.36 GB)", False, "2bit", False),
            ("2bit MoE + 1.125b NG fp16/128 (13.48 GB)", False, "1bit_fp16_128", False),
            ("Stage1C: 3b MoE (FP8sc) + 1.125b NG (17.01 GB)", True, "1bit_fp16_128", True),
        ]
        results = []
        for label, m3, ngm, fp8sc in configs:
            print(f"\n{'='*72}\nTesting: {label}\n{'='*72}", flush=True)
            set_moe_bits(m3)
            set_ng_mode(ngm)
            if fp8sc:
                # Apply FP8 e4m3 quantization to MoE scales on both CPU & GPU slab!
                for layer in model.model.layers:
                    em = layer.mlp.experts
                    em.gu_sc.copy_(em.gu_sc.to(torch.float8_e4m3fn).to(torch.float16))
                    em.dn_sc.copy_(em.dn_sc.to(torch.float8_e4m3fn).to(torch.float16))
                slab.gu_sc.copy_(slab.gu_sc.to(torch.float8_e4m3fn).to(torch.float16))
                slab.dn_sc.copy_(slab.dn_sc.to(torch.float8_e4m3fn).to(torch.float16))
            ppl, n_tok, dt = eval_wikitext2_ppl(
                model, tokenizer, Path(args.wiki_path), seq_len=args.seq_len, n_chunks=args.n_chunks, batch_size=args.batch_size
            )
            results.append((label, ppl, dt))

        print(f"\n{'='*72}\nWIKITEXT-2 RAW PPL SUMMARY ({args.n_chunks} x {args.seq_len} tok)\n{'='*72}", flush=True)
        base_ppl = results[0][1]
        for label, ppl, dt in results:
            print(f"  {label:<50s} | PPL = {ppl:7.4f} (delta = {ppl - base_ppl:+.4f}) | {dt:.1f}s", flush=True)
        return

    if args.sim_moe_fp8_scales:
        print("  [SIM] Quantizing all 40 layers MoE scales -> FP8 e4m3fn in-place...", flush=True)
        for L in range(len(model.model.layers)):
            em = model.model.layers[L].mlp.experts
            em.gu_sc.copy_(em.gu_sc.to(torch.float8_e4m3fn).to(torch.float16))
            em.dn_sc.copy_(em.dn_sc.to(torch.float8_e4m3fn).to(torch.float16))

    if args.sim_ngram_1bit:
        print(f"  [SIM] Wrapping E8NgramEmbedding with 1.125-bit 256-unit E8 ({args.sim_ngram_1bit})...", flush=True)
        ng_mod = model.model.layers[1].ple.ple_embedding.ngram_embedding
        orig_fwd = ng_mod.forward
        smode = args.sim_ngram_1bit

        def sim_fwd(ngram_ids: torch.Tensor) -> torch.Tensor:
            ids_np = ngram_ids.detach().cpu().numpy()
            import numpy as np
            c1_t = torch.from_numpy(np.array(ng_mod.c1_mm[ids_np], copy=True)).to(ng_mod.ctx.device, non_blocking=True)
            sc_t = torch.from_numpy(np.array(ng_mod.sc_mm[ids_np], copy=True)).to(ng_mod.ctx.device, non_blocking=True)
            c2_t = None
            if ng_mod.c2_mm is not None:
                c2_t = torch.from_numpy(np.array(ng_mod.c2_mm[ids_np], copy=True)).to(ng_mod.ctx.device, non_blocking=True)
            w_rot = ng_mod.ctx.decode_rotated(c1_t, sc_t, c2_t, ng_mod.gamma, ng_mod.mode, out_dtype=ng_mod.compute_dtype)
            w_rot_1b = quantize_e8_256unit_1bit_sim(w_rot, scale_mode=smode)
            return ng_mod.ker.fwht_bf16(w_rot_1b)

        ng_mod.forward = sim_fwd

    ppl, n_tok, dt = eval_wikitext2_ppl(
        model, tokenizer, Path(args.wiki_path), seq_len=args.seq_len, n_chunks=args.n_chunks, batch_size=args.batch_size
    )
    print(
        f"\n>>> RESULT [{args.quality_mode} | ng1b={args.sim_ngram_1bit or 'off'} | fp8sc={args.sim_moe_fp8_scales}]: "
        f"WikiText-2 PPL = {ppl:.4f} ({n_tok:,} tokens in {dt:.1f}s)\n",
        flush=True,
    )

    if not args.skip_gen:
        for idx, prompt in enumerate(DEFAULT_PROMPTS, 1):
            batch = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                tokenize=True,
                return_tensors="pt",
                return_dict=True,
                enable_thinking=False,
                reasoning_effort="off",
            )
            input_ids = batch["input_ids"].to("cuda")
            gen_ids, t_pre, t_dec = fast_decode_generate(
                model, input_ids, max_new_tokens=args.max_tokens, use_cudagraph=True, use_mtp=True, draft_steps=2
            )
            ans = tokenizer.decode(gen_ids, skip_special_tokens=True)
            dec_tps = max(len(gen_ids) - 1, 1) / max(t_dec, 1e-6)
            print(f"[Prompt {idx} | {len(gen_ids)} tok | {dec_tps:.2f} tok/s]\n{ans}\n{'-'*60}", flush=True)


if __name__ == "__main__":
    run_eval()
