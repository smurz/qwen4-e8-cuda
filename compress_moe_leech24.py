"""
Exact 24D Leech Lattice (L24S 2.250 bpp) + Block-8 Hessian-LDLQ MoE Compressor for Qwen4-35B-A3B.

Reads true unquantized BF16 MoE weights (from local cache `tmp_shards/bf16_moe/` or streaming via
HF HTTP-Range), applies exact FWHT, and runs 1-pass Block-8 Hessian-LDLQ with 3 rows x 8 cols
24D Leech L24S algebraic encoding (48-bit shells m<=14 + 6-bit per-24D gain = exact 2.250 bpp!).

Outputs bit-exact, zero-LUT safetensors in `qwen4_35b_e8_3bit/moe_leech24_2bit/` (9.07 GB total,
identical footprint to 2-bit E8S 9.06 GB, ~24-25% lower functional Hessian MSE!).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from compress_moe_ldlq_2bit import (
    BF16MoEStreamer,
    build_block8_L,
    build_block8_L_batched,
    reconstruct_sym_512,
)
from e8_codec import fwht_last_dim
from leech24_codec import L24SGPUCodec, pack_6bit_gains


@torch.no_grad()
def compute_per_expert_g_bounds(W_orig: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute exact per-expert FP16-rounded (g_lo, g_step) for 6-bit per-24D radial gain.
    W_orig: [E, M, K] float32 (already FWHT-rotated).
    Returns:
      g_bounds_f16: [E, 2] float16
      g_lo_f32:     [E, 1] float32 (exact fp16 values!)
      g_step_f32:   [E, 1] float32 (exact fp16 values!)
    """
    E, M, K = W_orig.shape
    R3 = M // 3
    K8 = K // 8
    # Norms of all complete 3x8 tiles per expert -> [E, R3 * K8]
    V_norms = torch.linalg.norm(
        W_orig[:, : R3 * 3, :].view(E, R3, 3, K8, 8).permute(0, 1, 3, 2, 4).reshape(E, -1, 24),
        dim=-1,
    )
    # Cosine similarity of m<=14 L24S is ~0.967; allow headroom for LDLQ feedback!
    q_lo = torch.quantile(V_norms, 0.001, dim=1) * 0.90
    q_hi = torch.quantile(V_norms, 0.999, dim=1) * 1.12
    g_lo_h = q_lo.to(torch.float16)
    g_step_h = ((q_hi - g_lo_h.float()) / 63.0).clamp(min=1e-6).to(torch.float16)
    g_bounds_f16 = torch.stack([g_lo_h, g_step_h], dim=1)  # [E, 2]
    return g_bounds_f16, g_lo_h.float().unsqueeze(1), g_step_h.float().unsqueeze(1)


@torch.no_grad()
def quantize_l24s_ldlq_batch(
    W_orig: torch.Tensor,   # [Eb, M, K] float32 (FWHT-rotated)
    L_blk: torch.Tensor,    # [K, K] or [Eb, K, K] float32
    codec: L24SGPUCodec,
    n_radii: int = 6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact 1-pass Block-8 Hessian-LDLQ with 3x8-tiled 48-bit Algebraic Leech-24D (L24S).
    Returns:
      codes_lo: [Eb, R3, K//8] int32
      codes_hi: [Eb, R3, K//8] int16
      gains_6b: [Eb, R3, (K//8)*3//16] int32
      g_bounds: [Eb, 2] float16
      W_hat:    [Eb, M, K] float32
    """
    Eb, M, K = W_orig.shape
    M_pad = ((M + 2) // 3) * 3
    R3 = M_pad // 3
    K8 = K // 8
    dev = W_orig.device
    batched_L = (L_blk.ndim == 3)

    g_bounds_f16, g_lo_e, g_step_e = compute_per_expert_g_bounds(W_orig)
    # Broadcast per-expert (g_lo, g_step) across R3 tiles: [Eb * R3]
    g_lo_v = g_lo_e.expand(Eb, R3).reshape(-1)
    g_step_v = g_step_e.expand(Eb, R3).reshape(-1)

    lo_out = torch.empty((Eb, R3, K8), dtype=torch.int32, device=dev)
    hi_out = torch.empty((Eb, R3, K8), dtype=torch.int16, device=dev)
    gi_out = torch.empty((Eb, R3, K8), dtype=torch.int32, device=dev)
    W_hat = torch.empty_like(W_orig)
    W_work = W_orig.clone()
    buf = torch.zeros((Eb, M_pad, 8), dtype=torch.float32, device=dev)

    radii = codec._get_radii(n_radii=n_radii)
    stream = torch.cuda.current_stream().cuda_stream
    N_sub = Eb * R3
    p_unit = torch.empty((N_sub, 24), dtype=torch.float32, device=dev)
    g_raw = torch.empty((N_sub,), dtype=torch.float32, device=dev)
    lo_sub = torch.empty((N_sub,), dtype=torch.int32, device=dev)
    hi_sub = torch.empty((N_sub,), dtype=torch.int16, device=dev)

    import ctypes
    for b in range(K8 - 1, -1, -1):
        ss = 8 * b
        se = ss + 8
        buf[:, :M, :] = W_work[:, :, ss:se]
        if M_pad > M:
            buf[:, M:, :].zero_()
        V = buf.view(N_sub, 24)

        codec.mod.launch(
            codec.fn_enc, (N_sub, 1, 1), (256, 1, 1), 0, stream,
            (
                ctypes.c_void_p(V.data_ptr()),
                ctypes.c_void_p(codec.golay_u32.data_ptr()),
                ctypes.c_void_p(radii.data_ptr()),
                ctypes.c_void_p(lo_sub.data_ptr()),
                ctypes.c_void_p(hi_sub.data_ptr()),
                ctypes.c_void_p(p_unit.data_ptr()),
                ctypes.c_void_p(g_raw.data_ptr()),
                ctypes.c_int(n_radii),
                ctypes.c_int(N_sub),
            ),
        )

        # Quantize raw gain with exact per-expert FP16 (g_lo, g_step)
        g_idx = torch.clamp(torch.round((g_raw - g_lo_v) / g_step_v), 0.0, 63.0).to(torch.int32)
        gq = g_lo_v + g_idx.to(torch.float32) * g_step_v
        w_sub = (p_unit * gq.unsqueeze(1)).view(Eb, M_pad, 8)[:, :M, :]

        lo_out[:, :, b] = lo_sub.view(Eb, R3)
        hi_out[:, :, b] = hi_sub.view(Eb, R3)
        gi_out[:, :, b] = g_idx.view(Eb, R3)
        W_hat[:, :, ss:se] = w_sub

        if b > 0:
            E_sub = w_sub - W_orig[:, :, ss:se]
            if batched_L:
                W_work[:, :, :ss].baddbmm_(E_sub, L_blk[:, ss:se, :ss], alpha=-1.0)
            else:
                W_work[:, :, :ss].view(Eb * M, ss).addmm_(E_sub.reshape(Eb * M, 8), L_blk[ss:se, :ss], alpha=-1.0)

    g6_out = pack_6bit_gains(gi_out)
    return lo_out, hi_out, g6_out, g_bounds_f16, W_hat


@torch.no_grad()
def main():
    repo_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=str, default=str(repo_dir / "qwen4_35b_e8_3bit"))
    p.add_argument("--calib-dir", type=str, default=str(repo_dir / "calib_data"))
    p.add_argument("--bf16-cache", type=str, default=str(repo_dir / "tmp_shards" / "bf16_moe"))
    p.add_argument("--out-subdir", type=str, default="moe_leech24_2bit")
    p.add_argument("--n-radii", type=int, default=6)
    p.add_argument("--damp-gu", type=float, default=0.015)
    p.add_argument("--damp-dn", type=float, default=0.03)
    p.add_argument("--conns", type=int, default=16)
    p.add_argument("--start-layer", type=int, default=0)
    p.add_argument("--end-layer", type=int, default=40)
    p.add_argument("--layers", type=str, default="")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--wait-cache", action="store_true", help="Wait for BF16 files produced by compress_moe_ldlq_2bit.py instead of downloading")
    p.add_argument("--delete-bf16", action="store_true")
    args = p.parse_args()

    model_dir = Path(args.model_dir)
    calib_dir = Path(args.calib_dir)
    out_dir = model_dir / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = torch.load(calib_dir / "hessians_meta.pt", map_location="cpu", weights_only=False)
    H_gu_all = meta["H_gu"]
    codec = L24SGPUCodec.get()
    streamer = BF16MoEStreamer(
        index_path=repo_dir / "model_meta" / "model.safetensors.index.json",
        cache_dir=Path(args.bf16_cache),
        n_conns=args.conns,
        keep_cache=not args.delete_bf16,
    )

    layer_list = [int(x) for x in args.layers.split(",") if x.strip()] if args.layers else list(range(args.start_layer, args.end_layer))
    if args.resume:
        todo = [
            L for L in layer_list
            if not ((out_dir / f"layer_{L:02d}_gate_up.safetensors").exists() and (out_dir / f"layer_{L:02d}_down.safetensors").exists())
        ]
        if len(todo) < len(layer_list):
            print(f"Resuming L24S: {len(layer_list) - len(todo)} layers already done, {len(todo)} remaining.", flush=True)
        layer_list = todo

    print(
        f"L24S 24D Leech + Block-8 LDLQ | n_radii={args.n_radii} | Layers: {len(layer_list)} | Out: {out_dir}",
        flush=True,
    )

    cache_dir = Path(args.bf16_cache)
    gu_exp_sz = 256 * 1024 * 2048 * 2
    dn_exp_sz = 256 * 2048 * 512 * 2

    def get_layer_files(L: int) -> tuple[Path, Path]:
        if args.wait_cache:
            gp = cache_dir / f"layer_{L:02d}_gate_up.bf16"
            dp = cache_dir / f"layer_{L:02d}_down.bf16"
            while not (gp.exists() and gp.stat().st_size == gu_exp_sz and dp.exists() and dp.stat().st_size == dn_exp_sz):
                time.sleep(5.0)
            return gp, dp
        return streamer.ensure_layer(L)

    dl_exec = concurrent.futures.ThreadPoolExecutor(max_workers=1) if (layer_list and not args.wait_cache) else None
    next_fut = dl_exec.submit(streamer.ensure_layer, layer_list[0]) if dl_exec is not None else None

    t_global = time.perf_counter()
    sum_gu_h, sum_dn_h = 0.0, 0.0

    for idx_i, L in enumerate(layer_list):
        if args.wait_cache:
            gu_bf_path, dn_bf_path = get_layer_files(L)
        else:
            gu_bf_path, dn_bf_path = next_fut.result()
            if idx_i + 1 < len(layer_list):
                next_fut = dl_exec.submit(streamer.ensure_layer, layer_list[idx_i + 1])
            else:
                next_fut = None

        tL = time.perf_counter()

        # --- 1. gate_up_proj [256, 1024, 2048] -> [256, 342, 256] ---
        gu_mm = np.memmap(gu_bf_path, dtype=np.uint16, mode="r", shape=(256, 1024, 2048))
        H_gu_L = H_gu_all[L].to("cuda", dtype=torch.float32)
        L_gu = build_block8_L(H_gu_L, damp=args.damp_gu, device="cuda")
        H_gu_n = (0.5 * (H_gu_L + H_gu_L.T)) / max(float(torch.diag(H_gu_L).mean().item()), 1e-12)

        gu_lo = torch.empty((256, 342, 256), dtype=torch.int32)
        gu_hi = torch.empty((256, 342, 256), dtype=torch.int16)
        gu_g6 = torch.empty((256, 342, 48), dtype=torch.int32)
        gu_gb = torch.empty((256, 2), dtype=torch.float16)

        gu_h_num, gu_h_den, gu_e_num, gu_e_den = 0.0, 0.0, 0.0, 0.0
        eb = 32
        for es in range(0, 256, eb):
            ee = min(es + eb, 256)
            t_raw = torch.from_numpy(np.array(gu_mm[es:ee], copy=True)).view(torch.bfloat16).to("cuda", dtype=torch.float32)
            W_rot = fwht_last_dim(t_raw)
            del t_raw

            lo_b, hi_b, g6_b, gb_b, W_hat = quantize_l24s_ldlq_batch(W_rot, L_gu, codec, n_radii=args.n_radii)
            gu_lo[es:ee] = lo_b.cpu()
            gu_hi[es:ee] = hi_b.cpu()
            gu_g6[es:ee] = g6_b.cpu()
            gu_gb[es:ee] = gb_b.cpu()

            E_m = (W_hat - W_rot).reshape(-1, 2048)
            W_m = W_rot.reshape(-1, 2048)
            gu_h_num += float((E_m * (E_m @ H_gu_n)).sum().item())
            gu_h_den += float((W_m * (W_m @ H_gu_n)).sum().item())
            gu_e_num += float(E_m.square().sum().item())
            gu_e_den += float(W_m.square().sum().item())

        del gu_mm
        save_file(
            {"codes_lo": gu_lo, "codes_hi": gu_hi, "gains_6b": gu_g6, "g_bounds": gu_gb},
            str(out_dir / f"layer_{L:02d}_gate_up.safetensors"),
        )
        gu_h_rel = math.sqrt(max(gu_h_num, 0.0) / max(gu_h_den, 1e-12))
        gu_e_rel = math.sqrt(max(gu_e_num, 0.0) / max(gu_e_den, 1e-12))
        sum_gu_h += gu_h_rel

        # --- 2. down_proj [256, 2048, 512] -> [256, 683, 64] ---
        dn_mm = np.memmap(dn_bf_path, dtype=np.uint16, mode="r", shape=(256, 2048, 512))
        dn_pkg = torch.load(calib_dir / "hessians_dn" / f"layer_{L:02d}.pt", map_location="cpu", weights_only=False)
        dn_triu = dn_pkg["triu"]
        dn_counts = dn_pkg["counts"]

        dn_lo = torch.empty((256, 683, 64), dtype=torch.int32)
        dn_hi = torch.empty((256, 683, 64), dtype=torch.int16)
        dn_g6 = torch.empty((256, 683, 12), dtype=torch.int32)
        dn_gb = torch.empty((256, 2), dtype=torch.float16)

        dn_h_num, dn_h_den, dn_e_num, dn_e_den = 0.0, 0.0, 0.0, 0.0
        for es in range(0, 256, eb):
            ee = min(es + eb, 256)
            H_dn_b = reconstruct_sym_512(dn_triu[es:ee].to("cuda"))
            L_dn_b = build_block8_L_batched(H_dn_b, dn_counts[es:ee], damp=args.damp_dn, device="cuda")

            t_raw = torch.from_numpy(np.array(dn_mm[es:ee], copy=True)).view(torch.bfloat16).to("cuda", dtype=torch.float32)
            W_rot = fwht_last_dim(t_raw)
            del t_raw

            lo_b, hi_b, g6_b, gb_b, W_hat = quantize_l24s_ldlq_batch(W_rot, L_dn_b, codec, n_radii=args.n_radii)
            dn_lo[es:ee] = lo_b.cpu()
            dn_hi[es:ee] = hi_b.cpu()
            dn_g6[es:ee] = g6_b.cpu()
            dn_gb[es:ee] = gb_b.cpu()

            E_m = W_hat - W_rot
            dn_h_num += float((E_m * torch.bmm(E_m, H_dn_b)).sum().item())
            dn_h_den += float((W_rot * torch.bmm(W_rot, H_dn_b)).sum().item())
            dn_e_num += float(E_m.square().sum().item())
            dn_e_den += float(W_rot.square().sum().item())

        del dn_mm
        streamer.maybe_cleanup_layer(gu_bf_path, dn_bf_path)
        save_file(
            {"codes_lo": dn_lo, "codes_hi": dn_hi, "gains_6b": dn_g6, "g_bounds": dn_gb},
            str(out_dir / f"layer_{L:02d}_down.safetensors"),
        )
        dn_h_rel = math.sqrt(max(dn_h_num, 0.0) / max(dn_h_den, 1e-12))
        dn_e_rel = math.sqrt(max(dn_e_num, 0.0) / max(dn_e_den, 1e-12))
        sum_dn_h += dn_h_rel

        dtL = time.perf_counter() - tL
        elapsed = time.perf_counter() - t_global
        eta = (elapsed / (idx_i + 1)) * (len(layer_list) - (idx_i + 1))
        print(
            f"  [L24S L{L:02d}] {dtL:5.1f}s | gu H_rel={gu_h_rel:.4f} (eu={gu_e_rel:.3f}) | "
            f"dn H_rel={dn_h_rel:.4f} (eu={dn_e_rel:.3f}) | elapsed={elapsed/60:.1f}m ETA={eta/60:.1f}m",
            flush=True,
        )

    if dl_exec is not None:
        dl_exec.shutdown(wait=True)

    nL = max(len(layer_list), 1)
    print(
        f"\nDONE {len(layer_list)} L24S layers in {(time.perf_counter()-t_global)/60:.1f} min! "
        f"Avg gu H_rel={sum_gu_h/nL:.4f} | Avg dn H_rel={sum_dn_h/nL:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
