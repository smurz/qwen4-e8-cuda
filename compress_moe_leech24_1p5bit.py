"""
Exact 38-Bit Asymmetric Radial-Shell Leech-24D (L24A-38, 1.5833 bpp) + Block-8 Hessian-LDLQ MoE Compressor
for 100% ALL-40-LAYER VRAM Qwen4-35B-A3B (`11gb_leech` / `14gb_leech`) on a Single 12 GB GPU!

Reads true unquantized BF16 MoE weights (from local `tmp_shards/bf16_moe/` or HTTP-Range streaming),
applies exact FWHT, and runs 1-pass Block-8 Hessian-LDLQ with 3x8-tiled 38-bit L24A-38 algebraic encoding.

Outputs bit-exact safetensors in `qwen4_35b_e8_3bit/moe_leech24_1p5bit/` (6.406 GB total for ALL 40 layers /
10,240 experts -> fits 100.0% permanently in 12 GB VRAM with ZERO PCIe offload & ZERO pinned MoE RAM!).
"""

from __future__ import annotations

import argparse
import concurrent.futures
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
from leech24_1p5_codec import L24A38GPUCodec
from leech24_codec import pack_6bit_gains


@torch.no_grad()
def fit_per_expert_g_lut(W_orig_norm: torch.Tensor, codec: L24A38GPUCodec) -> torch.Tensor:
    """
    Fast per-expert 4-bin Lloyd-Max g_lut fit [Eb, 4] float16 on a stratified 1/8 column subsample (< 2 ms/batch!).
    Adapts radii cleanly to heavy-tailed vs Gaussian layers (L00, L22, L39, etc.).
    """
    Eb, M, K = W_orig_norm.shape
    M_pad = ((M + 2) // 3) * 3
    R3 = M_pad // 3
    K8 = K // 8
    dev = W_orig_norm.device

    Wp = torch.zeros((Eb, M_pad, K), dtype=torch.float32, device=dev)
    Wp[:, :M, :] = W_orig_norm
    # Subsample 32 columns per expert (32 * R3 ~ 11K-22K vectors/expert)
    stride = max(1, K8 // 32)
    cols = torch.arange(0, K8, stride, device=dev)[:32]
    V_sub = (
        Wp.view(Eb, R3, 3, K8, 8)[:, :, :, cols, :]
        .permute(0, 1, 3, 2, 4)
        .reshape(Eb, -1, 24)
        .contiguous()
    )
    N_per_e = V_sub.shape[1]
    _, _, dots, _, _, dotl = codec.encode_dual(V_sub.reshape(-1, 24))
    dots = dots.view(Eb, N_per_e)
    dotl = dotl.view(Eb, N_per_e)

    g_out = torch.empty((Eb, 4), dtype=torch.float16, device=dev)
    for e in range(Eb):
        bd = torch.stack([dots[e], dotl[e], dotl[e], dots[e]], dim=1)  # [N_e, 4]
        r_b = torch.tensor([3.45, 4.20, 5.03, 5.75], dtype=torch.float32, device=dev)
        for _ in range(12):
            bb = ((r_b[None, :] ** 2) - 2.0 * r_b[None, :] * bd).argmin(dim=1)
            for b in range(4):
                sel = (bb == b)
                if sel.sum() > 16:
                    r_b[b] = bd[sel, b].mean()
        g_out[e] = r_b.to(torch.float16)
    return g_out


@torch.no_grad()
def quantize_l24a38_ldlq_batch(
    W_orig: torch.Tensor,   # [Eb, M, K] float32 (FWHT-rotated)
    L_blk: torch.Tensor,    # [K, K] or [Eb, K, K] float32
    codec: L24A38GPUCodec,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact 1-pass Block-8 Hessian-LDLQ with 3x8-tiled 38-bit L24A-38.
    Returns (codes_lo, codes_hi6, row_sc, g_lut, W_hat).
    """
    Eb, M, K = W_orig.shape
    M_pad = ((M + 2) // 3) * 3
    R3 = M_pad // 3
    K8 = K // 8
    dev = W_orig.device
    batched_L = (L_blk.ndim == 3)

    # 1. Exact per-tile-row FP16 RMS scale
    Wp = torch.zeros((Eb, M_pad, K), dtype=torch.float32, device=dev)
    Wp[:, :M, :] = W_orig
    V_all = Wp.view(Eb, R3, 3, K8, 8).permute(0, 1, 3, 2, 4).reshape(Eb, R3, K8, 24)
    row_rms = torch.sqrt(V_all.square().mean(dim=(2, 3)).clamp(min=1e-12))
    row_sc_f16 = row_rms.to(torch.float16).clamp(min=1e-4)
    row_sc_m = row_sc_f16.float().unsqueeze(-1).expand(Eb, R3, 3).reshape(Eb, M_pad)[:, :M].unsqueeze(-1)

    W_orig_norm = W_orig / row_sc_m
    g_lut_f16 = fit_per_expert_g_lut(W_orig_norm, codec)     # [Eb, 4] fp16
    g_lut_f32 = g_lut_f16.float().contiguous()               # [Eb, 4] fp32
    # Broadcast [Eb, 1, 4] -> [Eb * R3, 4] for fast bin selection
    g_lut_v = g_lut_f32.unsqueeze(1).expand(Eb, R3, 4).reshape(Eb * R3, 4)

    W_work = W_orig_norm.clone()
    W_hat_norm = torch.empty_like(W_orig)
    lo_out = torch.empty((Eb, R3, K8), dtype=torch.int32, device=dev)
    hi6_raw = torch.empty((Eb, R3, K8), dtype=torch.int32, device=dev)
    buf = torch.zeros((Eb, M_pad, 8), dtype=torch.float32, device=dev)
    N_sub = Eb * R3

    for j in range(K8 - 1, -1, -1):
        c0 = j * 8
        c1 = c0 + 8
        buf[:, :M, :] = W_work[:, :, c0:c1]
        if M_pad > M:
            buf[:, M:, :].zero_()
        V_j = buf.view(N_sub, 24).contiguous()

        gs, rs, dots, gl, rl, dotl = codec.encode_dual(V_j)
        bd = torch.stack([dots, dotl, dotl, dots], dim=1)  # [N_sub, 4]
        best_b = ((g_lut_v ** 2) - 2.0 * g_lut_v * bd).argmin(dim=1)
        use_large = (best_b == 1) | (best_b == 2)
        g_win = torch.where(use_large, gl, gs).to(torch.int64) & 0xFFF
        r_win = torch.where(use_large, rl, rs).to(torch.int64) & 0xFFFFFFFF
        R_full = r_win + codec.bin_off_i64[best_b]

        lo_j = (g_win | ((R_full & 0xFFFFF) << 12)).to(torch.uint32).view(torch.int32).contiguous()
        hi6_j = ((R_full >> 20) & 63).to(torch.int32).contiguous()

        v_dec = codec.decode_batched(lo_j, hi6_j, g_lut_f32, vecs_per_exp=R3)
        Q_j = v_dec.view(Eb, M_pad, 8)[:, :M, :]

        lo_out[:, :, j] = lo_j.view(Eb, R3)
        hi6_raw[:, :, j] = hi6_j.view(Eb, R3)
        W_hat_norm[:, :, c0:c1] = Q_j

        if j > 0:
            E_sub = Q_j - W_orig_norm[:, :, c0:c1]
            if batched_L:
                W_work[:, :, :c0].baddbmm_(E_sub, L_blk[:, c0:c1, :c0], alpha=-1.0)
            else:
                W_work[:, :, :c0].view(Eb * M, c0).addmm_(E_sub.reshape(Eb * M, 8), L_blk[c0:c1, :c0], alpha=-1.0)

    hi6_pk = pack_6bit_gains(hi6_raw)
    return lo_out, hi6_pk, row_sc_f16, g_lut_f16, W_hat_norm * row_sc_m


@torch.no_grad()
def main():
    repo_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=str, default=str(repo_dir / "qwen4_35b_e8_3bit"))
    p.add_argument("--calib-dir", type=str, default=str(repo_dir / "calib_data"))
    p.add_argument("--bf16-cache", type=str, default=str(repo_dir / "tmp_shards" / "bf16_moe"))
    p.add_argument("--out-subdir", type=str, default="moe_leech24_1p5bit")
    p.add_argument("--damp-gu", type=float, default=0.015)
    p.add_argument("--damp-dn", type=float, default=0.03)
    p.add_argument("--conns", type=int, default=16)
    p.add_argument("--start-layer", type=int, default=0)
    p.add_argument("--end-layer", type=int, default=40)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--delete-bf16", action="store_true")
    args = p.parse_args()

    model_dir = Path(args.model_dir)
    calib_dir = Path(args.calib_dir)
    out_dir = model_dir / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = torch.load(calib_dir / "hessians_meta.pt", map_location="cpu", weights_only=False)
    H_gu_all = meta["H_gu"]
    codec = L24A38GPUCodec.get()

    streamer = BF16MoEStreamer(
        index_path=repo_dir / "model_meta" / "model.safetensors.index.json",
        cache_dir=Path(args.bf16_cache),
        n_conns=args.conns,
        keep_cache=not args.delete_bf16,
    )

    layer_list = list(range(args.start_layer, args.end_layer))
    if args.resume:
        todo = [
            L for L in layer_list
            if not ((out_dir / f"layer_{L:02d}_gate_up.safetensors").exists() and (out_dir / f"layer_{L:02d}_down.safetensors").exists())
        ]
        if len(todo) < len(layer_list):
            print(f"Resuming: {len(layer_list) - len(todo)} layers complete, {len(todo)} remaining.", flush=True)
        layer_list = todo
    if not layer_list:
        print("All requested layers already complete!")
        return

    print(
        f"Compressing {len(layer_list)} layers with 38-Bit Asymmetric Leech-24D (L24A-38, 1.5833 bpp) + Block-8 LDLQ -> {out_dir}",
        flush=True,
    )

    dl_exec = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    next_fut = dl_exec.submit(streamer.ensure_layer, layer_list[0])
    t_glob = time.perf_counter()
    sum_gu, sum_dn = 0.0, 0.0

    for idx_i, L in enumerate(layer_list):
        gu_bf_path, dn_bf_path = next_fut.result()
        if idx_i + 1 < len(layer_list):
            next_fut = dl_exec.submit(streamer.ensure_layer, layer_list[idx_i + 1])

        tL = time.perf_counter()
        # --- 1. gate_up_proj [256, 1024, 2048] ---
        gu_mm = np.memmap(gu_bf_path, dtype=np.uint16, mode="r", shape=(256, 1024, 2048))
        H_gu_L = H_gu_all[L].to("cuda", dtype=torch.float32)
        L_gu = build_block8_L(H_gu_L, damp=args.damp_gu, device="cuda")
        H_gu_n = (0.5 * (H_gu_L + H_gu_L.T)) / max(float(torch.diag(H_gu_L).mean().item()), 1e-12)

        gu_lo = torch.empty((256, 342, 256), dtype=torch.int32)
        gu_hi6 = torch.empty((256, 342, 48), dtype=torch.int32)
        gu_rsc = torch.empty((256, 342), dtype=torch.float16)
        gu_gl = torch.empty((256, 4), dtype=torch.float16)
        gu_num, gu_den, gu_enum, gu_eden = 0.0, 0.0, 0.0, 0.0

        for es in range(0, 256, 32):
            ee = min(es + 32, 256)
            t_raw = torch.from_numpy(np.array(gu_mm[es:ee], copy=True)).view(torch.bfloat16).to("cuda", dtype=torch.float32)
            W_src = fwht_last_dim(t_raw)
            del t_raw
            lo, hi6, rsc, gl, W_hat = quantize_l24a38_ldlq_batch(W_src, L_gu, codec)
            gu_lo[es:ee], gu_hi6[es:ee], gu_rsc[es:ee], gu_gl[es:ee] = lo.cpu(), hi6.cpu(), rsc.cpu(), gl.cpu()
            E = (W_hat - W_src).reshape(-1, 2048)
            Wf = W_src.reshape(-1, 2048)
            gu_num += float((E * (E @ H_gu_n)).sum().item())
            gu_den += float((Wf * (Wf @ H_gu_n)).sum().item())
            gu_enum += float(E.square().sum().item())
            gu_eden += float(Wf.square().sum().item())
        del gu_mm
        save_file(
            {"codes_lo": gu_lo, "codes_hi6": gu_hi6, "row_sc": gu_rsc, "g_lut": gu_gl},
            str(out_dir / f"layer_{L:02d}_gate_up.safetensors"),
        )
        gu_hrel = math.sqrt(max(gu_num, 0.0) / max(gu_den, 1e-12))
        gu_erel = math.sqrt(max(gu_enum, 0.0) / max(gu_eden, 1e-12))

        # --- 2. down_proj [256, 2048, 512] ---
        dn_mm = np.memmap(dn_bf_path, dtype=np.uint16, mode="r", shape=(256, 2048, 512))
        dn_pkg = torch.load(calib_dir / "hessians_dn" / f"layer_{L:02d}.pt", map_location="cpu", weights_only=False)
        dn_triu, dn_counts = dn_pkg["triu"], dn_pkg["counts"]

        dn_lo = torch.empty((256, 683, 64), dtype=torch.int32)
        dn_hi6 = torch.empty((256, 683, 12), dtype=torch.int32)
        dn_rsc = torch.empty((256, 683), dtype=torch.float16)
        dn_gl = torch.empty((256, 4), dtype=torch.float16)
        dn_num, dn_den, dn_enum, dn_eden = 0.0, 0.0, 0.0, 0.0

        for es in range(0, 256, 32):
            ee = min(es + 32, 256)
            H_dn_b = reconstruct_sym_512(dn_triu[es:ee].to("cuda"))
            L_dn_b = build_block8_L_batched(H_dn_b, dn_counts[es:ee], damp=args.damp_dn, device="cuda")
            t_raw = torch.from_numpy(np.array(dn_mm[es:ee], copy=True)).view(torch.bfloat16).to("cuda", dtype=torch.float32)
            W_src = fwht_last_dim(t_raw)
            del t_raw
            lo, hi6, rsc, gl, W_hat = quantize_l24a38_ldlq_batch(W_src, L_dn_b, codec)
            dn_lo[es:ee], dn_hi6[es:ee], dn_rsc[es:ee], dn_gl[es:ee] = lo.cpu(), hi6.cpu(), rsc.cpu(), gl.cpu()
            E = W_hat - W_src
            dn_num += float((E * torch.bmm(E, H_dn_b)).sum().item())
            dn_den += float((W_src * torch.bmm(W_src, H_dn_b)).sum().item())
            dn_enum += float(E.square().sum().item())
            dn_eden += float(W_src.square().sum().item())
        del dn_mm
        streamer.maybe_cleanup_layer(gu_bf_path, dn_bf_path)
        save_file(
            {"codes_lo": dn_lo, "codes_hi6": dn_hi6, "row_sc": dn_rsc, "g_lut": dn_gl},
            str(out_dir / f"layer_{L:02d}_down.safetensors"),
        )
        dn_hrel = math.sqrt(max(dn_num, 0.0) / max(dn_den, 1e-12))
        dn_erel = math.sqrt(max(dn_enum, 0.0) / max(dn_eden, 1e-12))
        sum_gu += gu_hrel
        sum_dn += dn_hrel

        print(
            f"[L{L:02d}] L24A-38 LDLQ ({time.perf_counter()-tL:4.1f}s) | "
            f"gate_up H_rel={gu_hrel:.4f} (eu={gu_erel:.4f}) | "
            f"down H_rel={dn_hrel:.4f} (eu={dn_erel:.4f})",
            flush=True,
        )

    dl_exec.shutdown(wait=True)
    nL = max(len(layer_list), 1)
    tot_gb = sum(f.stat().st_size for f in out_dir.glob("*.safetensors")) / 1e9
    print(
        f"\nDONE {nL} layers in {time.perf_counter()-t_glob:.1f}s | {tot_gb:.3f} GB total | "
        f"Avg gate_up H_rel={sum_gu/nL:.4f} | Avg down H_rel={sum_dn/nL:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
