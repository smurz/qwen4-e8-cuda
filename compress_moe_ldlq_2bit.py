"""
Exact Block-8 Hessian-LDLQ E8S 2-Bit MoE Compressor in FWHT Basis for Qwen4-35B-A3B.

Given:
  - Existing near-lossless 3-bit E8 MoE weights in qwen4_35b_e8_3bit/moe_tensors/ (zero 64 GB re-download!)
  - Collected FWHT-basis Hessians H_gu [40, 2048, 2048] and per-expert H_dn [40, 256, 512, 512]
    from collect_hessian_router.py

Algorithm (Exact Block-8 LDLQ, QuIP# Section 3.1 generalized to 8D E8S with block-64 scales):
  1. Damped Hessian in FWHT coordinates: H_d = H / N + damp * mean(diag(H / N)) * I
  2. Exact Cholesky: H_d = L_chol @ L_chol.T
  3. Block-8 unit lower-triangular factor:
       L_blk[:, 8b:8b+8] = L_chol[:, 8b:8b+8] @ inv(L_chol[8b:8b+8, 8b:8b+8])
     so H_d = L_blk @ D_blk @ L_blk.T with D_blk block-8x8 diagonal.
  4. Right-to-left quantization across 64-col scale groups g = K//64 - 1 .. 0:
       - 2-pass intra-group optimal FP16 scale refinement + intra-group Block-8 error feedback
       - Exact error vs W_orig: E_g = W_hat_g - W_orig_g
       - Single TensorCore GEMM inter-group feedback: W_work[:, :64*g] -= E_g @ L_blk[64*g:64*g+64, :64*g]
  5. Outputs 100% format-compatible (c1: int16, scales: float16) safetensors in moe_ldlq_2bit/,
     running directly on our existing 50-62+ tok/s sm_89 CUDA MoE kernels with ZERO kernel changes!
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from e8_codec import E8GPUContext


def build_block8_L(H_raw: torch.Tensor, damp: float = 0.01, device: str = "cuda") -> torch.Tensor:
    """
    Build exact Block-8 unit lower-triangular LDLQ factor L_blk [K, K] float32 from raw symmetric H_raw [K, K].
    Guarantees H_d = L_blk @ D_blk @ L_blk.T and L_blk[8b:8b+8, 8b:8b+8] == I_8.
    """
    K = H_raw.shape[0]
    H = H_raw.to(device=device, dtype=torch.float64)
    H = 0.5 * (H + H.T)
    diag_mean = float(torch.diag(H).mean().item())
    if diag_mean <= 1e-12:
        return torch.eye(K, dtype=torch.float32, device=device)

    H = H / diag_mean
    # Progressive damping fallback in case of near-singular expert Hessian
    eye = torch.eye(K, dtype=torch.float64, device=device)
    L_chol = None
    for d_try in (damp, damp * 3.0, damp * 10.0, 0.25, 1.0):
        try:
            L_chol = torch.linalg.cholesky(H + d_try * eye)
            break
        except RuntimeError:
            continue
    if L_chol is None:
        return torch.eye(K, dtype=torch.float32, device=device)

    # Convert L_chol into exact Block-8 unit lower-triangular L_blk:
    # For each 8-col block b: L_blk[8b:, 8b:8b+8] = L_chol[8b:, 8b:8b+8] @ inv(L_chol[8b:8b+8, 8b:8b+8])
    B = K // 8
    L_blk = torch.zeros_like(L_chol)
    # Batch-invert all B diagonal 8x8 lower-triangular blocks at once!
    diag_blocks = torch.stack([L_chol[8 * b : 8 * b + 8, 8 * b : 8 * b + 8] for b in range(B)], dim=0)  # [B, 8, 8]
    inv_diag = torch.linalg.inv(diag_blocks)  # [B, 8, 8]
    for b in range(B):
        s = 8 * b
        L_blk[s:, s : s + 8] = L_chol[s:, s : s + 8] @ inv_diag[b]
        L_blk[s : s + 8, s : s + 8] = torch.eye(8, dtype=torch.float64, device=device)

    return L_blk.to(torch.float32)


def build_block8_L_batched(H_batch: torch.Tensor, counts: torch.Tensor, damp: float = 0.01, min_count: int = 32, device: str = "cuda") -> torch.Tensor:
    """
    Build exact Block-8 unit lower-triangular L_blk [E, K, K] float32 for a batch of E experts.
    Rare experts (count < min_count) smoothly increase damping toward identity (graceful RTN fallback!).
    """
    E, K, _ = H_batch.shape
    B = K // 8
    H = H_batch.to(device=device, dtype=torch.float64)
    H = 0.5 * (H + H.transpose(1, 2))

    eye = torch.eye(K, dtype=torch.float64, device=device)
    L_out = eye.unsqueeze(0).expand(E, K, K).clone().to(torch.float32)

    diag_means = torch.diagonal(H, dim1=1, dim2=2).mean(dim=1)  # [E]
    counts_gpu = counts.to(device=device, dtype=torch.float64)

    # Adaptive damping: sparse experts get slightly stronger shrinkage toward identity!
    # e.g., count >= 512 -> damp; count = 64 -> damp * 4; count < min_count -> damp = 1.0
    eff_damp = torch.where(
        counts_gpu >= min_count,
        (damp * (512.0 / counts_gpu.clamp(min=min_count, max=512.0))).clamp(max=0.25),
        torch.full_like(counts_gpu, 1.0),
    )

    valid = (diag_means > 1e-12) & (counts_gpu >= min_count)
    if not valid.any():
        return L_out

    v_idx = valid.nonzero(as_tuple=False).squeeze(-1)
    Hv = H[v_idx] / diag_means[v_idx].view(-1, 1, 1)
    Hv = Hv + eff_damp[v_idx].view(-1, 1, 1) * eye.unsqueeze(0)

    L_chol, info = torch.linalg.cholesky_ex(Hv)
    # Fallback for any numerical non-PD edge case
    bad = info != 0
    if bad.any():
        for bi in bad.nonzero(as_tuple=False).squeeze(-1).tolist():
            Hv_i = Hv[bi]
            for extra in (0.05, 0.2, 1.0):
                Lc, inf = torch.linalg.cholesky_ex(Hv_i + extra * eye)
                if int(inf.item()) == 0:
                    L_chol[bi] = Lc
                    break
            else:
                L_chol[bi] = eye

    # Batch-invert all [Ev, B, 8, 8] diagonal blocks!
    Ev = L_chol.shape[0]
    diag_blks = torch.stack([L_chol[:, 8 * b : 8 * b + 8, 8 * b : 8 * b + 8] for b in range(B)], dim=1)  # [Ev, B, 8, 8]
    inv_diag = torch.linalg.inv(diag_blks)  # [Ev, B, 8, 8]
    L_blk_v = torch.zeros_like(L_chol)
    eye8 = torch.eye(8, dtype=torch.float64, device=device).unsqueeze(0)
    for b in range(B):
        s = 8 * b
        L_blk_v[:, s:, s : s + 8] = torch.bmm(L_chol[:, s:, s : s + 8], inv_diag[:, b])
        L_blk_v[:, s : s + 8, s : s + 8] = eye8

    L_out[v_idx] = L_blk_v.to(torch.float32)
    return L_out


@torch.no_grad()
def quantize_ldlq_e8s_2bit_shared_H(
    W_orig: torch.Tensor,
    L_blk: torch.Tensor,
    ctx: E8GPUContext,
    beta_init: float = 0.96,
    refine_scale: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact Block-8 Hessian-LDLQ E8S 2-bit quantization of W_orig [M, K] (already FWHT-rotated)
    under shared Block-8 unit lower-triangular L_blk [K, K].
    Returns:
      c1:     [M, K // 8] int16
      scales: [M, K // 64] float16
      W_hat:  [M, K] float32
    """
    M, K = W_orig.shape
    n_groups = K // 64
    dev = W_orig.device

    W_work = W_orig.clone()
    W_hat = torch.empty_like(W_orig)
    c1_out = torch.empty((M, K // 8), dtype=torch.int16, device=dev)
    sc_out = torch.empty((M, n_groups), dtype=torch.float16, device=dev)

    for g in range(n_groups - 1, -1, -1):
        gs = 64 * g
        ge = gs + 64
        Wg0 = W_work[:, gs:ge]          # [M, 64] (includes all feedback from groups > g)
        Wo_g = W_orig[:, gs:ge]         # [M, 64]
        L_gg = L_blk[gs:ge, gs:ge]      # [64, 64]

        rms_g = torch.sqrt(Wg0.square().mean(dim=1, keepdim=True) + 1e-12)  # [M, 1]
        sc_g = (rms_g * beta_init).to(torch.float16).to(torch.float32).clamp(min=1e-7)

        n_passes = 2 if refine_scale else 1
        for p_idx in range(n_passes):
            Wg_loc = Wg0.clone()
            xhat_g = torch.empty((M, 64), dtype=torch.float32, device=dev)
            wtgt_g = torch.empty((M, 64), dtype=torch.float32, device=dev)
            c1_g = torch.empty((M, 8), dtype=torch.int16, device=dev)
            inv_norm = beta_init / sc_g  # normalizes W_target to unit-RMS scale expected by E8S!

            for sub in range(7, -1, -1):
                ss = 8 * sub
                se = ss + 8
                tgt = Wg_loc[:, ss:se]
                wtgt_g[:, ss:se] = tgt
                bn = tgt * inv_norm
                c_sub, xh_sub = ctx.encode_e8s_2bit_vectors(bn, chunk_size=M)
                c1_g[:, sub] = c_sub
                xhat_g[:, ss:se] = xh_sub
                w_hat_sub = xh_sub * sc_g
                if sub > 0:
                    E_sub = w_hat_sub - Wo_g[:, ss:se]
                    Wg_loc[:, :ss].addmm_(E_sub, L_gg[ss:se, :ss], alpha=-1.0)

            if p_idx == 0 and refine_scale:
                # Optimal LSQ FP16 scale for this 64-block!
                num = (wtgt_g * xhat_g).sum(dim=1, keepdim=True)
                den = xhat_g.square().sum(dim=1, keepdim=True) + 1e-12
                sc_new = (num / den).clamp(min=1e-7).to(torch.float16).to(torch.float32)
                sc_g = sc_new

        W_hat_g = xhat_g * sc_g
        W_hat[:, gs:ge] = W_hat_g
        c1_out[:, 8 * g : 8 * g + 8] = c1_g
        sc_out[:, g] = sc_g.squeeze(1).to(torch.float16)

        # Single big TensorCore GEMM propagating exact group error E_g to all earlier groups 0..g-1!
        if g > 0:
            E_g = W_hat_g - Wo_g  # [M, 64]
            W_work[:, :gs].addmm_(E_g, L_blk[gs:ge, :gs], alpha=-1.0)

    return c1_out, sc_out, W_hat


@torch.no_grad()
def quantize_ldlq_e8s_2bit_batched_H(
    W_orig: torch.Tensor,
    L_blk: torch.Tensor,
    ctx: E8GPUContext,
    beta_init: float = 0.96,
    refine_scale: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Batched Block-8 Hessian-LDLQ E8S 2-bit quantization for E experts in parallel:
      W_orig: [E, M, K] float32 (already FWHT-rotated)
      L_blk:  [E, K, K] float32 (per-expert Block-8 unit lower-triangular)
    Returns:
      c1:     [E, M, K // 8] int16
      scales: [E, M, K // 64] float16
      W_hat:  [E, M, K] float32
    """
    E, M, K = W_orig.shape
    n_groups = K // 64
    dev = W_orig.device

    W_work = W_orig.clone()
    W_hat = torch.empty_like(W_orig)
    c1_out = torch.empty((E, M, K // 8), dtype=torch.int16, device=dev)
    sc_out = torch.empty((E, M, n_groups), dtype=torch.float16, device=dev)

    for g in range(n_groups - 1, -1, -1):
        gs = 64 * g
        ge = gs + 64
        Wg0 = W_work[:, :, gs:ge]       # [E, M, 64]
        Wo_g = W_orig[:, :, gs:ge]      # [E, M, 64]
        L_gg = L_blk[:, gs:ge, gs:ge]   # [E, 64, 64]

        rms_g = torch.sqrt(Wg0.square().mean(dim=2, keepdim=True) + 1e-12)  # [E, M, 1]
        sc_g = (rms_g * beta_init).to(torch.float16).to(torch.float32).clamp(min=1e-7)

        n_passes = 2 if refine_scale else 1
        for p_idx in range(n_passes):
            Wg_loc = Wg0.clone()
            xhat_g = torch.empty((E, M, 64), dtype=torch.float32, device=dev)
            wtgt_g = torch.empty((E, M, 64), dtype=torch.float32, device=dev)
            c1_g = torch.empty((E, M, 8), dtype=torch.int16, device=dev)
            inv_norm = beta_init / sc_g

            for sub in range(7, -1, -1):
                ss = 8 * sub
                se = ss + 8
                tgt = Wg_loc[:, :, ss:se]
                wtgt_g[:, :, ss:se] = tgt
                bn = (tgt * inv_norm).reshape(E * M, 8)
                c_sub, xh_sub = ctx.encode_e8s_2bit_vectors(bn, chunk_size=E * M)
                c1_g[:, :, sub] = c_sub.view(E, M)
                xh_sub = xh_sub.view(E, M, 8)
                xhat_g[:, :, ss:se] = xh_sub
                w_hat_sub = xh_sub * sc_g
                if sub > 0:
                    E_sub = w_hat_sub - Wo_g[:, :, ss:se]
                    Wg_loc[:, :, :ss].baddbmm_(E_sub, L_gg[:, ss:se, :ss], alpha=-1.0)

            if p_idx == 0 and refine_scale:
                num = (wtgt_g * xhat_g).sum(dim=2, keepdim=True)
                den = xhat_g.square().sum(dim=2, keepdim=True) + 1e-12
                sc_g = (num / den).clamp(min=1e-7).to(torch.float16).to(torch.float32)

        W_hat_g = xhat_g * sc_g
        W_hat[:, :, gs:ge] = W_hat_g
        c1_out[:, :, 8 * g : 8 * g + 8] = c1_g
        sc_out[:, :, g] = sc_g.squeeze(2).to(torch.float16)

        if g > 0:
            E_g = W_hat_g - Wo_g
            W_work[:, :, :gs].baddbmm_(E_g, L_blk[:, gs:ge, :gs], alpha=-1.0)

    return c1_out, sc_out, W_hat


def reconstruct_sym_512(triu: torch.Tensor) -> torch.Tensor:
    """Reconstruct [E, 512, 512] symmetric float32 tensor from compact upper-triangle [E, 131328]."""
    E = triu.shape[0]
    mat = torch.zeros((E, 512, 512), dtype=torch.float32, device=triu.device)
    idx = torch.triu_indices(512, 512, device=triu.device)
    mat[:, idx[0], idx[1]] = triu
    mat[:, idx[1], idx[0]] = triu
    return mat


@torch.no_grad()
def run_ldlq_compression():
    repo_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=str, default=str(repo_dir / "qwen4_35b_e8_3bit"))
    p.add_argument("--calib-dir", type=str, default=str(repo_dir / "calib_data"))
    p.add_argument("--out-subdir", type=str, default="moe_ldlq_2bit")
    p.add_argument("--damp-gu", type=float, default=0.01)
    p.add_argument("--damp-dn", type=float, default=0.02)
    p.add_argument("--start-layer", type=int, default=0)
    p.add_argument("--end-layer", type=int, default=40)
    p.add_argument("--layers", type=str, default="", help="Optional comma-separated subset of layers (e.g. '0,15,35') for quick damping test")
    p.add_argument("--no-refine-scale", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Do not write safetensors (for damping sweep)")
    args = p.parse_args()

    model_dir = Path(args.model_dir)
    calib_dir = Path(args.calib_dir)
    out_dir = model_dir / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    t_meta = manifest["tensors"]
    meta = torch.load(calib_dir / "hessians_meta.pt", map_location="cpu", weights_only=False)
    H_gu_all = meta["H_gu"]  # [40, 2048, 2048]
    ctx = E8GPUContext("cuda")

    # Empirically verify exact canonical beta_init for E8S-2bit once (~0.05s)
    torch.manual_seed(0)
    g_test = torch.randn((32768, 8), device="cuda")
    _, xh_test = ctx.encode_e8s_2bit_vectors(g_test)
    beta_init = float((g_test * xh_test).sum() / (xh_test.square().sum() + 1e-12))
    print(f"Canonical E8S-2bit beta_init = {beta_init:.5f} | Output dir: {out_dir}", flush=True)

    t_global = time.perf_counter()
    sum_gu_rtn, sum_gu_ldlq = 0.0, 0.0
    sum_dn_rtn, sum_dn_ldlq = 0.0, 0.0

    layer_list = [int(x) for x in args.layers.split(",") if x.strip()] if args.layers else list(range(args.start_layer, args.end_layer))
    for L in layer_list:
        tL = time.perf_counter()
        gu_key = f"model.layers.{L}.mlp.experts.gate_up_proj"
        dn_key = f"model.layers.{L}.mlp.experts.down_proj"
        gu_gamma = float(t_meta[gu_key]["gamma"])
        dn_gamma = float(t_meta[dn_key]["gamma"])

        # --- 1. gate_up_proj [256, 1024, 2048] ---
        gu_src = load_file(str(model_dir / t_meta[gu_key]["file"]))
        H_gu_L = H_gu_all[L].to("cuda", dtype=torch.float32)
        L_gu = build_block8_L(H_gu_L, damp=args.damp_gu, device="cuda")
        # Normalize H_gu_L for clean relative proxy error logging
        H_gu_n = (0.5 * (H_gu_L + H_gu_L.T)) / max(float(torch.diag(H_gu_L).mean().item()), 1e-12)

        gu_c1_out = torch.empty((256, 1024, 256), dtype=torch.int16)
        gu_sc_out = torch.empty((256, 1024, 32), dtype=torch.float16)

        gu_num_rtn, gu_num_ldlq, gu_den = 0.0, 0.0, 0.0
        gu_e_rtn, gu_e_ldlq, gu_e_den = 0.0, 0.0, 0.0
        eb = 32  # 32 experts = 32,768 rows x 2048 cols (268 MB f32 -> blazing fast on RTX 4080!)
        for es in range(0, 256, eb):
            ee = min(es + eb, 256)
            c1_s = gu_src["c1"][es:ee].to("cuda")
            sc_s = gu_src["scales"][es:ee].to("cuda")
            c2_s = gu_src["c2"][es:ee].to("cuda")
            # Decode high-accuracy 3-bit source (already in FWHT-2048 basis!)
            W3 = ctx.decode_rotated(c1_s, sc_s, c2_s, gu_gamma, "e8_3bit", out_dtype=torch.float32).reshape(-1, 2048)
            W2_rtn = ctx.decode_rotated(c1_s, sc_s, None, 0.0, "e8_2bit", out_dtype=torch.float32).reshape(-1, 2048)

            c1_q, sc_q, W2_ldlq = quantize_ldlq_e8s_2bit_shared_H(
                W3, L_gu, ctx, beta_init=beta_init, refine_scale=not args.no_refine_scale
            )
            gu_c1_out[es:ee] = c1_q.view(ee - es, 1024, 256).cpu()
            gu_sc_out[es:ee] = sc_q.view(ee - es, 1024, 32).cpu()

            # Measure exact Hessian-weighted & Euclidean relative error!
            E_rtn = W2_rtn - W3
            E_ld = W2_ldlq - W3
            gu_num_rtn += float((E_rtn * (E_rtn @ H_gu_n)).sum().item())
            gu_num_ldlq += float((E_ld * (E_ld @ H_gu_n)).sum().item())
            gu_den += float((W3 * (W3 @ H_gu_n)).sum().item())
            gu_e_rtn += float(E_rtn.square().sum().item())
            gu_e_ldlq += float(E_ld.square().sum().item())
            gu_e_den += float(W3.square().sum().item())

        if not args.dry_run:
            save_file({"c1": gu_c1_out, "scales": gu_sc_out}, str(out_dir / f"layer_{L:02d}_gate_up.safetensors"))
        gu_rel_rtn = math.sqrt(max(gu_num_rtn, 0.0) / max(gu_den, 1e-12))
        gu_rel_ldlq = math.sqrt(max(gu_num_ldlq, 0.0) / max(gu_den, 1e-12))
        gu_eu_ldlq = math.sqrt(max(gu_e_ldlq, 0.0) / max(gu_e_den, 1e-12))
        sum_gu_rtn += gu_rel_rtn
        sum_gu_ldlq += gu_rel_ldlq

        # --- 2. down_proj [256, 2048, 512] (per-expert H_dn!) ---
        dn_src = load_file(str(model_dir / t_meta[dn_key]["file"]))
        dn_h_pkg = torch.load(calib_dir / "hessians_dn" / f"layer_{L:02d}.pt", map_location="cpu", weights_only=False)
        dn_triu = dn_h_pkg["triu"]      # [256, 131328]
        dn_counts = dn_h_pkg["counts"]  # [256]

        dn_c1_out = torch.empty((256, 2048, 64), dtype=torch.int16)
        dn_sc_out = torch.empty((256, 2048, 8), dtype=torch.float16)

        dn_num_rtn, dn_num_ldlq, dn_den = 0.0, 0.0, 0.0
        dn_e_ldlq, dn_e_den = 0.0, 0.0
        eb_dn = 32
        for es in range(0, 256, eb_dn):
            ee = min(es + eb_dn, 256)
            H_dn_b = reconstruct_sym_512(dn_triu[es:ee].to("cuda"))  # [eb, 512, 512]
            L_dn_b = build_block8_L_batched(H_dn_b, dn_counts[es:ee], damp=args.damp_dn, device="cuda")

            c1_s = dn_src["c1"][es:ee].to("cuda")
            sc_s = dn_src["scales"][es:ee].to("cuda")
            c2_s = dn_src["c2"][es:ee].to("cuda")
            W3 = ctx.decode_rotated(c1_s, sc_s, c2_s, dn_gamma, "e8_3bit", out_dtype=torch.float32)  # [eb, 2048, 512]
            W2_rtn = ctx.decode_rotated(c1_s, sc_s, None, 0.0, "e8_2bit", out_dtype=torch.float32)

            c1_q, sc_q, W2_ldlq = quantize_ldlq_e8s_2bit_batched_H(
                W3, L_dn_b, ctx, beta_init=beta_init, refine_scale=not args.no_refine_scale
            )
            dn_c1_out[es:ee] = c1_q.cpu()
            dn_sc_out[es:ee] = sc_q.cpu()

            # Exact router-weighted Hessian proxy error on down_proj!
            E_rtn = W2_rtn - W3
            E_ld = W2_ldlq - W3
            dn_num_rtn += float((E_rtn * torch.bmm(E_rtn, H_dn_b)).sum().item())
            dn_num_ldlq += float((E_ld * torch.bmm(E_ld, H_dn_b)).sum().item())
            dn_den += float((W3 * torch.bmm(W3, H_dn_b)).sum().item())
            dn_e_ldlq += float(E_ld.square().sum().item())
            dn_e_den += float(W3.square().sum().item())

        if not args.dry_run:
            save_file({"c1": dn_c1_out, "scales": dn_sc_out}, str(out_dir / f"layer_{L:02d}_down.safetensors"))
        dn_rel_rtn = math.sqrt(max(dn_num_rtn, 0.0) / max(dn_den, 1e-12))
        dn_rel_ldlq = math.sqrt(max(dn_num_ldlq, 0.0) / max(dn_den, 1e-12))
        dn_eu_ldlq = math.sqrt(max(dn_e_ldlq, 0.0) / max(dn_e_den, 1e-12))
        sum_dn_rtn += dn_rel_rtn
        sum_dn_ldlq += dn_rel_ldlq

        dtL = time.perf_counter() - tL
        gu_mse_cut = (1.0 - (gu_rel_ldlq / max(gu_rel_rtn, 1e-9)) ** 2) * 100.0
        dn_mse_cut = (1.0 - (dn_rel_ldlq / max(dn_rel_rtn, 1e-9)) ** 2) * 100.0
        print(
            f"  [L{L:02d}] {dtL:4.1f}s | gu H: {gu_rel_rtn:.4f}->{gu_rel_ldlq:.4f} ({gu_mse_cut:+5.1f}% MSE, eu={gu_eu_ldlq:.3f}) | "
            f"dn H: {dn_rel_rtn:.4f}->{dn_rel_ldlq:.4f} ({dn_mse_cut:+5.1f}% MSE, eu={dn_eu_ldlq:.3f})",
            flush=True,
        )

    nL = max(len(layer_list), 1)
    dt_tot = time.perf_counter() - t_global
    print(
        f"\nDone {nL} layers in {dt_tot:.1f}s! Avg gate_up H-err: {sum_gu_rtn/nL:.4f} -> {sum_gu_ldlq/nL:.4f} | "
        f"Avg down H-err: {sum_dn_rtn/nL:.4f} -> {sum_dn_ldlq/nL:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    run_ldlq_compression()
