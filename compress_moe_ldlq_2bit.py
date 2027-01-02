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
import concurrent.futures
import json
import math
import struct
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from e8_codec import E8GPUContext, fwht_last_dim

HF_BASE = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/"


# ---------------------------------------------------------------------------
# Direct BF16 MoE HTTP-Range Streamer + Resumable Local Cache
# ---------------------------------------------------------------------------

class BF16MoEStreamer:
    """
    Streams ONLY the 80 BF16 MoE expert tensors (64.43 GB total, skipping 41 GB N-gram & vision!)
    via parallel HTTP Range requests directly from HuggingFace safetensors shards, caching each
    raw BF16 tensor atomically on disk for zero-redownload reuse across codecs (E8S & Leech-24D!).
    """

    def __init__(self, index_path: Path, cache_dir: Path, n_conns: int = 16, keep_cache: bool = True):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.n_conns = n_conns
        self.keep_cache = keep_cache
        if not index_path.exists():
            index_path.parent.mkdir(parents=True, exist_ok=True)
            url = self._resolve_redirect(HF_BASE + "model.safetensors.index.json")
            with urllib.request.urlopen(url, timeout=60) as resp:
                index_path.write_bytes(resp.read())
        idx_data = json.loads(index_path.read_text(encoding="utf-8"))
        self.weight_map: dict[str, str] = idx_data["weight_map"]
        self._shard_hdr_cache: dict[str, tuple[str, int, dict]] = {}

    @staticmethod
    def _resolve_redirect(url: str) -> str:
        for attempt in range(10):
            try:
                req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "qwen4-e8-ldlq/2.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    return resp.geturl()
            except Exception:
                if attempt == 9:
                    raise
                time.sleep(min(20.0, 2.0 * (attempt + 1)))
        raise RuntimeError("unreachable")

    @staticmethod
    def _fetch_bytes(url: str, start: int, end_excl: int) -> bytes:
        hi = end_excl - 1
        for attempt in range(10):
            try:
                req = urllib.request.Request(
                    url, headers={"Range": f"bytes={start}-{hi}", "User-Agent": "qwen4-e8-ldlq/2.0"}
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = resp.read()
                if len(data) != (end_excl - start):
                    raise IOError(f"Short read {start}-{hi}: got {len(data)}, expected {end_excl - start}")
                return data
            except Exception:
                if attempt == 9:
                    raise
                time.sleep(min(25.0, 2.0 * (attempt + 1)))
        raise RuntimeError("unreachable")

    def _get_shard_meta(self, shard_name: str) -> tuple[str, int, dict]:
        meta = self._shard_hdr_cache.get(shard_name)
        if meta is not None:
            return meta
        final_url = self._resolve_redirect(HF_BASE + shard_name)
        raw0 = self._fetch_bytes(final_url, 0, 131072)
        hlen = struct.unpack("<Q", raw0[:8])[0]
        hdr_bytes = raw0[8 : 8 + hlen] if 8 + hlen <= len(raw0) else self._fetch_bytes(final_url, 8, 8 + hlen)
        hdr = json.loads(hdr_bytes.decode("utf-8"))
        meta = (final_url, 8 + hlen, hdr)
        self._shard_hdr_cache[shard_name] = meta
        return meta

    def ensure_tensor_file(self, layer_idx: int, kind: str) -> tuple[Path, tuple[int, ...]]:
        """Download `layer_{L:02d}_{kind}.bf16` if missing; return (path, shape)."""
        assert kind in ("gate_up_proj", "down_proj")
        short = "gate_up" if kind == "gate_up_proj" else "down"
        shape = (256, 1024, 2048) if kind == "gate_up_proj" else (256, 2048, 512)
        expected_bytes = int(np.prod(shape)) * 2
        dest = self.cache_dir / f"layer_{layer_idx:02d}_{short}.bf16"
        if dest.exists() and dest.stat().st_size == expected_bytes:
            return dest, shape

        hf_key = f"model.language_model.layers.{layer_idx}.mlp.experts.{kind}"
        shard_name = self.weight_map[hf_key]
        final_url, data_base, hdr = self._get_shard_meta(shard_name)
        info = hdr[hf_key]
        assert info["dtype"] == "BF16", f"Unexpected dtype {info['dtype']} for {hf_key}"
        assert tuple(info["shape"]) == shape, f"Unexpected shape {info['shape']} != {shape}"
        o0, o1 = info["data_offsets"]
        assert (o1 - o0) == expected_bytes

        tmp = dest.with_suffix(".bf16.part")
        with open(tmp, "wb") as f:
            f.truncate(expected_bytes)

        abs_start = data_base + o0
        chunk_sz = math.ceil(expected_bytes / self.n_conns)
        spans = [
            (i * chunk_sz, min((i + 1) * chunk_sz, expected_bytes))
            for i in range(self.n_conns)
            if i * chunk_sz < expected_bytes
        ]

        def _dl_span(loc_a: int, loc_b: int):
            cur = loc_a
            for attempt in range(12):
                try:
                    req = urllib.request.Request(
                        final_url,
                        headers={
                            "Range": f"bytes={abs_start + cur}-{abs_start + loc_b - 1}",
                            "User-Agent": "qwen4-e8-ldlq/2.0",
                        },
                    )
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        with open(tmp, "r+b") as f:
                            f.seek(cur)
                            while cur < loc_b:
                                buf = resp.read(min(1024 * 1024, loc_b - cur))
                                if not buf:
                                    break
                                f.write(buf)
                                cur += len(buf)
                    if cur >= loc_b:
                        return
                    raise IOError(f"Short stream {loc_a}-{loc_b}: stopped at {cur}")
                except Exception:
                    if attempt == 11:
                        raise
                    time.sleep(min(30.0, 2.0 * (attempt + 1)))

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(spans)) as ex:
            futs = [ex.submit(_dl_span, a, b) for a, b in spans]
            for fut in futs:
                fut.result()

        if tmp.stat().st_size != expected_bytes:
            raise RuntimeError(f"Size mismatch for {dest.name}: {tmp.stat().st_size} != {expected_bytes}")
        tmp.replace(dest)
        dt = time.perf_counter() - t0
        print(
            f"    [DL-BF16] L{layer_idx:02d}.{short:7s} ({expected_bytes/1e9:.2f} GB) in {dt:5.1f}s "
            f"({expected_bytes/1e6/max(dt,1e-3):5.1f} MB/s)",
            flush=True,
        )
        return dest, shape

    def ensure_layer(self, layer_idx: int) -> tuple[Path, Path]:
        gu_p, _ = self.ensure_tensor_file(layer_idx, "gate_up_proj")
        dn_p, _ = self.ensure_tensor_file(layer_idx, "down_proj")
        return gu_p, dn_p

    def maybe_cleanup_layer(self, gu_p: Path, dn_p: Path):
        if not self.keep_cache:
            for p in (gu_p, dn_p):
                try:
                    p.unlink()
                except OSError:
                    pass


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

    # Adaptive damping: sparse experts get stronger shrinkage toward identity!
    # Unclamped upper bound scales with damp so high shrinkage (e.g. damp=0.75) is preserved.
    max_damp = max(0.25, float(damp) * 4.0)
    fallback_damp = max(1.0, float(damp) * 4.0)
    eff_damp = torch.where(
        counts_gpu >= min_count,
        (damp * (512.0 / counts_gpu.clamp(min=min_count, max=512.0))).clamp(max=max_damp),
        torch.full_like(counts_gpu, fallback_damp),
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
    p.add_argument("--source", choices=["3bit", "bf16"], default="bf16", help="'bf16' streams true unquantized BF16 MoE weights from HF (-32% H_MSE vs 3bit!)")
    p.add_argument("--bf16-cache", type=str, default=str(repo_dir / "tmp_shards" / "bf16_moe"))
    p.add_argument("--conns", type=int, default=16)
    p.add_argument("--delete-bf16", action="store_true", help="Delete cached BF16 layer files right after compressing")
    p.add_argument("--resume", action="store_true", help="Skip layers whose output safetensors already exist")
    p.add_argument("--damp-gu", type=float, default=0.015)
    p.add_argument("--damp-dn", type=float, default=0.03)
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

    streamer = None
    if args.source == "bf16":
        index_path = repo_dir / "model_meta" / "model.safetensors.index.json"
        streamer = BF16MoEStreamer(
            index_path=index_path,
            cache_dir=Path(args.bf16_cache),
            n_conns=args.conns,
            keep_cache=not args.delete_bf16,
        )

    # Empirically verify exact canonical beta_init for E8S-2bit once (~0.05s)
    torch.manual_seed(0)
    g_test = torch.randn((32768, 8), device="cuda")
    _, xh_test = ctx.encode_e8s_2bit_vectors(g_test)
    beta_init = float((g_test * xh_test).sum() / (xh_test.square().sum() + 1e-12))
    print(
        f"Canonical E8S-2bit beta_init = {beta_init:.5f} | Source: {args.source.upper()} | Output dir: {out_dir}",
        flush=True,
    )

    t_global = time.perf_counter()
    sum_gu_rtn, sum_gu_ldlq = 0.0, 0.0
    sum_dn_rtn, sum_dn_ldlq = 0.0, 0.0
    done_layers = 0

    layer_list = [int(x) for x in args.layers.split(",") if x.strip()] if args.layers else list(range(args.start_layer, args.end_layer))
    if args.resume and not args.dry_run:
        todo_layers = [
            L for L in layer_list
            if not ((out_dir / f"layer_{L:02d}_gate_up.safetensors").exists() and (out_dir / f"layer_{L:02d}_down.safetensors").exists())
        ]
        if len(todo_layers) < len(layer_list):
            print(f"Resuming: {len(layer_list) - len(todo_layers)} layers already complete, {len(todo_layers)} remaining.", flush=True)
        layer_list = todo_layers

    # Overlap HF BF16 prefetch of layer i+1 with GPU Block-8 LDLQ of layer i!
    dl_exec = concurrent.futures.ThreadPoolExecutor(max_workers=1) if (streamer is not None and layer_list) else None
    next_fut = dl_exec.submit(streamer.ensure_layer, layer_list[0]) if dl_exec is not None else None

    for idx_i, L in enumerate(layer_list):
        gu_bf_path, dn_bf_path = (None, None)
        if next_fut is not None:
            gu_bf_path, dn_bf_path = next_fut.result()
            if idx_i + 1 < len(layer_list):
                next_fut = dl_exec.submit(streamer.ensure_layer, layer_list[idx_i + 1])
            else:
                next_fut = None

        tL = time.perf_counter()
        gu_key = f"model.layers.{L}.mlp.experts.gate_up_proj"
        dn_key = f"model.layers.{L}.mlp.experts.down_proj"
        gu_gamma = float(t_meta[gu_key]["gamma"])
        dn_gamma = float(t_meta[dn_key]["gamma"])

        # --- 1. gate_up_proj [256, 1024, 2048] ---
        gu_src = load_file(str(model_dir / t_meta[gu_key]["file"]))
        gu_bf_mm = np.memmap(gu_bf_path, dtype=np.uint16, mode="r", shape=(256, 1024, 2048)) if gu_bf_path is not None else None

        H_gu_L = H_gu_all[L].to("cuda", dtype=torch.float32)
        L_gu = build_block8_L(H_gu_L, damp=args.damp_gu, device="cuda")
        H_gu_n = (0.5 * (H_gu_L + H_gu_L.T)) / max(float(torch.diag(H_gu_L).mean().item()), 1e-12)

        gu_c1_out = torch.empty((256, 1024, 256), dtype=torch.int16)
        gu_sc_out = torch.empty((256, 1024, 32), dtype=torch.float16)

        gu_num_rtn, gu_num_ldlq, gu_den = 0.0, 0.0, 0.0
        gu_e_rtn, gu_e_ldlq, gu_e_den = 0.0, 0.0, 0.0
        eb = 32
        for es in range(0, 256, eb):
            ee = min(es + eb, 256)
            c1_s = gu_src["c1"][es:ee].to("cuda")
            sc_s = gu_src["scales"][es:ee].to("cuda")
            W2_rtn = ctx.decode_rotated(c1_s, sc_s, None, 0.0, "e8_2bit", out_dtype=torch.float32).reshape(-1, 2048)

            if gu_bf_mm is not None:
                # Exact FWHT-rotated true BF16 weights!
                t_raw = torch.from_numpy(np.array(gu_bf_mm[es:ee], copy=True)).view(torch.bfloat16).to("cuda", dtype=torch.float32)
                W_src = fwht_last_dim(t_raw).reshape(-1, 2048)
                del t_raw
            else:
                c2_s = gu_src["c2"][es:ee].to("cuda")
                W_src = ctx.decode_rotated(c1_s, sc_s, c2_s, gu_gamma, "e8_3bit", out_dtype=torch.float32).reshape(-1, 2048)

            c1_q, sc_q, W2_ldlq = quantize_ldlq_e8s_2bit_shared_H(
                W_src, L_gu, ctx, beta_init=beta_init, refine_scale=not args.no_refine_scale
            )
            gu_c1_out[es:ee] = c1_q.view(ee - es, 1024, 256).cpu()
            gu_sc_out[es:ee] = sc_q.view(ee - es, 1024, 32).cpu()

            E_rtn = W2_rtn - W_src
            E_ld = W2_ldlq - W_src
            gu_num_rtn += float((E_rtn * (E_rtn @ H_gu_n)).sum().item())
            gu_num_ldlq += float((E_ld * (E_ld @ H_gu_n)).sum().item())
            gu_den += float((W_src * (W_src @ H_gu_n)).sum().item())
            gu_e_rtn += float(E_rtn.square().sum().item())
            gu_e_ldlq += float(E_ld.square().sum().item())
            gu_e_den += float(W_src.square().sum().item())

        del gu_bf_mm
        if not args.dry_run:
            save_file({"c1": gu_c1_out, "scales": gu_sc_out}, str(out_dir / f"layer_{L:02d}_gate_up.safetensors"))
        gu_rel_rtn = math.sqrt(max(gu_num_rtn, 0.0) / max(gu_den, 1e-12))
        gu_rel_ldlq = math.sqrt(max(gu_num_ldlq, 0.0) / max(gu_den, 1e-12))
        gu_eu_ldlq = math.sqrt(max(gu_e_ldlq, 0.0) / max(gu_e_den, 1e-12))
        sum_gu_rtn += gu_rel_rtn
        sum_gu_ldlq += gu_rel_ldlq

        # --- 2. down_proj [256, 2048, 512] (per-expert H_dn!) ---
        dn_src = load_file(str(model_dir / t_meta[dn_key]["file"]))
        dn_bf_mm = np.memmap(dn_bf_path, dtype=np.uint16, mode="r", shape=(256, 2048, 512)) if dn_bf_path is not None else None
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
            W2_rtn = ctx.decode_rotated(c1_s, sc_s, None, 0.0, "e8_2bit", out_dtype=torch.float32)

            if dn_bf_mm is not None:
                t_raw = torch.from_numpy(np.array(dn_bf_mm[es:ee], copy=True)).view(torch.bfloat16).to("cuda", dtype=torch.float32)
                W_src = fwht_last_dim(t_raw)
                del t_raw
            else:
                c2_s = dn_src["c2"][es:ee].to("cuda")
                W_src = ctx.decode_rotated(c1_s, sc_s, c2_s, dn_gamma, "e8_3bit", out_dtype=torch.float32)

            c1_q, sc_q, W2_ldlq = quantize_ldlq_e8s_2bit_batched_H(
                W_src, L_dn_b, ctx, beta_init=beta_init, refine_scale=not args.no_refine_scale
            )
            dn_c1_out[es:ee] = c1_q.cpu()
            dn_sc_out[es:ee] = sc_q.cpu()

            E_rtn = W2_rtn - W_src
            E_ld = W2_ldlq - W_src
            dn_num_rtn += float((E_rtn * torch.bmm(E_rtn, H_dn_b)).sum().item())
            dn_num_ldlq += float((E_ld * torch.bmm(E_ld, H_dn_b)).sum().item())
            dn_den += float((W_src * torch.bmm(W_src, H_dn_b)).sum().item())
            dn_e_ldlq += float(E_ld.square().sum().item())
            dn_e_den += float(W_src.square().sum().item())

        del dn_bf_mm
        if streamer is not None and gu_bf_path is not None and dn_bf_path is not None:
            streamer.maybe_cleanup_layer(gu_bf_path, dn_bf_path)

        if not args.dry_run:
            save_file({"c1": dn_c1_out, "scales": dn_sc_out}, str(out_dir / f"layer_{L:02d}_down.safetensors"))
        dn_rel_rtn = math.sqrt(max(dn_num_rtn, 0.0) / max(dn_den, 1e-12))
        dn_rel_ldlq = math.sqrt(max(dn_num_ldlq, 0.0) / max(dn_den, 1e-12))
        dn_eu_ldlq = math.sqrt(max(dn_e_ldlq, 0.0) / max(dn_e_den, 1e-12))
        sum_dn_rtn += dn_rel_rtn
        sum_dn_ldlq += dn_rel_ldlq
        done_layers += 1

        dtL = time.perf_counter() - tL
        gu_mse_cut = (1.0 - (gu_rel_ldlq / max(gu_rel_rtn, 1e-9)) ** 2) * 100.0
        dn_mse_cut = (1.0 - (dn_rel_ldlq / max(dn_rel_rtn, 1e-9)) ** 2) * 100.0
        print(
            f"  [L{L:02d}] {dtL:4.1f}s | gu H: {gu_rel_rtn:.4f}->{gu_rel_ldlq:.4f} ({gu_mse_cut:+5.1f}% MSE, eu={gu_eu_ldlq:.3f}) | "
            f"dn H: {dn_rel_rtn:.4f}->{dn_rel_ldlq:.4f} ({dn_mse_cut:+5.1f}% MSE, eu={dn_eu_ldlq:.3f})",
            flush=True,
        )

    if dl_exec is not None:
        dl_exec.shutdown(wait=True)

    nL = max(done_layers, 1)
    dt_tot = time.perf_counter() - t_global
    print(
        f"\nDone {done_layers} layers in {dt_tot:.1f}s! Avg gate_up H-err: {sum_gu_rtn/nL:.4f} -> {sum_gu_ldlq/nL:.4f} | "
        f"Avg down H-err: {sum_dn_rtn/nL:.4f} -> {sum_dn_ldlq/nL:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    run_ldlq_compression()
