"""
GPU benchmark of exact fixed-width FWHT + E8S (2.25 / 3.25 / 4.25 bpp, ZERO entropy coding!)
on REAL cached unquantized BF16 weights of Qwen/Qwen4-35B-A3B!
"""
import math
import time
from pathlib import Path
import numpy as np
import torch
from e8_codec import E8GPUContext, fwht_last_dim

CACHE = Path(__file__).resolve().parent / "cache"


def load_bf16_torch(filename: str, shape: tuple[int, ...], device: str = "cuda") -> torch.Tensor:
    raw = (CACHE / filename).read_bytes()
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
    # Zero-copy uint16 -> torch.bfloat16 via view
    t = torch.from_numpy(u16.copy()).view(torch.bfloat16).to(device=device, dtype=torch.float32)
    return t


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.linalg.norm(a - b) / (torch.linalg.norm(a) + 1e-12))


def main():
    assert torch.cuda.is_available(), "CUDA required!"
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")
    t0 = time.time()
    ctx = E8GPUContext("cuda")
    print(f"Initialized E8GPUContext (4096x16 = 65536 E8S + 256 E8R) in {time.time()-t0:.2f}s")

    # Verify FWHT involution exactness
    test_x = torch.randn(128, 2048, device="cuda")
    inv_err = rel_err(test_x, fwht_last_dim(fwht_last_dim(test_x)))
    print(f"FWHT involution check (dim=2048): rel_err = {inv_err:.2e}")

    tensors = [
        ("ngram_100k",      "model_language_model_layers_1_ple_ple_embedding_ngram_embedding_shard_0_weight__0_100000.bf16", (100000, 128)),
        ("moe_L20_down_e0", "model_language_model_layers_20_mlp_experts_down_proj__0_32.bf16", (32, 2048, 512)),
        ("moe_L0_gate_e0",  "model_language_model_layers_0_mlp_experts_gate_up_proj__0_16.bf16", (16, 1024, 2048)),
        ("deltanet_L0_qkv", "model_language_model_layers_0_linear_attn_in_proj_qkv_weight__full.bf16", (8192, 2048)),
        ("selfattn_L3_q",   "model_language_model_layers_3_self_attn_q_proj_weight__full.bf16", (8192, 2048)),
        ("hc_L0_mix_down",  "model_language_model_layers_0_attn_hyper_connection_input_mix_weight_down_weight__full.bf16", (256, 8192)),
        ("embed_32k",       "model_language_model_embed_tokens_weight__0_32768.bf16", (32768, 2048)),
        ("lm_head_32k",     "lm_head_weight__0_32768.bf16", (32768, 2048)),
    ]

    # 1. Tune optimal alpha1 for E8S-2bit and alpha2 for E8R-1bit on moe_L20_down_e0 (1M weights)
    W_cal = load_bf16_torch(tensors[1][1], tensors[1][2])[0]  # (2048, 512)
    W_cal_rot = fwht_last_dim(W_cal)
    print("\n--- Scanning optimal scale alpha1 for E8S-2bit (65,536 exact spherical E8 points) ---")
    best_a1, best_e1 = 1.65, 9.0
    for a1 in (1.30, 1.45, 1.55, 1.65, 1.75, 1.85, 1.95, 2.05):
        out = ctx.quantize_tensor_rotated(W_cal_rot, mode="e8_2bit", alpha1=a1)
        e = rel_err(W_cal_rot, out["W_hat"])
        print(f"  alpha1={a1:.2f} -> E8S-2bit (2.25 bpp) rel_err = {e:.4f}")
        if e < best_e1:
            best_e1, best_a1 = e, a1

    print(f"\n--- Scanning optimal alpha2_1bit for E8S-3bit (2-stage: uint16 + uint8 = 3.25 bpp) [alpha1={best_a1}] ---")
    best_a2_1, best_e3 = 1.40, 9.0
    for a2 in (0.90, 1.10, 1.25, 1.40, 1.55, 1.70, 1.85):
        out = ctx.quantize_tensor_rotated(W_cal_rot, mode="e8_3bit", alpha1=best_a1, alpha2_1bit=a2)
        e = rel_err(W_cal_rot, out["W_hat"])
        print(f"  alpha2_1bit={a2:.2f} -> E8S-3bit (3.25 bpp) rel_err = {e:.4f} (gamma={out['gamma']:.4f})")
        if e < best_e3:
            best_e3, best_a2_1 = e, a2

    print(f"\n--- Scanning optimal alpha2_2bit for E8S-4bit (2-stage: uint16 + uint16 = 4.25 bpp) [alpha1={best_a1}] ---")
    best_a2_2, best_e4 = 1.65, 9.0
    for a2 in (1.35, 1.50, 1.65, 1.80, 1.95):
        out = ctx.quantize_tensor_rotated(W_cal_rot, mode="e8_4bit", alpha1=best_a1, alpha2_2bit=a2)
        e = rel_err(W_cal_rot, out["W_hat"])
        print(f"  alpha2_2bit={a2:.2f} -> E8S-4bit (4.25 bpp) rel_err = {e:.4f} (gamma={out['gamma']:.4f})")
        if e < best_e4:
            best_e4, best_a2_2 = e, a2

    # 2. Full benchmark across ALL 8 real Qwen4-35B-A3B BF16 weight families + throughput!
    print(f"\n=== FULL BENCHMARK ON REAL QWEN4-35B-A3B BF16 WEIGHTS (alpha1={best_a1}, a2_1b={best_a2_1}, a2_2b={best_a2_2}) ===")
    print(f"{'Tensor':18s} {'Shape':18s} {'E8-2.25b':>9s} {'E8-3.25b':>9s} {'E8-4.25b':>9s} {'Enc(M/s)':>10s} {'Dec(GB/s)':>10s}")
    for alias, fname, shape in tensors:
        W = load_bf16_torch(fname, shape)
        if W.ndim == 3:
            W = W[:4].reshape(-1, W.shape[-1])  # 4 experts for speed & realism
        W_rot = fwht_last_dim(W)
        n_elem = W.numel()

        torch.cuda.synchronize()
        ts = time.perf_counter()
        o2 = ctx.quantize_tensor_rotated(W_rot, mode="e8_2bit", alpha1=best_a1)
        torch.cuda.synchronize()
        dt_enc = time.perf_counter() - ts
        e2 = rel_err(W, fwht_last_dim(o2["W_hat"]))

        o3 = ctx.quantize_tensor_rotated(W_rot, mode="e8_3bit", alpha1=best_a1, alpha2_1bit=best_a2_1)
        e3 = rel_err(W, fwht_last_dim(o3["W_hat"]))

        o4 = ctx.quantize_tensor_rotated(W_rot, mode="e8_4bit", alpha1=best_a1, alpha2_2bit=best_a2_2)
        e4 = rel_err(W, fwht_last_dim(o4["W_hat"]))

        # Measure GPU decode throughput (bf16 output)
        torch.cuda.synchronize()
        td = time.perf_counter()
        for _ in range(10):
            dec = ctx.decode_rotated(o2["c1"], o2["scales"], mode="e8_2bit", out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        dt_dec = (time.perf_counter() - td) / 10.0
        # Verify decode matches W_hat
        dec_err = rel_err(o2["W_hat"], dec.float())
        assert dec_err < 1e-2, f"Decode mismatch: {dec_err}"

        enc_mps = (n_elem / 1e6) / dt_enc
        dec_gbs = (n_elem * 2 / 1e9) / dt_dec  # effective BF16 output GB/s
        print(f"{alias:18s} {str(tuple(W.shape)):18s} {e2:9.4f} {e3:9.4f} {e4:9.4f} {enc_mps:10.1f} {dec_gbs:10.1f}")

    print("Shannon Gaussian Lower Bound: 2.00b = 0.2500 | 3.00b = 0.1250 | 4.00b = 0.0625")


if __name__ == "__main__":
    main()
