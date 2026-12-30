"""
Unit test & RTX 4080 micro-benchmark for all fused sm_89 NVRTC CUDA kernels in e8_cuda_kernels.py:
  1. Fused E8 MoE (gate_up + silu*fwht512 + down_reduce) for BOTH 3-bit and 2-bit vs PyTorch reference!
  2. Fused FWHT-bf16 vs Kronecker FWHT reference!
  3. Fused causal_conv1d_update_k4_silu vs Transformers reference!
  4. Fused deltanet_recurrent_step_norm vs Transformers reference!
"""
import time
import torch
import torch.nn.functional as F

from e8_codec import E8GPUContext, fwht_last_dim
from e8_cuda_kernels import E8CudaKernels
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextRMSNormGated,
    causal_conv1d_update,
    torch_recurrent_gated_delta_rule,
)


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float(torch.linalg.norm(af - bf) / (torch.linalg.norm(af) + 1e-12))


@torch.no_grad()
def main():
    t0 = time.time()
    ker = E8CudaKernels.get()
    print(f"[OK] Compiled all sm_89 CUDA kernels via NVRTC in {time.time()-t0:.2f}s!", flush=True)

    ctx = E8GPUContext("cuda")

    # ------------------------------------------------------------------
    # 1. Test FWHT-bf16 kernel
    # ------------------------------------------------------------------
    for dim in (128, 512, 2048, 8192):
        x = torch.randn(4, dim, device="cuda", dtype=torch.bfloat16)
        ref = fwht_last_dim(x)
        got = ker.fwht_bf16(x)
        err = rel_err(ref, got)
        assert err < 3e-3, f"FWHT dim={dim} mismatch: {err}"
    print("[PASS] fwht_bf16 matches Kronecker FWHT across dims 128..8192!", flush=True)

    # ------------------------------------------------------------------
    # 2. Test Fused E8 MoE Slab kernels (BOTH 3-bit and 2-bit!)
    # ------------------------------------------------------------------
    SLOTS = 16
    gu_W = torch.randn(SLOTS, 1024, 2048, device="cuda") * 0.02
    dn_W = torch.randn(SLOTS, 2048, 512, device="cuda") * 0.02
    gu_o = ctx.quantize_tensor_rotated(fwht_last_dim(gu_W), mode="e8_3bit")
    dn_o = ctx.quantize_tensor_rotated(fwht_last_dim(dn_W), mode="e8_3bit")

    x = torch.randn(1, 2048, device="cuda", dtype=torch.bfloat16)
    x_rot = ker.fwht_bf16(x)
    slots = [0, 3, 5, 7, 9, 11, 13, 15]
    weights = [0.22, 0.18, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05]
    w_t = torch.tensor(weights, device="cuda", dtype=torch.bfloat16)

    for use_3bit, mode in ((True, "e8_3bit"), (False, "e8_2bit")):
        # PyTorch reference
        c2_gu = gu_o["c2"][slots] if use_3bit else None
        c2_dn = dn_o["c2"][slots] if use_3bit else None
        g_gu = gu_o["gamma"] if use_3bit else 0.0
        g_dn = dn_o["gamma"] if use_3bit else 0.0
        w_gu = ctx.decode_rotated(gu_o["c1"][slots], gu_o["scales"][slots], c2_gu, g_gu, mode, torch.bfloat16)
        gu_out = torch.matmul(w_gu, x_rot[0].unsqueeze(-1)).squeeze(-1)
        gate, up = gu_out.chunk(2, dim=-1)
        h_rot = fwht_last_dim(F.silu(gate) * up)
        w_dn = ctx.decode_rotated(dn_o["c1"][slots], dn_o["scales"][slots], c2_dn, g_dn, mode, torch.bfloat16)
        dn_out = torch.bmm(w_dn, h_rot.unsqueeze(-1)).squeeze(-1)
        ref = (dn_out * w_t.unsqueeze(-1)).sum(dim=0, keepdim=True)

        # Fused CUDA kernel
        got = ker.moe_forward_slab(
            x_rot, ctx.cb256_f16,
            gu_o["c1"], gu_o["scales"], gu_o["c2"],
            dn_o["c1"], dn_o["scales"], dn_o["c2"],
            g_gu, g_dn, slots, weights, use_3bit=use_3bit,
        )
        err = rel_err(ref, got)
        assert err < 1.5e-2, f"MoE {mode} mismatch: {err}"

        # Micro-benchmark 40 layers (1 full token of MoE!)
        for _ in range(10):
            _ = ker.moe_forward_slab(
                x_rot, ctx.cb256_f16,
                gu_o["c1"], gu_o["scales"], gu_o["c2"],
                dn_o["c1"], dn_o["scales"], dn_o["c2"],
                g_gu, g_dn, slots, weights, use_3bit=use_3bit,
            )
        torch.cuda.synchronize()
        ts = time.perf_counter()
        for _ in range(40):
            _ = ker.moe_forward_slab(
                x_rot, ctx.cb256_f16,
                gu_o["c1"], gu_o["scales"], gu_o["c2"],
                dn_o["c1"], dn_o["scales"], dn_o["c2"],
                g_gu, g_dn, slots, weights, use_3bit=use_3bit,
            )
        torch.cuda.synchronize()
        ms_40L = (time.perf_counter() - ts) * 1000.0
        bytes_40L = 40 * 8 * (1024 * 2048 + 2048 * 512) * (3.25 if use_3bit else 2.25) / 8.0
        print(
            f"[PASS] Fused CUDA MoE ({mode}): rel_err={err:.4e} | 40 layers = {ms_40L:.2f} ms "
            f"(eff BW = {bytes_40L/1e6/ms_40L:.1f} GB/s!)",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 3. Test Fused causal_conv1d_update_k4_silu
    # ------------------------------------------------------------------
    C = 8192
    x_c = torch.randn(1, C, 1, device="cuda", dtype=torch.bfloat16)
    st_ref = torch.randn(1, C, 4, device="cuda", dtype=torch.bfloat16)
    st_got = st_ref.clone()
    wt = torch.randn(C, 4, device="cuda", dtype=torch.bfloat16)
    out_ref = causal_conv1d_update(x_c, st_ref, wt, None, activation="silu")
    out_got = ker.causal_conv1d_update_k4_silu(x_c, st_got, wt)
    err_c = rel_err(out_ref, out_got)
    err_st = rel_err(st_ref, st_got)
    assert err_c < 1e-2 and err_st < 1e-6, f"Conv1d mismatch: out={err_c}, state={err_st}"
    print(f"[PASS] Fused causal_conv1d_update_k4_silu: out_err={err_c:.4e}, state_err={err_st:.4e}", flush=True)

    # ------------------------------------------------------------------
    # 4. Test Fused deltanet_recurrent_step_norm
    # ------------------------------------------------------------------
    qkv = torch.randn(1, 1, 8192, device="cuda", dtype=torch.bfloat16) * 0.5
    z = torch.randn(1, 1, 4096, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(1, 1, 32, device="cuda", dtype=torch.bfloat16) * 0.2
    b = torch.randn(1, 1, 32, device="cuda", dtype=torch.bfloat16) * 0.2
    A_log = torch.randn(32, device="cuda", dtype=torch.bfloat16) * 0.3
    dt_bias = torch.ones(32, device="cuda", dtype=torch.bfloat16)
    norm_mod = Qwen4MoeTextRMSNormGated(128, eps=1e-6, activation="sigmoid").to("cuda", dtype=torch.bfloat16)
    norm_mod.weight.data.normal_(1.0, 0.1)
    S_ref = torch.randn(1, 32, 128, 128, device="cuda", dtype=torch.float32) * 0.1
    S_got = S_ref.clone()

    q, k, v = torch.split(qkv, [2048, 2048, 4096], dim=-1)
    q = q.reshape(1, 1, 16, 128)
    k = k.reshape(1, 1, 16, 128)
    v = v.reshape(1, 1, 32, 128)
    beta = b.sigmoid()
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias)
    core_ref, S_next_ref = torch_recurrent_gated_delta_rule(
        q, k, v, g=g, beta=beta, initial_state=S_ref, output_final_state=True, use_qk_l2norm_in_kernel=True
    )
    out_dn_ref = norm_mod(core_ref.reshape(-1, 128), z.reshape(-1, 128)).reshape(1, 1, 4096)

    out_dn_got = ker.deltanet_step_norm(qkv, z, a, b, A_log, dt_bias, norm_mod.weight, S_got, eps=1e-6, use_sigmoid_gate=True)
    err_o = rel_err(out_dn_ref, out_dn_got)
    err_S = rel_err(S_next_ref, S_got)
    assert err_o < 1e-2 and err_S < 5e-3, f"DeltaNet mismatch: out={err_o}, state={err_S}"

    # Benchmark 30 layers of Conv1d + DeltaNet!
    torch.cuda.synchronize()
    ts = time.perf_counter()
    for _ in range(30):
        _ = ker.causal_conv1d_update_k4_silu(x_c, st_got, wt)
        _ = ker.deltanet_step_norm(qkv, z, a, b, A_log, dt_bias, norm_mod.weight, S_got, eps=1e-6, use_sigmoid_gate=True)
    torch.cuda.synchronize()
    ms_30L = (time.perf_counter() - ts) * 1000.0
    print(f"[PASS] Fused DeltaNet+Conv1d: out_err={err_o:.4e}, state_err={err_S:.4e} | 30 layers = {ms_30L:.2f} ms!", flush=True)

    # 5. Test Fused RMSNorm + HC Mix + HC Inject!
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNorm
    rn = Qwen4MoeTextRMSNorm(8192, group_size=2048, eps=1e-6).to("cuda", dtype=torch.bfloat16)
    rn.weight.data.normal_(0.0, 0.2)
    hx = torch.randn(1, 1, 8192, device="cuda", dtype=torch.bfloat16)
    rn_ref = rn(hx)
    rn_got = ker.qwen4_rmsnorm(hx, rn.weight, 2048, 1e-6)
    assert rel_err(rn_ref, rn_got) < 5e-3, f"RMSNorm mismatch: {rel_err(rn_ref, rn_got)}"

    up = torch.randn(1, 1, 8192, device="cuda", dtype=torch.bfloat16)
    mix_ref = (torch.sigmoid(up).unflatten(-1, (4, 2048)) * rn_ref.unflatten(-1, (4, 2048))).mean(dim=-2)
    mix_got = ker.hc_mix(up, rn_got)
    assert rel_err(mix_ref, mix_got) < 5e-3, f"HC mix mismatch: {rel_err(mix_ref, mix_got)}"

    blk_out = torch.randn(1, 1, 2048, device="cuda", dtype=torch.bfloat16)
    inj_raw = torch.randn(1, 1, 4, device="cuda", dtype=torch.bfloat16)
    inj_ref = hx + (blk_out.unsqueeze(-2) * (2.0 * torch.sigmoid(inj_raw / 4.0)).unsqueeze(-1)).flatten(-2)
    inj_got = ker.hc_inject(hx, blk_out, inj_raw)
    assert rel_err(inj_ref, inj_got) < 5e-3, f"HC inject mismatch: {rel_err(inj_ref, inj_got)}"
    print("[PASS] Fused qwen4_rmsnorm + hc_mix + hc_inject ALL verified!", flush=True)


if __name__ == "__main__":
    main()
