"""
Unified PhaseAttn KV-Cache + Batched MTP Speculative Decode sm_89 CUDA Kernels (NVRTC).

Kernels included:
  1. phase_kv_pack_bf16:
     H64 FWHT + phase_q2 (2.25 bpe Keys, 7.11x cut) + Conway-Sloane 240-root phase_e8 (1.125 bpe Values, 14.22x cut)
     -> Combined 1.69 bpe (9.48x smaller KV cache): 32K context fits in ~79 MB VRAM (128K in ~287 MB)!
  2. kv_scatter_frontier_batched_bf16:
     Scatters B in {1..4} new K/V tokens into the exact BF16 working-memory Frontier ring.
  3. gqa_decode_biphasic_phase_splitk_bf16 + gqa_decode_reduce_gate_5s_bf16:
     Biphasic Split-K online-softmax attention fusing PhaseAttn Archive [0..arch_len) (4 splits, H64-orthogonal
     on-the-fly phase_q2 K & zero-LUT analytical Conway-Sloane phase_e8 V!) + Causal BF16 Frontier [0..front_base+b]
     (1 split) + fused sigmoid output gate from q_gate for B in {1..4} tokens!
  4. causal_conv1d_update_k4_silu_batched & ple_conv1d_update_k4_d3_silu_batched:
     Exact batched B in {1..4} conv1d updates saving per-step snapshots [B, C, K] for 0.01 ms rollback!
  5. deltanet_step_norm_batched & deltanet_rollback_replay:
     Exact batched B in {1..4} GatedDeltaNet step saving S_backup on b=0 + exact state replay on reject!
  6. moe_dedup_experts + e8_moe_gate_up_{2bit,3bit}_batched + silu_mul_fwht512_batched + e8_moe_down_reduce_{2bit,3bit}_batched:
     Unique-expert deduplicated batched E8 MoE (loads each unique expert ONCE across all B<=4 tokens, ~40% less BW!).
  7. hc_mix_batched_bf16 & hc_inject_batched_bf16:
     Batched B in {1..4} Hyper-Connection mix & inject.
  8. int4_lm_head_argmax_bf16:
     Group-64 symmetric INT4 GEMV + two-stage argmax for ~0.95 ms MTP draft lm_head (vs 3.55 ms BF16)!
"""

import ctypes
import math
import numpy as np
import torch

from e8_codec import E8S_COMP_A, E8S_COMP_P, build_e8s_tables
from nvrtc_loader import CudaModule


def _build_phase_mtp_source() -> str:
    h8, _, _, _, _, _ = build_e8s_tables(4096)
    h8_masks = [sum(int(h8[i, j]) << j for j in range(8)) for i in range(16)]
    shell_scales = [0.0] * 13
    for k in range(1, 13):
        rp = math.sqrt(k * 8) * 0.5
        shell_scales[k] = 0.5 * ((rp / E8S_COMP_A) ** (1.0 / E8S_COMP_P) / rp)

    # 28 ordered pairs (a < b) in 0..7 packed as (a << 4) | b for Conway-Sloane E8 Type-A roots
    pairs = []
    for a in range(8):
        for b in range(a + 1, 8):
            pairs.append((a << 4) | b)
    assert len(pairs) == 28

    header = (
        f"__constant__ unsigned int c_h8[16] = {{ {', '.join(str(x) for x in h8_masks)} }};\n"
        f"__constant__ float c_shell[13] = {{ {', '.join(f'{x:.8f}f' for x in shell_scales)} }};\n"
        f"__constant__ unsigned char c_e8_pairs[28] = {{ {', '.join(str(x) for x in pairs)} }};\n"
        "__constant__ float c_phase_q2[4] = { -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f };\n"
    )
    return header + _CUDA_SRC


_CUDA_SRC = r"""
__device__ __forceinline__ float bf16_to_f32(unsigned short h) {
    return __uint_as_float(((unsigned int)h) << 16);
}
__device__ __forceinline__ unsigned short f32_to_bf16(float f) {
    unsigned int u = __float_as_uint(f);
    unsigned int r = 0x7FFFu + ((u >> 16) & 1u);
    return (unsigned short)((u + r) >> 16);
}
__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ unsigned short f32_to_f16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}
__device__ __forceinline__ float warp_reduce_sum_8(float v) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1, 8);
    return v;
}

// Orthonormal H64 FWHT in shared memory (64 threads per block OR 256 threads doing 4 independent H64s!)
__device__ __forceinline__ void fwht64_block_smem(float* s, int local_id) {
    #pragma unroll
    for (int step = 1; step < 64; step <<= 1) {
        int partner = local_id ^ step;
        float a = s[local_id];
        float b = s[partner];
        __syncthreads();
        s[local_id] = (local_id < partner) ? (a + b) : (b - a);
        __syncthreads();
    }
    s[local_id] *= 0.125f;
    __syncthreads();
}

// =========================================================================
// 1. PhaseAttn KV Archive Packer:
//    H64 FWHT + phase_q2 Keys (2.25 bpe, QK=64) + Conway-Sloane phase_e8 Values (1.125 bpe, QK=128)
//    Input:  k_src, v_src [2, src_stride, 256] bf16 starting at src_offset
//    Output: k_arch_q [2, max_arch, 64] u8, k_arch_d [2, max_arch, 4] f16,
//            v_arch_q [2, max_arch, 32] u8, v_arch_d [2, max_arch, 2] f16 starting at dst_offset
//    Grid: (n_tokens, 2, 1), Block: (64, 1, 1)
// =========================================================================
extern "C" __global__ void phase_kv_pack_bf16(
    const unsigned short* __restrict__ k_src,
    const unsigned short* __restrict__ v_src,
    unsigned char* __restrict__ k_arch_q,
    unsigned short* __restrict__ k_arch_d,
    unsigned char* __restrict__ v_arch_q,
    unsigned short* __restrict__ v_arch_d,
    int src_stride,
    int src_offset,
    int max_arch,
    int dst_offset
) {
    __shared__ float s_buf[128];
    __shared__ unsigned char s_q2[64];
    __shared__ float s_red[4];

    const int t_rel = blockIdx.x;
    const int kvh   = blockIdx.y;   // 0 or 1
    const int tid   = threadIdx.x;  // 0..63
    const int warp  = tid >> 5;     // 0 or 1
    const int lane  = tid & 31;

    const size_t src_t = (size_t)kvh * (size_t)src_stride + (size_t)(src_offset + t_rel);
    const size_t dst_t = (size_t)kvh * (size_t)max_arch   + (size_t)(dst_offset + t_rel);
    const unsigned short* k_in = k_src + src_t * 256u;
    const unsigned short* v_in = v_src + src_t * 256u;

    // --- Part A: Pack Keys into 4 x phase_q2 blocks (QK=64) ---
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        s_buf[tid] = bf16_to_f32(k_in[blk * 64 + tid]);
        __syncthreads();
        fwht64_block_smem(s_buf, tid);
        float x = s_buf[tid];

        // Compute sigma = sqrt(sum(x^2) / 64)
        float w2 = warp_reduce_sum(x * x);
        if (lane == 0) s_red[warp] = w2;
        __syncthreads();
        float sigma = sqrtf((s_red[0] + s_red[1]) * (1.0f / 64.0f));
        float inv_s = (sigma > 1e-12f) ? (1.0f / sigma) : 0.0f;

        float z = x * inv_s;
        unsigned int q = (z < -0.9815988f) ? 0u : (z < 0.0f ? 1u : (z < 0.9815988f ? 2u : 3u));
        float lv = c_phase_q2[q];
        s_q2[tid] = (unsigned char)q;

        // LSQ optimal scale d = sum(x * lv) / sum(lv * lv)
        float wxq = warp_reduce_sum(x * lv);
        float wq2 = warp_reduce_sum(lv * lv);
        if (lane == 0) {
            s_red[warp]     = wxq;
            s_red[warp + 2] = wq2;
        }
        __syncthreads();

        if (tid == 0) {
            float sum_xq = s_red[0] + s_red[1];
            float sum_q2 = s_red[2] + s_red[3];
            float d = (sum_q2 > 1e-12f) ? (sum_xq / sum_q2) : 0.0f;
            k_arch_d[dst_t * 4u + blk] = f32_to_f16(d);
        }
        if (tid < 16) {
            unsigned char b = (unsigned char)(
                (s_q2[tid * 4 + 0]     ) |
                (s_q2[tid * 4 + 1] << 2) |
                (s_q2[tid * 4 + 2] << 4) |
                (s_q2[tid * 4 + 3] << 6)
            );
            k_arch_q[dst_t * 64u + blk * 16 + tid] = b;
        }
        __syncthreads();
    }

    // --- Part B: Pack Values into 2 x phase_e8 blocks (QK=128, exact O(8) Conway-Sloane 240-root E8!) ---
    const float inv_s2 = 0.7071067811865475f;
    const float inv_s8 = 0.3535533905932738f;

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        // H64 on first 64 dims -> s_buf[0..63]
        s_buf[tid] = bf16_to_f32(v_in[half * 128 + tid]);
        __syncthreads();
        fwht64_block_smem(s_buf, tid);
        // H64 on second 64 dims -> s_buf[64..127]
        s_buf[64 + tid] = bf16_to_f32(v_in[half * 128 + 64 + tid]);
        __syncthreads();
        fwht64_block_smem(s_buf + 64, tid);

        // First 16 threads encode the 16 x 8D sub-vectors using exact O(8) Conway-Sloane E8!
        float my_score = 0.0f;
        if (tid < 16) {
            const float* v = s_buf + tid * 8;
            // Type-A (112 roots: +/- 1/sqrt(2) at top-2 abs coordinates)
            int i0 = 0, i1 = 1;
            float a0 = fabsf(v[0]), a1 = fabsf(v[1]);
            if (a1 > a0) { int ti = i0; i0 = i1; i1 = ti; float ta = a0; a0 = a1; a1 = ta; }
            #pragma unroll
            for (int c = 2; c < 8; ++c) {
                float ac = fabsf(v[c]);
                if (ac > a0) { a1 = a0; i1 = i0; a0 = ac; i0 = c; }
                else if (ac > a1) { a1 = ac; i1 = c; }
            }
            float score_a = (a0 + a1) * inv_s2;

            // Type-B (128 roots: +/- 1/sqrt(8) with even negative parity)
            float sum_abs = 0.0f, min_abs = 1e30f;
            int min_c = 0, neg_cnt = 0;
            unsigned int mask = 0u;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float ac = fabsf(v[c]);
                sum_abs += ac;
                if (ac < min_abs) { min_abs = ac; min_c = c; }
                if (v[c] < 0.0f) { neg_cnt++; mask |= (1u << c); }
            }
            float score_b = sum_abs * inv_s8;
            if (neg_cnt & 1) {
                score_b = (sum_abs - 2.0f * min_abs) * inv_s8;
                mask ^= (1u << min_c);
            }

            unsigned char code;
            if (score_a >= score_b) {
                int a = (i0 < i1) ? i0 : i1;
                int b = (i0 < i1) ? i1 : i0;
                unsigned int pid = (unsigned int)(a * (15 - a) / 2 + (b - a - 1));
                unsigned int sa = (v[a] < 0.0f) ? 1u : 0u;
                unsigned int sb = (v[b] < 0.0f) ? 2u : 0u;
                code = (unsigned char)((pid << 2) | sa | sb);
                my_score = score_a;
            } else {
                code = (unsigned char)(112u + (mask & 0x7Fu));
                my_score = score_b;
            }
            v_arch_q[dst_t * 32u + half * 16 + tid] = code;
        }
        // Warp 0 reduces sum of my_score across 16 sub-vectors (all unit-norm -> sum_q2 = 16.0!)
        if (warp == 0) {
            float tot_xq = warp_reduce_sum(my_score);
            if (lane == 0) {
                v_arch_d[dst_t * 2u + half] = f32_to_f16(tot_xq * (1.0f / 16.0f));
            }
        }
        __syncthreads();
    }
}

// =========================================================================
// 2. Batched KV Scatter into BF16 Frontier [2, front_cap, 256]
//    k_new, v_new: [B, 2, 256] bf16 -> written at front_base_gpu[0] + b
//    Grid: (2, B, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void kv_scatter_frontier_batched_bf16(
    const unsigned short* __restrict__ k_new,   // [B, 2, 256] (layout: transpose(1,2) gives [2, B, 256]!)
    const unsigned short* __restrict__ v_new,   // [2, B, 256]
    unsigned short* __restrict__ k_front,       // [2, front_cap, 256]
    unsigned short* __restrict__ v_front,       // [2, front_cap, 256]
    const int* __restrict__ front_base_gpu,     // [1] starting slot in frontier
    int front_cap,
    int B
) {
    const int h = blockIdx.x;   // 0..1
    const int b = blockIdx.y;   // 0..B-1
    const int d = threadIdx.x;  // 0..255
    const int pos = front_base_gpu[0] + b;
    const size_t dst = ((size_t)h * (size_t)front_cap + (size_t)pos) * 256u + (size_t)d;
    const size_t src = ((size_t)h * (size_t)B + (size_t)b) * 256u + (size_t)d;
    k_front[dst] = k_new[src];
    v_front[dst] = v_new[src];
}

// =========================================================================
// 3. Biphasic Split-K PhaseAttn + BF16 Frontier GQA Decode Attention (B in 1..4 causal!)
//    Splits sp = 0..15 scan PhaseAttn Archive [0 .. arch_len) (phase_q2 K + Conway-Sloane phase_e8 V)
//    Split  sp = 16    scans exact BF16 Frontier [0 .. front_base + b] (causal within batch!)
//    (When arch_len == 0, splits 0..3 divide BF16 Frontier [0..front_base+b] and splits 4..16 exit immediately!)
//    Grid: (16, 17, B), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void gqa_decode_biphasic_phase_splitk_bf16(
    const unsigned short* __restrict__ q_bf16,      // [16, B, 256] (standard [1, 16, B, 256] contiguous!)
    const unsigned char*  __restrict__ k_arch_q,    // [2, max_arch, 64]
    const unsigned short* __restrict__ k_arch_d,    // [2, max_arch, 4]
    const unsigned char*  __restrict__ v_arch_q,    // [2, max_arch, 32]
    const unsigned short* __restrict__ v_arch_d,    // [2, max_arch, 2]
    const unsigned short* __restrict__ k_front,     // [2, front_cap, 256]
    const unsigned short* __restrict__ v_front,     // [2, front_cap, 256]
    const int* __restrict__ arch_len_gpu,           // [1] number of archived tokens
    const int* __restrict__ front_base_gpu,         // [1] base pos in frontier for token b=0
    int max_arch,
    int front_cap,
    int B,
    float scale,
    float k_gain,
    float* __restrict__ part_o,                     // [B, 16, 17, 256]
    float* __restrict__ part_m,                     // [B, 16, 17]
    float* __restrict__ part_l                      // [B, 16, 17]
) {
    __shared__ float s_vec[256];
    __shared__ float s_red[2][8];

    const int qh = blockIdx.x;    // 0..15
    const int sp = blockIdx.y;    // 0..16 (0..15 archive, 16 frontier)
    const int b  = blockIdx.z;    // 0..B-1
    const int d  = threadIdx.x;   // 0..255
    const int warp = d >> 5;
    const int lane = d & 31;

    const int arch_len  = arch_len_gpu[0];
    const int front_len = front_base_gpu[0] + b + 1;
    const int out_idx   = (b * 16 + qh) * 17 + sp;
    const int kvh       = qh >> 3;

    // Fast early exit when arch_len == 0 for unused splits 4..16
    if (arch_len == 0 && sp >= 4) {
        if (d == 0) { part_m[out_idx] = -1e30f; part_l[out_idx] = 0.0f; }
        return;
    }

    const float q_raw = bf16_to_f32(q_bf16[((size_t)qh * (size_t)B + (size_t)b) * 256u + (size_t)d]) * scale;

    // --- Fast path: when arch_len == 0, splits 0..3 parallelize BF16 Frontier directly! ---
    if (arch_len == 0) {
        const int chunk = (front_len + 3) >> 2;
        const int t0 = sp * chunk;
        int t1 = t0 + chunk;
        if (t1 > front_len) t1 = front_len;
        if (t0 >= t1) {
            if (d == 0) { part_m[out_idx] = -1e30f; part_l[out_idx] = 0.0f; }
            return;
        }
        const unsigned short* kb = k_front + (size_t)kvh * (size_t)front_cap * 256u;
        const unsigned short* vb = v_front + (size_t)kvh * (size_t)front_cap * 256u;
        float m_i = -1e30f, l_i = 0.0f, acc = 0.0f;
        for (int t = t0; t < t1; ++t) {
            const int buf = t & 1;
            const size_t off = (size_t)t * 256u + (size_t)d;
            float prod = warp_reduce_sum(q_raw * bf16_to_f32(kb[off]));
            if (lane == 0) s_red[buf][warp] = prod;
            __syncthreads();
            float score = s_red[buf][0]+s_red[buf][1]+s_red[buf][2]+s_red[buf][3]
                        + s_red[buf][4]+s_red[buf][5]+s_red[buf][6]+s_red[buf][7];
            float m_new = fmaxf(m_i, score);
            float alpha = expf(m_i - m_new);
            float p = expf(score - m_new);
            acc = fmaf(acc, alpha, p * bf16_to_f32(vb[off]));
            l_i = fmaf(l_i, alpha, p);
            m_i = m_new;
        }
        part_o[(size_t)out_idx * 256u + (size_t)d] = acc;
        if (d == 0) { part_m[out_idx] = m_i; part_l[out_idx] = l_i; }
        return;
    }

    // --- Biphasic Path (arch_len > 0): sp == 16 scans exact BF16 Frontier ---
    if (sp == 16) {
        if (front_len <= 0) {
            if (d == 0) { part_m[out_idx] = -1e30f; part_l[out_idx] = 0.0f; }
            return;
        }
        const unsigned short* kb = k_front + (size_t)kvh * (size_t)front_cap * 256u;
        const unsigned short* vb = v_front + (size_t)kvh * (size_t)front_cap * 256u;
        float m_i = -1e30f, l_i = 0.0f, acc = 0.0f;
        for (int t = 0; t < front_len; ++t) {
            const int buf = t & 1;
            const size_t off = (size_t)t * 256u + (size_t)d;
            float prod = warp_reduce_sum(q_raw * bf16_to_f32(kb[off]));
            if (lane == 0) s_red[buf][warp] = prod;
            __syncthreads();
            float score = s_red[buf][0]+s_red[buf][1]+s_red[buf][2]+s_red[buf][3]
                        + s_red[buf][4]+s_red[buf][5]+s_red[buf][6]+s_red[buf][7];
            float m_new = fmaxf(m_i, score);
            float alpha = expf(m_i - m_new);
            float p = expf(score - m_new);
            acc = fmaf(acc, alpha, p * bf16_to_f32(vb[off]));
            l_i = fmaf(l_i, alpha, p);
            m_i = m_new;
        }
        part_o[(size_t)out_idx * 256u + (size_t)d] = acc;
        if (d == 0) { part_m[out_idx] = m_i; part_l[out_idx] = l_i; }
        return;
    }

    // --- Biphasic Path (arch_len > 0): sp in 0..15 scans PhaseAttn Archive [0 .. arch_len) ---
    const int chunk = (arch_len + 15) >> 4;
    const int t0 = sp * chunk;
    int t1 = t0 + chunk;
    if (t1 > arch_len) t1 = arch_len;
    if (t0 >= t1) {
        if (d == 0) { part_m[out_idx] = -1e30f; part_l[out_idx] = 0.0f; }
        return;
    }

    // Rotate q ONCE via 4 parallel H64 FWHTs in s_vec[256] (each 64-dim block independent!)
    const int blk64 = d >> 6;     // 0..3
    const int in64  = d & 63;     // 0..63
    s_vec[d] = q_raw;
    __syncthreads();
    fwht64_block_smem(s_vec + blk64 * 64, in64);
    const float q_rot = s_vec[d] * k_gain;

    const unsigned char*  kq_base = k_arch_q + (size_t)kvh * (size_t)max_arch * 64u;
    const unsigned short* kd_base = k_arch_d + (size_t)kvh * (size_t)max_arch * 4u;
    const unsigned char*  vq_base = v_arch_q + (size_t)kvh * (size_t)max_arch * 32u;
    const unsigned short* vd_base = v_arch_d + (size_t)kvh * (size_t)max_arch * 2u;

    const int k_byte_off = d >> 2;
    const int k_shift    = (d & 3) << 1;
    const int v_sub      = d >> 3;   // 0..31
    const int v_coord    = d & 7;    // 0..7
    const int v_half     = d >> 7;   // 0..1
    const float inv_s2   = 0.7071067811865475f;
    const float inv_s8   = 0.3535533905932738f;

    float m_i = -1e30f, l_i = 0.0f, acc_rot = 0.0f;

    for (int t = t0; t < t1; ++t) {
        const int buf = t & 1;
        // Decode phase_q2 Key in rotated H64 basis
        unsigned int q2 = (kq_base[(size_t)t * 64u + k_byte_off] >> k_shift) & 3u;
        float dk = f16_to_f32(kd_base[(size_t)t * 4u + blk64]);
        float k_rot = dk * c_phase_q2[q2];

        float prod = warp_reduce_sum(q_rot * k_rot);
        if (lane == 0) s_red[buf][warp] = prod;
        __syncthreads();
        float score = s_red[buf][0]+s_red[buf][1]+s_red[buf][2]+s_red[buf][3]
                    + s_red[buf][4]+s_red[buf][5]+s_red[buf][6]+s_red[buf][7];

        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);

        // Zero-LUT analytical Conway-Sloane phase_e8 Value decode in rotated H64 basis!
        unsigned int eidx = vq_base[(size_t)t * 32u + v_sub];
        float dv = f16_to_f32(vd_base[(size_t)t * 2u + v_half]);
        float v_rot = 0.0f;
        if (eidx < 112u) {
            unsigned int pair = c_e8_pairs[eidx >> 2];
            int a = pair >> 4;
            int bb = pair & 0xF;
            if (v_coord == a)      v_rot = ((eidx & 1u) ? -inv_s2 : inv_s2) * dv;
            else if (v_coord == bb) v_rot = ((eidx & 2u) ? -inv_s2 : inv_s2) * dv;
        } else {
            unsigned int m = eidx - 112u;
            unsigned int bit = (v_coord < 7) ? ((m >> v_coord) & 1u) : ((unsigned int)__popc(m) & 1u);
            v_rot = (bit ? -inv_s8 : inv_s8) * dv;
        }

        acc_rot = fmaf(acc_rot, alpha, p * v_rot);
        l_i = fmaf(l_i, alpha, p);
        m_i = m_new;
    }

    // Invert H64 ONCE at the end of the archive pass!
    s_vec[d] = acc_rot;
    __syncthreads();
    fwht64_block_smem(s_vec + blk64 * 64, in64);

    part_o[(size_t)out_idx * 256u + (size_t)d] = s_vec[d];
    if (d == 0) {
        part_m[out_idx] = m_i;
        part_l[out_idx] = l_i;
    }
}

// =========================================================================
// 4. 17-Split GQA Reduction + Fused Sigmoid Output Gate (B in 1..4)
//    q_gate_bf16: [B, 16, 512] -> out_bf16: [B, 4096]
//    Grid: (16, B, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void gqa_decode_reduce_gate_5s_bf16(
    const float* __restrict__ part_o,              // [B, 16, 17, 256]
    const float* __restrict__ part_m,              // [B, 16, 17]
    const float* __restrict__ part_l,              // [B, 16, 17]
    const unsigned short* __restrict__ q_gate_bf16,// [B, 16, 512]
    unsigned short* __restrict__ out_bf16          // [B, 16, 256]
) {
    const int qh = blockIdx.x;
    const int b  = blockIdx.y;
    const int d  = threadIdx.x;
    const int base = (b * 16 + qh) * 17;

    float m_max = -1e30f;
    float ms[17], ls[17];
    #pragma unroll
    for (int s = 0; s < 17; ++s) {
        ms[s] = part_m[base + s];
        ls[s] = part_l[base + s];
        if (ls[s] > 0.0f) m_max = fmaxf(m_max, ms[s]);
    }
    float l_tot = 0.0f;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < 17; ++s) {
        if (ls[s] > 0.0f) {
            float w = expf(ms[s] - m_max);
            l_tot += ls[s] * w;
            acc = fmaf(part_o[(size_t)(base + s) * 256u + (size_t)d], w, acc);
        }
    }
    float val = acc / fmaxf(l_tot, 1e-20f);
    float g = bf16_to_f32(q_gate_bf16[((size_t)b * 16u + (size_t)qh) * 512u + 256u + (size_t)d]);
    float sig_g = 1.0f / (1.0f + expf(-g));
    out_bf16[((size_t)b * 16u + (size_t)qh) * 256u + (size_t)d] = f32_to_bf16(val * sig_g);
}

// =========================================================================
// 5. Batched Causal Conv1d (k=4) + SiLU + Per-Step Snapshots for Exact Rollback
//    x_bf16: [B, C], conv_state: [C, 4] (updated in-place to post-B),
//    snaps: [B, C, 4] (stores state after step b=0..B-1 for instant rollback!)
//    out_bf16: [B, C]
// =========================================================================
extern "C" __global__ void causal_conv1d_update_k4_silu_batched(
    const unsigned short* __restrict__ x_bf16,
    unsigned short* __restrict__ conv_state,
    unsigned short* __restrict__ conv_snaps,
    const unsigned short* __restrict__ weight_bf16,
    unsigned short* __restrict__ out_bf16,
    int C,
    int B
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    unsigned short* st = conv_state + (size_t)c * 4u;
    const unsigned short* wt = weight_bf16 + (size_t)c * 4u;
    float w0 = bf16_to_f32(wt[0]), w1 = bf16_to_f32(wt[1]);
    float w2 = bf16_to_f32(wt[2]), w3 = bf16_to_f32(wt[3]);

    unsigned short s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3];
    for (int b = 0; b < B; ++b) {
        unsigned short x0 = x_bf16[(size_t)b * (size_t)C + (size_t)c];
        s0 = s1; s1 = s2; s2 = s3; s3 = x0;
        if (conv_snaps != nullptr) {
            unsigned short* sn = conv_snaps + ((size_t)b * (size_t)C + (size_t)c) * 4u;
            sn[0] = s0; sn[1] = s1; sn[2] = s2; sn[3] = s3;
        }
        float acc = bf16_to_f32(s0)*w0 + bf16_to_f32(s1)*w1 + bf16_to_f32(s2)*w2 + bf16_to_f32(s3)*w3;
        out_bf16[(size_t)b * (size_t)C + (size_t)c] = f32_to_bf16(acc / (1.0f + expf(-acc)));
    }
    st[0] = s0; st[1] = s1; st[2] = s2; st[3] = s3;
}

// =========================================================================
// 6. Batched PLE Dilated Conv1d (k=4, d=3, state_len=9) + SiLU + Per-Step Snapshots
// =========================================================================
extern "C" __global__ void ple_conv1d_update_k4_d3_silu_batched(
    const unsigned short* __restrict__ x_bf16,
    unsigned short* __restrict__ state_9,
    unsigned short* __restrict__ state_snaps,
    const unsigned short* __restrict__ weight_4,
    unsigned short* __restrict__ out_bf16,
    int C,
    int B
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    unsigned short* st = state_9 + (size_t)c * 9u;
    const unsigned short* wt = weight_4 + (size_t)c * 4u;
    float w0 = bf16_to_f32(wt[0]), w1 = bf16_to_f32(wt[1]);
    float w2 = bf16_to_f32(wt[2]), w3 = bf16_to_f32(wt[3]);

    unsigned short s[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) s[i] = st[i];

    for (int b = 0; b < B; ++b) {
        unsigned short x0 = x_bf16[(size_t)b * (size_t)C + (size_t)c];
        float acc = bf16_to_f32(s[0])*w0 + bf16_to_f32(s[3])*w1 + bf16_to_f32(s[6])*w2 + bf16_to_f32(x0)*w3;
        out_bf16[(size_t)b * (size_t)C + (size_t)c] = f32_to_bf16(acc / (1.0f + expf(-acc)));

        #pragma unroll
        for (int i = 0; i < 8; ++i) s[i] = s[i + 1];
        s[8] = x0;

        if (state_snaps != nullptr) {
            unsigned short* sn = state_snaps + ((size_t)b * (size_t)C + (size_t)c) * 9u;
            #pragma unroll
            for (int i = 0; i < 9; ++i) sn[i] = s[i];
        }
    }
    #pragma unroll
    for (int i = 0; i < 9; ++i) st[i] = s[i];
}

// =========================================================================
// 7. Batched GatedDeltaNet Recurrent Step + Fused Norm (B in 1..4) + S_backup!
//    Saves initial S into S_backup on step b=0 (0.08 ms) so partial reject replays cleanly!
//    Grid: (32, 1, 1), Block: (128, 1, 1)
// =========================================================================
extern "C" __global__ void deltanet_step_norm_batched(
    const unsigned short* __restrict__ qkv_bf16,    // [B, 8192]
    const unsigned short* __restrict__ z_bf16,      // [B, 4096]
    const unsigned short* __restrict__ a_bf16,      // [B, 32]
    const unsigned short* __restrict__ b_bf16,      // [B, 32]
    const unsigned short* __restrict__ A_log_bf16,  // [32]
    const unsigned short* __restrict__ dt_bias_bf16,// [32]
    const unsigned short* __restrict__ norm_w_bf16, // [128]
    float* __restrict__ S_f32,                      // [32, 128, 128] (in-place)
    float* __restrict__ S_backup_f32,               // [32, 128, 128] (optional pre-batch snapshot)
    unsigned short* __restrict__ out_bf16,          // [B, 4096]
    float eps,
    int use_sigmoid_gate,
    int B
) {
    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float s_red[4];

    const int vh = blockIdx.x;    // 0..31
    const int kh = vh >> 1;       // 0..15 (GVA 2x)
    const int v  = threadIdx.x;   // 0..127
    const int warp_id = v >> 5;
    const int lane    = v & 31;

    float* S_head  = S_f32 + (size_t)vh * (128u * 128u);
    float* S_bkp   = (S_backup_f32 != nullptr) ? (S_backup_f32 + (size_t)vh * (128u * 128u)) : nullptr;
    const float exp_A = expf(bf16_to_f32(A_log_bf16[vh]));
    const float dt_b  = bf16_to_f32(dt_bias_bf16[vh]);
    const float nw    = bf16_to_f32(norm_w_bf16[v]);

    for (int step = 0; step < B; ++step) {
        const unsigned short* qkv_s = qkv_bf16 + (size_t)step * 8192u;
        const unsigned short* z_s   = z_bf16   + (size_t)step * 4096u;
        const unsigned short* a_s   = a_bf16   + (size_t)step * 32u;
        const unsigned short* b_s   = b_bf16   + (size_t)step * 32u;

        float q_raw = bf16_to_f32(qkv_s[kh * 128 + v]);
        float k_raw = bf16_to_f32(qkv_s[2048 + kh * 128 + v]);

        float q2 = warp_reduce_sum(q_raw * q_raw);
        if (lane == 0) s_red[warp_id] = q2;
        __syncthreads();
        float q_inv = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + 1e-6f) * 0.08838834764831845f; // 1/sqrt(128)
        __syncthreads();

        float k2 = warp_reduce_sum(k_raw * k_raw);
        if (lane == 0) s_red[warp_id] = k2;
        __syncthreads();
        float k_inv = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + 1e-6f);
        sq[v] = q_raw * q_inv;
        sk[v] = k_raw * k_inv;
        __syncthreads();

        float a_val = bf16_to_f32(a_s[vh]) + dt_b;
        float sp = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
        float decay = expf(-exp_A * sp);
        float beta  = 1.0f / (1.0f + expf(-bf16_to_f32(b_s[vh])));

        float kv_mem = 0.0f;
        #pragma unroll 8
        for (int k = 0; k < 128; ++k) {
            float s_orig = S_head[k * 128 + v];
            if (step == 0 && S_bkp != nullptr) S_bkp[k * 128 + v] = s_orig;
            float s_val = s_orig * decay;
            S_head[k * 128 + v] = s_val;
            kv_mem = fmaf(s_val, sk[k], kv_mem);
        }

        float v_val = bf16_to_f32(qkv_s[4096 + vh * 128 + v]);
        float delta = (v_val - kv_mem) * beta;
        float o_val = 0.0f;
        #pragma unroll 8
        for (int k = 0; k < 128; ++k) {
            float s_new = fmaf(sk[k], delta, S_head[k * 128 + v]);
            S_head[k * 128 + v] = s_new;
            o_val = fmaf(s_new, sq[k], o_val);
        }

        float o2 = warp_reduce_sum(o_val * o_val);
        if (lane == 0) s_red[warp_id] = o2;
        __syncthreads();
        float rms_inv = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
        __syncthreads();

        float normed = bf16_to_f32(f32_to_bf16(o_val * rms_inv)) * nw;
        float z_val = bf16_to_f32(z_s[vh * 128 + v]);
        float sig_z = 1.0f / (1.0f + expf(-z_val));
        float gate_val = use_sigmoid_gate ? sig_z : (z_val * sig_z);
        out_bf16[(size_t)step * 4096u + (size_t)vh * 128u + (size_t)v] = f32_to_bf16(normed * gate_val);
    }
}

// =========================================================================
// 8. Exact DeltaNet State Rollback Replay (only called when accepted < K!)
//    Restores S from S_backup and replays exactly n_keep steps (1..K) in ~0.02 ms/layer!
//    Grid: (32, 1, 1), Block: (128, 1, 1)
// =========================================================================
extern "C" __global__ void deltanet_rollback_replay(
    const unsigned short* __restrict__ qkv_bf16,    // [B, 8192]
    const unsigned short* __restrict__ a_bf16,      // [B, 32]
    const unsigned short* __restrict__ b_bf16,      // [B, 32]
    const unsigned short* __restrict__ A_log_bf16,  // [32]
    const unsigned short* __restrict__ dt_bias_bf16,// [32]
    const float* __restrict__ S_backup_f32,         // [32, 128, 128]
    float* __restrict__ S_f32,                      // [32, 128, 128]
    int n_keep
) {
    __shared__ float sk[128];
    __shared__ float s_red[4];

    const int vh = blockIdx.x;
    const int kh = vh >> 1;
    const int v  = threadIdx.x;
    const int warp_id = v >> 5;
    const int lane    = v & 31;

    const float* S_bkp = S_backup_f32 + (size_t)vh * (128u * 128u);
    float* S_head      = S_f32        + (size_t)vh * (128u * 128u);
    const float exp_A  = expf(bf16_to_f32(A_log_bf16[vh]));
    const float dt_b   = bf16_to_f32(dt_bias_bf16[vh]);

    #pragma unroll 8
    for (int k = 0; k < 128; ++k) S_head[k * 128 + v] = S_bkp[k * 128 + v];

    for (int step = 0; step < n_keep; ++step) {
        const unsigned short* qkv_s = qkv_bf16 + (size_t)step * 8192u;
        const unsigned short* a_s   = a_bf16   + (size_t)step * 32u;
        const unsigned short* b_s   = b_bf16   + (size_t)step * 32u;

        float k_raw = bf16_to_f32(qkv_s[2048 + kh * 128 + v]);
        float k2 = warp_reduce_sum(k_raw * k_raw);
        if (lane == 0) s_red[warp_id] = k2;
        __syncthreads();
        float k_inv = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + 1e-6f);
        sk[v] = k_raw * k_inv;
        __syncthreads();

        float a_val = bf16_to_f32(a_s[vh]) + dt_b;
        float sp = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
        float decay = expf(-exp_A * sp);
        float beta  = 1.0f / (1.0f + expf(-bf16_to_f32(b_s[vh])));

        float kv_mem = 0.0f;
        #pragma unroll 8
        for (int k = 0; k < 128; ++k) {
            float s_val = S_head[k * 128 + v] * decay;
            S_head[k * 128 + v] = s_val;
            kv_mem = fmaf(s_val, sk[k], kv_mem);
        }
        float v_val = bf16_to_f32(qkv_s[4096 + vh * 128 + v]);
        float delta = (v_val - kv_mem) * beta;
        #pragma unroll 8
        for (int k = 0; k < 128; ++k) {
            S_head[k * 128 + v] = fmaf(sk[k], delta, S_head[k * 128 + v]);
        }
    }
}

// =========================================================================
// 9. Batched Hyper-Connection Mix & Inject (B in 1..4)
// =========================================================================
extern "C" __global__ void hc_mix_batched_bf16(
    const unsigned short* __restrict__ up_bf16,      // [B, 8192]
    const unsigned short* __restrict__ normed_bf16,  // [B, 8192]
    unsigned short* __restrict__ out_bf16            // [B, 2048]
) {
    const int h = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    if (h >= 2048) return;
    const unsigned short* up = up_bf16     + (size_t)b * 8192u;
    const unsigned short* nm = normed_bf16 + (size_t)b * 8192u;
    float acc = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int idx = c * 2048 + h;
        float u = bf16_to_f32(up[idx]);
        float n = bf16_to_f32(nm[idx]);
        acc = fmaf(1.0f / (1.0f + expf(-u)), n, acc);
    }
    out_bf16[(size_t)b * 2048u + (size_t)h] = f32_to_bf16(acc * 0.25f);
}

extern "C" __global__ void hc_inject_batched_bf16(
    const unsigned short* __restrict__ hyper_in_bf16, // [B, 8192]
    const unsigned short* __restrict__ block_bf16,    // [B, 2048]
    const unsigned short* __restrict__ inj_raw_bf16,  // [B, 4]
    unsigned short* __restrict__ out_bf16             // [B, 8192]
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int b   = blockIdx.y;
    if (idx >= 8192) return;
    const int c = idx >> 11;
    const int h = idx & 2047;
    float ir = bf16_to_f32(inj_raw_bf16[(size_t)b * 4u + (size_t)c]) * 0.25f;
    float w  = 2.0f / (1.0f + expf(-ir));
    float res = fmaf(bf16_to_f32(block_bf16[(size_t)b * 2048u + (size_t)h]), w,
                     bf16_to_f32(hyper_in_bf16[(size_t)b * 8192u + (size_t)idx]));
    out_bf16[(size_t)b * 8192u + (size_t)idx] = f32_to_bf16(res);
}

// =========================================================================
// 10. Unique-Expert Deduplicated Batched E8 MoE (B in 1..4)
//     Reads each unique expert weight matrix ONCE across all B tokens sharing it!
// =========================================================================
extern "C" __global__ void moe_dedup_experts(
    const long long* __restrict__ top_k_idx,   // [B, 8]
    const unsigned short* __restrict__ top_k_w,// [B, 8] bf16
    int* __restrict__ unique_eidx,             // [32] (-1 past U)
    int* __restrict__ unique_mask,             // [32] bitmask of tokens b in 0..B-1
    float* __restrict__ unique_w,              // [32, 4] router weights per (u, b)
    int* __restrict__ num_unique,              // [1] U <= 32
    int* __restrict__ trace_out,               // optional [32] int32 for LRU promoter
    int B
) {
    if (threadIdx.x != 0) return;
    int U = 0;
    for (int i = 0; i < 32; ++i) {
        unique_eidx[i] = -1;
        unique_mask[i] = 0;
        unique_w[i * 4 + 0] = 0.0f;
        unique_w[i * 4 + 1] = 0.0f;
        unique_w[i * 4 + 2] = 0.0f;
        unique_w[i * 4 + 3] = 0.0f;
    }
    for (int b = 0; b < B; ++b) {
        for (int k = 0; k < 8; ++k) {
            int e = (int)top_k_idx[b * 8 + k];
            float w = bf16_to_f32(top_k_w[b * 8 + k]);
            int found = -1;
            for (int u = 0; u < U; ++u) {
                if (unique_eidx[u] == e) { found = u; break; }
            }
            if (found < 0) {
                found = U++;
                unique_eidx[found] = e;
            }
            unique_mask[found] |= (1 << b);
            unique_w[found * 4 + b] += w;
        }
    }
    num_unique[0] = U;
    if (trace_out != nullptr) {
        for (int i = 0; i < 32; ++i) trace_out[i] = unique_eidx[i];
    }
}

__device__ __forceinline__ void decode8_e8_to_reg(
    unsigned int code, const uint2* __restrict__ s_abs, float w[8]
) {
    uint2 ap = s_abs[code >> 4];
    unsigned int hm = c_h8[code & 15u];
    unsigned int lo = ap.x, hi = ap.y;
    int a0 = lo & 0xFFu, a1 = (lo >> 8) & 0xFFu, a2 = (lo >> 16) & 0xFFu, a3 = (lo >> 24);
    int a4 = hi & 0xFFu, a5 = (hi >> 8) & 0xFFu, a6 = (hi >> 16) & 0xFFu, a7 = (hi >> 24);
    int n2 = a0*a0 + a1*a1 + a2*a2 + a3*a3 + a4*a4 + a5*a5 + a6*a6 + a7*a7;
    float sh = c_shell[n2 >> 3];
    w[0] = ((((hm     ) ^ (a0 >> 1)) & 1u) ? (float)a0 : -(float)a0) * sh;
    w[1] = ((((hm >> 1) ^ (a1 >> 1)) & 1u) ? (float)a1 : -(float)a1) * sh;
    w[2] = ((((hm >> 2) ^ (a2 >> 1)) & 1u) ? (float)a2 : -(float)a2) * sh;
    w[3] = ((((hm >> 3) ^ (a3 >> 1)) & 1u) ? (float)a3 : -(float)a3) * sh;
    w[4] = ((((hm >> 4) ^ (a4 >> 1)) & 1u) ? (float)a4 : -(float)a4) * sh;
    w[5] = ((((hm >> 5) ^ (a5 >> 1)) & 1u) ? (float)a5 : -(float)a5) * sh;
    w[6] = ((((hm >> 6) ^ (a6 >> 1)) & 1u) ? (float)a6 : -(float)a6) * sh;
    w[7] = ((((hm >> 7) ^ (a7 >> 1)) & 1u) ? (float)a7 : -(float)a7) * sh;
}

__device__ __forceinline__ void add_cb2_to_reg(uint4 v, float gamma, float w[8]) {
    w[0] = fmaf(gamma, f16_to_f32((unsigned short)(v.x & 0xFFFFu)), w[0]);
    w[1] = fmaf(gamma, f16_to_f32((unsigned short)(v.x >> 16)),     w[1]);
    w[2] = fmaf(gamma, f16_to_f32((unsigned short)(v.y & 0xFFFFu)), w[2]);
    w[3] = fmaf(gamma, f16_to_f32((unsigned short)(v.y >> 16)),     w[3]);
    w[4] = fmaf(gamma, f16_to_f32((unsigned short)(v.z & 0xFFFFu)), w[4]);
    w[5] = fmaf(gamma, f16_to_f32((unsigned short)(v.z >> 16)),     w[5]);
    w[6] = fmaf(gamma, f16_to_f32((unsigned short)(v.w & 0xFFFFu)), w[6]);
    w[7] = fmaf(gamma, f16_to_f32((unsigned short)(v.w >> 16)),     w[7]);
}

// Persistent 52KB dynamic-SMEM Unique-Expert Batched gate_up GEMM!
// Grid: (16, 32, 1), Block: (256, 1, 1), Dynamic SMEM: 52 KB (32KB abs + 4KB cb2 + 16KB sx[4][2048] f16)
template <bool USE_3BIT>
__device__ void e8_moe_gate_up_batched_impl(
    const unsigned short* __restrict__ x_rot_bf16, // [B, 2048] bf16
    const uint2* __restrict__ g_abs,
    const uint4* __restrict__ g_cb2,
    const uint4* __restrict__ slab_c1,
    const unsigned short* __restrict__ slab_sc,
    const uint2* __restrict__ slab_c2,
    const uint4* __restrict__ cpu_c1,
    const unsigned short* __restrict__ cpu_sc,
    const uint2* __restrict__ cpu_c2,
    const int* __restrict__ unique_eidx,
    const int* __restrict__ unique_mask,
    const int* __restrict__ slot_table_L,
    float gamma,
    int B,
    float* __restrict__ out_f32                    // [32, 4, 1024]
) {
    const int u = blockIdx.y;
    const int eidx = unique_eidx[u];
    if (eidx < 0) return;  // Exit on instruction #1 for unused slots beyond U!

    const int mask = unique_mask[u];
    extern __shared__ unsigned char smem_raw[];
    uint2* s_abs          = (uint2*)smem_raw;                        // 32768 B
    uint4* s_cb2          = (uint4*)(smem_raw + 32768);              // 4096 B
    unsigned short* sx16  = (unsigned short*)(smem_raw + 36864);     // B * 4096 B (<= 16384 B)

    const int tid = threadIdx.x;
    for (int i = tid; i < 4096; i += 256) s_abs[i] = g_abs[i];
    if (USE_3BIT) s_cb2[tid] = g_cb2[tid];
    for (int b = 0; b < B; ++b) {
        if ((mask >> b) & 1) {
            for (int i = tid; i < 2048; i += 256) {
                sx16[b * 2048 + i] = f32_to_f16(bf16_to_f32(x_rot_bf16[b * 2048 + i]));
            }
        }
    }
    __syncthreads();

    const int slot = slot_table_L[eidx];
    const bool in_vram = (slot >= 0);
    const size_t base_e = (size_t)(in_vram ? slot : eidx);
    const uint4* __restrict__ p_c1          = in_vram ? slab_c1 : cpu_c1;
    const unsigned short* __restrict__ p_sc = in_vram ? slab_sc : cpu_sc;
    const uint2* __restrict__ p_c2          = in_vram ? slab_c2 : cpu_c2;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int base_row = blockIdx.x * 64 + warp;

    // Collect list of active tokens (1..4) for this expert!
    int act_b[4];
    int n_act = 0;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        if (b < B && ((mask >> b) & 1)) act_b[n_act++] = b;
    }

    #pragma unroll 4
    for (int r_it = 0; r_it < 8; ++r_it) {
        const int row = base_row + r_it * 8;
        const size_t idx = (base_e * 1024u + (size_t)row) * 32u + (size_t)lane;
        const uint4 c1 = __ldg(&p_c1[idx]);
        const float sc = f16_to_f32(__ldg(&p_sc[idx]));
        uint2 c2;
        if (USE_3BIT) c2 = __ldg(&p_c2[idx]);

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        unsigned int codes1[8] = {
            c1.x & 0xFFFFu, c1.x >> 16, c1.y & 0xFFFFu, c1.y >> 16,
            c1.z & 0xFFFFu, c1.z >> 16, c1.w & 0xFFFFu, c1.w >> 16
        };
        unsigned int codes2[8];
        if (USE_3BIT) {
            codes2[0] = (c2.x      ) & 0xFFu; codes2[1] = (c2.x >>  8) & 0xFFu;
            codes2[2] = (c2.x >> 16) & 0xFFu; codes2[3] = (c2.x >> 24);
            codes2[4] = (c2.y      ) & 0xFFu; codes2[5] = (c2.y >>  8) & 0xFFu;
            codes2[6] = (c2.y >> 16) & 0xFFu; codes2[7] = (c2.y >> 24);
        }

        // Decode each 8D block ONCE, multiply against all n_act tokens!
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            float w[8];
            decode8_e8_to_reg(codes1[g], s_abs, w);
            if (USE_3BIT) add_cb2_to_reg(s_cb2[codes2[g]], gamma, w);
            const int xoff = lane * 64 + g * 8;
            for (int ai = 0; ai < n_act; ++ai) {
                const unsigned short* xp = sx16 + act_b[ai] * 2048 + xoff;
                float d = w[0]*f16_to_f32(xp[0]) + w[1]*f16_to_f32(xp[1]) + w[2]*f16_to_f32(xp[2]) + w[3]*f16_to_f32(xp[3])
                        + w[4]*f16_to_f32(xp[4]) + w[5]*f16_to_f32(xp[5]) + w[6]*f16_to_f32(xp[6]) + w[7]*f16_to_f32(xp[7]);
                acc[ai] += d;
            }
        }
        for (int ai = 0; ai < n_act; ++ai) {
            float sum = warp_reduce_sum(acc[ai] * sc);
            if (lane == 0) out_f32[((size_t)u * 4u + (size_t)act_b[ai]) * 1024u + (size_t)row] = sum;
        }
    }
}

extern "C" __global__ void e8_moe_gate_up_3bit_batched(
    const unsigned short* x, const uint2* g_abs, const uint4* g_cb2,
    const uint4* sc1, const unsigned short* ssc, const uint2* sc2,
    const uint4* cc1, const unsigned short* csc, const uint2* cc2,
    const int* ue, const int* um, const int* st, float gamma, int B, float* out
) {
    e8_moe_gate_up_batched_impl<true>(x, g_abs, g_cb2, sc1, ssc, sc2, cc1, csc, cc2, ue, um, st, gamma, B, out);
}

extern "C" __global__ void e8_moe_gate_up_2bit_batched(
    const unsigned short* x, const uint2* g_abs, const uint4* g_cb2,
    const uint4* sc1, const unsigned short* ssc, const uint2* sc2,
    const uint4* cc1, const unsigned short* csc, const uint2* cc2,
    const int* ue, const int* um, const int* st, float gamma, int B, float* out
) {
    e8_moe_gate_up_batched_impl<false>(x, g_abs, g_cb2, sc1, ssc, sc2, cc1, csc, cc2, ue, um, st, gamma, B, out);
}

// Batched SiLU(gate) * up + FWHT-512 for active (u, b) pairs!
// Grid: (32, B, 1), Block: (256, 1, 1)
extern "C" __global__ void silu_mul_fwht512_batched(
    const float* __restrict__ gu_f32,          // [32, 4, 1024]
    const int* __restrict__ unique_mask,       // [32]
    unsigned short* __restrict__ h_rot_f16     // [32, 4, 512]
) {
    const int u = blockIdx.x;
    const int b = blockIdx.y;
    if (((unique_mask[u] >> b) & 1) == 0) return;

    __shared__ float s[512];
    const int tid = threadIdx.x;
    const float* base = gu_f32 + ((size_t)u * 4u + (size_t)b) * 1024u;

    float g0 = base[tid],       u0 = base[512 + tid];
    float g1 = base[tid + 256], u1 = base[512 + tid + 256];
    s[tid]       = (g0 / (1.0f + expf(-g0))) * u0;
    s[tid + 256] = (g1 / (1.0f + expf(-g1))) * u1;
    __syncthreads();

    #pragma unroll
    for (int step = 1; step < 512; step <<= 1) {
        int mask_s = step - 1;
        int j = ((tid & ~mask_s) << 1) | (tid & mask_s);
        float a = s[j];
        float bb = s[j + step];
        __syncthreads();
        s[j]        = a + bb;
        s[j + step] = a - bb;
        __syncthreads();
    }

    const float inv_s = 0.04419417382415922f; // 1 / sqrt(512)
    unsigned short* out = h_rot_f16 + ((size_t)u * 4u + (size_t)b) * 512u;
    out[tid]       = f32_to_f16(s[tid]       * inv_s);
    out[tid + 256] = f32_to_f16(s[tid + 256] * inv_s);
}

// Batched Unique-Expert down_reduce (reads each unique expert ONCE across all B tokens!)
// Grid: (64, 1, 1), Block: (256, 1, 1) -> 36 KB static SMEM!
template <bool USE_3BIT>
__device__ void e8_moe_down_reduce_batched_impl(
    const unsigned short* __restrict__ h_rot_f16,  // [32, 4, 512]
    const uint2* __restrict__ g_abs,
    const uint4* __restrict__ g_cb2,
    const uint4* __restrict__ slab_c1,
    const unsigned short* __restrict__ slab_sc,
    const uint2* __restrict__ slab_c2,
    const uint4* __restrict__ cpu_c1,
    const unsigned short* __restrict__ cpu_sc,
    const uint2* __restrict__ cpu_c2,
    const int* __restrict__ unique_eidx,
    const int* __restrict__ unique_mask,
    const float* __restrict__ unique_w,            // [32, 4]
    const int* __restrict__ num_unique,            // [1]
    const int* __restrict__ slot_table_L,
    float gamma,
    int B,
    unsigned short* __restrict__ out_bf16          // [B, 2048]
) {
    __shared__ uint2 s_abs[4096];
    __shared__ uint4 s_cb2[256];

    const int tid = threadIdx.x;
    for (int i = tid; i < 4096; i += 256) s_abs[i] = g_abs[i];
    if (USE_3BIT) s_cb2[tid] = g_cb2[tid];
    __syncthreads();

    const int U = num_unique[0];
    const int sub_row = tid >> 3;   // 0..31 (32 rows per block)
    const int lane8   = tid & 7;    // 0..7 (8 x 64 = 512)
    const int row     = blockIdx.x * 32 + sub_row;

    float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int u = 0; u < U; ++u) {
        const int eidx = unique_eidx[u];
        const int mask = unique_mask[u];
        const int slot = slot_table_L[eidx];
        const bool in_vram = (slot >= 0);
        const size_t base_e = (size_t)(in_vram ? slot : eidx);
        const uint4* __restrict__ p_c1          = in_vram ? slab_c1 : cpu_c1;
        const unsigned short* __restrict__ p_sc = in_vram ? slab_sc : cpu_sc;
        const uint2* __restrict__ p_c2          = in_vram ? slab_c2 : cpu_c2;

        const size_t idx = (base_e * 2048u + (size_t)row) * 8u + (size_t)lane8;
        const uint4 c1 = __ldg(&p_c1[idx]);
        const float sc = f16_to_f32(__ldg(&p_sc[idx]));
        uint2 c2;
        if (USE_3BIT) c2 = __ldg(&p_c2[idx]);

        unsigned int codes1[8] = {
            c1.x & 0xFFFFu, c1.x >> 16, c1.y & 0xFFFFu, c1.y >> 16,
            c1.z & 0xFFFFu, c1.z >> 16, c1.w & 0xFFFFu, c1.w >> 16
        };
        unsigned int codes2[8];
        if (USE_3BIT) {
            codes2[0] = (c2.x      ) & 0xFFu; codes2[1] = (c2.x >>  8) & 0xFFu;
            codes2[2] = (c2.x >> 16) & 0xFFu; codes2[3] = (c2.x >> 24);
            codes2[4] = (c2.y      ) & 0xFFu; codes2[5] = (c2.y >>  8) & 0xFFu;
            codes2[6] = (c2.y >> 16) & 0xFFu; codes2[7] = (c2.y >> 24);
        }

        int act_b[4];
        int n_act = 0;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < B && ((mask >> b) & 1)) act_b[n_act++] = b;
        }
        float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            float w[8];
            decode8_e8_to_reg(codes1[g], s_abs, w);
            if (USE_3BIT) add_cb2_to_reg(s_cb2[codes2[g]], gamma, w);
            const int hoff = lane8 * 64 + g * 8;
            for (int ai = 0; ai < n_act; ++ai) {
                const int b = act_b[ai];
                const unsigned short* hp = h_rot_f16 + ((size_t)u * 4u + (size_t)b) * 512u + hoff;
                part[ai] += w[0]*f16_to_f32(hp[0]) + w[1]*f16_to_f32(hp[1]) + w[2]*f16_to_f32(hp[2]) + w[3]*f16_to_f32(hp[3])
                          + w[4]*f16_to_f32(hp[4]) + w[5]*f16_to_f32(hp[5]) + w[6]*f16_to_f32(hp[6]) + w[7]*f16_to_f32(hp[7]);
            }
        }
        for (int ai = 0; ai < n_act; ++ai) {
            const int b = act_b[ai];
            total[b] = fmaf(part[ai] * sc, unique_w[u * 4 + b], total[b]);
        }
    }

    for (int b = 0; b < B; ++b) {
        float sum = warp_reduce_sum_8(total[b]);
        if (lane8 == 0) out_bf16[(size_t)b * 2048u + (size_t)row] = f32_to_bf16(sum);
    }
}

extern "C" __global__ void e8_moe_down_reduce_3bit_batched(
    const unsigned short* h, const uint2* g_abs, const uint4* g_cb2,
    const uint4* sc1, const unsigned short* ssc, const uint2* sc2,
    const uint4* cc1, const unsigned short* csc, const uint2* cc2,
    const int* ue, const int* um, const float* uw, const int* nu,
    const int* st, float gamma, int B, unsigned short* out
) {
    e8_moe_down_reduce_batched_impl<true>(h, g_abs, g_cb2, sc1, ssc, sc2, cc1, csc, cc2, ue, um, uw, nu, st, gamma, B, out);
}

extern "C" __global__ void e8_moe_down_reduce_2bit_batched(
    const unsigned short* h, const uint2* g_abs, const uint4* g_cb2,
    const uint4* sc1, const unsigned short* ssc, const uint2* sc2,
    const uint4* cc1, const unsigned short* csc, const uint2* cc2,
    const int* ue, const int* um, const float* uw, const int* nu,
    const int* st, float gamma, int B, unsigned short* out
) {
    e8_moe_down_reduce_batched_impl<false>(h, g_abs, g_cb2, sc1, ssc, sc2, cc1, csc, cc2, ue, um, uw, nu, st, gamma, B, out);
}

// =========================================================================
// 11. Ultra-Fast INT4 Group-64 Symmetric Draft LM Head GEMV + Fused Block Argmax (~0.95 ms!)
//     w_q4: [V, 1024] uint8 (2 signed nibbles in [-7..+7] stored as (q+8) in [1..15])
//     w_sc: [V, 32]   float16 (group-64 scale)
//     Grid: (N_BLOCKS, 1, 1), Block: (256, 1, 1) -> each block handles 64 vocab rows (8 warps x 8 rows)
// =========================================================================
extern "C" __global__ void int4_lm_head_block_argmax(
    const unsigned short* __restrict__ x_bf16,   // [2048]
    const uint4* __restrict__ w_q4,              // [V, 64] uint4 (= [V, 1024] u8, 2 uint4s per 64-group!)
    const unsigned short* __restrict__ w_sc,     // [V, 32] f16
    int V,
    float* __restrict__ blk_max_val,             // [gridDim.x]
    int* __restrict__ blk_max_idx                // [gridDim.x]
) {
    __shared__ float sx[2048];
    __shared__ float s_val[8];
    __shared__ int   s_idx[8];

    const int tid = threadIdx.x;
    for (int i = tid; i < 2048; i += 256) sx[i] = bf16_to_f32(x_bf16[i]);
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;  // 0..31 -> group g of 64 elements!
    const float* xp = sx + lane * 64;

    float best_v = -1e30f;
    int   best_i = 0;

    const int base_row = blockIdx.x * 64 + warp;
    #pragma unroll 4
    for (int r_it = 0; r_it < 8; ++r_it) {
        const int row = base_row + r_it * 8;
        if (row >= V) break;
        const size_t gidx = (size_t)row * 32u + (size_t)lane;
        const uint4 p0 = __ldg(&w_q4[gidx * 2u + 0u]);  // 32 nibbles = 32 weights
        const uint4 p1 = __ldg(&w_q4[gidx * 2u + 1u]);  // 32 nibbles = 32 weights
        const float sc = f16_to_f32(__ldg(&w_sc[gidx]));

        unsigned int words[8] = { p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w };
        float acc = 0.0f;
        #pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            unsigned int u = words[wi];
            const float* xw = xp + wi * 8;
            acc = fmaf((float)((int)((u      ) & 0xFu) - 8), xw[0], acc);
            acc = fmaf((float)((int)((u >>  4) & 0xFu) - 8), xw[1], acc);
            acc = fmaf((float)((int)((u >>  8) & 0xFu) - 8), xw[2], acc);
            acc = fmaf((float)((int)((u >> 12) & 0xFu) - 8), xw[3], acc);
            acc = fmaf((float)((int)((u >> 16) & 0xFu) - 8), xw[4], acc);
            acc = fmaf((float)((int)((u >> 20) & 0xFu) - 8), xw[5], acc);
            acc = fmaf((float)((int)((u >> 24) & 0xFu) - 8), xw[6], acc);
            acc = fmaf((float)((int)((u >> 28) & 0xFu) - 8), xw[7], acc);
        }
        float sum = warp_reduce_sum(acc * sc);
        if (lane == 0 && sum > best_v) {
            best_v = sum;
            best_i = row;
        }
    }
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = s_val[0];
        int   bi = s_idx[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > bv) { bv = s_val[w]; bi = s_idx[w]; }
        }
        blk_max_val[blockIdx.x] = bv;
        blk_max_idx[blockIdx.x] = bi;
    }
}

extern "C" __global__ void argmax_reduce_blocks(
    const float* __restrict__ blk_val,
    const int* __restrict__ blk_idx,
    int N,
    long long* __restrict__ out_tok
) {
    __shared__ float sv[256];
    __shared__ int   si[256];
    const int tid = threadIdx.x;
    float bv = -1e30f;
    int   bi = 0;
    for (int i = tid; i < N; i += 256) {
        float v = blk_val[i];
        if (v > bv) { bv = v; bi = blk_idx[i]; }
    }
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step && sv[tid + step] > sv[tid]) {
            sv[tid] = sv[tid + step];
            si[tid] = si[tid + step];
        }
        __syncthreads();
    }
    if (tid == 0) out_tok[0] = (long long)si[0];
}

// =========================================================================
// 12. High-Occupancy Group-128 Symmetric W8A16 INT8 Backbone GEMM (B in 1..4!)
//     Uses FP16 shared memory sx[B][2048] (<= 16 KB even at B=4 -> high SM occupancy!)
//     w_i8: [N, K/16] uint4 (16 signed int8 per 128-bit load), w_sc: [N, K/128] f16
//     K must be a multiple of 256. Grid: ((N + 7) / 8, 1, 1), Block: (256, 1, 1).
// =========================================================================
template <int B>
__device__ void w8a16_g128_gemm_impl(
    const unsigned short* __restrict__ x_bf16,   // [B, K]
    const uint4* __restrict__ w_i8,              // [N, K/16]
    const unsigned short* __restrict__ w_sc,     // [N, K/128] f16
    unsigned short* __restrict__ out_bf16,       // [B, N]
    int N,
    int K
) {
    __shared__ unsigned short sx[B][2048];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;

    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    const int K16  = K >> 4;
    const int K128 = K >> 7;
    const uint4* w_row = (row < N) ? (w_i8 + (size_t)row * (size_t)K16) : nullptr;
    const unsigned short* s_row = (row < N) ? (w_sc + (size_t)row * (size_t)K128) : nullptr;

    for (int k0 = 0; k0 < K; k0 += 2048) {
        int tile = (K - k0 < 2048) ? (K - k0) : 2048;
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            for (int i = tid; i < tile; i += 256) {
                sx[b][i] = f32_to_f16(bf16_to_f32(x_bf16[(size_t)b * (size_t)K + (size_t)(k0 + i)]));
            }
        }
        __syncthreads();

        if (row < N) {
            int tile16 = tile >> 4;
            int base16 = k0 >> 4;
            for (int j = lane; j < tile16; j += 32) {
                uint4 pack = __ldg(&w_row[base16 + j]);
                float sc = f16_to_f32(__ldg(&s_row[(base16 + j) >> 3]));  // 8 uint4s = 128 weights!
                unsigned int words[4] = { pack.x, pack.y, pack.z, pack.w };
                int xoff = j * 16;
                float loc[B];
                #pragma unroll
                for (int b = 0; b < B; ++b) loc[b] = 0.0f;
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    unsigned int u = words[wi];
                    float w0 = (float)(signed char)(u & 0xFFu);
                    float w1 = (float)(signed char)((u >> 8) & 0xFFu);
                    float w2 = (float)(signed char)((u >> 16) & 0xFFu);
                    float w3 = (float)(signed char)(u >> 24);
                    int xo = xoff + wi * 4;
                    #pragma unroll
                    for (int b = 0; b < B; ++b) {
                        loc[b] = fmaf(w0, f16_to_f32(sx[b][xo + 0]), loc[b]);
                        loc[b] = fmaf(w1, f16_to_f32(sx[b][xo + 1]), loc[b]);
                        loc[b] = fmaf(w2, f16_to_f32(sx[b][xo + 2]), loc[b]);
                        loc[b] = fmaf(w3, f16_to_f32(sx[b][xo + 3]), loc[b]);
                    }
                }
                #pragma unroll
                for (int b = 0; b < B; ++b) acc[b] = fmaf(loc[b], sc, acc[b]);
            }
        }
        __syncthreads();
    }

    if (row < N) {
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            float sum = warp_reduce_sum(acc[b]);
            if (lane == 0) out_bf16[(size_t)b * (size_t)N + (size_t)row] = f32_to_bf16(sum);
        }
    }
}

extern "C" __global__ void w8a16_g128_b1(const unsigned short* x, const uint4* w, const unsigned short* s, unsigned short* o, int N, int K) { w8a16_g128_gemm_impl<1>(x,w,s,o,N,K); }
extern "C" __global__ void w8a16_g128_b2(const unsigned short* x, const uint4* w, const unsigned short* s, unsigned short* o, int N, int K) { w8a16_g128_gemm_impl<2>(x,w,s,o,N,K); }
extern "C" __global__ void w8a16_g128_b3(const unsigned short* x, const uint4* w, const unsigned short* s, unsigned short* o, int N, int K) { w8a16_g128_gemm_impl<3>(x,w,s,o,N,K); }
extern "C" __global__ void w8a16_g128_b4(const unsigned short* x, const uint4* w, const unsigned short* s, unsigned short* o, int N, int K) { w8a16_g128_gemm_impl<4>(x,w,s,o,N,K); }

// =========================================================================
// 13. Zero-LUT Analytical 1.125-bit 256-Unit-Sphere E8 + Fused H128 FWHT
//     Decodes [N, 16] uint8 codes + [N] fp16 scales -> [N, 128] bf16 in ONE launch!
//     Grid: (N, 1, 1), Block: (128, 1, 1)
// =========================================================================
extern "C" __global__ void decode_ngram_e8_1bit_fwht128_bf16(
    const unsigned char* __restrict__ q_u8,
    const unsigned short* __restrict__ d_f16,
    unsigned short* __restrict__ out_bf16,
    int N
) {
    __shared__ float s[128];
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int sub = tid >> 3;
    const int c   = tid & 7;

    const unsigned int code = (unsigned int)q_u8[(size_t)row * 16u + (size_t)sub];
    const float sc = f16_to_f32(d_f16[row]);

    float val = 0.0f;
    if (code < 112u) {
        unsigned int pair = (unsigned int)c_e8_pairs[code >> 2];
        int a = (int)(pair >> 4);
        int b = (int)(pair & 15u);
        if (c == a)      val = (code & 1u) ? -0.7071067811865475f : 0.7071067811865475f;
        else if (c == b) val = (code & 2u) ? -0.7071067811865475f : 0.7071067811865475f;
    } else if (code < 240u) {
        unsigned int m7 = code - 112u;
        unsigned int mask = m7 | ((__popc(m7) & 1u) << 7);
        val = ((mask >> c) & 1u) ? -0.3535533905932738f : 0.3535533905932738f;
    } else {
        int ax = (int)((code - 240u) >> 1);
        if (c == ax) val = (code & 1u) ? -1.0f : 1.0f;
    }
    s[tid] = val * sc;
    __syncthreads();

    #pragma unroll
    for (int step = 1; step < 128; step <<= 1) {
        int partner = tid ^ step;
        float a = s[tid];
        float b = s[partner];
        __syncthreads();
        s[tid] = (tid < partner) ? (a + b) : (b - a);
        __syncthreads();
    }
    out_bf16[(size_t)row * 128u + (size_t)tid] = f32_to_bf16(s[tid] * 0.08838834764831845f);
}
"""


class PhaseMtpKernels:
    _instance = None

    @classmethod
    def get(cls) -> "PhaseMtpKernels":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self.mod = CudaModule(_build_phase_mtp_source(), name="phase_mtp_kernels_v1.cu")
        self.fn_phase_pack = self.mod.get_func("phase_kv_pack_bf16")
        self.fn_kv_scatter_b = self.mod.get_func("kv_scatter_frontier_batched_bf16")
        self.fn_gqa_biphasic = self.mod.get_func("gqa_decode_biphasic_phase_splitk_bf16")
        self.fn_gqa_red5 = self.mod.get_func("gqa_decode_reduce_gate_5s_bf16")
        self.fn_conv_b = self.mod.get_func("causal_conv1d_update_k4_silu_batched")
        self.fn_ple_conv_b = self.mod.get_func("ple_conv1d_update_k4_d3_silu_batched")
        self.fn_dn_b = self.mod.get_func("deltanet_step_norm_batched")
        self.fn_dn_rb = self.mod.get_func("deltanet_rollback_replay")
        self.fn_hc_mix_b = self.mod.get_func("hc_mix_batched_bf16")
        self.fn_hc_inj_b = self.mod.get_func("hc_inject_batched_bf16")
        self.fn_dedup = self.mod.get_func("moe_dedup_experts")
        self.fn_gu_3b = self.mod.get_func("e8_moe_gate_up_3bit_batched", max_dynamic_smem=65536)
        self.fn_gu_2b = self.mod.get_func("e8_moe_gate_up_2bit_batched", max_dynamic_smem=65536)
        self.fn_silu_b = self.mod.get_func("silu_mul_fwht512_batched")
        self.fn_dn_3b = self.mod.get_func("e8_moe_down_reduce_3bit_batched")
        self.fn_dn_2b = self.mod.get_func("e8_moe_down_reduce_2bit_batched")
        self.fn_lm_int4 = self.mod.get_func("int4_lm_head_block_argmax")
        self.fn_argmax_red = self.mod.get_func("argmax_reduce_blocks")
        self.fn_w8 = {
            1: self.mod.get_func("w8a16_g128_b1"),
            2: self.mod.get_func("w8a16_g128_b2"),
            3: self.mod.get_func("w8a16_g128_b3"),
            4: self.mod.get_func("w8a16_g128_b4"),
        }
        self.fn_ng_1bit = self.mod.get_func("decode_ngram_e8_1bit_fwht128_bf16")

        _, abs_table, _, _, _, _ = build_e8s_tables(4096)
        self.abs_table_gpu = torch.from_numpy(abs_table.astype(np.uint8)).to("cuda").contiguous()

        # Reusable static scratch buffers for batched B<=4 decode (zero per-call allocs!)
        self.buf_gqa_o = torch.empty((4, 16, 17, 256), dtype=torch.float32, device="cuda")
        self.buf_gqa_m = torch.empty((4, 16, 17), dtype=torch.float32, device="cuda")
        self.buf_gqa_l = torch.empty((4, 16, 17), dtype=torch.float32, device="cuda")
        self.buf_ue = torch.empty((32,), dtype=torch.int32, device="cuda")
        self.buf_um = torch.empty((32,), dtype=torch.int32, device="cuda")
        self.buf_uw = torch.empty((32, 4), dtype=torch.float32, device="cuda")
        self.buf_nu = torch.empty((1,), dtype=torch.int32, device="cuda")
        self.buf_gu_f32 = torch.empty((32, 4, 1024), dtype=torch.float32, device="cuda")
        self.buf_hrot_f16 = torch.empty((32, 4, 512), dtype=torch.float16, device="cuda")
        self.buf_lm_val = torch.empty((4096,), dtype=torch.float32, device="cuda")
        self.buf_lm_idx = torch.empty((4096,), dtype=torch.int32, device="cuda")

    def phase_kv_pack(
        self,
        k_src: torch.Tensor,      # [1, 2, src_stride, 256] bf16
        v_src: torch.Tensor,
        k_arch_q: torch.Tensor,   # [1, 2, max_arch, 64] uint8
        k_arch_d: torch.Tensor,   # [1, 2, max_arch, 4] float16
        v_arch_q: torch.Tensor,   # [1, 2, max_arch, 32] uint8
        v_arch_d: torch.Tensor,   # [1, 2, max_arch, 2] float16
        src_offset: int,
        dst_offset: int,
        n_tokens: int,
    ):
        if n_tokens <= 0:
            return
        stream = torch.cuda.current_stream().cuda_stream
        self.mod.launch(
            self.fn_phase_pack, (n_tokens, 2, 1), (64, 1, 1), 0, stream,
            (
                ctypes.c_uint64(k_src.data_ptr()),
                ctypes.c_uint64(v_src.data_ptr()),
                ctypes.c_uint64(k_arch_q.data_ptr()),
                ctypes.c_uint64(k_arch_d.data_ptr()),
                ctypes.c_uint64(v_arch_q.data_ptr()),
                ctypes.c_uint64(v_arch_d.data_ptr()),
                ctypes.c_int32(k_src.shape[2]),
                ctypes.c_int32(src_offset),
                ctypes.c_int32(k_arch_q.shape[2]),
                ctypes.c_int32(dst_offset),
            ),
        )

    def kv_scatter_frontier_batched(
        self,
        k_new: torch.Tensor,       # [1, 2, B, 256] contiguous
        v_new: torch.Tensor,
        k_front: torch.Tensor,     # [1, 2, front_cap, 256]
        v_front: torch.Tensor,
        front_base_gpu: torch.Tensor,
        B: int,
    ):
        stream = torch.cuda.current_stream().cuda_stream
        self.mod.launch(
            self.fn_kv_scatter_b, (2, B, 1), (256, 1, 1), 0, stream,
            (
                ctypes.c_uint64(k_new.data_ptr()),
                ctypes.c_uint64(v_new.data_ptr()),
                ctypes.c_uint64(k_front.data_ptr()),
                ctypes.c_uint64(v_front.data_ptr()),
                ctypes.c_uint64(front_base_gpu.data_ptr()),
                ctypes.c_int32(k_front.shape[2]),
                ctypes.c_int32(B),
            ),
        )

    def gqa_decode_biphasic_gated(
        self,
        q_bf16: torch.Tensor,         # [1, 16, B, 256] contiguous
        k_arch_q: torch.Tensor,       # [1, 2, max_arch, 64]
        k_arch_d: torch.Tensor,       # [1, 2, max_arch, 4]
        v_arch_q: torch.Tensor,       # [1, 2, max_arch, 32]
        v_arch_d: torch.Tensor,       # [1, 2, max_arch, 2]
        k_front: torch.Tensor,        # [1, 2, front_cap, 256]
        v_front: torch.Tensor,        # [1, 2, front_cap, 256]
        q_gate_bf16: torch.Tensor,    # [1, B, 16, 512] contiguous
        arch_len_gpu: torch.Tensor,   # [1] int32
        front_base_gpu: torch.Tensor, # [1] int32
        B: int,
        scale: float,
        k_gain: float = 1.0,
    ) -> torch.Tensor:
        out = torch.empty((1, B, 4096), dtype=torch.bfloat16, device=q_bf16.device)
        stream = torch.cuda.current_stream().cuda_stream
        self.mod.launch(
            self.fn_gqa_biphasic, (16, 17, B), (256, 1, 1), 0, stream,
            (
                ctypes.c_uint64(q_bf16.data_ptr()),
                ctypes.c_uint64(k_arch_q.data_ptr()),
                ctypes.c_uint64(k_arch_d.data_ptr()),
                ctypes.c_uint64(v_arch_q.data_ptr()),
                ctypes.c_uint64(v_arch_d.data_ptr()),
                ctypes.c_uint64(k_front.data_ptr()),
                ctypes.c_uint64(v_front.data_ptr()),
                ctypes.c_uint64(arch_len_gpu.data_ptr()),
                ctypes.c_uint64(front_base_gpu.data_ptr()),
                ctypes.c_int32(k_arch_q.shape[2]),
                ctypes.c_int32(k_front.shape[2]),
                ctypes.c_int32(B),
                ctypes.c_float(scale),
                ctypes.c_float(k_gain),
                ctypes.c_uint64(self.buf_gqa_o.data_ptr()),
                ctypes.c_uint64(self.buf_gqa_m.data_ptr()),
                ctypes.c_uint64(self.buf_gqa_l.data_ptr()),
            ),
        )
        self.mod.launch(
            self.fn_gqa_red5, (16, B, 1), (256, 1, 1), 0, stream,
            (
                ctypes.c_uint64(self.buf_gqa_o.data_ptr()),
                ctypes.c_uint64(self.buf_gqa_m.data_ptr()),
                ctypes.c_uint64(self.buf_gqa_l.data_ptr()),
                ctypes.c_uint64(q_gate_bf16.data_ptr()),
                ctypes.c_uint64(out.data_ptr()),
            ),
        )
        return out

    def causal_conv1d_batched(
        self, x_bf16: torch.Tensor, conv_state: torch.Tensor, conv_snaps: torch.Tensor | None, weight: torch.Tensor, B: int
    ) -> torch.Tensor:
        C = weight.shape[0]
        out = torch.empty((1, B, C), dtype=torch.bfloat16, device=x_bf16.device)
        stream = torch.cuda.current_stream().cuda_stream
        sn_ptr = conv_snaps.data_ptr() if conv_snaps is not None else 0
        self.mod.launch(
            self.fn_conv_b, ((C + 255) // 256, 1, 1), (256, 1, 1), 0, stream,
            (
                ctypes.c_uint64(x_bf16.data_ptr()),
                ctypes.c_uint64(conv_state.data_ptr()),
                ctypes.c_uint64(sn_ptr),
                ctypes.c_uint64(weight.data_ptr()),
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_int32(C),
                ctypes.c_int32(B),
            ),
        )
        return out

    def ple_conv1d_batched(
        self, x_bf16: torch.Tensor, state_9: torch.Tensor, state_snaps: torch.Tensor | None, weight_4: torch.Tensor, B: int
    ) -> torch.Tensor:
        C = weight_4.shape[0]
        out = torch.empty((1, B, C), dtype=torch.bfloat16, device=x_bf16.device)
        stream = torch.cuda.current_stream().cuda_stream
        sn_ptr = state_snaps.data_ptr() if state_snaps is not None else 0
        self.mod.launch(
            self.fn_ple_conv_b, ((C + 255) // 256, 1, 1), (256, 1, 1), 0, stream,
            (
                ctypes.c_uint64(x_bf16.data_ptr()),
                ctypes.c_uint64(state_9.data_ptr()),
                ctypes.c_uint64(sn_ptr),
                ctypes.c_uint64(weight_4.data_ptr()),
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_int32(C),
                ctypes.c_int32(B),
            ),
        )
        return out

    def deltanet_step_norm_batched(
        self,
        qkv_bf16: torch.Tensor,
        z_bf16: torch.Tensor,
        a_bf16: torch.Tensor,
        b_bf16: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_w: torch.Tensor,
        S_f32: torch.Tensor,
        S_backup_f32: torch.Tensor | None,
        B: int,
        eps: float = 1e-6,
        use_sigmoid_gate: bool = True,
    ) -> torch.Tensor:
        out = torch.empty((1, B, 4096), dtype=torch.bfloat16, device=qkv_bf16.device)
        stream = torch.cuda.current_stream().cuda_stream
        bkp_ptr = S_backup_f32.data_ptr() if S_backup_f32 is not None else 0
        self.mod.launch(
            self.fn_dn_b, (32, 1, 1), (128, 1, 1), 0, stream,
            (
                ctypes.c_uint64(qkv_bf16.data_ptr()),
                ctypes.c_uint64(z_bf16.data_ptr()),
                ctypes.c_uint64(a_bf16.data_ptr()),
                ctypes.c_uint64(b_bf16.data_ptr()),
                ctypes.c_uint64(A_log.data_ptr()),
                ctypes.c_uint64(dt_bias.data_ptr()),
                ctypes.c_uint64(norm_w.data_ptr()),
                ctypes.c_uint64(S_f32.data_ptr()),
                ctypes.c_uint64(bkp_ptr),
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_float(eps),
                ctypes.c_int32(1 if use_sigmoid_gate else 0),
                ctypes.c_int32(B),
            ),
        )
        return out

    def deltanet_rollback(
        self,
        qkv_bf16: torch.Tensor,
        a_bf16: torch.Tensor,
        b_bf16: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        S_backup_f32: torch.Tensor,
        S_f32: torch.Tensor,
        n_keep: int,
    ):
        stream = torch.cuda.current_stream().cuda_stream
        self.mod.launch(
            self.fn_dn_rb, (32, 1, 1), (128, 1, 1), 0, stream,
            (
                ctypes.c_uint64(qkv_bf16.data_ptr()),
                ctypes.c_uint64(a_bf16.data_ptr()),
                ctypes.c_uint64(b_bf16.data_ptr()),
                ctypes.c_uint64(A_log.data_ptr()),
                ctypes.c_uint64(dt_bias.data_ptr()),
                ctypes.c_uint64(S_backup_f32.data_ptr()),
                ctypes.c_uint64(S_f32.data_ptr()),
                ctypes.c_int32(n_keep),
            ),
        )

    def hc_mix_batched(self, up: torch.Tensor, normed: torch.Tensor, B: int) -> torch.Tensor:
        out = torch.empty((1, B, 2048), dtype=torch.bfloat16, device=up.device)
        stream = torch.cuda.current_stream().cuda_stream
        self.mod.launch(
            self.fn_hc_mix_b, (8, B, 1), (256, 1, 1), 0, stream,
            (ctypes.c_uint64(up.data_ptr()), ctypes.c_uint64(normed.data_ptr()), ctypes.c_uint64(out.data_ptr())),
        )
        return out

    def hc_inject_batched(self, hyper_in: torch.Tensor, block_out: torch.Tensor, inj_raw: torch.Tensor, B: int) -> torch.Tensor:
        out = torch.empty((1, B, 8192), dtype=torch.bfloat16, device=hyper_in.device)
        stream = torch.cuda.current_stream().cuda_stream
        self.mod.launch(
            self.fn_hc_inj_b, (32, B, 1), (256, 1, 1), 0, stream,
            (
                ctypes.c_uint64(hyper_in.data_ptr()),
                ctypes.c_uint64(block_out.data_ptr()),
                ctypes.c_uint64(inj_raw.data_ptr()),
                ctypes.c_uint64(out.data_ptr()),
            ),
        )
        return out

    def moe_forward_batched_nosync(
        self,
        x_rot_bf16: torch.Tensor,      # [B, 2048]
        cb2_f16: torch.Tensor,
        slab_gu_c1: torch.Tensor,
        slab_gu_sc: torch.Tensor,
        slab_gu_c2: torch.Tensor | None,
        slab_dn_c1: torch.Tensor,
        slab_dn_sc: torch.Tensor,
        slab_dn_c2: torch.Tensor | None,
        cpu_gu_c1_dptr: int,
        cpu_gu_sc_dptr: int,
        cpu_gu_c2_dptr: int,
        cpu_dn_c1_dptr: int,
        cpu_dn_sc_dptr: int,
        cpu_dn_c2_dptr: int,
        top_k_idx_gpu: torch.Tensor,   # [B, 8] int64
        top_k_w_gpu: torch.Tensor,     # [B, 8] bf16
        slot_table_L_gpu: torch.Tensor,
        trace_L_gpu: torch.Tensor | None,  # [32] int32
        gu_gamma: float,
        dn_gamma: float,
        use_3bit: bool,
        B: int,
    ) -> torch.Tensor:
        stream = torch.cuda.current_stream().cuda_stream
        gu_c2_ptr = slab_gu_c2.data_ptr() if (use_3bit and slab_gu_c2 is not None) else 0
        dn_c2_ptr = slab_dn_c2.data_ptr() if (use_3bit and slab_dn_c2 is not None) else 0
        trace_ptr = trace_L_gpu.data_ptr() if trace_L_gpu is not None else 0

        # 1. Deduplicate up to B*8 experts on GPU (~0.003 ms)
        self.mod.launch(
            self.fn_dedup, (1, 1, 1), (1, 1, 1), 0, stream,
            (
                ctypes.c_uint64(top_k_idx_gpu.data_ptr()),
                ctypes.c_uint64(top_k_w_gpu.data_ptr()),
                ctypes.c_uint64(self.buf_ue.data_ptr()),
                ctypes.c_uint64(self.buf_um.data_ptr()),
                ctypes.c_uint64(self.buf_uw.data_ptr()),
                ctypes.c_uint64(self.buf_nu.data_ptr()),
                ctypes.c_uint64(trace_ptr),
                ctypes.c_int32(B),
            ),
        )
        # 2. Unique-expert batched gate_up (53248 B dynamic SMEM for B<=4!)
        smem_bytes = 36864 + B * 4096
        self.mod.launch(
            self.fn_gu_3b if use_3bit else self.fn_gu_2b, (16, 32, 1), (256, 1, 1), smem_bytes, stream,
            (
                ctypes.c_uint64(x_rot_bf16.data_ptr()),
                ctypes.c_uint64(self.abs_table_gpu.data_ptr()),
                ctypes.c_uint64(cb2_f16.data_ptr()),
                ctypes.c_uint64(slab_gu_c1.data_ptr()),
                ctypes.c_uint64(slab_gu_sc.data_ptr()),
                ctypes.c_uint64(gu_c2_ptr),
                ctypes.c_uint64(cpu_gu_c1_dptr),
                ctypes.c_uint64(cpu_gu_sc_dptr),
                ctypes.c_uint64(cpu_gu_c2_dptr),
                ctypes.c_uint64(self.buf_ue.data_ptr()),
                ctypes.c_uint64(self.buf_um.data_ptr()),
                ctypes.c_uint64(slot_table_L_gpu.data_ptr()),
                ctypes.c_float(gu_gamma),
                ctypes.c_int32(B),
                ctypes.c_uint64(self.buf_gu_f32.data_ptr()),
            ),
        )
        # 3. Batched SiLU * up + FWHT-512
        self.mod.launch(
            self.fn_silu_b, (32, B, 1), (256, 1, 1), 0, stream,
            (
                ctypes.c_uint64(self.buf_gu_f32.data_ptr()),
                ctypes.c_uint64(self.buf_um.data_ptr()),
                ctypes.c_uint64(self.buf_hrot_f16.data_ptr()),
            ),
        )
        # 4. Unique-expert batched down_reduce
        out = torch.empty((B, 2048), dtype=torch.bfloat16, device=x_rot_bf16.device)
        self.mod.launch(
            self.fn_dn_3b if use_3bit else self.fn_dn_2b, (64, 1, 1), (256, 1, 1), 0, stream,
            (
                ctypes.c_uint64(self.buf_hrot_f16.data_ptr()),
                ctypes.c_uint64(self.abs_table_gpu.data_ptr()),
                ctypes.c_uint64(cb2_f16.data_ptr()),
                ctypes.c_uint64(slab_dn_c1.data_ptr()),
                ctypes.c_uint64(slab_dn_sc.data_ptr()),
                ctypes.c_uint64(dn_c2_ptr),
                ctypes.c_uint64(cpu_dn_c1_dptr),
                ctypes.c_uint64(cpu_dn_sc_dptr),
                ctypes.c_uint64(cpu_dn_c2_dptr),
                ctypes.c_uint64(self.buf_ue.data_ptr()),
                ctypes.c_uint64(self.buf_um.data_ptr()),
                ctypes.c_uint64(self.buf_uw.data_ptr()),
                ctypes.c_uint64(self.buf_nu.data_ptr()),
                ctypes.c_uint64(slot_table_L_gpu.data_ptr()),
                ctypes.c_float(dn_gamma),
                ctypes.c_int32(B),
                ctypes.c_uint64(out.data_ptr()),
            ),
        )
        return out

    @staticmethod
    @torch.no_grad()
    def quantize_lm_head_int4(weight_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize [V, 2048] bf16 lm_head into group-64 symmetric INT4 (~270 MB) in ~0.1s!"""
        V, K = weight_bf16.shape
        assert K == 2048
        q_out = torch.empty((V, K // 2), dtype=torch.uint8, device=weight_bf16.device)
        sc_out = torch.empty((V, K // 64), dtype=torch.float16, device=weight_bf16.device)
        for st in range(0, V, 16384):
            en = min(st + 16384, V)
            w = weight_bf16[st:en].float().view(-1, 32, 64)
            amax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            sc = (amax / 7.0).to(torch.float16)
            q = torch.round(w / sc.float()).clamp(-7, 7).to(torch.int32) + 8  # [1..15]
            q = q.view(-1, 1024, 2)
            q_out[st:en] = (q[..., 0] | (q[..., 1] << 4)).to(torch.uint8)
            sc_out[st:en] = sc.squeeze(-1)
        return q_out.contiguous(), sc_out.contiguous()

    def int4_lm_head_argmax(
        self, x_bf16: torch.Tensor, w_q4: torch.Tensor, w_sc: torch.Tensor, out_tok: torch.Tensor
    ):
        V = w_q4.shape[0]
        n_blk = (V + 63) // 64
        stream = torch.cuda.current_stream().cuda_stream
        self.mod.launch(
            self.fn_lm_int4, (n_blk, 1, 1), (256, 1, 1), 0, stream,
            (
                ctypes.c_uint64(x_bf16.data_ptr()),
                ctypes.c_uint64(w_q4.data_ptr()),
                ctypes.c_uint64(w_sc.data_ptr()),
                ctypes.c_int32(V),
                ctypes.c_uint64(self.buf_lm_val.data_ptr()),
                ctypes.c_uint64(self.buf_lm_idx.data_ptr()),
            ),
        )
        self.mod.launch(
            self.fn_argmax_red, (1, 1, 1), (256, 1, 1), 0, stream,
            (
                ctypes.c_uint64(self.buf_lm_val.data_ptr()),
                ctypes.c_uint64(self.buf_lm_idx.data_ptr()),
                ctypes.c_int32(n_blk),
                ctypes.c_uint64(out_tok.data_ptr()),
            ),
        )

    @staticmethod
    @torch.no_grad()
    def quantize_w8_g128(weight_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize [N, K] bf16 matrix (K % 128 == 0) to group-128 symmetric INT8 (~2x less VRAM, rel_err ~0.003!)."""
        N, K = weight_bf16.shape
        assert K % 128 == 0, f"K={K} not divisible by 128"
        q_out = torch.empty((N, K), dtype=torch.int8, device=weight_bf16.device)
        sc_out = torch.empty((N, K // 128), dtype=torch.float16, device=weight_bf16.device)
        for st in range(0, N, 16384):
            en = min(st + 16384, N)
            w = weight_bf16[st:en].float().view(-1, K // 128, 128)
            amax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            sc = (amax / 127.0).to(torch.float16)
            q = torch.round(w / sc.float()).clamp(-127, 127).to(torch.int8)
            q_out[st:en] = q.view(-1, K)
            sc_out[st:en] = sc.squeeze(-1)
        return q_out.contiguous(), sc_out.contiguous()

    def w8a16_linear(self, x_bf16: torch.Tensor, w_i8: torch.Tensor, w_sc: torch.Tensor) -> torch.Tensor:
        """Fast W8A16 GEMM for B in 1..4 (CUDA kernel) or prefill B > 4 (on-the-fly chunked dequant + cuBLAS)."""
        orig_shape = x_bf16.shape
        K = orig_shape[-1]
        N = w_i8.shape[0]
        x2d = x_bf16.reshape(-1, K).contiguous()
        B = x2d.shape[0]
        if 1 <= B <= 4 and (K % 256 == 0):
            out = torch.empty((B, N), dtype=torch.bfloat16, device=x_bf16.device)
            stream = torch.cuda.current_stream().cuda_stream
            self.mod.launch(
                self.fn_w8[B], ((N + 7) // 8, 1, 1), (256, 1, 1), 0, stream,
                (
                    ctypes.c_uint64(x2d.data_ptr()),
                    ctypes.c_uint64(w_i8.data_ptr()),
                    ctypes.c_uint64(w_sc.data_ptr()),
                    ctypes.c_uint64(out.data_ptr()),
                    ctypes.c_int32(N),
                    ctypes.c_int32(K),
                ),
            )
            return out.view(*orig_shape[:-1], N)
        # Prefill fallback (seq_len > 4): dequantize in chunks so VRAM overhead stays tiny!
        if N <= 32768:
            w_bf = (w_i8.view(N, K // 128, 128).to(torch.bfloat16) * w_sc.to(torch.bfloat16).unsqueeze(-1)).view(N, K)
            return torch.nn.functional.linear(x2d, w_bf).view(*orig_shape[:-1], N)
        chunks = []
        for st in range(0, N, 32768):
            en = min(st + 32768, N)
            w_bf = (w_i8[st:en].view(en - st, K // 128, 128).to(torch.bfloat16) * w_sc[st:en].to(torch.bfloat16).unsqueeze(-1)).view(en - st, K)
            chunks.append(torch.nn.functional.linear(x2d, w_bf))
        return torch.cat(chunks, dim=-1).view(*orig_shape[:-1], N)

    def decode_ngram_1bit_fwht128(self, q_u8: torch.Tensor, d_f16: torch.Tensor) -> torch.Tensor:
        """Fused 1-launch analytical 256-unit E8 decode + H128 FWHT: [..., 16] u8 + [...] f16 -> [..., 128] bf16."""
        prefix = q_u8.shape[:-1]
        N = q_u8.numel() // 16
        q_flat = q_u8.reshape(N, 16).contiguous()
        d_flat = d_f16.reshape(N).contiguous()
        out = torch.empty((N, 128), dtype=torch.bfloat16, device=q_u8.device)
        stream = torch.cuda.current_stream().cuda_stream
        self.mod.launch(
            self.fn_ng_1bit, (N, 1, 1), (128, 1, 1), 0, stream,
            (
                ctypes.c_uint64(q_flat.data_ptr()),
                ctypes.c_uint64(d_flat.data_ptr()),
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_int32(N),
            ),
        )
        return out.view(*prefix, 128)
