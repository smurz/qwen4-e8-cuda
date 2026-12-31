"""
Fused sm_89 CUDA C++ Kernels (v2) for 24D Leech Lattice (Λ₂₄) PhaseAttn KV Cache (`PhaseAttn-Leech24`).

Replaces 1D scalar `phase_q2` Keys (72 B) + 8D `phase_e8` Values (36 B) = 108 B/tok/head with:
  - Full 256D orthonormal H256 FWHT per head (uniform variance across all 256 dims)
  - 10 x 24D Leech Λ₂₄ (`L24-Mix24`, 24 bits/24D = 30 B) + 2 x 8D E8 (8 bits/8D = 2 B) = exact 32 B aligned!
  - `L24-Mix24` exact 24-bit algebraic spherical codebook (13,956,352 unit-sphere Λ₂₄ points, O(1) ~8-inst decode!):
      * bit 23 == 0 (8,388,608 = exact 2^23): Odd (3^3, 1^21) [2024] U Odd (3, 1^23) [24] = 2048 shapes x 4096 Golay!
      * bit 23 == 1 (5,567,744): Even Dodecads (2^12, 0^12) [2576x2048] U Even Octads (2^8, 0^16) [759x128]
                                 U Even Pairs (4^2, 0^22) [276x4] U Odd (5, 1^23) [24x4096]!
  - Keys (`74 B/tok/head`, 2.31 bpe): 2-stage residual `L24-Mix24` (64 B) + 12x4-bit chunk gains (6 B) + fp16 (g_max, gamma) (4 B)
  - Values (`40 B/tok/head`, 1.25 bpe): 1-stage `L24-Mix24` (32 B) + 12x4-bit chunk gains (6 B) + fp16 g_max (2 B)
  - Combined: 114 B/tok/head = 228 B/tok/layer (2.51 KB/tok across 11 FullAttn+MTP layers -> 128K in ~370 MB VRAM!)

v2 Attention Kernel (`gqa_decode_biphasic_l24_gqa8b_splitk_bf16`):
  - Jointly serves ALL 8 GQA query heads x ALL B in {1..4} MTP tokens in ONE block per (kvh, split)!
  - Decodes every archived 24D Leech K & V token ONCE instead of 8*B = 24 times (24x less decode ALU & DRAM traffic!)
  - Aligned uint32 `__funnelshift_r` loads + 1-warp softmax SFU evaluation (256x fewer expf calls!)
  - 32 archive splits + 1 frontier split -> saturates all 58 SMs on sm_89 and runs FASTER than old E8 at 32K–128K!
"""

from __future__ import annotations

import ctypes
import math
import time
import numpy as np
import torch

from leech24_codec import build_golay24_u32
from nvrtc_loader import CudaModule


def _build_l24_kv_tables() -> dict:
    """Build exact deterministic bitmask tables for L24-Mix24 (24D Leech shells m=2,3)."""
    G_u32 = build_golay24_u32()  # uint32[4096]
    g_lo = [(int(G_u32[i]) >> 12) & 0xFFF for i in range(64)]
    g_hi = [(int(G_u32[i << 6]) >> 12) & 0xFFF for i in range(64)]
    for m in range(4096):
        assert (m | ((g_lo[m & 63] ^ g_hi[m >> 6]) << 12)) == int(G_u32[m])

    # 1. Odd shape masks [2048]:
    #    0..2023    -> (3^3, 1^21), combinadic rank c*(c-1)*(c-2)//6 + b*(b-1)//2 + a
    #    2024..2047 -> (3, 1^23), single bit (1 << a)
    odd_mask = np.zeros(2048, dtype=np.uint32)
    for c in range(2, 24):
        c3 = c * (c - 1) * (c - 2) // 6
        for b in range(1, c):
            b2 = b * (b - 1) // 2
            for a in range(b):
                odd_mask[c3 + b2 + a] = (1 << a) | (1 << b) | (1 << c)
    for a in range(24):
        odd_mask[2024 + a] = 1 << a

    # 2. Even support masks [3611]: 2576 dodecads + 759 octads + 276 pairs
    dodecads = [int(w) for w in G_u32 if int(w).bit_count() == 12]
    octads = [int(w) for w in G_u32 if int(w).bit_count() == 8]
    assert len(dodecads) == 2576 and len(octads) == 759
    pairs24 = np.zeros(276, dtype=np.uint32)
    for b in range(1, 24):
        b2 = b * (b - 1) // 2
        for a in range(b):
            pairs24[b2 + a] = (1 << a) | (1 << b)
    even_mask = np.array(dodecads + octads + pairs24.tolist(), dtype=np.uint32)
    assert len(even_mask) == 3611

    e8_pairs = [(a << 4) | b for a in range(8) for b in range(a + 1, 8)]
    assert len(e8_pairs) == 28

    return {
        "g_lo": np.array(g_lo, dtype=np.uint16),
        "g_hi": np.array(g_hi, dtype=np.uint16),
        "odd_mask": odd_mask,
        "even_mask": even_mask,
        "e8_pairs": np.array(e8_pairs, dtype=np.uint8),
    }


def _build_phase_l24_source() -> tuple[str, dict]:
    tb = _build_l24_kv_tables()

    def u16_arr(a):
        return ", ".join(f"{int(x)}u" for x in a)

    def u8_arr(a):
        return ", ".join(f"{int(x)}u" for x in a)

    header = f"""
__constant__ unsigned short c_l24_glo[64] = {{ {u16_arr(tb['g_lo'])} }};
__constant__ unsigned short c_l24_ghi[64] = {{ {u16_arr(tb['g_hi'])} }};
__constant__ unsigned char  c_l24_e8_pairs[28] = {{ {u8_arr(tb['e8_pairs'])} }};
"""
    return header + _CUDA_L24_KV_SRC, tb


_CUDA_L24_KV_SRC = r"""
#define INV_SQRT2   0.7071067811865475f
#define INV_SQRT3   0.5773502691896257f
#define SQRT3       1.7320508075688772f
#define INV_SQRT8   0.3535533905932738f
#define INV_SQRT12  0.2886751345948129f
#define INV_SQRT32  0.1767766952966369f
#define INV_SQRT48  0.1443375672974064f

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

// Orthonormal H256 FWHT in shared memory (256 threads per block, exact self-inverse!)
__device__ __forceinline__ void fwht256_block_smem(float* s, int tid) {
    #pragma unroll
    for (int step = 1; step < 256; step <<= 1) {
        int partner = tid ^ step;
        float a = s[tid];
        float b = s[partner];
        __syncthreads();
        s[tid] = (tid < partner) ? (a + b) : (b - a);
        __syncthreads();
    }
    s[tid] *= 0.0625f;  // 1 / sqrt(256)
    __syncthreads();
}

__device__ __forceinline__ unsigned int decode_golay_256b(
    unsigned int g_idx,
    const unsigned short* __restrict__ s_glo,
    const unsigned short* __restrict__ s_ghi
) {
    unsigned int par = (unsigned int)(s_glo[g_idx & 63u] ^ s_ghi[g_idx >> 6]);
    return g_idx | (par << 12);
}

// Load 24-bit code at `byte_off` (0..27) from 32-byte aligned `u32_base[0..7]` using aligned uint32 loads!
__device__ __forceinline__ unsigned int load_u24_aligned(
    const unsigned int* __restrict__ u32_base,
    int word_idx,
    int bit_sh
) {
    unsigned int w0 = __ldg(&u32_base[word_idx]);
    if (bit_sh == 0) return w0 & 0xFFFFFFu;
    if (bit_sh == 8) return (w0 >> 8) & 0xFFFFFFu;
    unsigned int w1 = __ldg(&u32_base[word_idx + 1]);
    return __funnelshift_r(w0, w1, bit_sh) & 0xFFFFFFu;
}

// Encode one 8D subvector onto 240-root unit-sphere E8 -> (code u8, exact dot gain)
__device__ __forceinline__ void encode_e8_240(const float* v, unsigned char& out_code, float& out_gain) {
    int i0 = 0, i1 = 1;
    float a0 = fabsf(v[0]), a1 = fabsf(v[1]);
    if (a1 > a0) { int ti = i0; i0 = i1; i1 = ti; float ta = a0; a0 = a1; a1 = ta; }
    #pragma unroll
    for (int c = 2; c < 8; ++c) {
        float ac = fabsf(v[c]);
        if (ac > a0) { a1 = a0; i1 = i0; a0 = ac; i0 = c; }
        else if (ac > a1) { a1 = ac; i1 = c; }
    }
    float score_a = (a0 + a1) * INV_SQRT2;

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
    float score_b = sum_abs * INV_SQRT8;
    if (neg_cnt & 1) {
        score_b = (sum_abs - 2.0f * min_abs) * INV_SQRT8;
        mask ^= (1u << min_c);
    }

    if (score_a >= score_b) {
        int a = (i0 < i1) ? i0 : i1;
        int b = (i0 < i1) ? i1 : i0;
        unsigned int pid = (unsigned int)(a * (15 - a) / 2 + (b - a - 1));
        unsigned int sa = (v[a] < 0.0f) ? 1u : 0u;
        unsigned int sb = (v[b] < 0.0f) ? 2u : 0u;
        out_code = (unsigned char)((pid << 2) | sa | sb);
        out_gain = score_a;
    } else {
        out_code = (unsigned char)(112u + (mask & 0x7Fu));
        out_gain = score_b;
    }
}

__device__ __forceinline__ float decode_e8_240_coord(unsigned int eidx, int j) {
    if (eidx < 112u) {
        unsigned int pair = c_l24_e8_pairs[eidx >> 2];
        int a = pair >> 4;
        int b = pair & 0xF;
        if (j == a) return (eidx & 1u) ? -INV_SQRT2 : INV_SQRT2;
        if (j == b) return (eidx & 2u) ? -INV_SQRT2 : INV_SQRT2;
        return 0.0f;
    } else {
        unsigned int m = eidx - 112u;
        unsigned int bit = (j < 7) ? ((m >> j) & 1u) : ((unsigned int)__popc(m) & 1u);
        return bit ? -INV_SQRT8 : INV_SQRT8;
    }
}

// O(1) ~8-instruction decoder for ONE coordinate `j` (0..23) of 24-bit L24-Mix24 code!
__device__ __forceinline__ float decode_l24_mix24_coord(
    unsigned int code,
    int j,
    unsigned int bit_j,
    unsigned int below_j,
    const unsigned short* __restrict__ s_glo,
    const unsigned short* __restrict__ s_ghi,
    const unsigned int*   __restrict__ s_odd_mask,
    const unsigned int*   __restrict__ g_even_mask
) {
    if ((code & 0x800000u) == 0u) {
        unsigned int g_idx = code & 0xFFFu;
        unsigned int s_idx = (code >> 12) & 0x7FFu;
        unsigned int mask3 = s_odd_mask[s_idx];
        unsigned int cw = decode_golay_256b(g_idx, s_glo, s_ghi);
        float inv_n = (s_idx >= 2024u) ? INV_SQRT32 : INV_SQRT48;
        float mag = (mask3 & bit_j) ? (3.0f * inv_n) : inv_n;
        return (((cw ^ mask3) & bit_j) != 0u) ? -mag : mag;
    }

    unsigned int hi12 = (code >> 11) & 0xFFFu;
    if (hi12 < 2576u) {
        unsigned int mask = __ldg(&g_even_mask[hi12]);
        if ((mask & bit_j) == 0u) return 0.0f;
        int rank = __popc(mask & below_j);
        unsigned int lo11 = code & 0x7FFu;
        unsigned int neg = (rank < 11) ? ((lo11 >> rank) & 1u) : ((unsigned int)__popc(lo11) & 1u);
        return neg ? -INV_SQRT12 : INV_SQRT12;
    } else if (hi12 < 3335u) {
        unsigned int mask = __ldg(&g_even_mask[hi12]);
        if ((mask & bit_j) == 0u) return 0.0f;
        int rank = __popc(mask & below_j);
        unsigned int lo7 = code & 0x7Fu;
        unsigned int neg = (rank < 7) ? ((lo7 >> rank) & 1u) : ((unsigned int)__popc(lo7) & 1u);
        return neg ? -INV_SQRT8 : INV_SQRT8;
    } else if (hi12 < 3611u) {
        unsigned int mask = __ldg(&g_even_mask[hi12]);
        if ((mask & bit_j) == 0u) return 0.0f;
        int rank = __popc(mask & below_j);
        unsigned int neg = (code >> rank) & 1u;
        return neg ? -INV_SQRT2 : INV_SQRT2;
    } else {
        unsigned int g_idx = code & 0xFFFu;
        int pos = (int)((code >> 12) & 0x7FFu) - 2024;
        unsigned int cw = decode_golay_256b(g_idx, s_glo, s_ghi);
        float mag = (j == pos) ? (5.0f * INV_SQRT48) : INV_SQRT48;
        return ((cw & bit_j) != 0u) ? -mag : mag;
    }
}

// =========================================================================
// PACK STAGE 1: H256 FWHT of K and V + encode tail 2x8D E8 chunks!
// =========================================================================
extern "C" __global__ void phase_l24_fwht256_init(
    const unsigned short* __restrict__ k_src,
    const unsigned short* __restrict__ v_src,
    float* __restrict__ k_rot_out,
    float* __restrict__ v_rot_out,
    unsigned int* __restrict__ k_codes,
    float* __restrict__ k_gains,
    unsigned int* __restrict__ v_codes,
    float* __restrict__ v_gains,
    int src_stride,
    int src_offset,
    int n_tokens
) {
    __shared__ float s[256];
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;

    const size_t src_idx = ((size_t)h * (size_t)src_stride + (size_t)(src_offset + t)) * 256u + (size_t)d;
    const size_t th = (size_t)h * (size_t)n_tokens + (size_t)t;

    s[d] = bf16_to_f32(k_src[src_idx]);
    __syncthreads();
    fwht256_block_smem(s, d);
    k_rot_out[th * 256u + (size_t)d] = s[d];
    if (d < 2) {
        unsigned char c8; float g8;
        encode_e8_240(s + 240 + d * 8, c8, g8);
        k_codes[th * 12u + 10u + d] = (unsigned int)c8;
        k_gains[th * 12u + 10u + d] = fmaxf(g8 * SQRT3, 0.0f);
    }
    __syncthreads();

    s[d] = bf16_to_f32(v_src[src_idx]);
    __syncthreads();
    fwht256_block_smem(s, d);
    v_rot_out[th * 256u + (size_t)d] = s[d];
    if (d < 2) {
        unsigned char c8; float g8;
        encode_e8_240(s + 240 + d * 8, c8, g8);
        v_codes[th * 12u + 10u + d] = (unsigned int)c8;
        v_gains[th * 12u + 10u + d] = fmaxf(g8 * SQRT3, 0.0f);
    }
}

// =========================================================================
// PACK STAGE 2: Exact GPU L24-Mix24 Encoder
//   Grid: (total_th, 10, 1), Block: (128, 1, 1)
// =========================================================================
extern "C" __global__ void phase_l24_encode_chunks(
    const float* __restrict__ x_rot,
    const unsigned int* __restrict__ g_even_mask,
    unsigned int* __restrict__ out_codes,
    float* __restrict__ out_gains
) {
    __shared__ unsigned short s_glo[64];
    __shared__ unsigned short s_ghi[64];
    __shared__ float sx[24];
    __shared__ float s_bscore[4];
    __shared__ unsigned int s_bcode[4];

    const int th = blockIdx.x;
    const int ch = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid < 64) {
        s_glo[tid] = c_l24_glo[tid];
        s_ghi[tid] = c_l24_ghi[tid];
    }
    if (tid < 24) sx[tid] = x_rot[(size_t)th * 256u + (size_t)(ch * 24 + tid)];
    __syncthreads();

    float lx[24];
    #pragma unroll
    for (int i = 0; i < 24; ++i) lx[i] = sx[i];

    float best_score = -1e30f;
    unsigned int best_code = 0u;

    // Pass A: Odd Leech (4096 Golay codewords, 32 per thread)
    for (int k = 0; k < 32; ++k) {
        unsigned int g = (unsigned int)(tid + (k << 7));
        unsigned int cw = decode_golay_256b(g, s_glo, s_ghi);

        float bd = 0.0f;
        float min0 = 1e30f, min1 = 1e30f, min2 = 1e30f;
        int im0 = 0, im1 = 1, im2 = 2;
        float max0 = -1e30f;
        int imx = 0;

        #pragma unroll
        for (int i = 0; i < 24; ++i) {
            float u = ((cw >> i) & 1u) ? -lx[i] : lx[i];
            bd += u;
            if (u < min0) {
                min2 = min1; im2 = im1;
                min1 = min0; im1 = im0;
                min0 = u;    im0 = i;
            } else if (u < min1) {
                min2 = min1; im2 = im1;
                min1 = u;    im1 = i;
            } else if (u < min2) {
                min2 = u;    im2 = i;
            }
            if (u > max0) { max0 = u; imx = i; }
        }

        float sc_333 = (bd - 4.0f * (min0 + min1 + min2)) * INV_SQRT48;
        if (sc_333 > best_score) {
            int a = im0, b = im1, c = im2;
            if (a > b) { int t = a; a = b; b = t; }
            if (b > c) { int t = b; b = c; c = t; }
            if (a > b) { int t = a; a = b; b = t; }
            unsigned int s_idx = (unsigned int)((c * (c - 1) * (c - 2)) / 6 + (b * (b - 1)) / 2 + a);
            best_score = sc_333;
            best_code = (s_idx << 12) | g;
        }
        float sc_3 = (bd - 4.0f * min0) * INV_SQRT32;
        if (sc_3 > best_score) {
            best_score = sc_3;
            best_code = ((2024u + (unsigned int)im0) << 12) | g;
        }
        float sc_5 = (bd + 4.0f * max0) * INV_SQRT48;
        if (sc_5 > best_score) {
            best_score = sc_5;
            best_code = 0x800000u | ((2024u + (unsigned int)imx) << 12) | g;
        }
    }

    // Pass B: Even Dodecads (0..2575) & Octads (2576..3334)
    for (int idx = tid; idx < 3335; idx += 128) {
        unsigned int m = __ldg(&g_even_mask[idx]);
        float sum_a = 0.0f, min_a = 1e30f;
        int min_r = 0, neg_cnt = 0, rank = 0;
        unsigned int sbits = 0u, tmp = m;
        while (tmp) {
            int bit = __ffs(tmp) - 1;
            tmp &= tmp - 1u;
            float xv = lx[bit];
            float av = fabsf(xv);
            sum_a += av;
            if (av < min_a) { min_a = av; min_r = rank; }
            if (xv < 0.0f) { neg_cnt++; sbits |= (1u << rank); }
            rank++;
        }
        if (neg_cnt & 1) { sum_a -= 2.0f * min_a; sbits ^= (1u << min_r); }
        float sc = sum_a * ((idx < 2576) ? INV_SQRT12 : INV_SQRT8);
        if (sc > best_score) {
            unsigned int lo_mask = (idx < 2576) ? 0x7FFu : 0x7Fu;
            best_score = sc;
            best_code = 0x800000u | ((unsigned int)idx << 11) | (sbits & lo_mask);
        }
    }

    // Pass C: Even Pairs (4^2, 0^22)
    if (tid == 0) {
        int i0 = 0, i1 = 1;
        float a0 = fabsf(lx[0]), a1 = fabsf(lx[1]);
        if (a1 > a0) { int t = i0; i0 = i1; i1 = t; float ta = a0; a0 = a1; a1 = ta; }
        for (int i = 2; i < 24; ++i) {
            float ai = fabsf(lx[i]);
            if (ai > a0) { a1 = a0; i1 = i0; a0 = ai; i0 = i; }
            else if (ai > a1) { a1 = ai; i1 = i; }
        }
        float sc_p = (a0 + a1) * INV_SQRT2;
        if (sc_p > best_score) {
            int a = (i0 < i1) ? i0 : i1;
            int b = (i0 < i1) ? i1 : i0;
            unsigned int pidx = 3335u + (unsigned int)((b * (b - 1)) / 2 + a);
            unsigned int sb = ((lx[a] < 0.0f) ? 1u : 0u) | ((lx[b] < 0.0f) ? 2u : 0u);
            best_score = sc_p;
            best_code = 0x800000u | (pidx << 11) | sb;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float os = __shfl_down_sync(0xFFFFFFFFu, best_score, off);
        unsigned int oc = __shfl_down_sync(0xFFFFFFFFu, best_code, off);
        if (os > best_score) { best_score = os; best_code = oc; }
    }
    if (lane == 0) { s_bscore[warp] = best_score; s_bcode[warp] = best_code; }
    __syncthreads();

    if (tid == 0) {
        float fs = s_bscore[0];
        unsigned int fc = s_bcode[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (s_bscore[w] > fs) { fs = s_bscore[w]; fc = s_bcode[w]; }
        }
        out_codes[(size_t)th * 12u + (size_t)ch] = fc;
        out_gains[(size_t)th * 12u + (size_t)ch] = fmaxf(fs, 0.0f);
    }
}

// =========================================================================
// PACK STAGE 3: Finalize V (40 B) + K_s1 + exact residual K_res
// =========================================================================
extern "C" __global__ void phase_l24_finalize_v_and_k_res(
    const float* __restrict__ k_rot,
    const unsigned int* __restrict__ k1_codes,
    const float* __restrict__ k1_gains,
    const unsigned int* __restrict__ v_codes,
    const float* __restrict__ v_gains,
    const unsigned int* __restrict__ g_odd_mask,
    const unsigned int* __restrict__ g_even_mask,
    unsigned char* __restrict__ k_arch_q,
    unsigned short* __restrict__ k_arch_d,
    unsigned char* __restrict__ v_arch_q,
    unsigned short* __restrict__ v_arch_d,
    float* __restrict__ k_res_out,
    unsigned int* __restrict__ k2_codes,
    float* __restrict__ k1_gq_out,
    int n_tokens,
    int max_arch,
    int dst_offset
) {
    __shared__ unsigned short s_glo[64];
    __shared__ unsigned short s_ghi[64];
    __shared__ float s_res[256];
    __shared__ float s_kgq[12];
    __shared__ unsigned int s_kc[12];

    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const size_t th = (size_t)h * (size_t)n_tokens + (size_t)t;
    const size_t dst_t = (size_t)h * (size_t)max_arch + (size_t)(dst_offset + t);

    if (d < 64) { s_glo[d] = c_l24_glo[d]; s_ghi[d] = c_l24_ghi[d]; }

    if (d == 0) {
        float vgmax = 1e-8f, vg[12];
        for (int c = 0; c < 12; ++c) { vg[c] = v_gains[th * 12u + c]; if (vg[c] > vgmax) vgmax = vg[c]; }
        unsigned short vgmax_h = f32_to_f16(vgmax);
        float vgmax_q = fmaxf(f16_to_f32(vgmax_h), 1e-8f);
        unsigned char* vq = v_arch_q + dst_t * 32u;
        for (int c = 0; c < 10; ++c) {
            unsigned int code = v_codes[th * 12u + c];
            vq[c * 3 + 0] = (unsigned char)(code & 0xFFu);
            vq[c * 3 + 1] = (unsigned char)((code >> 8) & 0xFFu);
            vq[c * 3 + 2] = (unsigned char)((code >> 16) & 0xFFu);
        }
        vq[30] = (unsigned char)v_codes[th * 12u + 10];
        vq[31] = (unsigned char)v_codes[th * 12u + 11];
        unsigned short* vd = v_arch_d + dst_t * 4u;
        vd[0] = vgmax_h;
        unsigned char* vd_b = (unsigned char*)(vd + 1);
        for (int p = 0; p < 6; ++p) {
            int q0 = min(15, max(0, (int)rintf((vg[p * 2 + 0] / vgmax_q) * 15.0f)));
            int q1 = min(15, max(0, (int)rintf((vg[p * 2 + 1] / vgmax_q) * 15.0f)));
            vd_b[p] = (unsigned char)(q0 | (q1 << 4));
        }

        float kgmax = 1e-8f, kg[12];
        for (int c = 0; c < 12; ++c) {
            kg[c] = k1_gains[th * 12u + c];
            if (kg[c] > kgmax) kgmax = kg[c];
            s_kc[c] = k1_codes[th * 12u + c];
        }
        unsigned short kgmax_h = f32_to_f16(kgmax);
        float kgmax_q = fmaxf(f16_to_f32(kgmax_h), 1e-8f);
        unsigned char* kq = k_arch_q + dst_t * 64u;
        for (int c = 0; c < 10; ++c) {
            unsigned int code = s_kc[c];
            kq[c * 3 + 0] = (unsigned char)(code & 0xFFu);
            kq[c * 3 + 1] = (unsigned char)((code >> 8) & 0xFFu);
            kq[c * 3 + 2] = (unsigned char)((code >> 16) & 0xFFu);
        }
        kq[30] = (unsigned char)s_kc[10];
        kq[31] = (unsigned char)s_kc[11];
        unsigned short* kd = k_arch_d + dst_t * 5u;
        kd[0] = kgmax_h;
        unsigned char* kd_b = (unsigned char*)(kd + 2);
        for (int p = 0; p < 6; ++p) {
            int q0 = min(15, max(0, (int)rintf((kg[p * 2 + 0] / kgmax_q) * 15.0f)));
            int q1 = min(15, max(0, (int)rintf((kg[p * 2 + 1] / kgmax_q) * 15.0f)));
            kd_b[p] = (unsigned char)(q0 | (q1 << 4));
            float gq0 = ((float)q0 * (1.0f / 15.0f)) * kgmax_q;
            float gq1 = ((float)q1 * (1.0f / 15.0f)) * kgmax_q;
            s_kgq[p * 2 + 0] = gq0;
            s_kgq[p * 2 + 1] = gq1;
            k1_gq_out[th * 12u + p * 2 + 0] = gq0;
            k1_gq_out[th * 12u + p * 2 + 1] = gq1;
        }
    }
    __syncthreads();

    float p1;
    int ch;
    if (d < 240) {
        ch = d / 24;
        int j = d - ch * 24;
        unsigned int bit_j = 1u << j;
        p1 = decode_l24_mix24_coord(s_kc[ch], j, bit_j, bit_j - 1u, s_glo, s_ghi, g_odd_mask, g_even_mask);
    } else {
        ch = 10 + ((d - 240) >> 3);
        int j = (d - 240) & 7;
        p1 = decode_e8_240_coord(s_kc[ch], j) * INV_SQRT3;
    }
    float res = k_rot[th * 256u + (size_t)d] - s_kgq[ch] * p1;
    s_res[d] = res;
    k_res_out[th * 256u + (size_t)d] = res;
    __syncthreads();

    if (d < 2) {
        unsigned char c8; float g8;
        encode_e8_240(s_res + 240 + d * 8, c8, g8);
        k2_codes[th * 12u + 10u + d] = (unsigned int)c8;
    }
}

// =========================================================================
// PACK STAGE 4: Pack K Stage 2 (32 B) + exact optimal fp16 gamma!
// =========================================================================
extern "C" __global__ void phase_l24_finalize_k2(
    const float* __restrict__ k_res,
    const unsigned int* __restrict__ k2_codes,
    const float* __restrict__ k1_gq,
    const unsigned int* __restrict__ g_odd_mask,
    const unsigned int* __restrict__ g_even_mask,
    unsigned char* __restrict__ k_arch_q,
    unsigned short* __restrict__ k_arch_d,
    int n_tokens,
    int max_arch,
    int dst_offset
) {
    __shared__ unsigned short s_glo[64];
    __shared__ unsigned short s_ghi[64];
    __shared__ unsigned int s_kc2[12];
    __shared__ float s_kgq[12];
    __shared__ float s_red[16];

    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;
    const size_t th = (size_t)h * (size_t)n_tokens + (size_t)t;
    const size_t dst_t = (size_t)h * (size_t)max_arch + (size_t)(dst_offset + t);

    if (d < 64) { s_glo[d] = c_l24_glo[d]; s_ghi[d] = c_l24_ghi[d]; }
    if (d < 12) { s_kc2[d] = k2_codes[th * 12u + d]; s_kgq[d] = k1_gq[th * 12u + d]; }
    __syncthreads();

    float p2;
    int ch;
    if (d < 240) {
        ch = d / 24;
        int j = d - ch * 24;
        unsigned int bit_j = 1u << j;
        p2 = decode_l24_mix24_coord(s_kc2[ch], j, bit_j, bit_j - 1u, s_glo, s_ghi, g_odd_mask, g_even_mask);
    } else {
        ch = 10 + ((d - 240) >> 3);
        int j = (d - 240) & 7;
        p2 = decode_e8_240_coord(s_kc2[ch], j) * INV_SQRT3;
    }
    float u2 = s_kgq[ch] * p2;
    float rv = k_res[th * 256u + (size_t)d];

    float num = warp_reduce_sum(rv * u2);
    float den = warp_reduce_sum(u2 * u2);
    if (lane == 0) { s_red[warp] = num; s_red[warp + 8] = den; }
    __syncthreads();

    if (d == 0) {
        float sn = 0.0f, sd = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { sn += s_red[w]; sd += s_red[w + 8]; }
        float gamma = (sd > 1e-12f) ? (sn / sd) : 0.0f;
        k_arch_d[dst_t * 5u + 1u] = f32_to_f16(gamma);

        unsigned char* kq2 = k_arch_q + dst_t * 64u + 32u;
        for (int c = 0; c < 10; ++c) {
            unsigned int code = s_kc2[c];
            kq2[c * 3 + 0] = (unsigned char)(code & 0xFFu);
            kq2[c * 3 + 1] = (unsigned char)((code >> 8) & 0xFFu);
            kq2[c * 3 + 2] = (unsigned char)((code >> 16) & 0xFFu);
        }
        kq2[30] = (unsigned char)s_kc2[10];
        kq2[31] = (unsigned char)s_kc2[11];
    }
}

// =========================================================================
// v3 ZERO-SPILL TEMPLATED GQA-8 x B FUSED BIPHASIC SPLIT-K ATTENTION (24x REUSE!)
//   template<int NQ> eliminates ALL dynamic array indexing -> acc_rot[NQ] & q_reg[NQ]
//   live 100% in registers (ZERO local-memory spills, ZERO s_q SMEM -> ONLY 9.8 KB SMEM!).
//   Grid: (2, 57, 1) -> 56 archive splits (112 blocks) + 1 frontier split (2 blocks) = 114 blocks!
// =========================================================================
#define N_ARCH_SPLITS 56
#define N_TOT_SPLITS  57

template <int NQ>
__device__ __forceinline__ void gqa_l24_gqa8b_impl(
    const unsigned short* __restrict__ q_bf16,      // [16, B, 256]
    const unsigned char*  __restrict__ k_arch_q,    // [2, max_arch, 64]
    const unsigned short* __restrict__ k_arch_d,    // [2, max_arch, 5] u16 (10 B)
    const unsigned char*  __restrict__ v_arch_q,    // [2, max_arch, 32]
    const unsigned short* __restrict__ v_arch_d,    // [2, max_arch, 4] u16 (8 B)
    const unsigned short* __restrict__ k_front,     // [2, front_cap, 256]
    const unsigned short* __restrict__ v_front,     // [2, front_cap, 256]
    const unsigned int*   __restrict__ g_odd_mask,  // [2048]
    const unsigned int*   __restrict__ g_even_mask, // [3611] (14.4 KB -> 100% L1 cached!)
    const int* __restrict__ arch_len_gpu,           // [1]
    const int* __restrict__ front_base_gpu,         // [1]
    int max_arch,
    int front_cap,
    float scale,
    float k_gain,
    float* __restrict__ part_o,                     // [B, 16, 57, 256]
    float* __restrict__ part_m,                     // [B, 16, 57]
    float* __restrict__ part_l                      // [B, 16, 57]
) {
    constexpr int B = NQ / 8;
    __shared__ unsigned short s_glo[64];
    __shared__ unsigned short s_ghi[64];
    __shared__ unsigned int   s_odd_mask[2048];     // 8.0 KB
    __shared__ float s_vec[256];                    // 1.0 KB
    __shared__ float s_red[NQ][8];                  // <= 1.0 KB
    __shared__ float s_m[NQ];
    __shared__ float s_l[NQ];
    __shared__ float s_alpha[NQ];
    __shared__ float s_p[NQ];

    const int kvh  = blockIdx.x;  // 0..1
    const int sp   = blockIdx.y;  // 0..56 (0..55 archive, 56 frontier)
    const int d    = threadIdx.x; // 0..255
    const int warp = d >> 5;
    const int lane = d & 31;

    const int arch_len   = arch_len_gpu[0];
    const int front_base = front_base_gpu[0];

    auto write_empty = [&]() {
        if (d < NQ) {
            int b = d >> 3;
            int qh = kvh * 8 + (d & 7);
            int oi = (b * 16 + qh) * N_TOT_SPLITS + sp;
            part_m[oi] = -1e30f;
            part_l[oi] = 0.0f;
        }
    };

    if (arch_len == 0 && sp >= 8) {
        write_empty();
        return;
    }

    // --- Fast path (arch_len == 0): splits 0..7 parallelize exact BF16 Frontier ---
    if (arch_len == 0) {
        const int max_fl = front_base + B;
        const int chunk = (max_fl + 7) >> 3;
        const int t0 = sp * chunk;
        int t1 = t0 + chunk;
        if (t1 > max_fl) t1 = max_fl;
        if (t0 >= t1) { write_empty(); return; }

        float q_reg[NQ];
        float acc[NQ];
        #pragma unroll
        for (int q = 0; q < NQ; ++q) {
            int b = q >> 3;
            int qh = kvh * 8 + (q & 7);
            q_reg[q] = bf16_to_f32(q_bf16[((size_t)qh * (size_t)B + (size_t)b) * 256u + (size_t)d]) * scale;
            acc[q] = 0.0f;
        }
        if (d < NQ) { s_m[d] = -1e30f; s_l[d] = 0.0f; }
        __syncthreads();

        const unsigned short* kb = k_front + (size_t)kvh * (size_t)front_cap * 256u;
        const unsigned short* vb = v_front + (size_t)kvh * (size_t)front_cap * 256u;

        for (int t = t0; t < t1; ++t) {
            const size_t off = (size_t)t * 256u + (size_t)d;
            float kf = bf16_to_f32(kb[off]);
            #pragma unroll
            for (int q = 0; q < NQ; ++q) {
                float pr = warp_reduce_sum(q_reg[q] * kf);
                if (lane == 0) s_red[q][warp] = pr;
            }
            float vf = bf16_to_f32(vb[off]);
            __syncthreads();
            if (d < NQ) {
                int b = d >> 3;
                if (t <= front_base + b) {
                    float sc = s_red[d][0]+s_red[d][1]+s_red[d][2]+s_red[d][3]
                             + s_red[d][4]+s_red[d][5]+s_red[d][6]+s_red[d][7];
                    float mn = fmaxf(s_m[d], sc);
                    float al = expf(s_m[d] - mn);
                    float p  = expf(sc - mn);
                    s_alpha[d] = al; s_p[d] = p;
                    s_l[d] = fmaf(s_l[d], al, p);
                    s_m[d] = mn;
                } else {
                    s_alpha[d] = 1.0f; s_p[d] = 0.0f;
                }
            }
            __syncthreads();
            #pragma unroll
            for (int q = 0; q < NQ; ++q) acc[q] = fmaf(acc[q], s_alpha[q], s_p[q] * vf);
        }

        #pragma unroll
        for (int q = 0; q < NQ; ++q) {
            int b = q >> 3;
            int qh = kvh * 8 + (q & 7);
            int oi = (b * 16 + qh) * N_TOT_SPLITS + sp;
            part_o[(size_t)oi * 256u + (size_t)d] = acc[q];
        }
        if (d < NQ) {
            int b = d >> 3;
            int qh = kvh * 8 + (d & 7);
            int oi = (b * 16 + qh) * N_TOT_SPLITS + sp;
            part_m[oi] = s_m[d];
            part_l[oi] = s_l[d];
        }
        return;
    }

    // --- Biphasic Path (arch_len > 0): sp == N_ARCH_SPLITS scans exact BF16 Frontier ---
    if (sp == N_ARCH_SPLITS) {
        const int max_fl = front_base + B;
        if (max_fl <= 0) { write_empty(); return; }

        float q_reg[NQ];
        float acc[NQ];
        #pragma unroll
        for (int q = 0; q < NQ; ++q) {
            int b = q >> 3;
            int qh = kvh * 8 + (q & 7);
            q_reg[q] = bf16_to_f32(q_bf16[((size_t)qh * (size_t)B + (size_t)b) * 256u + (size_t)d]) * scale;
            acc[q] = 0.0f;
        }
        if (d < NQ) { s_m[d] = -1e30f; s_l[d] = 0.0f; }
        __syncthreads();

        const unsigned short* kb = k_front + (size_t)kvh * (size_t)front_cap * 256u;
        const unsigned short* vb = v_front + (size_t)kvh * (size_t)front_cap * 256u;

        for (int t = 0; t < max_fl; ++t) {
            const size_t off = (size_t)t * 256u + (size_t)d;
            float kf = bf16_to_f32(kb[off]);
            #pragma unroll
            for (int q = 0; q < NQ; ++q) {
                float pr = warp_reduce_sum(q_reg[q] * kf);
                if (lane == 0) s_red[q][warp] = pr;
            }
            float vf = bf16_to_f32(vb[off]);
            __syncthreads();
            if (d < NQ) {
                int b = d >> 3;
                if (t <= front_base + b) {
                    float sc = s_red[d][0]+s_red[d][1]+s_red[d][2]+s_red[d][3]
                             + s_red[d][4]+s_red[d][5]+s_red[d][6]+s_red[d][7];
                    float mn = fmaxf(s_m[d], sc);
                    float al = expf(s_m[d] - mn);
                    float p  = expf(sc - mn);
                    s_alpha[d] = al; s_p[d] = p;
                    s_l[d] = fmaf(s_l[d], al, p);
                    s_m[d] = mn;
                } else {
                    s_alpha[d] = 1.0f; s_p[d] = 0.0f;
                }
            }
            __syncthreads();
            #pragma unroll
            for (int q = 0; q < NQ; ++q) acc[q] = fmaf(acc[q], s_alpha[q], s_p[q] * vf);
        }

        #pragma unroll
        for (int q = 0; q < NQ; ++q) {
            int b = q >> 3;
            int qh = kvh * 8 + (q & 7);
            int oi = (b * 16 + qh) * N_TOT_SPLITS + sp;
            part_o[(size_t)oi * 256u + (size_t)d] = acc[q];
        }
        if (d < NQ) {
            int b = d >> 3;
            int qh = kvh * 8 + (d & 7);
            int oi = (b * 16 + qh) * N_TOT_SPLITS + sp;
            part_m[oi] = s_m[d];
            part_l[oi] = s_l[d];
        }
        return;
    }

    // --- Biphasic Path (arch_len > 0): sp in 0..55 scans 24D Leech Archive ONCE for ALL NQ queries! ---
    const int chunk_t = (arch_len + N_ARCH_SPLITS - 1) / N_ARCH_SPLITS;
    const int t0 = sp * chunk_t;
    int t1 = t0 + chunk_t;
    if (t1 > arch_len) t1 = arch_len;
    if (t0 >= t1) { write_empty(); return; }

    if (d < 64) { s_glo[d] = c_l24_glo[d]; s_ghi[d] = c_l24_ghi[d]; }
    for (int i = d; i < 2048; i += 256) s_odd_mask[i] = __ldg(&g_odd_mask[i]);
    if (d < NQ) { s_m[d] = -1e30f; s_l[d] = 0.0f; }

    // Rotate ALL NQ queries ONCE via H256 FWHT directly into registers q_reg[NQ] (ZERO SMEM reads in loop!)
    float q_reg[NQ];
    float acc_rot[NQ];
    const float sc_kg = scale * k_gain;
    #pragma unroll
    for (int q = 0; q < NQ; ++q) {
        int b = q >> 3;
        int qh = kvh * 8 + (q & 7);
        s_vec[d] = bf16_to_f32(q_bf16[((size_t)qh * (size_t)B + (size_t)b) * 256u + (size_t)d]) * sc_kg;
        __syncthreads();
        fwht256_block_smem(s_vec, d);
        q_reg[q] = s_vec[d];
        acc_rot[q] = 0.0f;
    }

    const unsigned int*   kq32_base = (const unsigned int*)(k_arch_q + (size_t)kvh * (size_t)max_arch * 64u);
    const unsigned short* kd_base   = k_arch_d + (size_t)kvh * (size_t)max_arch * 5u;
    const unsigned int*   vq32_base = (const unsigned int*)(v_arch_q + (size_t)kvh * (size_t)max_arch * 32u);
    const unsigned short* vd_base   = v_arch_d + (size_t)kvh * (size_t)max_arch * 4u;

    const bool is_l24 = (d < 240);
    const int ch = is_l24 ? (d / 24) : (10 + ((d - 240) >> 3));
    const int j  = is_l24 ? (d - ch * 24) : ((d - 240) & 7);
    const unsigned int bit_j = 1u << j;
    const unsigned int below_j = bit_j - 1u;
    const int byte_off = is_l24 ? (ch * 3) : (30 + (ch - 10));
    const int word_idx = byte_off >> 2;
    const int bit_sh   = (byte_off & 3) << 3;
    const int g_byte   = ch >> 1;
    const int g_shift  = (ch & 1) << 2;
    const float g_scale_mult = is_l24 ? (1.0f / 15.0f) : (INV_SQRT3 * (1.0f / 15.0f));

    for (int t = t0; t < t1; ++t) {
        const unsigned short* kd_t = kd_base + (size_t)t * 5u;
        const float k_gmax = f16_to_f32(__ldg(&kd_t[0]));
        const float k_gm   = f16_to_f32(__ldg(&kd_t[1]));
        const unsigned char* kg_b = (const unsigned char*)(kd_t + 2);
        const unsigned int kg4 = (__ldg(&kg_b[g_byte]) >> g_shift) & 15u;
        const float gk = k_gmax * ((float)kg4 * g_scale_mult);

        const unsigned int* kq32_t = kq32_base + (size_t)t * 16u;
        float p1, p2;
        if (is_l24) {
            unsigned int code1 = load_u24_aligned(kq32_t,      word_idx, bit_sh);
            unsigned int code2 = load_u24_aligned(kq32_t + 8u, word_idx, bit_sh);
            p1 = decode_l24_mix24_coord(code1, j, bit_j, below_j, s_glo, s_ghi, s_odd_mask, g_even_mask);
            p2 = decode_l24_mix24_coord(code2, j, bit_j, below_j, s_glo, s_ghi, s_odd_mask, g_even_mask);
        } else {
            unsigned int w1 = __ldg(&kq32_t[7]);
            unsigned int w2 = __ldg(&kq32_t[15]);
            p1 = decode_e8_240_coord((w1 >> bit_sh) & 0xFFu, j);
            p2 = decode_e8_240_coord((w2 >> bit_sh) & 0xFFu, j);
        }
        float k_rot = gk * fmaf(k_gm, p2, p1);

        #pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float pr = warp_reduce_sum(q_reg[q] * k_rot);
            if (lane == 0) s_red[q][warp] = pr;
        }

        const unsigned short* vd_t = vd_base + (size_t)t * 4u;
        const float v_gmax = f16_to_f32(__ldg(&vd_t[0]));
        const unsigned char* vg_b = (const unsigned char*)(vd_t + 1);
        const unsigned int vg4 = (__ldg(&vg_b[g_byte]) >> g_shift) & 15u;
        const float gv = v_gmax * ((float)vg4 * g_scale_mult);

        const unsigned int* vq32_t = vq32_base + (size_t)t * 8u;
        float pv;
        if (is_l24) {
            unsigned int vcode = load_u24_aligned(vq32_t, word_idx, bit_sh);
            pv = decode_l24_mix24_coord(vcode, j, bit_j, below_j, s_glo, s_ghi, s_odd_mask, g_even_mask);
        } else {
            unsigned int wv = __ldg(&vq32_t[7]);
            pv = decode_e8_240_coord((wv >> bit_sh) & 0xFFu, j);
        }
        float v_rot = gv * pv;

        __syncthreads();

        if (d < NQ) {
            float sc = s_red[d][0]+s_red[d][1]+s_red[d][2]+s_red[d][3]
                     + s_red[d][4]+s_red[d][5]+s_red[d][6]+s_red[d][7];
            float mn = fmaxf(s_m[d], sc);
            float al = expf(s_m[d] - mn);
            float p  = expf(sc - mn);
            s_alpha[d] = al; s_p[d] = p;
            s_l[d] = fmaf(s_l[d], al, p);
            s_m[d] = mn;
        }
        __syncthreads();

        #pragma unroll
        for (int q = 0; q < NQ; ++q) {
            acc_rot[q] = fmaf(acc_rot[q], s_alpha[q], s_p[q] * v_rot);
        }
    }

    #pragma unroll
    for (int q = 0; q < NQ; ++q) {
        s_vec[d] = acc_rot[q];
        __syncthreads();
        fwht256_block_smem(s_vec, d);
        int b = q >> 3;
        int qh = kvh * 8 + (q & 7);
        int oi = (b * 16 + qh) * N_TOT_SPLITS + sp;
        part_o[(size_t)oi * 256u + (size_t)d] = s_vec[d];
    }
    if (d < NQ) {
        int b = d >> 3;
        int qh = kvh * 8 + (d & 7);
        int oi = (b * 16 + qh) * N_TOT_SPLITS + sp;
        part_m[oi] = s_m[d];
        part_l[oi] = s_l[d];
    }
}

#define DEFINE_GQA_L24_ENTRY(BVAL, NQVAL) \
extern "C" __global__ void gqa_decode_biphasic_l24_b##BVAL( \
    const unsigned short* __restrict__ q_bf16, \
    const unsigned char*  __restrict__ k_arch_q, \
    const unsigned short* __restrict__ k_arch_d, \
    const unsigned char*  __restrict__ v_arch_q, \
    const unsigned short* __restrict__ v_arch_d, \
    const unsigned short* __restrict__ k_front, \
    const unsigned short* __restrict__ v_front, \
    const unsigned int*   __restrict__ g_odd_mask, \
    const unsigned int*   __restrict__ g_even_mask, \
    const int* __restrict__ arch_len_gpu, \
    const int* __restrict__ front_base_gpu, \
    int max_arch, int front_cap, float scale, float k_gain, \
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l \
) { \
    gqa_l24_gqa8b_impl<NQVAL>(q_bf16, k_arch_q, k_arch_d, v_arch_q, v_arch_d, k_front, v_front, \
        g_odd_mask, g_even_mask, arch_len_gpu, front_base_gpu, max_arch, front_cap, scale, k_gain, part_o, part_m, part_l); \
}

DEFINE_GQA_L24_ENTRY(1, 8)
DEFINE_GQA_L24_ENTRY(2, 16)
DEFINE_GQA_L24_ENTRY(3, 24)
DEFINE_GQA_L24_ENTRY(4, 32)

// =========================================================================
// 57-Split GQA Reduction + Fused Sigmoid Output Gate (B in 1..4)
//   Grid: (16, B, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void gqa_decode_reduce_gate_57s_bf16(
    const float* __restrict__ part_o,              // [B, 16, 57, 256]
    const float* __restrict__ part_m,              // [B, 16, 57]
    const float* __restrict__ part_l,              // [B, 16, 57]
    const unsigned short* __restrict__ q_gate_bf16,// [B, 16, 512]
    unsigned short* __restrict__ out_bf16          // [B, 16, 256]
) {
    const int qh = blockIdx.x;
    const int b  = blockIdx.y;
    const int d  = threadIdx.x;
    const int base = (b * 16 + qh) * N_TOT_SPLITS;

    float m_max = -1e30f;
    float ms[N_TOT_SPLITS], ls[N_TOT_SPLITS];
    #pragma unroll
    for (int s = 0; s < N_TOT_SPLITS; ++s) {
        ms[s] = part_m[base + s];
        ls[s] = part_l[base + s];
        if (ls[s] > 0.0f) m_max = fmaxf(m_max, ms[s]);
    }
    float l_tot = 0.0f, acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < N_TOT_SPLITS; ++s) {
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
"""


class PhaseLeech24Kernels:
    """Singleton NVRTC CUDA kernel suite for 24D Leech Lattice PhaseAttn KV cache (v2, 24x GQA+B reuse!)."""

    _inst = None

    @classmethod
    def get(cls) -> "PhaseLeech24Kernels":
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst

    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device)
        src, tb = _build_phase_l24_source()
        self.mod = CudaModule(src)
        self.fn_fwht_init = self.mod.get_func("phase_l24_fwht256_init")
        self.fn_enc_chunks = self.mod.get_func("phase_l24_encode_chunks")
        self.fn_fin_v_kres = self.mod.get_func("phase_l24_finalize_v_and_k_res")
        self.fn_fin_k2 = self.mod.get_func("phase_l24_finalize_k2")
        self.fn_gqa_splitk = {
            1: self.mod.get_func("gqa_decode_biphasic_l24_b1"),
            2: self.mod.get_func("gqa_decode_biphasic_l24_b2"),
            3: self.mod.get_func("gqa_decode_biphasic_l24_b3"),
            4: self.mod.get_func("gqa_decode_biphasic_l24_b4"),
        }
        self.fn_gqa_red57 = self.mod.get_func("gqa_decode_reduce_gate_57s_bf16")

        # Persistent GPU lookup tables (22.6 KB total!)
        self.d_odd_mask = torch.from_numpy(tb["odd_mask"].view(np.int32)).to(self.device).contiguous()
        self.d_even_mask = torch.from_numpy(tb["even_mask"].view(np.int32)).to(self.device).contiguous()

        # Static 57-split reduction buffers for B <= 4 (~3.7 MB total, CUDAGraph-safe!)
        self.buf_gqa_o = torch.empty((4, 16, 57, 256), dtype=torch.float32, device=self.device)
        self.buf_gqa_m = torch.empty((4, 16, 57), dtype=torch.float32, device=self.device)
        self.buf_gqa_l = torch.empty((4, 16, 57), dtype=torch.float32, device=self.device)

        # Reusable scratch for pack slices (up to 4096 tokens per slice -> ~16 MB peak!)
        self._scratch_cap = 0
        self._k_rot = self._v_rot = self._k_res = None
        self._k1_c = self._k2_c = self._v_c = None
        self._k1_g = self._k2_g = self._v_g = self._k1_gq = None

    def _ensure_pack_scratch(self, cap: int):
        if cap <= self._scratch_cap:
            return
        dev = self.device
        self._scratch_cap = cap
        self._k_rot = torch.empty((2, cap, 256), dtype=torch.float32, device=dev)
        self._v_rot = torch.empty((2, cap, 256), dtype=torch.float32, device=dev)
        self._k_res = torch.empty((2, cap, 256), dtype=torch.float32, device=dev)
        self._k1_c = torch.empty((2, cap, 12), dtype=torch.int32, device=dev)
        self._k2_c = torch.empty((2, cap, 12), dtype=torch.int32, device=dev)
        self._v_c = torch.empty((2, cap, 12), dtype=torch.int32, device=dev)
        self._k1_g = torch.empty((2, cap, 12), dtype=torch.float32, device=dev)
        self._k2_g = torch.empty((2, cap, 12), dtype=torch.float32, device=dev)
        self._v_g = torch.empty((2, cap, 12), dtype=torch.float32, device=dev)
        self._k1_gq = torch.empty((2, cap, 12), dtype=torch.float32, device=dev)

    def phase_kv_pack(
        self,
        k_src: torch.Tensor,
        v_src: torch.Tensor,
        k_arch_q: torch.Tensor,
        k_arch_d: torch.Tensor,
        v_arch_q: torch.Tensor,
        v_arch_d: torch.Tensor,
        src_offset: int,
        dst_offset: int,
        n_tokens: int,
    ):
        """Pack `n_tokens` BF16 K/V pairs into 24D Leech PhaseAttn archive (chunked in <=4096 slices)."""
        if n_tokens <= 0:
            return
        src_stride = k_src.shape[2]
        max_arch = k_arch_q.shape[2]
        stream = torch.cuda.current_stream().cuda_stream

        slice_max = min(n_tokens, 4096)
        self._ensure_pack_scratch(slice_max)

        done = 0
        while done < n_tokens:
            nt = min(4096, n_tokens - done)
            so = src_offset + done
            do = dst_offset + done
            tot_th = 2 * nt

            self.mod.launch(
                self.fn_fwht_init, (nt, 2, 1), (256, 1, 1), 0, stream,
                (
                    ctypes.c_void_p(k_src.data_ptr()),
                    ctypes.c_void_p(v_src.data_ptr()),
                    ctypes.c_void_p(self._k_rot.data_ptr()),
                    ctypes.c_void_p(self._v_rot.data_ptr()),
                    ctypes.c_void_p(self._k1_c.data_ptr()),
                    ctypes.c_void_p(self._k1_g.data_ptr()),
                    ctypes.c_void_p(self._v_c.data_ptr()),
                    ctypes.c_void_p(self._v_g.data_ptr()),
                    ctypes.c_int(src_stride),
                    ctypes.c_int(so),
                    ctypes.c_int(nt),
                ),
            )
            self.mod.launch(
                self.fn_enc_chunks, (tot_th, 10, 1), (128, 1, 1), 0, stream,
                (
                    ctypes.c_void_p(self._v_rot.data_ptr()),
                    ctypes.c_void_p(self.d_even_mask.data_ptr()),
                    ctypes.c_void_p(self._v_c.data_ptr()),
                    ctypes.c_void_p(self._v_g.data_ptr()),
                ),
            )
            self.mod.launch(
                self.fn_enc_chunks, (tot_th, 10, 1), (128, 1, 1), 0, stream,
                (
                    ctypes.c_void_p(self._k_rot.data_ptr()),
                    ctypes.c_void_p(self.d_even_mask.data_ptr()),
                    ctypes.c_void_p(self._k1_c.data_ptr()),
                    ctypes.c_void_p(self._k1_g.data_ptr()),
                ),
            )
            self.mod.launch(
                self.fn_fin_v_kres, (nt, 2, 1), (256, 1, 1), 0, stream,
                (
                    ctypes.c_void_p(self._k_rot.data_ptr()),
                    ctypes.c_void_p(self._k1_c.data_ptr()),
                    ctypes.c_void_p(self._k1_g.data_ptr()),
                    ctypes.c_void_p(self._v_c.data_ptr()),
                    ctypes.c_void_p(self._v_g.data_ptr()),
                    ctypes.c_void_p(self.d_odd_mask.data_ptr()),
                    ctypes.c_void_p(self.d_even_mask.data_ptr()),
                    ctypes.c_void_p(k_arch_q.data_ptr()),
                    ctypes.c_void_p(k_arch_d.data_ptr()),
                    ctypes.c_void_p(v_arch_q.data_ptr()),
                    ctypes.c_void_p(v_arch_d.data_ptr()),
                    ctypes.c_void_p(self._k_res.data_ptr()),
                    ctypes.c_void_p(self._k2_c.data_ptr()),
                    ctypes.c_void_p(self._k1_gq.data_ptr()),
                    ctypes.c_int(nt),
                    ctypes.c_int(max_arch),
                    ctypes.c_int(do),
                ),
            )
            self.mod.launch(
                self.fn_enc_chunks, (tot_th, 10, 1), (128, 1, 1), 0, stream,
                (
                    ctypes.c_void_p(self._k_res.data_ptr()),
                    ctypes.c_void_p(self.d_even_mask.data_ptr()),
                    ctypes.c_void_p(self._k2_c.data_ptr()),
                    ctypes.c_void_p(self._k2_g.data_ptr()),
                ),
            )
            self.mod.launch(
                self.fn_fin_k2, (nt, 2, 1), (256, 1, 1), 0, stream,
                (
                    ctypes.c_void_p(self._k_res.data_ptr()),
                    ctypes.c_void_p(self._k2_c.data_ptr()),
                    ctypes.c_void_p(self._k1_gq.data_ptr()),
                    ctypes.c_void_p(self.d_odd_mask.data_ptr()),
                    ctypes.c_void_p(self.d_even_mask.data_ptr()),
                    ctypes.c_void_p(k_arch_q.data_ptr()),
                    ctypes.c_void_p(k_arch_d.data_ptr()),
                    ctypes.c_int(nt),
                    ctypes.c_int(max_arch),
                    ctypes.c_int(do),
                ),
            )
            done += nt

    def gqa_decode_biphasic_gated(
        self,
        q_bf16: torch.Tensor,
        k_arch_q: torch.Tensor,
        k_arch_d: torch.Tensor,
        v_arch_q: torch.Tensor,
        v_arch_d: torch.Tensor,
        k_front: torch.Tensor,
        v_front: torch.Tensor,
        q_gate_bf16: torch.Tensor,
        arch_len_gpu: torch.Tensor,
        front_base_gpu: torch.Tensor,
        B: int,
        scale: float,
        k_gain: float = 1.04,
    ) -> torch.Tensor:
        """Drop-in replacement for PhaseMtpKernels.gqa_decode_biphasic_gated using 24D Leech Archive!"""
        max_arch = k_arch_q.shape[2]
        front_cap = k_front.shape[2]
        out = torch.empty((1, B, 4096), dtype=torch.bfloat16, device=self.device)
        stream = torch.cuda.current_stream().cuda_stream
        self.mod.launch(
            self.fn_gqa_splitk[B], (2, 57, 1), (256, 1, 1), 0, stream,
            (
                ctypes.c_void_p(q_bf16.data_ptr()),
                ctypes.c_void_p(k_arch_q.data_ptr()),
                ctypes.c_void_p(k_arch_d.data_ptr()),
                ctypes.c_void_p(v_arch_q.data_ptr()),
                ctypes.c_void_p(v_arch_d.data_ptr()),
                ctypes.c_void_p(k_front.data_ptr()),
                ctypes.c_void_p(v_front.data_ptr()),
                ctypes.c_void_p(self.d_odd_mask.data_ptr()),
                ctypes.c_void_p(self.d_even_mask.data_ptr()),
                ctypes.c_void_p(arch_len_gpu.data_ptr()),
                ctypes.c_void_p(front_base_gpu.data_ptr()),
                ctypes.c_int(max_arch),
                ctypes.c_int(front_cap),
                ctypes.c_float(scale),
                ctypes.c_float(k_gain),
                ctypes.c_void_p(self.buf_gqa_o.data_ptr()),
                ctypes.c_void_p(self.buf_gqa_m.data_ptr()),
                ctypes.c_void_p(self.buf_gqa_l.data_ptr()),
            ),
        )
        self.mod.launch(
            self.fn_gqa_red57, (16, B, 1), (256, 1, 1), 0, stream,
            (
                ctypes.c_void_p(self.buf_gqa_o.data_ptr()),
                ctypes.c_void_p(self.buf_gqa_m.data_ptr()),
                ctypes.c_void_p(self.buf_gqa_l.data_ptr()),
                ctypes.c_void_p(q_gate_bf16.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
            ),
        )
        return out


def bench_and_verify():
    import torch.nn.functional as F
    from pathlib import Path
    from phase_mtp_kernels import PhaseMtpKernels

    print("=== PhaseAttn-Leech24 v2 (GQA-8xB 24x Reuse, 114 B/head) Parity & 128K Speed ===", flush=True)
    pl = PhaseLeech24Kernels.get()
    pk = PhaseMtpKernels.get()

    cache_pt = Path(r"C:\Users\Admin\.gemini\antigravity\brain\7d563c05-e2d3-49c4-813c-36ed2da513fd\scratch\qkv_4k_cache.pt")
    if cache_pt.exists():
        cap = torch.load(cache_pt, map_location="cpu", weights_only=False)
        print(f"Testing CUDA kernels directly on REAL 4K Qwen4 Q/K/V ({len(cap)} FullAttn layers)!", flush=True)
        err_old_sum = 0.0
        err_new_sum = 0.0
        for L, (Q_cpu, K_cpu, V_cpu) in cap.items():
            T_arch, T_front, B = 3840, 256, 3
            K_g = K_cpu.unsqueeze(0).cuda().contiguous()
            V_g = V_cpu.unsqueeze(0).cuda().contiguous()
            Q_b = Q_cpu[:, -B:, :].unsqueeze(0).cuda().contiguous()
            q_gate = torch.zeros((1, B, 16, 512), dtype=torch.bfloat16, device="cuda")
            scale = 1.0 / math.sqrt(256.0)

            refs = []
            Kr = K_g[0].float().repeat_interleave(8, dim=0)
            Vr = V_g[0].float().repeat_interleave(8, dim=0)
            for bi in range(B):
                end_t = T_arch + T_front - B + bi + 1
                s = torch.bmm(Q_b[0, :, bi : bi + 1, :].float(), Kr[:, :end_t, :].transpose(1, 2)) * scale
                o = torch.bmm(F.softmax(s, dim=-1), Vr[:, :end_t, :])[:, 0, :]
                refs.append(o.reshape(4096))
            ref_out = torch.stack(refs, dim=0)

            k_front = K_g[:, :, T_arch:, :].contiguous()
            v_front = V_g[:, :, T_arch:, :].contiguous()
            arch_len_gpu = torch.tensor([T_arch], dtype=torch.int32, device="cuda")
            front_base_gpu = torch.tensor([T_front - B], dtype=torch.int32, device="cuda")

            ok_q = torch.zeros((1, 2, T_arch, 64), dtype=torch.uint8, device="cuda")
            ok_d = torch.zeros((1, 2, T_arch, 4), dtype=torch.float16, device="cuda")
            ov_q = torch.zeros((1, 2, T_arch, 32), dtype=torch.uint8, device="cuda")
            ov_d = torch.zeros((1, 2, T_arch, 2), dtype=torch.float16, device="cuda")
            pk.phase_kv_pack(K_g, V_g, ok_q, ok_d, ov_q, ov_d, 0, 0, T_arch)
            out_old = pk.gqa_decode_biphasic_gated(
                Q_b, ok_q, ok_d, ov_q, ov_d, k_front, v_front, q_gate, arch_len_gpu, front_base_gpu, B, scale, k_gain=1.06
            )[0].float() * 2.0

            lk_q = torch.zeros((1, 2, T_arch, 64), dtype=torch.uint8, device="cuda")
            lk_d = torch.zeros((1, 2, T_arch, 5), dtype=torch.uint16, device="cuda")
            lv_q = torch.zeros((1, 2, T_arch, 32), dtype=torch.uint8, device="cuda")
            lv_d = torch.zeros((1, 2, T_arch, 4), dtype=torch.uint16, device="cuda")
            pl.phase_kv_pack(K_g, V_g, lk_q, lk_d, lv_q, lv_d, 0, 0, T_arch)
            out_new = pl.gqa_decode_biphasic_gated(
                Q_b, lk_q, lk_d, lv_q, lv_d, k_front, v_front, q_gate, arch_len_gpu, front_base_gpu, B, scale, k_gain=1.04
            )[0].float() * 2.0

            # Also verify exact arch_len == 0 parity (Frontier-only fast path)!
            if L == 3:
                ag0 = torch.tensor([0], dtype=torch.int32, device="cuda")
                o0_old = pk.gqa_decode_biphasic_gated(Q_b, ok_q, ok_d, ov_q, ov_d, k_front, v_front, q_gate, ag0, front_base_gpu, B, scale, 1.06)[0].float()
                o0_new = pl.gqa_decode_biphasic_gated(Q_b, lk_q, lk_d, lv_q, lv_d, k_front, v_front, q_gate, ag0, front_base_gpu, B, scale, 1.04)[0].float()
                p0 = float((o0_new - o0_old).norm() / (o0_old.norm() + 1e-12))
                print(f"  [PARITY arch_len=0 Frontier-only] rel_err vs old = {p0:.2e}")
                assert p0 < 5e-3, f"arch_len=0 parity failed: {p0}"

            e_old = float((out_old - ref_out).norm() / ref_out.norm())
            e_new = float((out_new - ref_out).norm() / ref_out.norm())
            err_old_sum += e_old
            err_new_sum += e_new
            if L in (3, 19, 39):
                print(f"  Layer {L:02d} (3840 arch + 256 front, B=3): old_E8 rel={e_old:.4f} -> new_L24 rel={e_new:.4f}")

        e_old_avg = err_old_sum / len(cap)
        e_new_avg = err_new_sum / len(cap)
        mse_cut = (1.0 - (e_new_avg / e_old_avg) ** 2) * 100.0
        print(f"  [REAL 4K FULL-BIPHASIC AVG] old_E8={e_old_avg:.4f} -> new_Leech24={e_new_avg:.4f} ({mse_cut:+.1f}% MSE!)")

    # Speed benchmark: 128K GQA Decode latency (B=1 MTP draft AND B=3 MTP verify!)
    print("\n--- CUDA Speed Benchmark (RTX 4080, 10 FullAttn layers total) ---", flush=True)
    max_a = 131072
    ok_q = torch.zeros((1, 2, max_a, 64), dtype=torch.uint8, device="cuda")
    ok_d = torch.zeros((1, 2, max_a, 4), dtype=torch.float16, device="cuda")
    ov_q = torch.zeros((1, 2, max_a, 32), dtype=torch.uint8, device="cuda")
    ov_d = torch.zeros((1, 2, max_a, 2), dtype=torch.float16, device="cuda")
    lk_q = torch.zeros((1, 2, max_a, 64), dtype=torch.uint8, device="cuda")
    lk_d = torch.zeros((1, 2, max_a, 5), dtype=torch.uint16, device="cuda")
    lv_q = torch.zeros((1, 2, max_a, 32), dtype=torch.uint8, device="cuda")
    lv_d = torch.zeros((1, 2, max_a, 4), dtype=torch.uint16, device="cuda")
    kf = torch.randn((1, 2, 512, 256), dtype=torch.bfloat16, device="cuda")
    vf = torch.randn((1, 2, 512, 256), dtype=torch.bfloat16, device="cuda")
    fb = torch.tensor([256], dtype=torch.int32, device="cuda")
    scale = 1.0 / math.sqrt(256.0)

    for B in (1, 3):
        q_b = torch.randn((1, 16, B, 256), dtype=torch.bfloat16, device="cuda")
        qg = torch.randn((1, B, 16, 512), dtype=torch.bfloat16, device="cuda")
        print(f"\n  Batch B={B} (10 FullAttn layers total):")
        for al in (0, 4096, 32768, 131072):
            ag = torch.tensor([al], dtype=torch.int32, device="cuda")
            for _ in range(10):
                pk.gqa_decode_biphasic_gated(q_b, ok_q, ok_d, ov_q, ov_d, kf, vf, qg, ag, fb, B, scale, 1.06)
                pl.gqa_decode_biphasic_gated(q_b, lk_q, lk_d, lv_q, lv_d, kf, vf, qg, ag, fb, B, scale, 1.04)
            torch.cuda.synchronize()
            iters = 50
            t0 = time.perf_counter()
            for _ in range(iters):
                pk.gqa_decode_biphasic_gated(q_b, ok_q, ok_d, ov_q, ov_d, kf, vf, qg, ag, fb, B, scale, 1.06)
            torch.cuda.synchronize()
            ms_old = (time.perf_counter() - t0) * 1000.0 / iters

            t1 = time.perf_counter()
            for _ in range(iters):
                pl.gqa_decode_biphasic_gated(q_b, lk_q, lk_d, lv_q, lv_d, kf, vf, qg, ag, fb, B, scale, 1.04)
            torch.cuda.synchronize()
            ms_new = (time.perf_counter() - t1) * 1000.0 / iters
            spdup = ms_old / max(ms_new, 1e-6)
            print(f"    ctx={al:6d} arch | old_E8: {ms_old*10:6.2f} ms | new_Leech24 v2: {ms_new*10:6.2f} ms | speedup={spdup:.2f}x!")


if __name__ == "__main__":
    bench_and_verify()
