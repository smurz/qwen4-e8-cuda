"""
Ultra-Fast Fused sm_89 CUDA C++ MoE GEMV Kernels (v2) for 48-Bit Algebraic Leech-24D (L24S).

v2 Optimizations (14.5 KB SMEM -> 100% max sm_89 warp occupancy = 6 blocks/SM!):
  1. 256-byte Linear Golay Decoder: exploits linearity of G_24 = [I_12 | B] to replace the
     16 KB golay[4096] table with two 64-entry uint16 tables (s_glo[64] ^ s_ghi[64] = 256 bytes!).
  2. 14.5 KB Total Persistent SMEM (vs 44 KB in E8S!):
       0.25 KB Golay + 1.9 KB Pascal + 1.4 KB Offsets + 6.9 KB Compact Meta + 4.0 KB fp16 input!
  3. 2x Interleaved Instruction-Level Parallelism (ILP=2): decodes TWO 24D tiles simultaneously
     per warp step, hiding SMEM combinadic unrank latency!
  4. Fast m4==0 path (95%+ of vectors): dot product uses only 3 bitmasks (m1, m2, m3) + rare
     tail fixup for m4/m5/m6!
  5. Full 58-SM saturation: Grid (22, 8, 1) for gate_up and (86, 1, 1) for down_reduce!
"""

from __future__ import annotations

import ctypes
import math
import time
import numpy as np
import torch

from leech24_codec import L24SGPUCodec, build_l24s_tables, pack_6bit_gains
from nvrtc_loader import CudaModule


def _build_gemv_v2_source() -> str:
    tb = build_l24s_tables()
    M = tb["M"]
    golay = tb["golay_u32"]  # uint32[4096], bits 12..23 are parity bits of message 0..4095!

    # Linear 6+6 split of parity bits (bits 12..23):
    # parity(g_lo | (g_hi << 6)) == parity(g_lo) ^ parity(g_hi << 6)
    g_lo_tab = [(int(golay[i]) >> 12) & 0xFFF for i in range(64)]
    g_hi_tab = [(int(golay[i << 6]) >> 12) & 0xFFF for i in range(64)]
    # Verify exactness on ALL 4096 Golay codewords!
    for m in range(4096):
        par = g_lo_tab[m & 63] ^ g_hi_tab[m >> 6]
        assert (m | (par << 12)) == int(golay[m]), f"Linear Golay split failed at {m}"

    # Compact Pascal table C[24][25] (600 uint32 = 2.4 KB!)
    binom25 = tb["binom_unrank"][:24, :25].copy()

    def arr_u32(a):
        return ", ".join(f"{int(x)}u" for x in np.asarray(a).ravel())

    def arr_u16(a):
        return ", ".join(f"{int(x)}u" for x in np.asarray(a).ravel())

    def arr_u64(a):
        return ", ".join(f"{int(x)}ULL" for x in np.asarray(a).ravel())

    def arr_u8(a):
        return ", ".join(str(int(x)) for x in np.asarray(a).ravel())

    def arr_f32(a):
        return ", ".join(f"{float(x):.8f}f" for x in np.asarray(a).ravel())

    k_pad = np.zeros((M, 8), dtype=np.uint8)
    k_pad[:, :6] = tb["k_arr"]

    header = f"""
#define L24S_M {M}
__constant__ unsigned short c_glo[64] = {{ {arr_u16(g_lo_tab)} }};
__constant__ unsigned short c_ghi[64] = {{ {arr_u16(g_hi_tab)} }};
__constant__ unsigned long long c_ms_off[{M + 1}] = {{ {arr_u64(tb['offsets'])} }};
__constant__ float c_ms_inv_norm[{M}] = {{ {arr_f32(tb['inv_norm'])} }};
__constant__ unsigned char c_ms_k[{M * 8}] = {{ {arr_u8(k_pad)} }};
__constant__ unsigned short c_ms_d1[{M}] = {{ {arr_u16(tb['d1'])} }};
__constant__ unsigned long long c_ms_m1[{M}] = {{ {arr_u64(tb['m1'])} }};
__constant__ unsigned short c_ms_dsub[{M * 4}] = {{ {arr_u16(tb['d_sub'])} }};
__constant__ unsigned int c_ms_msub[{M * 4}] = {{ {arr_u32(tb['m_sub'])} }};
__constant__ unsigned int c_binom25[600] = {{ {arr_u32(binom25)} }};
"""
    return header + _GEMV_V2_BODY


_GEMV_V2_BODY = r"""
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

// Ultra-compact 40-byte SMEM metadata (173 * 40 = 6.92 KB!)
struct __align__(8) L24SMetaCompact {
    unsigned long long m1;    // 8
    unsigned int msub[4];     // 16
    float inv_norm;           // 4
    unsigned short d1;        // 2
    unsigned short dsub[3];   // 6  (d5 is always 1 or 2 -> stored in k[6]!)
    unsigned char k[4];       // 4  (k1, k2, k3, packed k4|k5|k6|d5!)
};

__device__ __forceinline__ void load_l24s_smem_v2(
    unsigned short* __restrict__ s_glo,
    unsigned short* __restrict__ s_ghi,
    unsigned int* __restrict__ s_binom,
    unsigned long long* __restrict__ s_off,
    L24SMetaCompact* __restrict__ s_meta
) {
    const int tid = threadIdx.x;
    for (int i = tid; i < 64; i += blockDim.x) {
        s_glo[i] = c_glo[i];
        s_ghi[i] = c_ghi[i];
    }
    for (int i = tid; i < 600; i += blockDim.x) s_binom[i] = c_binom25[i];
    for (int i = tid; i <= L24S_M; i += blockDim.x) s_off[i] = c_ms_off[i];
    for (int i = tid; i < L24S_M; i += blockDim.x) {
        L24SMetaCompact m;
        m.m1 = c_ms_m1[i];
        m.inv_norm = c_ms_inv_norm[i];
        m.d1 = c_ms_d1[i];
        #pragma unroll
        for (int j = 0; j < 4; ++j) m.msub[j] = c_ms_msub[i * 4 + j];
        #pragma unroll
        for (int j = 0; j < 3; ++j) m.dsub[j] = c_ms_dsub[i * 4 + j];
        m.k[0] = c_ms_k[i * 8 + 0];
        m.k[1] = c_ms_k[i * 8 + 1];
        m.k[2] = c_ms_k[i * 8 + 2];
        // Pack k4 (2b: 0..2), k5 (2b: 0..1), k6 (1b: 0..1), d5-1 (2b: 0..1) into 1 byte!
        unsigned int k4 = c_ms_k[i * 8 + 3];
        unsigned int k5 = c_ms_k[i * 8 + 4];
        unsigned int k6 = c_ms_k[i * 8 + 5];
        unsigned int d5m1 = c_ms_dsub[i * 4 + 3] - 1u;
        m.k[3] = (unsigned char)(k4 | (k5 << 2) | (k6 << 4) | (d5m1 << 5));
        s_meta[i] = m;
    }
}

__device__ __forceinline__ unsigned int unpack_gain6(const unsigned int* __restrict__ g_row, int t) {
    const int grp = t >> 4;
    const int j = t & 15;
    const int bp = j * 6;
    const int w = bp >> 5;
    const int sh = bp & 31;
    const unsigned int v0 = __ldg(&g_row[grp * 3 + w]);
    unsigned int val = (v0 >> sh) & 63u;
    if (sh > 26) {
        const unsigned int v1 = __ldg(&g_row[grp * 3 + w + 1]);
        val |= (v1 << (32 - sh)) & 63u;
    }
    return val;
}

__device__ __forceinline__ unsigned int decode_golay_256b(
    unsigned int g_idx,
    const unsigned short* __restrict__ s_glo,
    const unsigned short* __restrict__ s_ghi
) {
    unsigned int par = (unsigned int)(s_glo[g_idx & 63u] ^ s_ghi[g_idx >> 6]);
    return g_idx | (par << 12);
}

// Ultra-fast ZERO-I2F 3x8 dot product using nested mask invariant (m3 <= m2 <= m1)!
__device__ __forceinline__ void apply_masks_dot3x8_f16(
    unsigned int m1, unsigned int m2, unsigned int m3,
    unsigned int m4, unsigned int m5, unsigned int m6,
    unsigned int neg_mask,
    float sc,
    const unsigned short* __restrict__ sx8,
    float& acc0, float& acc1, float& acc2
) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float xv = f16_to_f32(sx8[i]);

        const unsigned int bit0 = 1u << i;
        float xs0 = (neg_mask & bit0) ? -xv : xv;
        float w0 = (m1 & bit0) ? 3.0f : 1.0f;
        w0 = (m2 & bit0) ? 5.0f : w0;
        w0 = (m3 & bit0) ? 7.0f : w0;
        s0 = fmaf(w0, xs0, s0);

        const unsigned int bit1 = 1u << (i + 8);
        float xs1 = (neg_mask & bit1) ? -xv : xv;
        float w1 = (m1 & bit1) ? 3.0f : 1.0f;
        w1 = (m2 & bit1) ? 5.0f : w1;
        w1 = (m3 & bit1) ? 7.0f : w1;
        s1 = fmaf(w1, xs1, s1);

        const unsigned int bit2 = 1u << (i + 16);
        float xs2 = (neg_mask & bit2) ? -xv : xv;
        float w2 = (m1 & bit2) ? 3.0f : 1.0f;
        w2 = (m2 & bit2) ? 5.0f : w2;
        w2 = (m3 & bit2) ? 7.0f : w2;
        s2 = fmaf(w2, xs2, s2);
    }

    if (__builtin_expect(m4 != 0u, 0)) {
        unsigned int t4 = m4;
        while (t4) {
            int bit = __ffs(t4) - 1;
            t4 &= t4 - 1u;
            unsigned int bm = 1u << bit;
            float dw = (m5 & bm) ? ((m6 & bm) ? 6.0f : 4.0f) : 2.0f;
            float xv = f16_to_f32(sx8[bit & 7]);
            float xs = (neg_mask & bm) ? -xv : xv;
            if (bit < 8) s0 = fmaf(dw, xs, s0);
            else if (bit < 16) s1 = fmaf(dw, xs, s1);
            else s2 = fmaf(dw, xs, s2);
        }
    }

    acc0 = fmaf(s0, sc, acc0);
    acc1 = fmaf(s1, sc, acc1);
    acc2 = fmaf(s2, sc, acc2);
}

// Decode levels 2..6 for one tile
__device__ __forceinline__ void decode_levels_2_to_6(
    const L24SMetaCompact& mt,
    unsigned int m1,
    unsigned int r_rest,
    const unsigned int* __restrict__ s_binom,
    unsigned int& m2, unsigned int& m3, unsigned int& m4, unsigned int& m5, unsigned int& m6
) {
    m2 = 0u; m3 = 0u; m4 = 0u; m5 = 0u; m6 = 0u;
    const int k1 = (int)mt.k[0];
    const int k2 = (int)mt.k[1];
    if (k2 == 0) return;

    unsigned int d2 = (unsigned int)mt.dsub[0];
    unsigned int r2 = (d2 == 1u) ? r_rest : __umulhi(r_rest, mt.msub[0]);
    unsigned int t2 = r_rest - r2 * d2;
    unsigned int tmp = m1;
    int rk = k2;
    for (int j = k1 - 1; j >= 0; --j) {
        int idx = 31 - __clz(tmp);
        tmp ^= (1u << idx);
        unsigned int c = s_binom[j * 25 + rk];
        unsigned int take = (r2 >= c) ? 1u : 0u;
        r2 -= take ? c : 0u;
        rk -= (int)take;
        m2 |= (take << idx);
    }

    const int k3 = (int)mt.k[2];
    if (k3 == 0) return;
    unsigned int d3 = (unsigned int)mt.dsub[1];
    unsigned int r3 = (d3 == 1u) ? t2 : __umulhi(t2, mt.msub[1]);
    unsigned int t3 = t2 - r3 * d3;
    tmp = m2;
    rk = k3;
    for (int j = k2 - 1; j >= 0; --j) {
        int idx = 31 - __clz(tmp);
        tmp ^= (1u << idx);
        unsigned int c = s_binom[j * 25 + rk];
        unsigned int take = (r3 >= c) ? 1u : 0u;
        r3 -= take ? c : 0u;
        rk -= (int)take;
        m3 |= (take << idx);
    }

    const unsigned int pk = (unsigned int)mt.k[3];
    const int k4 = (int)(pk & 3u);
    if (k4 == 0) return;
    unsigned int d4 = (unsigned int)mt.dsub[2];
    unsigned int r4 = (d4 == 1u) ? t3 : __umulhi(t3, mt.msub[2]);
    unsigned int t4 = t3 - r4 * d4;
    tmp = m3;
    rk = k4;
    for (int j = k3 - 1; j >= 0; --j) {
        int idx = 31 - __clz(tmp);
        tmp ^= (1u << idx);
        unsigned int c = s_binom[j * 25 + rk];
        unsigned int take = (r4 >= c) ? 1u : 0u;
        r4 -= take ? c : 0u;
        rk -= (int)take;
        m4 |= (take << idx);
    }

    const int k5 = (int)((pk >> 2) & 3u);
    if (k5 == 0) return;
    unsigned int d5 = ((pk >> 5) & 3u) + 1u;
    unsigned int r5 = (d5 == 1u) ? t4 : __umulhi(t4, mt.msub[3]);
    unsigned int r6 = t4 - r5 * d5;
    tmp = m4;
    rk = k5;
    for (int j = k4 - 1; j >= 0; --j) {
        int idx = 31 - __clz(tmp);
        tmp ^= (1u << idx);
        unsigned int c = s_binom[j * 25 + rk];
        unsigned int take = (r5 >= c) ? 1u : 0u;
        r5 -= take ? c : 0u;
        rk -= (int)take;
        m5 |= (take << idx);
    }

    const int k6 = (int)((pk >> 4) & 1u);
    if (k6 == 0) return;
    tmp = m5;
    rk = k6;
    for (int j = k5 - 1; j >= 0; --j) {
        int idx = 31 - __clz(tmp);
        tmp ^= (1u << idx);
        unsigned int c = s_binom[j * 25 + rk];
        unsigned int take = (r6 >= c) ? 1u : 0u;
        r6 -= take ? c : 0u;
        rk -= (int)take;
        m6 |= (take << idx);
    }
}

// 2x INTERLEAVED (ILP=2!) Algebraic Decode of TWO 24D tiles simultaneously -> hides SMEM latency!
__device__ __forceinline__ void decode_l24s_pair_dot3x8_f16(
    unsigned int loA, unsigned short hiA, float gainA, const unsigned short* __restrict__ sxA,
    unsigned int loB, unsigned short hiB, float gainB, const unsigned short* __restrict__ sxB,
    const unsigned short* __restrict__ s_glo,
    const unsigned short* __restrict__ s_ghi,
    const unsigned int* __restrict__ s_binom,
    const unsigned long long* __restrict__ s_off,
    const L24SMetaCompact* __restrict__ s_meta,
    float& acc0, float& acc1, float& acc2
) {
    unsigned int gA = loA & 0xFFFu;
    unsigned int gB = loB & 0xFFFu;
    unsigned long long RA = ((unsigned long long)(loA >> 12)) | (((unsigned long long)hiA) << 20);
    unsigned long long RB = ((unsigned long long)(loB >> 12)) | (((unsigned long long)hiB) << 20);

    // Interleaved 8-step binary search for A and B
    int lo_a = 0, hi_a = L24S_M - 1;
    int lo_b = 0, hi_b = L24S_M - 1;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int mid_a = (lo_a + hi_a + 1) >> 1;
        int mid_b = (lo_b + hi_b + 1) >> 1;
        unsigned long long oa = s_off[mid_a];
        unsigned long long ob = s_off[mid_b];
        if (RA >= oa) lo_a = mid_a; else hi_a = mid_a - 1;
        if (RB >= ob) lo_b = mid_b; else hi_b = mid_b - 1;
    }
    const unsigned long long remA = RA - s_off[lo_a];
    const unsigned long long remB = RB - s_off[lo_b];
    const L24SMetaCompact& mtA = s_meta[lo_a];
    const L24SMetaCompact& mtB = s_meta[lo_b];

    unsigned int r1A, rrA, r1B, rrB;
    if (mtA.d1 == 1u) { r1A = (unsigned int)remA; rrA = 0u; }
    else { unsigned long long q = __umul64hi(remA, mtA.m1); r1A = (unsigned int)q; rrA = (unsigned int)(remA - q * (unsigned long long)mtA.d1); }
    if (mtB.d1 == 1u) { r1B = (unsigned int)remB; rrB = 0u; }
    else { unsigned long long q = __umul64hi(remB, mtB.m1); r1B = (unsigned int)q; rrB = (unsigned int)(remB - q * (unsigned long long)mtB.d1); }

    // Interleaved Level-1 24-step unrank (2 independent SMEM chains in flight simultaneously!)
    unsigned int m1A = 0u, m1B = 0u;
    int rkA = (int)mtA.k[0];
    int rkB = (int)mtB.k[0];
    #pragma unroll
    for (int i = 23; i >= 0; --i) {
        unsigned int cA = s_binom[i * 25 + rkA];
        unsigned int cB = s_binom[i * 25 + rkB];
        unsigned int tA = (r1A >= cA) ? 1u : 0u;
        unsigned int tB = (r1B >= cB) ? 1u : 0u;
        r1A -= tA ? cA : 0u;
        r1B -= tB ? cB : 0u;
        rkA -= (int)tA;
        rkB -= (int)tB;
        m1A |= (tA << i);
        m1B |= (tB << i);
    }

    unsigned int m2A, m3A, m4A, m5A, m6A;
    unsigned int m2B, m3B, m4B, m5B, m6B;
    decode_levels_2_to_6(mtA, m1A, rrA, s_binom, m2A, m3A, m4A, m5A, m6A);
    decode_levels_2_to_6(mtB, m1B, rrB, s_binom, m2B, m3B, m4B, m5B, m6B);

    unsigned int negA = decode_golay_256b(gA, s_glo, s_ghi) ^ m1A ^ m2A ^ m3A ^ m4A ^ m5A ^ m6A;
    unsigned int negB = decode_golay_256b(gB, s_glo, s_ghi) ^ m1B ^ m2B ^ m3B ^ m4B ^ m5B ^ m6B;

    apply_masks_dot3x8_f16(m1A, m2A, m3A, m4A, m5A, m6A, negA, gainA * mtA.inv_norm, sxA, acc0, acc1, acc2);
    apply_masks_dot3x8_f16(m1B, m2B, m3B, m4B, m5B, m6B, negB, gainB * mtB.inv_norm, sxB, acc0, acc1, acc2);
}

// =========================================================================
// 1. ZERO-SYNC 14.5KB-SMEM L24S MoE gate_up GEMV (v2, ILP=2, 100% Occupancy!)
//    Grid: (22, 8, 1) -> 16 3-row groups/block (2 groups/warp), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void l24s_moe_gate_up_nosync(
    const unsigned short* __restrict__ x_rot_bf16,
    const unsigned int* __restrict__ slab_lo,
    const unsigned short* __restrict__ slab_hi,
    const unsigned int* __restrict__ slab_g6,
    const unsigned short* __restrict__ slab_gb,
    const unsigned int* __restrict__ cpu_lo,
    const unsigned short* __restrict__ cpu_hi,
    const unsigned int* __restrict__ cpu_g6,
    const unsigned short* __restrict__ cpu_gb,
    const long long* __restrict__ top_k_idx,
    const int* __restrict__ slot_table_L,
    int* __restrict__ trace_out,
    float* __restrict__ out_f32
) {
    __shared__ unsigned short s_glo[64];
    __shared__ unsigned short s_ghi[64];
    __shared__ unsigned int s_binom[600];
    __shared__ unsigned long long s_off[L24S_M + 1];
    __shared__ L24SMetaCompact s_meta[L24S_M];
    __shared__ unsigned short sx[2048];  // fp16 -> 4 KB! Total SMEM = 14.5 KB!

    const int tid = threadIdx.x;
    load_l24s_smem_v2(s_glo, s_ghi, s_binom, s_off, s_meta);
    for (int i = tid; i < 2048; i += 256) sx[i] = f32_to_f16(bf16_to_f32(x_rot_bf16[i]));
    __syncthreads();

    const int exp_k = blockIdx.y;
    const int eidx  = (int)top_k_idx[exp_k];
    const int slot  = slot_table_L[eidx];
    if (blockIdx.x == 0 && tid == 0 && trace_out != nullptr) {
        trace_out[exp_k] = eidx;
    }

    const bool in_vram = (slot >= 0);
    const size_t base_e = (size_t)(in_vram ? slot : eidx);
    const unsigned int* __restrict__ p_lo   = in_vram ? slab_lo : cpu_lo;
    const unsigned short* __restrict__ p_hi = in_vram ? slab_hi : cpu_hi;
    const unsigned int* __restrict__ p_g6   = in_vram ? slab_g6 : cpu_g6;
    const unsigned short* __restrict__ p_gb = in_vram ? slab_gb : cpu_gb;

    const float g_lo   = f16_to_f32(__ldg(&p_gb[base_e * 2u + 0u]));
    const float g_step = f16_to_f32(__ldg(&p_gb[base_e * 2u + 1u]));

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg_base = blockIdx.x * 16 + warp;

    for (int it = 0; it < 2; ++it) {
        const int rg = rg_base + it * 8;
        if (rg >= 342) break;

        const size_t row_off = (base_e * 342u + (size_t)rg) * 256u;
        const unsigned int* g_row = p_g6 + (base_e * 342u + (size_t)rg) * 48u;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
        // 4 pairs of tiles per lane = 8 tiles/lane (ILP=2!)
        for (int p = 0; p < 4; ++p) {
            const int tA = (p * 2) * 32 + lane;
            const int tB = (p * 2 + 1) * 32 + lane;
            const unsigned int loA = __ldg(&p_lo[row_off + tA]);
            const unsigned short hiA = __ldg(&p_hi[row_off + tA]);
            const float gainA = fmaf((float)unpack_gain6(g_row, tA), g_step, g_lo);

            const unsigned int loB = __ldg(&p_lo[row_off + tB]);
            const unsigned short hiB = __ldg(&p_hi[row_off + tB]);
            const float gainB = fmaf((float)unpack_gain6(g_row, tB), g_step, g_lo);

            decode_l24s_pair_dot3x8_f16(
                loA, hiA, gainA, sx + tA * 8,
                loB, hiB, gainB, sx + tB * 8,
                s_glo, s_ghi, s_binom, s_off, s_meta,
                acc0, acc1, acc2
            );
        }

        acc0 = warp_reduce_sum(acc0);
        acc1 = warp_reduce_sum(acc1);
        acc2 = warp_reduce_sum(acc2);
        if (lane == 0) {
            const int r0 = rg * 3;
            float* dst = out_f32 + exp_k * 1024;
            dst[r0] = acc0;
            if (r0 + 1 < 1024) dst[r0 + 1] = acc1;
            if (r0 + 2 < 1024) dst[r0 + 2] = acc2;
        }
    }
}

// =========================================================================
// 2. ZERO-SYNC 18.5KB-SMEM L24S MoE down_proj + Top-8 Reduction (v2, ILP=2!)
//    Grid: (86, 1, 1) -> 8 3-row groups/block (1 group/warp -> saturates all 58 SMs!)
// =========================================================================
extern "C" __global__ void l24s_moe_down_reduce_nosync(
    const unsigned short* __restrict__ h_rot_f16,
    const unsigned int* __restrict__ slab_lo,
    const unsigned short* __restrict__ slab_hi,
    const unsigned int* __restrict__ slab_g6,
    const unsigned short* __restrict__ slab_gb,
    const unsigned int* __restrict__ cpu_lo,
    const unsigned short* __restrict__ cpu_hi,
    const unsigned int* __restrict__ cpu_g6,
    const unsigned short* __restrict__ cpu_gb,
    const long long* __restrict__ top_k_idx,
    const unsigned short* __restrict__ top_k_w_bf16,
    const int* __restrict__ slot_table_L,
    unsigned short* __restrict__ out_bf16
) {
    __shared__ unsigned short s_glo[64];
    __shared__ unsigned short s_ghi[64];
    __shared__ unsigned int s_binom[600];
    __shared__ unsigned long long s_off[L24S_M + 1];
    __shared__ L24SMetaCompact s_meta[L24S_M];
    __shared__ unsigned short sh[8 * 512];  // 8 KB -> 18.5 KB total SMEM (5 blocks/SM!)
    __shared__ int s_eidx[8];
    __shared__ int s_slot[8];
    __shared__ float s_wt[8];
    __shared__ float s_glo_e[8];
    __shared__ float s_gstep_e[8];

    const int tid = threadIdx.x;
    load_l24s_smem_v2(s_glo, s_ghi, s_binom, s_off, s_meta);
    for (int i = tid; i < 8 * 512; i += 256) sh[i] = h_rot_f16[i];
    if (tid < 8) {
        int e = (int)top_k_idx[tid];
        int sl = slot_table_L[e];
        s_eidx[tid] = e;
        s_slot[tid] = sl;
        s_wt[tid] = bf16_to_f32(top_k_w_bf16[tid]);
        const bool in_vram = (sl >= 0);
        const size_t be = (size_t)(in_vram ? sl : e);
        const unsigned short* p_gb = in_vram ? slab_gb : cpu_gb;
        s_glo_e[tid]   = f16_to_f32(__ldg(&p_gb[be * 2u + 0u]));
        s_gstep_e[tid] = f16_to_f32(__ldg(&p_gb[be * 2u + 1u]));
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = blockIdx.x * 8 + warp;
    if (rg >= 683) return;

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f;
    for (int k = 0; k < 8; ++k) {
        const int sl = s_slot[k];
        const bool in_vram = (sl >= 0);
        const size_t be = (size_t)(in_vram ? sl : s_eidx[k]);
        const unsigned int* __restrict__ p_lo   = in_vram ? slab_lo : cpu_lo;
        const unsigned short* __restrict__ p_hi = in_vram ? slab_hi : cpu_hi;
        const unsigned int* __restrict__ p_g6   = in_vram ? slab_g6 : cpu_g6;

        const size_t row_off = (be * 683u + (size_t)rg) * 64u;
        const unsigned int* g_row = p_g6 + (be * 683u + (size_t)rg) * 12u;
        const unsigned short* xh = sh + k * 512;
        const float gl = s_glo_e[k];
        const float gs = s_gstep_e[k];

        // Exact 1 pair per lane (tA = lane, tB = lane + 32 -> covers all 64 tiles with ILP=2!)
        const int tA = lane;
        const int tB = lane + 32;
        const unsigned int loA = __ldg(&p_lo[row_off + tA]);
        const unsigned short hiA = __ldg(&p_hi[row_off + tA]);
        const float gainA = fmaf((float)unpack_gain6(g_row, tA), gs, gl);

        const unsigned int loB = __ldg(&p_lo[row_off + tB]);
        const unsigned short hiB = __ldg(&p_hi[row_off + tB]);
        const float gainB = fmaf((float)unpack_gain6(g_row, tB), gs, gl);

        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f;
        decode_l24s_pair_dot3x8_f16(
            loA, hiA, gainA, xh + tA * 8,
            loB, hiB, gainB, xh + tB * 8,
            s_glo, s_ghi, s_binom, s_off, s_meta,
            e0, e1, e2
        );
        const float wt = s_wt[k];
        tot0 = fmaf(wt, e0, tot0);
        tot1 = fmaf(wt, e1, tot1);
        tot2 = fmaf(wt, e2, tot2);
    }

    tot0 = warp_reduce_sum(tot0);
    tot1 = warp_reduce_sum(tot1);
    tot2 = warp_reduce_sum(tot2);
    if (lane == 0) {
        const int r0 = rg * 3;
        out_bf16[r0] = f32_to_bf16(tot0);
        if (r0 + 1 < 2048) out_bf16[r0 + 1] = f32_to_bf16(tot1);
        if (r0 + 2 < 2048) out_bf16[r0 + 2] = f32_to_bf16(tot2);
    }
}

// =========================================================================
// 3. Unique-Expert Deduplicated Batched L24S MoE gate_up (B in 1..4 for MTP!)
//    Grid: (22, 32, 1), Block: (256, 1, 1) -> 26.5 KB static SMEM!
//    Decodes each unique expert tile ONCE across all tokens sharing it!
// =========================================================================
__device__ __forceinline__ void apply_masks_dot3x8_multi_f16(
    unsigned int m1, unsigned int m2, unsigned int m3,
    unsigned int m4, unsigned int m5, unsigned int m6,
    unsigned int neg_mask,
    float sc,
    const unsigned short* __restrict__ sx_base, // stride `sx_stride` per token b
    size_t sx_stride,
    int col_off,
    const int* act_b,
    int n_act,
    float acc0[4], float acc1[4], float acc2[4]
) {
    float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float s2[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned int bit0 = 1u << i;
        float w0 = (m1 & bit0) ? 3.0f : 1.0f;
        w0 = (m2 & bit0) ? 5.0f : w0;
        w0 = (m3 & bit0) ? 7.0f : w0;
        if (neg_mask & bit0) w0 = -w0;

        const unsigned int bit1 = 1u << (i + 8);
        float w1 = (m1 & bit1) ? 3.0f : 1.0f;
        w1 = (m2 & bit1) ? 5.0f : w1;
        w1 = (m3 & bit1) ? 7.0f : w1;
        if (neg_mask & bit1) w1 = -w1;

        const unsigned int bit2 = 1u << (i + 16);
        float w2 = (m1 & bit2) ? 3.0f : 1.0f;
        w2 = (m2 & bit2) ? 5.0f : w2;
        w2 = (m3 & bit2) ? 7.0f : w2;
        if (neg_mask & bit2) w2 = -w2;

        for (int ai = 0; ai < n_act; ++ai) {
            float xv = f16_to_f32(sx_base[(size_t)act_b[ai] * sx_stride + (size_t)(col_off + i)]);
            s0[ai] = fmaf(w0, xv, s0[ai]);
            s1[ai] = fmaf(w1, xv, s1[ai]);
            s2[ai] = fmaf(w2, xv, s2[ai]);
        }
    }

    if (__builtin_expect(m4 != 0u, 0)) {
        unsigned int t4 = m4;
        while (t4) {
            int bit = __ffs(t4) - 1;
            t4 &= t4 - 1u;
            unsigned int bm = 1u << bit;
            float dw = (m5 & bm) ? ((m6 & bm) ? 6.0f : 4.0f) : 2.0f;
            if (neg_mask & bm) dw = -dw;
            int ci = col_off + (bit & 7);
            for (int ai = 0; ai < n_act; ++ai) {
                float xv = f16_to_f32(sx_base[(size_t)act_b[ai] * sx_stride + (size_t)ci]);
                if (bit < 8) s0[ai] = fmaf(dw, xv, s0[ai]);
                else if (bit < 16) s1[ai] = fmaf(dw, xv, s1[ai]);
                else s2[ai] = fmaf(dw, xv, s2[ai]);
            }
        }
    }

    for (int ai = 0; ai < n_act; ++ai) {
        acc0[ai] = fmaf(s0[ai], sc, acc0[ai]);
        acc1[ai] = fmaf(s1[ai], sc, acc1[ai]);
        acc2[ai] = fmaf(s2[ai], sc, acc2[ai]);
    }
}

__device__ __forceinline__ void decode_one_tile_masks(
    unsigned int clo, unsigned short chi,
    const unsigned short* __restrict__ s_glo,
    const unsigned short* __restrict__ s_ghi,
    const unsigned int* __restrict__ s_binom,
    const unsigned long long* __restrict__ s_off,
    const L24SMetaCompact* __restrict__ s_meta,
    unsigned int& m1, unsigned int& m2, unsigned int& m3,
    unsigned int& m4, unsigned int& m5, unsigned int& m6,
    unsigned int& neg_mask,
    float& inv_norm
) {
    unsigned int g_idx = clo & 0xFFFu;
    unsigned long long R = ((unsigned long long)(clo >> 12)) | (((unsigned long long)chi) << 20);
    int lo = 0, hi = L24S_M - 1;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int mid = (lo + hi + 1) >> 1;
        if (R >= s_off[mid]) lo = mid;
        else hi = mid - 1;
    }
    const unsigned long long rem = R - s_off[lo];
    const L24SMetaCompact& mt = s_meta[lo];
    inv_norm = mt.inv_norm;

    unsigned int r1, rr;
    if (mt.d1 == 1u) { r1 = (unsigned int)rem; rr = 0u; }
    else { unsigned long long q = __umul64hi(rem, mt.m1); r1 = (unsigned int)q; rr = (unsigned int)(rem - q * (unsigned long long)mt.d1); }

    m1 = 0u;
    int rk = (int)mt.k[0];
    #pragma unroll
    for (int i = 23; i >= 0; --i) {
        unsigned int c = s_binom[i * 25 + rk];
        unsigned int take = (r1 >= c) ? 1u : 0u;
        r1 -= take ? c : 0u;
        rk -= (int)take;
        m1 |= (take << i);
    }
    decode_levels_2_to_6(mt, m1, rr, s_binom, m2, m3, m4, m5, m6);
    neg_mask = decode_golay_256b(g_idx, s_glo, s_ghi) ^ m1 ^ m2 ^ m3 ^ m4 ^ m5 ^ m6;
}

extern "C" __global__ void l24s_moe_gate_up_batched(
    const unsigned short* __restrict__ x_rot_bf16, // [B, 2048] bf16
    const unsigned int* __restrict__ slab_lo,
    const unsigned short* __restrict__ slab_hi,
    const unsigned int* __restrict__ slab_g6,
    const unsigned short* __restrict__ slab_gb,
    const unsigned int* __restrict__ cpu_lo,
    const unsigned short* __restrict__ cpu_hi,
    const unsigned int* __restrict__ cpu_g6,
    const unsigned short* __restrict__ cpu_gb,
    const int* __restrict__ unique_eidx,           // [32]
    const int* __restrict__ unique_mask,           // [32]
    const int* __restrict__ slot_table_L,          // [256]
    int B,
    float* __restrict__ out_f32                    // [32, 4, 1024]
) {
    const int u = blockIdx.y;
    const int eidx = unique_eidx[u];
    if (eidx < 0) return;
    const int mask = unique_mask[u];

    __shared__ unsigned short s_glo[64];
    __shared__ unsigned short s_ghi[64];
    __shared__ unsigned int s_binom[600];
    __shared__ unsigned long long s_off[L24S_M + 1];
    __shared__ L24SMetaCompact s_meta[L24S_M];
    __shared__ unsigned short sx[4 * 2048];        // 16 KB -> 26.5 KB static SMEM!

    const int tid = threadIdx.x;
    load_l24s_smem_v2(s_glo, s_ghi, s_binom, s_off, s_meta);
    for (int b = 0; b < B; ++b) {
        if ((mask >> b) & 1) {
            for (int i = tid; i < 2048; i += 256) {
                sx[b * 2048 + i] = f32_to_f16(bf16_to_f32(x_rot_bf16[b * 2048 + i]));
            }
        }
    }
    __syncthreads();

    int act_b[4];
    int n_act = 0;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        if (b < B && ((mask >> b) & 1)) act_b[n_act++] = b;
    }

    const int slot = slot_table_L[eidx];
    const bool in_vram = (slot >= 0);
    const size_t base_e = (size_t)(in_vram ? slot : eidx);
    const unsigned int* __restrict__ p_lo   = in_vram ? slab_lo : cpu_lo;
    const unsigned short* __restrict__ p_hi = in_vram ? slab_hi : cpu_hi;
    const unsigned int* __restrict__ p_g6   = in_vram ? slab_g6 : cpu_g6;
    const unsigned short* __restrict__ p_gb = in_vram ? slab_gb : cpu_gb;

    const float g_lo   = f16_to_f32(__ldg(&p_gb[base_e * 2u + 0u]));
    const float g_step = f16_to_f32(__ldg(&p_gb[base_e * 2u + 1u]));

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg_base = blockIdx.x * 16 + warp;

    for (int it = 0; it < 2; ++it) {
        const int rg = rg_base + it * 8;
        if (rg >= 342) break;

        const size_t row_off = (base_e * 342u + (size_t)rg) * 256u;
        const unsigned int* g_row = p_g6 + (base_e * 342u + (size_t)rg) * 48u;

        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int s = 0; s < 8; ++s) {
            const int t = s * 32 + lane;
            const unsigned int clo = __ldg(&p_lo[row_off + t]);
            const unsigned short chi = __ldg(&p_hi[row_off + t]);
            const float gain = fmaf((float)unpack_gain6(g_row, t), g_step, g_lo);
            unsigned int m1, m2, m3, m4, m5, m6, neg_mask;
            float inv_n;
            decode_one_tile_masks(clo, chi, s_glo, s_ghi, s_binom, s_off, s_meta, m1, m2, m3, m4, m5, m6, neg_mask, inv_n);
            apply_masks_dot3x8_multi_f16(m1, m2, m3, m4, m5, m6, neg_mask, gain * inv_n, sx, 2048u, t * 8, act_b, n_act, acc0, acc1, acc2);
        }

        const int r0 = rg * 3;
        for (int ai = 0; ai < n_act; ++ai) {
            float v0 = warp_reduce_sum(acc0[ai]);
            float v1 = warp_reduce_sum(acc1[ai]);
            float v2 = warp_reduce_sum(acc2[ai]);
            if (lane == 0) {
                float* dst = out_f32 + ((size_t)u * 4u + (size_t)act_b[ai]) * 1024u;
                dst[r0] = v0;
                if (r0 + 1 < 1024) dst[r0 + 1] = v1;
                if (r0 + 2 < 1024) dst[r0 + 2] = v2;
            }
        }
    }
}

// =========================================================================
// 4. Unique-Expert Deduplicated Batched L24S MoE down_reduce (B in 1..4!)
//    Grid: (86, 1, 1), Block: (256, 1, 1) -> ONLY 10.5 KB static SMEM!
// =========================================================================
extern "C" __global__ void l24s_moe_down_reduce_batched(
    const unsigned short* __restrict__ h_rot_f16,  // [32, 4, 512]
    const unsigned int* __restrict__ slab_lo,
    const unsigned short* __restrict__ slab_hi,
    const unsigned int* __restrict__ slab_g6,
    const unsigned short* __restrict__ slab_gb,
    const unsigned int* __restrict__ cpu_lo,
    const unsigned short* __restrict__ cpu_hi,
    const unsigned int* __restrict__ cpu_g6,
    const unsigned short* __restrict__ cpu_gb,
    const int* __restrict__ unique_eidx,           // [32]
    const int* __restrict__ unique_mask,           // [32]
    const float* __restrict__ unique_w,            // [32, 4]
    const int* __restrict__ num_unique,            // [1]
    const int* __restrict__ slot_table_L,          // [256]
    int B,
    unsigned short* __restrict__ out_bf16          // [B, 2048]
) {
    __shared__ unsigned short s_glo[64];
    __shared__ unsigned short s_ghi[64];
    __shared__ unsigned int s_binom[600];
    __shared__ unsigned long long s_off[L24S_M + 1];
    __shared__ L24SMetaCompact s_meta[L24S_M];

    load_l24s_smem_v2(s_glo, s_ghi, s_binom, s_off, s_meta);
    __syncthreads();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = blockIdx.x * 8 + warp;
    if (rg >= 683) return;

    const int U = num_unique[0];
    float tot0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float tot1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float tot2[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int u = 0; u < U; ++u) {
        const int eidx = unique_eidx[u];
        const int mask = unique_mask[u];
        const int slot = slot_table_L[eidx];
        const bool in_vram = (slot >= 0);
        const size_t be = (size_t)(in_vram ? slot : eidx);
        const unsigned int* __restrict__ p_lo   = in_vram ? slab_lo : cpu_lo;
        const unsigned short* __restrict__ p_hi = in_vram ? slab_hi : cpu_hi;
        const unsigned int* __restrict__ p_g6   = in_vram ? slab_g6 : cpu_g6;
        const unsigned short* __restrict__ p_gb = in_vram ? slab_gb : cpu_gb;

        const float gl = f16_to_f32(__ldg(&p_gb[be * 2u + 0u]));
        const float gs = f16_to_f32(__ldg(&p_gb[be * 2u + 1u]));
        const size_t row_off = (be * 683u + (size_t)rg) * 64u;
        const unsigned int* g_row = p_g6 + (be * 683u + (size_t)rg) * 12u;
        const unsigned short* h_u = h_rot_f16 + (size_t)u * (4u * 512u);

        int act_b[4];
        int n_act = 0;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < B && ((mask >> b) & 1)) act_b[n_act++] = b;
        }

        float e0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float e1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float e2[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int t = s * 32 + lane;
            const unsigned int clo = __ldg(&p_lo[row_off + t]);
            const unsigned short chi = __ldg(&p_hi[row_off + t]);
            const float gain = fmaf((float)unpack_gain6(g_row, t), gs, gl);
            unsigned int m1, m2, m3, m4, m5, m6, neg_mask;
            float inv_n;
            decode_one_tile_masks(clo, chi, s_glo, s_ghi, s_binom, s_off, s_meta, m1, m2, m3, m4, m5, m6, neg_mask, inv_n);
            apply_masks_dot3x8_multi_f16(m1, m2, m3, m4, m5, m6, neg_mask, gain * inv_n, h_u, 512u, t * 8, act_b, n_act, e0, e1, e2);
        }

        for (int ai = 0; ai < n_act; ++ai) {
            int b = act_b[ai];
            float wt = unique_w[u * 4 + b];
            tot0[b] = fmaf(wt, e0[ai], tot0[b]);
            tot1[b] = fmaf(wt, e1[ai], tot1[b]);
            tot2[b] = fmaf(wt, e2[ai], tot2[b]);
        }
    }

    const int r0 = rg * 3;
    for (int b = 0; b < B; ++b) {
        float v0 = warp_reduce_sum(tot0[b]);
        float v1 = warp_reduce_sum(tot1[b]);
        float v2 = warp_reduce_sum(tot2[b]);
        if (lane == 0) {
            unsigned short* dst = out_bf16 + (size_t)b * 2048u;
            dst[r0] = f32_to_bf16(v0);
            if (r0 + 1 < 2048) dst[r0 + 1] = f32_to_bf16(v1);
            if (r0 + 2 < 2048) dst[r0 + 2] = f32_to_bf16(v2);
        }
    }
}

// =========================================================================
// 5. Fast Prefill Matrix Decoder: L24S [R3, K8] -> BF16 [M, K] (10.5 KB SMEM!)
//    Grid: (R3, 1, 1), Block: (K8, 1, 1) (256 for gate_up, 64 for down_proj)
// =========================================================================
extern "C" __global__ void l24s_decode_matrix_bf16(
    const unsigned int* __restrict__ in_lo,     // [R3, K8]
    const unsigned short* __restrict__ in_hi,   // [R3, K8]
    const unsigned int* __restrict__ in_g6,     // [R3, K8 * 3 / 16]
    const unsigned short* __restrict__ in_gb,   // [2] fp16
    unsigned short* __restrict__ out_bf16,      // [M, K]
    int M, int R3, int K8
) {
    __shared__ unsigned short s_glo[64];
    __shared__ unsigned short s_ghi[64];
    __shared__ unsigned int s_binom[600];
    __shared__ unsigned long long s_off[L24S_M + 1];
    __shared__ L24SMetaCompact s_meta[L24S_M];

    load_l24s_smem_v2(s_glo, s_ghi, s_binom, s_off, s_meta);
    __syncthreads();

    const int rg = blockIdx.x;
    const int t = threadIdx.x;
    if (rg >= R3 || t >= K8) return;

    const float g_lo = f16_to_f32(in_gb[0]);
    const float g_step = f16_to_f32(in_gb[1]);
    const size_t idx = (size_t)rg * (size_t)K8 + (size_t)t;
    const unsigned int clo = in_lo[idx];
    const unsigned short chi = in_hi[idx];
    const unsigned int* g_row = in_g6 + (size_t)rg * (size_t)((K8 * 3) >> 4);
    const float gain = fmaf((float)unpack_gain6(g_row, t), g_step, g_lo);

    unsigned int m1, m2, m3, m4, m5, m6, neg_mask;
    float inv_n;
    decode_one_tile_masks(clo, chi, s_glo, s_ghi, s_binom, s_off, s_meta, m1, m2, m3, m4, m5, m6, neg_mask, inv_n);
    const float sc = gain * inv_n;

    const int K = K8 * 8;
    const int r0 = rg * 3;
    const int c0 = t * 8;
    #pragma unroll
    for (int rr = 0; rr < 3; ++rr) {
        if (r0 + rr >= M) break;
        unsigned short* dst = out_bf16 + (size_t)(r0 + rr) * (size_t)K + (size_t)c0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int bit = rr * 8 + i;
            unsigned int bm = 1u << bit;
            int a = 1 + 2 * (int)(((m1 >> bit) & 1u) + ((m2 >> bit) & 1u) + ((m3 >> bit) & 1u)
                                + ((m4 >> bit) & 1u) + ((m5 >> bit) & 1u) + ((m6 >> bit) & 1u));
            float w = (neg_mask & bm) ? -(float)a : (float)a;
            dst[i] = f32_to_bf16(w * sc);
        }
    }
}
"""


class L24SCudaKernels:
    _inst = None

    @classmethod
    def get(cls) -> "L24SCudaKernels":
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst

    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device)
        self.mod = CudaModule(_build_gemv_v2_source())
        self.fn_gu = self.mod.get_func("l24s_moe_gate_up_nosync")
        self.fn_dn = self.mod.get_func("l24s_moe_down_reduce_nosync")
        self.fn_gu_b = self.mod.get_func("l24s_moe_gate_up_batched")
        self.fn_dn_b = self.mod.get_func("l24s_moe_down_reduce_batched")
        self.fn_dec_mat = self.mod.get_func("l24s_decode_matrix_bf16")
        self._gu_buf = torch.empty((8, 1024), dtype=torch.float32, device=self.device)
        self._h_buf = torch.empty((8, 512), dtype=torch.float16, device=self.device)
        self._out_buf = torch.empty((1, 2048), dtype=torch.bfloat16, device=self.device)
        self._gu_b_buf = torch.empty((32, 4, 1024), dtype=torch.float32, device=self.device)
        self._h_b_buf = torch.empty((32, 4, 512), dtype=torch.float16, device=self.device)
        self._out_b_buf = torch.empty((4, 2048), dtype=torch.bfloat16, device=self.device)

    def decode_matrix_bf16(
        self, lo: torch.Tensor, hi: torch.Tensor, g6: torch.Tensor, gb: torch.Tensor, M: int
    ) -> torch.Tensor:
        """Fast GPU prefill dequant of a single L24S expert [R3, K8] -> BF16 [M, K8*8]."""
        R3, K8 = lo.shape
        out = torch.empty((M, K8 * 8), dtype=torch.bfloat16, device=self.device)
        stream = torch.cuda.current_stream().cuda_stream
        self.mod.launch(
            self.fn_dec_mat, (R3, 1, 1), (max(K8, 256), 1, 1), 0, stream,
            (
                ctypes.c_void_p(lo.data_ptr()),
                ctypes.c_void_p(hi.data_ptr()),
                ctypes.c_void_p(g6.data_ptr()),
                ctypes.c_void_p(gb.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_int(M),
                ctypes.c_int(R3),
                ctypes.c_int(K8),
            ),
        )
        return out

    def moe_forward_nosync(
        self, x_rot_bf16, eker,
        slab_gu_lo, slab_gu_hi, slab_gu_g6, slab_gu_gb,
        slab_dn_lo, slab_dn_hi, slab_dn_g6, slab_dn_gb,
        cpu_gu_lo, cpu_gu_hi, cpu_gu_g6, cpu_gu_gb,
        cpu_dn_lo, cpu_dn_hi, cpu_dn_g6, cpu_dn_gb,
        top_k_idx, top_k_w_bf16, slot_table_L, trace_out,
    ) -> torch.Tensor:
        """Complete zero-sync single-token (B=1, top_k=8) L24S MoE forward pass!"""
        self.moe_gate_up_nosync(
            x_rot_bf16, slab_gu_lo, slab_gu_hi, slab_gu_g6, slab_gu_gb,
            cpu_gu_lo, cpu_gu_hi, cpu_gu_g6, cpu_gu_gb,
            top_k_idx, slot_table_L, trace_out, self._gu_buf,
        )
        stream = torch.cuda.current_stream().cuda_stream
        eker.mod.launch(
            eker.fn_silu_fwht, (8, 1, 1), (256, 1, 1), 0, stream,
            (ctypes.c_void_p(self._gu_buf.data_ptr()), ctypes.c_void_p(self._h_buf.data_ptr())),
        )
        out = torch.empty((1, 2048), dtype=torch.bfloat16, device=self.device)
        return self.moe_down_reduce_nosync(
            self._h_buf, slab_dn_lo, slab_dn_hi, slab_dn_g6, slab_dn_gb,
            cpu_dn_lo, cpu_dn_hi, cpu_dn_g6, cpu_dn_gb,
            top_k_idx, top_k_w_bf16, slot_table_L, out,
        )

    def moe_forward_batched_nosync(
        self, x_rot_bf16, pk,
        slab_gu_lo, slab_gu_hi, slab_gu_g6, slab_gu_gb,
        slab_dn_lo, slab_dn_hi, slab_dn_g6, slab_dn_gb,
        cpu_gu_lo, cpu_gu_hi, cpu_gu_g6, cpu_gu_gb,
        cpu_dn_lo, cpu_dn_hi, cpu_dn_g6, cpu_dn_gb,
        top_k_idx, top_k_w_bf16, slot_table_L, trace_batched_L, B: int,
    ) -> torch.Tensor:
        """Complete zero-sync unique-expert deduplicated batched (B in 1..4) L24S MoE forward for MTP!"""
        stream = torch.cuda.current_stream().cuda_stream
        pk.mod.launch(
            pk.fn_dedup, (1, 1, 1), (1, 1, 1), 0, stream,
            (
                ctypes.c_void_p(top_k_idx.data_ptr()),
                ctypes.c_void_p(top_k_w_bf16.data_ptr()),
                ctypes.c_void_p(pk.buf_ue.data_ptr()),
                ctypes.c_void_p(pk.buf_um.data_ptr()),
                ctypes.c_void_p(pk.buf_uw.data_ptr()),
                ctypes.c_void_p(pk.buf_nu.data_ptr()),
                ctypes.c_void_p(trace_batched_L.data_ptr() if trace_batched_L is not None else 0),
                ctypes.c_int(B),
            ),
        )
        self.mod.launch(
            self.fn_gu_b, (22, 32, 1), (256, 1, 1), 0, stream,
            (
                ctypes.c_void_p(x_rot_bf16.data_ptr()),
                ctypes.c_void_p(slab_gu_lo.data_ptr()),
                ctypes.c_void_p(slab_gu_hi.data_ptr()),
                ctypes.c_void_p(slab_gu_g6.data_ptr()),
                ctypes.c_void_p(slab_gu_gb.data_ptr()),
                ctypes.c_void_p(cpu_gu_lo),
                ctypes.c_void_p(cpu_gu_hi),
                ctypes.c_void_p(cpu_gu_g6),
                ctypes.c_void_p(cpu_gu_gb),
                ctypes.c_void_p(pk.buf_ue.data_ptr()),
                ctypes.c_void_p(pk.buf_um.data_ptr()),
                ctypes.c_void_p(slot_table_L.data_ptr()),
                ctypes.c_int(B),
                ctypes.c_void_p(self._gu_b_buf.data_ptr()),
            ),
        )
        pk.mod.launch(
            pk.fn_silu_b, (32, B, 1), (256, 1, 1), 0, stream,
            (
                ctypes.c_void_p(self._gu_b_buf.data_ptr()),
                ctypes.c_void_p(pk.buf_um.data_ptr()),
                ctypes.c_void_p(self._h_b_buf.data_ptr()),
            ),
        )
        out = torch.empty((B, 2048), dtype=torch.bfloat16, device=self.device)
        self.mod.launch(
            self.fn_dn_b, (86, 1, 1), (256, 1, 1), 0, stream,
            (
                ctypes.c_void_p(self._h_b_buf.data_ptr()),
                ctypes.c_void_p(slab_dn_lo.data_ptr()),
                ctypes.c_void_p(slab_dn_hi.data_ptr()),
                ctypes.c_void_p(slab_dn_g6.data_ptr()),
                ctypes.c_void_p(slab_dn_gb.data_ptr()),
                ctypes.c_void_p(cpu_dn_lo),
                ctypes.c_void_p(cpu_dn_hi),
                ctypes.c_void_p(cpu_dn_g6),
                ctypes.c_void_p(cpu_dn_gb),
                ctypes.c_void_p(pk.buf_ue.data_ptr()),
                ctypes.c_void_p(pk.buf_um.data_ptr()),
                ctypes.c_void_p(pk.buf_uw.data_ptr()),
                ctypes.c_void_p(pk.buf_nu.data_ptr()),
                ctypes.c_void_p(slot_table_L.data_ptr()),
                ctypes.c_int(B),
                ctypes.c_void_p(out.data_ptr()),
            ),
        )
        return out

    def moe_gate_up_nosync(
        self, x_rot_bf16, slab_lo, slab_hi, slab_g6, slab_gb,
        cpu_lo_ptr, cpu_hi_ptr, cpu_g6_ptr, cpu_gb_ptr,
        top_k_idx, slot_table_L, trace_out, out_f32=None,
    ):
        if out_f32 is None:
            out_f32 = self._gu_buf
        stream = torch.cuda.current_stream().cuda_stream
        self.mod.launch(
            self.fn_gu, (22, 8, 1), (256, 1, 1), 0, stream,
            (
                ctypes.c_void_p(x_rot_bf16.data_ptr()),
                ctypes.c_void_p(slab_lo.data_ptr()),
                ctypes.c_void_p(slab_hi.data_ptr()),
                ctypes.c_void_p(slab_g6.data_ptr()),
                ctypes.c_void_p(slab_gb.data_ptr()),
                ctypes.c_void_p(cpu_lo_ptr),
                ctypes.c_void_p(cpu_hi_ptr),
                ctypes.c_void_p(cpu_g6_ptr),
                ctypes.c_void_p(cpu_gb_ptr),
                ctypes.c_void_p(top_k_idx.data_ptr()),
                ctypes.c_void_p(slot_table_L.data_ptr()),
                ctypes.c_void_p(trace_out.data_ptr() if trace_out is not None else 0),
                ctypes.c_void_p(out_f32.data_ptr()),
            ),
        )
        return out_f32

    def moe_down_reduce_nosync(
        self, h_rot_f16, slab_lo, slab_hi, slab_g6, slab_gb,
        cpu_lo_ptr, cpu_hi_ptr, cpu_g6_ptr, cpu_gb_ptr,
        top_k_idx, top_k_w_bf16, slot_table_L, out_bf16=None,
    ):
        if out_bf16 is None:
            out_bf16 = self._out_buf
        stream = torch.cuda.current_stream().cuda_stream
        self.mod.launch(
            self.fn_dn, (86, 1, 1), (256, 1, 1), 0, stream,
            (
                ctypes.c_void_p(h_rot_f16.data_ptr()),
                ctypes.c_void_p(slab_lo.data_ptr()),
                ctypes.c_void_p(slab_hi.data_ptr()),
                ctypes.c_void_p(slab_g6.data_ptr()),
                ctypes.c_void_p(slab_gb.data_ptr()),
                ctypes.c_void_p(cpu_lo_ptr),
                ctypes.c_void_p(cpu_hi_ptr),
                ctypes.c_void_p(cpu_g6_ptr),
                ctypes.c_void_p(cpu_gb_ptr),
                ctypes.c_void_p(top_k_idx.data_ptr()),
                ctypes.c_void_p(top_k_w_bf16.data_ptr()),
                ctypes.c_void_p(slot_table_L.data_ptr()),
                ctypes.c_void_p(out_bf16.data_ptr()),
            ),
        )
        return out_bf16


def bench_and_verify():
    import torch.nn.functional as F
    from e8_cuda_kernels import E8CudaKernels
    from e8_codec import E8GPUContext

    print("=== L24S v2 (14.5 KB SMEM, 256B Linear Golay, ILP=2) Parity & Speed ===", flush=True)
    codec = L24SGPUCodec.get()
    lker = L24SCudaKernels.get()
    eker = E8CudaKernels.get()
    ectx = E8GPUContext("cuda")

    torch.manual_seed(7)
    W_gu = torch.randn((8, 1024, 2048), device="cuda", dtype=torch.float32) * 0.03
    W_dn = torch.randn((8, 2048, 512), device="cuda", dtype=torch.float32) * 0.03

    def pack_moe(W: torch.Tensor):
        E, M, K = W.shape
        M_pad = ((M + 2) // 3) * 3
        R3 = M_pad // 3
        K8 = K // 8
        lo_all = torch.empty((E, R3, K8), dtype=torch.int32, device="cuda")
        hi_all = torch.empty((E, R3, K8), dtype=torch.int16, device="cuda")
        g6_all = torch.empty((E, R3, (K8 // 16) * 3), dtype=torch.int32, device="cuda")
        gb_all = torch.empty((E, 2), dtype=torch.float16, device="cuda")
        W_hat = torch.empty_like(W)
        for e in range(E):
            Wp = torch.zeros((M_pad, K), device="cuda")
            Wp[:M] = W[e]
            V = Wp.view(R3, 3, K8, 8).permute(0, 2, 1, 3).reshape(-1, 24).contiguous()
            lo, hi, gi, _, (gl, gs) = codec.encode_vectors(V, n_radii=4)
            gl_h = float(torch.tensor(gl, dtype=torch.float16).item())
            gs_h = float(torch.tensor(gs, dtype=torch.float16).item())
            lo_all[e] = lo.view(R3, K8)
            hi_all[e] = hi.view(R3, K8)
            g6_all[e] = pack_6bit_gains(gi.view(R3, K8))
            gb_all[e, 0] = gl_h
            gb_all[e, 1] = gs_h
            p_dec = codec.decode_unit_vectors(lo, hi)
            gq = gl_h + gi.float() * gs_h
            W_hat[e] = (p_dec * gq.unsqueeze(1)).view(R3, K8, 3, 8).permute(0, 2, 1, 3).reshape(M_pad, K)[:M]
        return lo_all, hi_all, g6_all, gb_all, W_hat

    gu_lo, gu_hi, gu_g6, gu_gb, W_gu_ref = pack_moe(W_gu)
    dn_lo, dn_hi, dn_g6, dn_gb, W_dn_ref = pack_moe(W_dn)

    x_bf16 = torch.randn((1, 2048), device="cuda", dtype=torch.bfloat16)
    top_k_idx = torch.arange(8, dtype=torch.int64, device="cuda")
    top_k_w = F.softmax(torch.randn(8, device="cuda"), dim=0).to(torch.bfloat16)
    slot_table = torch.arange(256, dtype=torch.int32, device="cuda")
    trace = torch.zeros(8, dtype=torch.int32, device="cuda")

    out_gu = lker.moe_gate_up_nosync(x_bf16, gu_lo, gu_hi, gu_g6, gu_gb, 0, 0, 0, 0, top_k_idx, slot_table, trace)
    ref_gu = torch.stack([F.linear(x_bf16.float(), W_gu_ref[k])[0] for k in range(8)], dim=0)
    gu_rel = float(torch.linalg.norm(out_gu - ref_gu) / torch.linalg.norm(ref_gu))
    print(f"[PARITY] gate_up_nosync:     rel_err = {gu_rel:.2e} (fp16 sx)")
    assert gu_rel < 1e-3, f"gate_up parity failed: {gu_rel}"

    h_f16 = torch.randn((8, 512), device="cuda", dtype=torch.float16)
    out_dn = lker.moe_down_reduce_nosync(h_f16, dn_lo, dn_hi, dn_g6, dn_gb, 0, 0, 0, 0, top_k_idx, top_k_w, slot_table)
    ref_dn = sum(float(top_k_w[k].float()) * F.linear(h_f16[k:k+1].float(), W_dn_ref[k])[0] for k in range(8))
    dn_rel = float(torch.linalg.norm(out_dn[0].float() - ref_dn) / torch.linalg.norm(ref_dn))
    print(f"[PARITY] down_reduce_nosync: rel_err = {dn_rel:.2e} (bf16 out)")
    assert dn_rel < 5e-3, f"down_reduce parity failed: {dn_rel}"

    # Verify decode_matrix_bf16 (prefill path) AND Batched MTP B=3 (with shared + distinct experts!)
    from phase_mtp_kernels import PhaseMtpKernels
    from e8_codec import fwht_last_dim
    pk = PhaseMtpKernels.get()
    W_dec_gu0 = lker.decode_matrix_bf16(gu_lo[0], gu_hi[0], gu_g6[0], gu_gb[0], M=1024)
    dec_rel = float(torch.linalg.norm(W_dec_gu0.float() - W_gu_ref[0]) / torch.linalg.norm(W_gu_ref[0]))
    W_dec_dn0 = lker.decode_matrix_bf16(dn_lo[0], dn_hi[0], dn_g6[0], dn_gb[0], M=2048)
    dec_dn_rel = float(torch.linalg.norm(W_dec_dn0.float() - W_dn_ref[0]) / torch.linalg.norm(W_dn_ref[0]))
    print(f"[PARITY] decode_matrix_bf16: gu={dec_rel:.2e}, dn={dec_dn_rel:.2e} (bf16)")
    assert dec_rel < 5e-3 and dec_dn_rel < 5e-3

    # Full B=3 batched MTP MoE parity check!
    x3_bf16 = torch.randn((3, 2048), device="cuda", dtype=torch.bfloat16)
    tk3_idx = torch.stack([torch.arange(8), torch.tensor([0,1,2,3,4,5,6,7]), torch.tensor([7,6,5,4,3,2,1,0])]).to("cuda", dtype=torch.int64)
    tk3_w = F.softmax(torch.randn((3, 8), device="cuda"), dim=-1).to(torch.bfloat16)
    tr3 = torch.full((32,), -1, dtype=torch.int32, device="cuda")
    out_b3 = lker.moe_forward_batched_nosync(
        x3_bf16, pk,
        gu_lo, gu_hi, gu_g6, gu_gb,
        dn_lo, dn_hi, dn_g6, dn_gb,
        0, 0, 0, 0, 0, 0, 0, 0,
        tk3_idx, tk3_w, slot_table, tr3, B=3,
    )
    ref_b3 = []
    for b in range(3):
        acc = torch.zeros((2048,), device="cuda", dtype=torch.float32)
        for k in range(8):
            e = int(tk3_idx[b, k].item())
            w = float(tk3_w[b, k].float().item())
            g, u = F.linear(x3_bf16[b : b + 1].float(), W_gu_ref[e]).chunk(2, dim=-1)
            hr = fwht_last_dim(F.silu(g) * u)
            acc += w * F.linear(hr, W_dn_ref[e])[0]
        ref_b3.append(acc)
    ref_b3 = torch.stack(ref_b3, dim=0)
    b3_rel = float(torch.linalg.norm(out_b3.float() - ref_b3) / torch.linalg.norm(ref_b3))
    print(f"[PARITY] moe_batched (B=3):  rel_err = {b3_rel:.2e} (full end-to-end MTP MoE!)")
    assert b3_rel < 5e-3, f"Batched MTP MoE parity failed: {b3_rel}"

    gu_c1 = torch.randint(-32768, 32767, (8, 1024, 256), dtype=torch.int16, device="cuda")
    gu_sc = torch.ones((8, 1024, 32), dtype=torch.float16, device="cuda")
    dn_c1 = torch.randint(-32768, 32767, (8, 2048, 64), dtype=torch.int16, device="cuda")
    dn_sc = torch.ones((8, 2048, 8), dtype=torch.float16, device="cuda")

    n_iters = 200
    for _ in range(20):
        lker.moe_gate_up_nosync(x_bf16, gu_lo, gu_hi, gu_g6, gu_gb, 0, 0, 0, 0, top_k_idx, slot_table, trace)
        lker.moe_down_reduce_nosync(h_f16, dn_lo, dn_hi, dn_g6, dn_gb, 0, 0, 0, 0, top_k_idx, top_k_w, slot_table)
        eker.moe_forward_nosync(x_bf16, ectx.cb256_f16, gu_c1, gu_sc, None, dn_c1, dn_sc, None, 0, 0, 0, 0, 0, 0, top_k_idx, top_k_w, slot_table, trace, 0.0, 0.0, use_3bit=False)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(n_iters):
        lker.moe_gate_up_nosync(x_bf16, gu_lo, gu_hi, gu_g6, gu_gb, 0, 0, 0, 0, top_k_idx, slot_table, trace)
    torch.cuda.synchronize()
    dt_gu_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

    t1 = time.perf_counter()
    for _ in range(n_iters):
        lker.moe_down_reduce_nosync(h_f16, dn_lo, dn_hi, dn_g6, dn_gb, 0, 0, 0, 0, top_k_idx, top_k_w, slot_table)
    torch.cuda.synchronize()
    dt_dn_ms = (time.perf_counter() - t1) * 1000.0 / n_iters
    dt_l24_ms = dt_gu_ms + dt_dn_ms

    t2 = time.perf_counter()
    for _ in range(n_iters):
        eker.moe_forward_nosync(x_bf16, ectx.cb256_f16, gu_c1, gu_sc, None, dn_c1, dn_sc, None, 0, 0, 0, 0, 0, 0, top_k_idx, top_k_w, slot_table, trace, 0.0, 0.0, use_3bit=False)
    torch.cuda.synchronize()
    dt_e8_ms = (time.perf_counter() - t2) * 1000.0 / n_iters

    eq_bf16_bytes = 8 * (1024 * 2048 + 2048 * 512) * 2
    print(f"\n[SPEED v2 — 1 MoE layer (8 active experts, 25.2M weights)]")
    print(f"  E8S-2bit (prod): {dt_e8_ms:.3f} ms/layer -> 40 layers = {dt_e8_ms*40:.2f} ms")
    print(f"  L24S-24D v2:     {dt_l24_ms:.3f} ms/layer (gu={dt_gu_ms:.3f} + dn={dt_dn_ms:.3f}) -> 40 layers = {dt_l24_ms*40:.2f} ms ({eq_bf16_bytes/(dt_l24_ms*1e-3)/1e9:.1f} GB/s eq. BF16!)")


if __name__ == "__main__":
    bench_and_verify()
