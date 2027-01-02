"""
Exact 38-Bit Asymmetric Radial-Shell Algebraic Odd-Leech (L24A-38, 1.5833 bpp) Codec
for 100% All-40-Layer VRAM Qwen4-35B-A3B (`11gb_leech` / `14gb_leech`) on a Single 12 GB GPU!

Mathematical Design — Asymmetric Variable-Density 4-Shell Leech Allocation inside 2^26:
  Packs 4 Lloyd-Max radial shells directly inside ONE 26-bit rank R in [0, 65,050,080) < 2^26
  x 12-bit Extended Binary Golay G_24 (4,096) = 38 bits / 24 weights (EXACT 1.5833 bpp!):
    - Bin 0 (low tail,  r0 ~ 3.45): ALL 15 odd-Leech multisets of m=2..6 ( 4,816,248 shapes)
    - Bin 1 (low bulk,  r1 ~ 4.20): ALL 22 odd-Leech multisets of m=2..7 (27,708,792 shapes)
    - Bin 2 (high bulk, r2 ~ 5.03): ALL 22 odd-Leech multisets of m=2..7 (27,708,792 shapes)
    - Bin 3 (high tail, r3 ~ 5.75): ALL 15 odd-Leech multisets of m=2..6 ( 4,816,248 shapes)
  Total: 65,050,080 shapes (96.93% of 2^26) x 4,096 Golay = 266.45 BILLION exact Λ_24 points!

Storage Layout for Qwen4-35B-A3B (ALL 40 layers / 10,240 experts = 6.406 GB = 100% in 12 GB VRAM!):
  - codes_lo:  int32   [E, R3, K8]            (bits 0..11 = Golay g_idx, bits 12..31 = R_lo 20b)
  - codes_hi6: int32   [E, R3, (K8 * 3) // 16](16 x 6-bit R_hi packed into 3x int32 -> exact 26b R!)
  - row_sc:    float16 [E, R3]                (per-tile-row RMS scale)
  - g_lut:     float16 [E, 4]                 (per-expert 4-shell Lloyd-Max radii [r0, r1, r2, r3])
  Decoder uses ONLY 3.20 KB static SMEM, ZERO 64-bit math (pure 32-bit __umulhi), and max coord <= 9!
"""

from __future__ import annotations

import ctypes
import math
import time
from functools import lru_cache

import numpy as np
import torch

from leech24_codec import L24S_VALS, _multinomial, _pack_ms_key, build_golay24_u32, pack_6bit_gains, unpack_6bit_gains
from nvrtc_loader import CudaModule

L24A38_SMALL_M = 15   # ALL multisets of shells m=2..6 (n2 <= 96):  4,816,248 shapes
L24A38_LARGE_M = 22   # ALL multisets of shells m=2..7 (n2 <= 112): 27,708,792 shapes


@lru_cache(maxsize=1)
def build_l24a38_tables() -> dict[str, np.ndarray]:
    """Build exact deterministic 32-bit tables for all 22 odd-Leech multisets (m=2..7, n2 <= 112)."""
    vals = L24S_VALS
    raw = []

    def rec(idx: int, rem: int, cur_n2: int, cur_s8: int, cnts: list[int]):
        if idx == len(vals) - 1:
            v = vals[idx]
            n2 = cur_n2 + rem * v * v
            if n2 <= 112:
                sgn_v = -v if ((v >> 1) & 1) else v
                if ((cur_s8 + rem * sgn_v) & 7) == 4:
                    raw.append((n2, _multinomial(cnts + [rem]), cnts + [rem]))
            return
        v = vals[idx]
        sgn_v = -v if ((v >> 1) & 1) else v
        v_next = vals[idx + 1]
        for c in range(rem, -1, -1):
            n2_c = cur_n2 + c * v * v
            if n2_c + (rem - c) * v_next * v_next > 112:
                break
            rec(idx + 1, rem - c, n2_c, cur_s8 + c * sgn_v, cnts + [c])

    rec(0, 24, 0, 0, [])
    raw.sort(key=lambda x: (x[0], -x[1], x[2]))

    M = len(raw)
    assert M == L24A38_LARGE_M, f"Expected 22 multisets for m<=7, got {M}"

    offsets = np.zeros(M + 1, dtype=np.uint32)
    inv_norm = np.zeros(M, dtype=np.float32)
    n2_arr = np.zeros(M, dtype=np.uint16)
    k_arr = np.zeros((M, 4), dtype=np.uint8)
    d1_arr = np.zeros(M, dtype=np.uint32)
    m1_arr = np.zeros(M, dtype=np.uint32)
    d_sub = np.zeros((M, 3), dtype=np.uint32)
    m_sub = np.zeros((M, 3), dtype=np.uint32)
    keys = np.zeros(M, dtype=np.uint32)

    cum = 0
    for i, (n2, np_cnt, cf) in enumerate(raw):
        offsets[i] = cum
        n2_arr[i] = n2
        inv_norm[i] = 1.0 / math.sqrt(float(n2))
        c1, c3, c5, c7, c9, c11, c13 = cf
        assert c11 == 0 and c13 == 0
        keys[i] = _pack_ms_key(c3, c5, c7, c9, 0, 0)

        k1 = 24 - c1
        k2 = k1 - c3
        k3 = k2 - c5
        k4 = k3 - c7
        assert k4 == c9 and k4 <= 1
        k_arr[i] = [k1, k2, k3, k4]

        n1 = math.comb(24, k1)
        n2c = math.comb(k1, k2)
        n3c = math.comb(k2, k3)
        n4c = math.comb(k3, k4)
        assert n1 * n2c * n3c * n4c == np_cnt

        d3 = n4c
        d2 = n3c * d3
        d1 = n2c * d2
        assert d1 <= 256

        d1_arr[i] = d1
        m1 = ((1 << 32) + d1 - 1) // d1 if d1 > 1 else 0
        m1_arr[i] = m1
        if d1 > 1:
            for test_x in (0, 1, d1 - 1, d1, np_cnt - 1):
                assert ((test_x * m1) >> 32) == test_x // d1

        for s_i, dv in enumerate((d2, d3, 1)):
            d_sub[i, s_i] = dv
            mv = ((1 << 32) + dv - 1) // dv if dv > 1 else 0
            m_sub[i, s_i] = mv
            if dv > 1:
                for test_x in (0, 1, dv - 1, dv, d1 - 1):
                    assert ((test_x * mv) >> 32) == test_x // dv

        cum += np_cnt

    offsets[M] = cum
    n_small = int(offsets[L24A38_SMALL_M])
    n_large = int(offsets[L24A38_LARGE_M])
    assert n_small == 4_816_248 and n_large == 27_708_792
    bin_off = np.array([0, n_small, n_small + n_large, n_small + 2 * n_large, 2 * n_small + 2 * n_large], dtype=np.uint32)
    assert int(bin_off[4]) == 65_050_080 < (1 << 26)

    order = np.argsort(keys)
    sorted_keys = keys[order].astype(np.uint32)
    sorted_ms_id = order.astype(np.int32)

    binom_unrank = np.zeros((25, 25), dtype=np.uint32)
    for n in range(25):
        binom_unrank[n, 0] = 0xFFFFFFFF
        for k in range(1, n + 1):
            binom_unrank[n, k] = math.comb(n, k)

    binom_rank = np.zeros((25, 25), dtype=np.uint32)
    for n in range(25):
        for k in range(n + 1):
            binom_rank[n, k] = math.comb(n, k)

    golay_u32 = build_golay24_u32()
    g_lo_tab = np.array([(int(golay_u32[i]) >> 12) & 0xFFF for i in range(64)], dtype=np.uint16)
    g_hi_tab = np.array([(int(golay_u32[i << 6]) >> 12) & 0xFFF for i in range(64)], dtype=np.uint16)

    return {
        "M": M,
        "M_small": L24A38_SMALL_M,
        "offsets": offsets,
        "bin_off": bin_off,
        "inv_norm": inv_norm,
        "n2": n2_arr,
        "k_arr": k_arr,
        "d1": d1_arr,
        "m1": m1_arr,
        "d_sub": d_sub,
        "m_sub": m_sub,
        "sorted_keys": sorted_keys,
        "sorted_ms_id": sorted_ms_id,
        "binom_unrank": binom_unrank,
        "binom_rank": binom_rank,
        "g_lo_tab": g_lo_tab,
        "g_hi_tab": g_hi_tab,
    }


def _batcher_sort_24_cuda() -> str:
    """Generate Batcher odd-even mergesort network for 24 floats (pruned from 32)."""
    pairs: list[tuple[int, int]] = []

    def _merge(i: int, n: int, k: int):
        if k * 2 < n:
            _merge(i, n, k * 2)
            _merge(i + k, n, k * 2)
            for j in range(i + k, i + n - k, k * 2):
                pairs.append((j, j + k))
        else:
            pairs.append((i, i + k))

    def _sort(i: int, n: int):
        if n > 1:
            _sort(i, n // 2)
            _sort(i + n // 2, n // 2)
            _merge(i, n, 1)

    _sort(0, 32)
    return "\n        ".join(f"swap2_f(y[{a}], y[{b}]);" for a, b in pairs if b < 24)


def _exact_score_22_cuda(tb: dict[str, np.ndarray]) -> str:
    """Generate exact closed-form inner-product evaluation for all 22 odd-Leech multisets (m<=7)."""
    lines = []
    for i in range(int(tb["M"])):
        k1, k2, k3, k4 = map(int, tb["k_arr"][i])
        n9, n7, n5, n3 = k4, k3 - k4, k2 - k3, k1 - k2
        expr = f"(base + 4.0f * (low[{n3 + n7}] + low[{n7}] + high[{n5 + n9}] + high[{n9}])) * c_ms_inv_norm[{i}]"
        if i < int(tb["M_small"]):
            lines.append(f"{{ float sc = {expr}; if (sc > best_s) {{ best_s = sc; key_s = ({i} << 12) | g; }} }}")
        else:
            lines.append(f"{{ float sc = {expr}; if (sc > best_l) {{ best_l = sc; key_l = ({i} << 12) | g; }} }}")
    return "\n        ".join(lines)


def _build_l24a38_codec_cuda_source() -> str:
    tb = build_l24a38_tables()
    M = tb["M"]
    arr_u32 = lambda a: ", ".join(f"{int(x)}u" for x in np.asarray(a).ravel())
    arr_u16 = lambda a: ", ".join(f"{int(x)}u" for x in np.asarray(a).ravel())
    arr_u8 = lambda a: ", ".join(str(int(x)) for x in np.asarray(a).ravel())
    arr_f32 = lambda a: ", ".join(f"{float(x):.8f}f" for x in np.asarray(a).ravel())

    header = f"""
#define L24A_M {M}
#define L24A_M_SMALL {tb['M_small']}
#define L24A_OFF1 {int(tb['bin_off'][1])}u
#define L24A_OFF2 {int(tb['bin_off'][2])}u
#define L24A_OFF3 {int(tb['bin_off'][3])}u
__constant__ unsigned short c_glo[64] = {{ {arr_u16(tb['g_lo_tab'])} }};
__constant__ unsigned short c_ghi[64] = {{ {arr_u16(tb['g_hi_tab'])} }};
__constant__ unsigned int c_ms_off[{M + 1}] = {{ {arr_u32(tb['offsets'])} }};
__constant__ unsigned int c_bin_off[4] = {{ {arr_u32(tb['bin_off'][:4])} }};
__constant__ float c_ms_inv_norm[{M}] = {{ {arr_f32(tb['inv_norm'])} }};
__constant__ unsigned char c_ms_k[{M * 4}] = {{ {arr_u8(tb['k_arr'])} }};
__constant__ unsigned int c_ms_d1[{M}] = {{ {arr_u32(tb['d1'])} }};
__constant__ unsigned int c_ms_m1[{M}] = {{ {arr_u32(tb['m1'])} }};
__constant__ unsigned int c_ms_dsub[{M * 3}] = {{ {arr_u32(tb['d_sub'])} }};
__constant__ unsigned int c_ms_msub[{M * 3}] = {{ {arr_u32(tb['m_sub'])} }};
__constant__ unsigned int c_sorted_keys[{M}] = {{ {arr_u32(tb['sorted_keys'])} }};
__constant__ int c_sorted_ms_id[{M}] = {{ {', '.join(str(int(x)) for x in tb['sorted_ms_id'])} }};
__constant__ unsigned int c_binom_unrank[625] = {{ {arr_u32(tb['binom_unrank'])} }};
__constant__ unsigned int c_binom_rank[625] = {{ {arr_u32(tb['binom_rank'])} }};
"""
    body = _L24A38_CODEC_BODY.replace("/* EXACT_SORT_24 */", _batcher_sort_24_cuda()).replace(
        "/* EXACT_SCORE_22 */", _exact_score_22_cuda(tb)
    )
    return header + body


_L24A38_CODEC_BODY = r"""
__device__ __forceinline__ unsigned int decode_golay_256b(
    unsigned int g_idx,
    const unsigned short* __restrict__ s_glo,
    const unsigned short* __restrict__ s_ghi
) {
    unsigned int par = (unsigned int)(s_glo[g_idx & 63u] ^ s_ghi[g_idx >> 6]);
    return g_idx | (par << 12);
}

__device__ __forceinline__ int lookup_ms_id(unsigned int key) {
    int lo = 0, hi = L24A_M - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        unsigned int km = c_sorted_keys[mid];
        if (km == key) return c_sorted_ms_id[mid];
        if (km < key) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

__device__ __forceinline__ void encode_l24a_point(
    const int* __restrict__ pt, int ms_id,
    unsigned int& out_g_idx, unsigned int& out_R_loc
) {
    unsigned int g_idx = 0u;
    int a[24];
    #pragma unroll
    for (int i = 0; i < 24; ++i) {
        int v = pt[i];
        int av = (v < 0) ? -v : v;
        a[i] = av;
        if (i < 12) {
            unsigned int bit = ((v < 0) ? 1u : 0u) ^ (((unsigned int)av >> 1) & 1u);
            g_idx |= (bit << i);
        }
    }

    unsigned int r1 = 0u;
    int p1[24], n1 = 0;
    #pragma unroll
    for (int i = 0; i < 24; ++i) {
        if (a[i] >= 3) { p1[n1] = i; n1++; r1 += c_binom_rank[i * 25 + n1]; }
    }

    unsigned int r2 = 0u;
    int p2[16], n2 = 0;
    for (int j = 0; j < n1; ++j) {
        if (a[p1[j]] >= 5) { p2[n2] = p1[j]; n2++; r2 += c_binom_rank[j * 25 + n2]; }
    }

    unsigned int r3 = 0u;
    int p3[8], n3 = 0;
    for (int j = 0; j < n2; ++j) {
        if (a[p2[j]] >= 7) { p3[n3] = p2[j]; n3++; r3 += c_binom_rank[j * 25 + n3]; }
    }

    unsigned int r4 = 0u;
    int n4 = 0;
    for (int j = 0; j < n3; ++j) {
        if (a[p3[j]] >= 9) { n4++; r4 += c_binom_rank[j * 25 + n4]; }
    }

    unsigned int d2 = c_ms_dsub[ms_id * 3 + 0];
    unsigned int d3 = c_ms_dsub[ms_id * 3 + 1];
    unsigned int r_rest = r2 * d2 + r3 * d3 + r4;
    out_g_idx = g_idx;
    out_R_loc = c_ms_off[ms_id] + r1 * c_ms_d1[ms_id] + r_rest;
}

__device__ __forceinline__ void decode_leech_odd_block_fast(
    const float* __restrict__ s_y,
    const unsigned short* __restrict__ s_glo,
    const unsigned short* __restrict__ s_ghi,
    float* __restrict__ s_e0, float* __restrict__ s_e1,
    float* __restrict__ s_p0, float* __restrict__ s_p1,
    float* __restrict__ s_q0, float* __restrict__ s_q1,
    float* __restrict__ s_q0a, float* __restrict__ s_q1a,
    unsigned char* __restrict__ s_par0, unsigned char* __restrict__ s_par1,
    float* __restrict__ s_d, float* __restrict__ s_p, unsigned char* __restrict__ s_par,
    float* __restrict__ s_wd, int* __restrict__ s_wc,
    int* __restrict__ s_best_pt
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (tid < 24) {
        float y = s_y[tid];
        float u0 = rintf((y - 1.0f) * 0.25f);
        float q0 = 4.0f * u0 + 1.0f;
        float r0 = y - q0;
        float e0 = r0 * r0;
        float q0a = q0 + ((r0 >= 0.0f) ? 4.0f : -4.0f);
        float d0a = y - q0a;
        s_e0[tid] = e0; s_p0[tid] = fmaxf(0.0f, d0a * d0a - e0);
        s_q0[tid] = q0; s_q0a[tid] = q0a; s_par0[tid] = (unsigned char)(((int)u0) & 1);

        float u1 = rintf((y - 3.0f) * 0.25f);
        float q1 = 4.0f * u1 + 3.0f;
        float r1 = y - q1;
        float e1 = r1 * r1;
        float q1a = q1 + ((r1 >= 0.0f) ? 4.0f : -4.0f);
        float d1a = y - q1a;
        s_e1[tid] = e1; s_p1[tid] = fmaxf(0.0f, d1a * d1a - e1);
        s_q1[tid] = q1; s_q1a[tid] = q1a; s_par1[tid] = (unsigned char)(((int)u1) & 1);
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        float dsum = 0.0f, pmin = 1e30f;
        unsigned int par = 0u;
        const int base = k * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = base + j;
            const unsigned int bit = ((unsigned int)tid >> j) & 1u;
            dsum += bit ? s_e1[idx] : s_e0[idx];
            pmin = fminf(pmin, bit ? s_p1[idx] : s_p0[idx]);
            par ^= bit ? (unsigned int)s_par1[idx] : (unsigned int)s_par0[idx];
        }
        s_d[k * 256 + tid] = dsum;
        s_p[k * 256 + tid] = pmin;
        s_par[k * 256 + tid] = (unsigned char)par;
    }
    __syncthreads();

    const float d0_base = s_d[tid];
    const float p0_base = s_p[tid];
    const unsigned int par0_base = (unsigned int)s_par[tid];
    const unsigned int par_lo = (unsigned int)s_glo[tid & 63];
    const unsigned int hi_base = (unsigned int)(tid >> 6);

    float my_d = 1e30f;
    int my_c = 0;
    #pragma unroll
    for (int step = 0; step < 16; ++step) {
        const unsigned int par_cw = par_lo ^ (unsigned int)s_ghi[hi_base + (step << 2)];
        const unsigned int b1 = (unsigned int)step | ((par_cw & 0xFu) << 4);
        const unsigned int b2 = (par_cw >> 4) & 0xFFu;
        float d = d0_base + s_d[256u + b1] + s_d[512u + b2];
        unsigned int par = par0_base ^ (unsigned int)s_par[256u + b1] ^ (unsigned int)s_par[512u + b2];
        if (par != 1u) {
            d += fminf(p0_base, fminf(s_p[256u + b1], s_p[512u + b2]));
        }
        if (d < my_d) { my_d = d; my_c = tid + (step << 8); }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float od = __shfl_down_sync(0xFFFFFFFFu, my_d, off);
        int oc = __shfl_down_sync(0xFFFFFFFFu, my_c, off);
        if (od < my_d || (od == my_d && oc < my_c)) { my_d = od; my_c = oc; }
    }
    if (lane == 0) { s_wd[warp] = my_d; s_wc[warp] = my_c; }
    __syncthreads();

    if (warp == 0) {
        float wd = (lane < 8) ? s_wd[lane] : 1e30f;
        int wc = (lane < 8) ? s_wc[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float od = __shfl_down_sync(0xFFFFFFFFu, wd, off);
            int oc = __shfl_down_sync(0xFFFFFFFFu, wc, off);
            if (od < wd || (od == wd && oc < wc)) { wd = od; wc = oc; }
        }
        int win_c = __shfl_sync(0xFFFFFFFFu, wc, 0);
        unsigned int cw = decode_golay_256b((unsigned int)win_c, s_glo, s_ghi);
        unsigned int bit = (lane < 24) ? ((cw >> lane) & 1u) : 0u;
        float val = (lane < 24) ? (bit ? s_q1[lane] : s_q0[lane]) : 0.0f;
        float alt = (lane < 24) ? (bit ? s_q1a[lane] : s_q0a[lane]) : 0.0f;
        float pv  = (lane < 24) ? (bit ? s_p1[lane] : s_p0[lane]) : 1e30f;
        unsigned int pbit = (lane < 24) ? (bit ? (unsigned int)s_par1[lane] : (unsigned int)s_par0[lane]) : 0u;
        unsigned int tot_par = __popc(__ballot_sync(0xFFFFFFFFu, (lane < 24) && (pbit != 0u))) & 1u;
        if (tot_par != 1u) {
            float mp = pv; int mj = lane;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float op = __shfl_down_sync(0xFFFFFFFFu, mp, off);
                int oj = __shfl_down_sync(0xFFFFFFFFu, mj, off);
                if (op < mp || (op == mp && oj < mj)) { mp = op; mj = oj; }
            }
            int flip_j = __shfl_sync(0xFFFFFFFFu, mj, 0);
            if (lane == flip_j) val = alt;
        }
        if (lane < 24) s_best_pt[lane] = (int)rintf(val);
    }
    __syncthreads();
}

extern "C" __global__ void l24a38_encode_dual_kernel(
    const float* __restrict__ in_x,
    const float* __restrict__ radii,
    unsigned int* __restrict__ out_gs,
    unsigned int* __restrict__ out_rs,
    float* __restrict__ out_dots,
    unsigned int* __restrict__ out_gl,
    unsigned int* __restrict__ out_rl,
    float* __restrict__ out_dotl,
    int n_radii,
    int N
) {
    int v = blockIdx.x;
    if (v >= N) return;

    __shared__ unsigned short s_glo[64], s_ghi[64];
    __shared__ float s_x[24], s_u[24], s_y[24], s_bcos_s[1], s_bcos_l[1];
    __shared__ int s_best_pt[24], s_win_s[24], s_win_l[24], s_ms_s[1], s_ms_l[1];
    __shared__ float s_e0[24], s_e1[24], s_p0[24], s_p1[24];
    __shared__ float s_q0[24], s_q1[24], s_q0a[24], s_q1a[24];
    __shared__ unsigned char s_par0[24], s_par1[24];
    __shared__ float s_d[768], s_p[768];
    __shared__ unsigned char s_par[768];
    __shared__ float s_wd[8];
    __shared__ int s_wc[8];

    const int tid = threadIdx.x;
    if (tid < 64) { s_glo[tid] = c_glo[tid]; s_ghi[tid] = c_ghi[tid]; }
    if (tid < 24) {
        s_x[tid] = in_x[(size_t)v * 24u + tid];
        int fb = (tid == 0) ? -3 : 1;
        s_win_s[tid] = fb;
        s_win_l[tid] = fb;
    }
    if (tid == 0) {
        s_bcos_s[0] = -2.0f; s_bcos_l[0] = -2.0f;
        s_ms_s[0] = 0; s_ms_l[0] = 0;
    }
    __syncthreads();

    if (tid < 32) {
        float xv = (tid < 24) ? s_x[tid] : 0.0f;
        float sq = xv * xv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        float inv_n = rsqrtf(fmaxf(sq, 1e-24f));
        if (tid < 24) s_u[tid] = xv * inv_n;
    }
    __syncthreads();

    for (int ri = 0; ri < n_radii; ++ri) {
        float rad = radii[ri];
        if (tid < 24) s_y[tid] = s_u[tid] * rad;
        __syncthreads();

        decode_leech_odd_block_fast(
            s_y, s_glo, s_ghi, s_e0, s_e1, s_p0, s_p1, s_q0, s_q1, s_q0a, s_q1a,
            s_par0, s_par1, s_d, s_p, s_par, s_wd, s_wc, s_best_pt
        );

        if (tid < 32) {
            int pv = (tid < 24) ? s_best_pt[tid] : 0;
            int av = (pv < 0) ? -pv : pv;
            float uv = (tid < 24) ? s_u[tid] : 0.0f;
            float dp = uv * (float)pv;
            int n2_i = pv * pv;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dp += __shfl_xor_sync(0xFFFFFFFFu, dp, off);
                n2_i += __shfl_xor_sync(0xFFFFFFFFu, n2_i, off);
            }
            unsigned int bad_abs = __ballot_sync(0xFFFFFFFFu, (tid < 24) && (av > 9));
            if (bad_abs == 0u && n2_i > 0 && n2_i <= 112) {
                unsigned int c3 = __popc(__ballot_sync(0xFFFFFFFFu, (tid < 24) && (av == 3)));
                unsigned int c5 = __popc(__ballot_sync(0xFFFFFFFFu, (tid < 24) && (av == 5)));
                unsigned int c7 = __popc(__ballot_sync(0xFFFFFFFFu, (tid < 24) && (av == 7)));
                unsigned int c9 = __popc(__ballot_sync(0xFFFFFFFFu, (tid < 24) && (av == 9)));
                unsigned int key = c3 | (c5 << 5) | (c7 << 9) | (c9 << 12);
                int ms_id = (tid == 0) ? lookup_ms_id(key) : -1;
                ms_id = __shfl_sync(0xFFFFFFFFu, ms_id, 0);
                if (ms_id >= 0) {
                    float cos_v = dp * c_ms_inv_norm[ms_id];
                    if (cos_v > s_bcos_l[0]) {
                        if (tid < 24) s_win_l[tid] = pv;
                        if (tid == 0) { s_bcos_l[0] = cos_v; s_ms_l[0] = ms_id; }
                    }
                    if (ms_id < L24A_M_SMALL && cos_v > s_bcos_s[0]) {
                        if (tid < 24) s_win_s[tid] = pv;
                        if (tid == 0) { s_bcos_s[0] = cos_v; s_ms_s[0] = ms_id; }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        unsigned int gs, rs, gl, rl;
        encode_l24a_point(s_win_s, s_ms_s[0], gs, rs);
        encode_l24a_point(s_win_l, s_ms_l[0], gl, rl);
        out_gs[v] = gs; out_rs[v] = rs;
        out_gl[v] = gl; out_rl[v] = rl;
    }
    if (tid < 32) {
        float xv = (tid < 24) ? s_x[tid] : 0.0f;
        float inv_s = c_ms_inv_norm[s_ms_s[0]];
        float inv_l = c_ms_inv_norm[s_ms_l[0]];
        float ds = xv * ((tid < 24) ? ((float)s_win_s[tid] * inv_s) : 0.0f);
        float dl = xv * ((tid < 24) ? ((float)s_win_l[tid] * inv_l) : 0.0f);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ds += __shfl_xor_sync(0xFFFFFFFFu, ds, off);
            dl += __shfl_xor_sync(0xFFFFFFFFu, dl, off);
        }
        if (tid == 0) { out_dots[v] = ds; out_dotl[v] = dl; }
    }
}

// Exact Golay-exhaustive odd-Leech direction search over ALL 4,096 G_24 codewords x 22 multisets (m<=7).
// By the rearrangement inequality, for any sign-flipped vector y, every signed multiset in {-7,-3,+1,+5,+9}
// attains its exact maximum inner product in sorted order of y — zero radial heuristic!
__device__ __forceinline__ void swap2_f(float& a, float& b) {
    float lo = fminf(a, b), hi = fmaxf(a, b);
    a = lo; b = hi;
}

__device__ __forceinline__ void warp_reduce_max_fk(float& v, int& k) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float nv = __shfl_down_sync(0xFFFFFFFFu, v, off);
        int nk = __shfl_down_sync(0xFFFFFFFFu, k, off);
        if (nv > v) { v = nv; k = nk; }
    }
}

extern "C" __global__ void l24a38_encode_dual_exact_kernel(
    const float* __restrict__ in_x,
    unsigned int* __restrict__ out_gs,
    unsigned int* __restrict__ out_rs,
    float* __restrict__ out_dots,
    unsigned int* __restrict__ out_gl,
    unsigned int* __restrict__ out_rl,
    float* __restrict__ out_dotl,
    int N
) {
    int v = blockIdx.x;
    if (v >= N) return;

    __shared__ unsigned short s_glo[64], s_ghi[64];
    __shared__ float s_x[24], s_ws[8], s_wl[8];
    __shared__ int s_ks[8], s_kl[8];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (tid < 64) { s_glo[tid] = c_glo[tid]; s_ghi[tid] = c_ghi[tid]; }
    if (tid < 24) s_x[tid] = in_x[(size_t)v * 24u + tid];
    __syncthreads();

    float best_s = -1e30f, best_l = -1e30f;
    int key_s = 0, key_l = 0;

    #pragma unroll 1
    for (int g = tid; g < 4096; g += 256) {
        unsigned int cw = decode_golay_256b((unsigned int)g, s_glo, s_ghi);
        float y[24], base = 0.0f;
        #pragma unroll
        for (int j = 0; j < 24; ++j) {
            y[j] = ((cw >> j) & 1u) ? -s_x[j] : s_x[j];
            base += y[j];
        }
        /* EXACT_SORT_24 */
        float low[12], high[4];
        low[0] = 0.0f; high[0] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 11; ++j) low[j + 1] = low[j] - y[j];
        #pragma unroll
        for (int j = 0; j < 3; ++j) high[j + 1] = high[j] + y[23 - j];
        /* EXACT_SCORE_22 */
    }
    if (best_s > best_l) { best_l = best_s; key_l = key_s; }

    warp_reduce_max_fk(best_s, key_s);
    warp_reduce_max_fk(best_l, key_l);
    if (lane == 0) {
        s_ws[warp] = best_s; s_ks[warp] = key_s;
        s_wl[warp] = best_l; s_kl[warp] = key_l;
    }
    __syncthreads();

    if (warp >= 2) return;
    float wv = (lane < 8) ? (warp == 0 ? s_ws[lane] : s_wl[lane]) : -1e30f;
    int wk = (lane < 8) ? (warp == 0 ? s_ks[lane] : s_kl[lane]) : 0;
    warp_reduce_max_fk(wv, wk);
    float win_dot = __shfl_sync(0xFFFFFFFFu, wv, 0);
    int win_key = __shfl_sync(0xFFFFFFFFu, wk, 0);

    unsigned int g_idx = (unsigned int)(win_key & 4095);
    int ms = win_key >> 12;
    unsigned int cw = decode_golay_256b(g_idx, s_glo, s_ghi);
    float z = (lane < 24) ? (((cw >> lane) & 1u) ? -s_x[lane] : s_x[lane]) : 1e30f;
    int order = 0;
    #pragma unroll
    for (int j = 0; j < 24; ++j) {
        float other = __shfl_sync(0xFFFFFFFFu, z, j);
        order += (other < z || (other == z && j < lane));
    }

    int k1 = (int)c_ms_k[ms * 4 + 0];
    int k2 = (int)c_ms_k[ms * 4 + 1];
    int k3 = (int)c_ms_k[ms * 4 + 2];
    int k4 = (int)c_ms_k[ms * 4 + 3];
    int level = (lane >= 24) ? 0 :
                (order < k3 - k4) ? 3 :
                (order < k3 - k4 + k1 - k2) ? 1 :
                (order >= 24 - k4) ? 4 :
                (order >= 24 - k4 - k2 + k3) ? 2 : 0;

    int prev = lane;
    unsigned int rank = 0u;
    #pragma unroll
    for (int j = 1; j <= 4; ++j) {
        unsigned int mask = __ballot_sync(0xFFFFFFFFu, (lane < 24) && (level >= j));
        int prior = __popc(mask & ((1u << lane) - 1u));
        unsigned int sc_j = (j == 1) ? c_ms_d1[ms] : c_ms_dsub[ms * 3 + (j - 2)];
        if (lane < 24 && level >= j) rank += sc_j * c_binom_rank[prev * 25 + prior + 1];
        prev = prior;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) rank += __shfl_down_sync(0xFFFFFFFFu, rank, off);

    if (lane == 0) {
        unsigned int R_loc = c_ms_off[ms] + rank;
        if (warp == 0) { out_gs[v] = g_idx; out_rs[v] = R_loc; out_dots[v] = win_dot; }
        else           { out_gl[v] = g_idx; out_rl[v] = R_loc; out_dotl[v] = win_dot; }
    }
}

// Batched decoder supporting per-expert g_lut [Eb, 4] (pass vecs_per_exp = N for single g_lut [1, 4]!)
extern "C" __global__ void l24a38_decode_batched_kernel(
    const unsigned int* __restrict__ in_lo,     // [N]
    const unsigned int* __restrict__ in_hi6_u8, // [N]
    const float*        __restrict__ g_lut_f32, // [Eb, 4]
    float*              __restrict__ out_vec,   // [N, 24]
    int vecs_per_exp,
    int N
) {
    __shared__ unsigned short s_glo[64], s_ghi[64];
    __shared__ unsigned int s_binom[625];
    __shared__ unsigned int s_off[L24A_M + 1];
    for (int i = threadIdx.x; i < 64; i += blockDim.x) { s_glo[i] = c_glo[i]; s_ghi[i] = c_ghi[i]; }
    for (int i = threadIdx.x; i < 625; i += blockDim.x) s_binom[i] = c_binom_unrank[i];
    for (int i = threadIdx.x; i <= L24A_M; i += blockDim.x) s_off[i] = c_ms_off[i];
    __syncthreads();

    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= N) return;

    unsigned int clo = in_lo[v];
    unsigned int g_idx = clo & 0xFFFu;
    unsigned int R = (clo >> 12) | ((in_hi6_u8[v] & 63u) << 20);

    int bin = (R >= L24A_OFF1) + (R >= L24A_OFF2) + (R >= L24A_OFF3);
    unsigned int R_loc = R - c_bin_off[bin];

    int lo = 0, hi = L24A_M - 1;
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        int mid = (lo + hi + 1) >> 1;
        if (R_loc >= s_off[mid]) lo = mid;
        else hi = mid - 1;
    }
    int ms = lo;
    unsigned int rem = R_loc - s_off[ms];

    unsigned int d1 = c_ms_d1[ms];
    unsigned int r1 = (d1 == 1u) ? rem : __umulhi(rem, c_ms_m1[ms]);
    unsigned int rr = rem - r1 * d1;

    int k1 = (int)c_ms_k[ms * 4 + 0];
    int k2 = (int)c_ms_k[ms * 4 + 1];
    int k3 = (int)c_ms_k[ms * 4 + 2];
    int k4 = (int)c_ms_k[ms * 4 + 3];

    unsigned int m1 = 0u, m2 = 0u, m3 = 0u, m4 = 0u;
    int rk = k1;
    #pragma unroll
    for (int i = 23; i >= 0; --i) {
        unsigned int c = s_binom[i * 25 + rk];
        unsigned int take = (r1 >= c) ? 1u : 0u;
        r1 -= take ? c : 0u;
        rk -= (int)take;
        m1 |= (take << i);
    }
    if (k2 > 0) {
        unsigned int d2 = c_ms_dsub[ms * 3 + 0];
        unsigned int r2 = (d2 == 1u) ? rr : __umulhi(rr, c_ms_msub[ms * 3 + 0]);
        unsigned int t2 = rr - r2 * d2;
        unsigned int tmp = m1;
        rk = k2;
        for (int j = k1 - 1; j >= 0; --j) {
            int idx = 31 - __clz(tmp);
            tmp ^= (1u << idx);
            unsigned int c = s_binom[j * 25 + rk];
            unsigned int take = (r2 >= c) ? 1u : 0u;
            r2 -= take ? c : 0u;
            rk -= (int)take;
            m2 |= (take << idx);
        }
        if (k3 > 0) {
            unsigned int d3 = c_ms_dsub[ms * 3 + 1];
            unsigned int r3 = (d3 == 1u) ? t2 : __umulhi(t2, c_ms_msub[ms * 3 + 1]);
            unsigned int r4 = t2 - r3 * d3;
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
            if (k4 > 0) {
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
            }
        }
    }

    int e = v / vecs_per_exp;
    unsigned int neg_mask = decode_golay_256b(g_idx, s_glo, s_ghi) ^ m1 ^ m2 ^ m3 ^ m4;
    float sc = g_lut_f32[e * 4 + bin] * c_ms_inv_norm[ms];
    float* dst = out_vec + (size_t)v * 24u;
    #pragma unroll
    for (int i = 0; i < 24; ++i) {
        int a = 1 + 2 * (int)(((m1 >> i) & 1u) + ((m2 >> i) & 1u) + ((m3 >> i) & 1u) + ((m4 >> i) & 1u));
        float w = ((neg_mask >> i) & 1u) ? -(float)a : (float)a;
        dst[i] = w * sc;
    }
}
"""


class L24A38GPUCodec:
    _inst = None

    @classmethod
    def get(cls, device: str = "cuda") -> "L24A38GPUCodec":
        if cls._inst is None:
            cls._inst = cls(device)
        return cls._inst

    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device)
        self.tables = build_l24a38_tables()
        self.mod = CudaModule(_build_l24a38_codec_cuda_source())
        self.fn_enc = self.mod.get_func("l24a38_encode_dual_kernel")
        self.fn_enc_exact = self.mod.get_func("l24a38_encode_dual_exact_kernel")
        self.fn_dec = self.mod.get_func("l24a38_decode_batched_kernel")
        self.radii_6 = torch.tensor([8.0, 8.9, 9.5, 10.0, 10.45, 10.9], dtype=torch.float32, device=self.device)
        self.bin_off_i64 = torch.tensor(self.tables["bin_off"][:4].astype(np.int64), dtype=torch.int64, device=self.device)

    @torch.no_grad()
    def encode_dual(self, V_norm: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Run fast 6-radius heuristic dual (m<=6 & m<=7) Leech-24D encoder on V_norm [N, 24] float32."""
        N = V_norm.shape[0]
        dev = self.device
        gs = torch.empty((N,), dtype=torch.int32, device=dev)
        rs = torch.empty((N,), dtype=torch.int32, device=dev)
        dots = torch.empty((N,), dtype=torch.float32, device=dev)
        gl = torch.empty((N,), dtype=torch.int32, device=dev)
        rl = torch.empty((N,), dtype=torch.int32, device=dev)
        dotl = torch.empty((N,), dtype=torch.float32, device=dev)
        stream = torch.cuda.current_stream().cuda_stream
        self.mod.launch(
            self.fn_enc, (N, 1, 1), (256, 1, 1), 0, stream,
            (
                ctypes.c_void_p(V_norm.data_ptr()),
                ctypes.c_void_p(self.radii_6.data_ptr()),
                ctypes.c_void_p(gs.data_ptr()),
                ctypes.c_void_p(rs.data_ptr()),
                ctypes.c_void_p(dots.data_ptr()),
                ctypes.c_void_p(gl.data_ptr()),
                ctypes.c_void_p(rl.data_ptr()),
                ctypes.c_void_p(dotl.data_ptr()),
                ctypes.c_int(6),
                ctypes.c_int(N),
            ),
        )
        return gs, rs, dots, gl, rl, dotl

    @torch.no_grad()
    def encode_dual_exact(self, V_norm: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Run EXACT Golay-exhaustive dual (m<=6 & m<=7) Leech-24D encoder on V_norm [N, 24] float32."""
        N = V_norm.shape[0]
        dev = self.device
        gs = torch.empty((N,), dtype=torch.int32, device=dev)
        rs = torch.empty((N,), dtype=torch.int32, device=dev)
        dots = torch.empty((N,), dtype=torch.float32, device=dev)
        gl = torch.empty((N,), dtype=torch.int32, device=dev)
        rl = torch.empty((N,), dtype=torch.int32, device=dev)
        dotl = torch.empty((N,), dtype=torch.float32, device=dev)
        stream = torch.cuda.current_stream().cuda_stream
        self.mod.launch(
            self.fn_enc_exact, (N, 1, 1), (256, 1, 1), 0, stream,
            (
                ctypes.c_void_p(V_norm.data_ptr()),
                ctypes.c_void_p(gs.data_ptr()),
                ctypes.c_void_p(rs.data_ptr()),
                ctypes.c_void_p(dots.data_ptr()),
                ctypes.c_void_p(gl.data_ptr()),
                ctypes.c_void_p(rl.data_ptr()),
                ctypes.c_void_p(dotl.data_ptr()),
                ctypes.c_int(N),
            ),
        )
        return gs, rs, dots, gl, rl, dotl

    @torch.no_grad()
    def decode_batched(
        self, lo_u32: torch.Tensor, hi6_u: torch.Tensor, g_lut_f32: torch.Tensor, vecs_per_exp: int
    ) -> torch.Tensor:
        N = lo_u32.numel()
        v_dec = torch.empty((N, 24), dtype=torch.float32, device=self.device)
        stream = torch.cuda.current_stream().cuda_stream
        self.mod.launch(
            self.fn_dec, ((N + 255) >> 8, 1, 1), (256, 1, 1), 0, stream,
            (
                ctypes.c_void_p(lo_u32.data_ptr()),
                ctypes.c_void_p(hi6_u.data_ptr()),
                ctypes.c_void_p(g_lut_f32.data_ptr()),
                ctypes.c_void_p(v_dec.data_ptr()),
                ctypes.c_int(vecs_per_exp),
                ctypes.c_int(N),
            ),
        )
        return v_dec

    @torch.no_grad()
    def encode_matrix_3x8(self, W_rot: torch.Tensor, return_what: bool = False, exact: bool = True) -> dict[str, torch.Tensor]:
        M, K = W_rot.shape
        M_pad = ((M + 2) // 3) * 3
        R3 = M_pad // 3
        K8 = K // 8
        dev = self.device
        Wp = torch.zeros((M_pad, K), dtype=torch.float32, device=dev)
        Wp[:M] = W_rot.to(device=dev, dtype=torch.float32)
        V = Wp.view(R3, 3, K8, 8).permute(0, 2, 1, 3).reshape(R3, K8, 24).contiguous()
        row_rms = torch.sqrt(V.square().mean(dim=(1, 2)).clamp(min=1e-12))
        if M_pad > M:
            row_rms[-1] = torch.sqrt(Wp[(R3 - 1) * 3 : M].square().mean().clamp(min=1e-12))
        row_sc_f16 = row_rms.to(torch.float16).clamp(min=1e-4)
        V_norm = (V / row_sc_f16.float()[:, None, None]).reshape(-1, 24).contiguous()
        N = V_norm.shape[0]

        gs, rs, dots, gl, rl, dotl = self.encode_dual_exact(V_norm) if exact else self.encode_dual(V_norm)
        bd = torch.stack([dots, dotl, dotl, dots], dim=1)
        r_b = torch.tensor([3.45, 4.20, 5.03, 5.75], dtype=torch.float32, device=dev)
        bd_sub = bd[:: max(1, N // 65536)]
        for _ in range(15):
            bb = ((r_b[None, :] ** 2) - 2.0 * r_b[None, :] * bd_sub).argmin(dim=1)
            for b in range(4):
                sel = (bb == b)
                if sel.sum() > 16:
                    r_b[b] = bd_sub[sel, b].mean()
        g_lut_f16 = r_b.to(torch.float16)
        g_lut_f32 = g_lut_f16.float()

        best_b = ((g_lut_f32[None, :] ** 2) - 2.0 * g_lut_f32[None, :] * bd).argmin(dim=1)
        use_large = (best_b == 1) | (best_b == 2)
        g_win = torch.where(use_large, gl, gs).to(torch.int64) & 0xFFF
        r_win = torch.where(use_large, rl, rs).to(torch.int64) & 0xFFFFFFFF
        R_full = r_win + self.bin_off_i64[best_b]

        lo_u32 = (g_win | ((R_full & 0xFFFFF) << 12)).to(torch.uint32).view(torch.int32).view(R3, K8)
        hi6_pk = pack_6bit_gains(((R_full >> 20) & 63).to(torch.int32).view(R3, K8))
        out = {"codes_lo": lo_u32, "codes_hi6": hi6_pk, "row_sc": row_sc_f16, "g_lut": g_lut_f16}
        if return_what:
            hi6_u = unpack_6bit_gains(hi6_pk).contiguous()
            v_dec = self.decode_batched(lo_u32.contiguous(), hi6_u, g_lut_f32.unsqueeze(0).contiguous(), N)
            V_out = v_dec.view(R3, K8, 24) * row_sc_f16.float()[:, None, None]
            out["W_hat"] = V_out.view(R3, K8, 3, 8).permute(0, 2, 1, 3).reshape(M_pad, K)[:M]
        return out


if __name__ == "__main__":
    codec = L24A38GPUCodec.get()
    torch.manual_seed(42)
    V_chk = torch.randn((4096, 24), device="cuda", dtype=torch.float32)
    gs_h, rs_h, ds_h, gl_h, rl_h, dl_h = codec.encode_dual(V_chk)
    gs_e, rs_e, ds_e, gl_e, rl_e, dl_e = codec.encode_dual_exact(V_chk)
    assert float((ds_e - ds_h).min().item()) >= -1e-4 and float((dl_e - dl_h).min().item()) >= -1e-4
    # Verify bit-exact roundtrip of exact encoder -> decoder!
    g_one = torch.ones((1, 4), dtype=torch.float32, device="cuda")
    R_l = rl_e.to(torch.int64) + codec.bin_off_i64[1]
    lo_l = ((gl_e.to(torch.int64) & 0xFFF) | ((R_l & 0xFFFFF) << 12)).to(torch.uint32).view(torch.int32).contiguous()
    hi_l = ((R_l >> 20) & 63).to(torch.int32).contiguous()
    v_dec = codec.decode_batched(lo_l, hi_l, g_one, vecs_per_exp=V_chk.shape[0])
    dot_err = float(((v_dec * V_chk).sum(-1) - dl_e).abs().max().item())
    norm_err = float((v_dec.norm(dim=-1) - 1.0).abs().max().item())
    assert dot_err < 1e-4 and norm_err < 1e-4, f"Exact roundtrip failed: dot_err={dot_err}, norm_err={norm_err}"
    print(f"[OK] Exact Golay search verified: dot_err={dot_err:.2e}, norm_err={norm_err:.2e}, gain vs 6-rad={float((dl_e - dl_h).mean()):+.5f}")
    for name, M, K in [("gate_up", 1024, 2048), ("down", 2048, 512)]:
        W = torch.randn((M, K), device="cuda", dtype=torch.float32) * 0.03
        q = codec.encode_matrix_3x8(W, return_what=True, exact=True)
        rel = float(torch.linalg.norm(W - q["W_hat"]) / torch.linalg.norm(W))
        nb = sum(q[k].numel() * q[k].element_size() for k in ("codes_lo", "codes_hi6", "row_sc", "g_lut"))
        print(f"[OK] {name} {M}x{K} (exact): {nb/1e3:.1f} KB ({nb*8/(M*K):.4f} bpp) | g_lut={[round(x,3) for x in q['g_lut'].tolist()]} | rel_err={rel:.5f}")
