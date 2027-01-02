"""
Ultra-Fast Fused-CUDA 1.125-bit Conway-Sloane 256-Unit-Sphere E8 N-gram Compressor.

Compresses all 160,003,584 x 128 Qwen4-35B-A3B N-gram PLE embeddings into exact 1.125 bpp
(2.880 GB, -5.44 GB vs 3-bit, 14.2x smaller than 40.96 GB BF16!):
  - `--source bf16` (v2.3.0 default): streams unquantized BF16 shards directly via HTTP-Range from
    `Qwen/Qwen4-35B-A3B`, applies exact H128 FWHT, and encodes directly without 3-bit double-quantization!
  - `--source 3bit`: fast offline re-encoding directly from local 3-bit FWHT memmaps (~10-20s).

Codebook (256 exact unit-norm vectors on S^7, ZERO decode LUT!):
  - 0..111   (112 pts): Type-A E8 minimal roots  +-1/sqrt(2) at pair (a < b)
  - 112..239 (128 pts): Type-B E8 minimal roots  +-1/sqrt(8) at all 8 coords (even neg parity)
  - 240..255 ( 16 pts): Type-C 8D orthoplex axes +-1.0 at single coord c

Scale modes (both exactly 1.125 bpp = 2.880 GB total!):
  - fp16_128: 1 FP16 scale per 128-dim row   -> ngram_e8_1bit_q.bin (2.560 GB) + ngram_e8_1bit_d.bin (0.320 GB)
  - fp8_64:   2 FP8_e4m3 scales per 64 dims  -> ngram_e8_1bit_q.bin (2.560 GB) + ngram_e8_1bit_d.bin (0.320 GB)
"""

import argparse
import concurrent.futures
import ctypes
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from compress_moe_ldlq_2bit import BF16MoEStreamer
from e8_codec import E8GPUContext, fwht_last_dim
from nvrtc_loader import CudaModule

_ENCODE_SRC = r"""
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

// Grid: ((N + 15) / 16, 1, 1), Block: (256, 1, 1) -> 16 rows/block, 16 threads/row (1 thread per 8D sub-vector!)
extern "C" __global__ void encode_ngram_3bit_to_1bit_e8(
    const short* __restrict__ c1,          // [N, 16] int16
    const unsigned short* __restrict__ sc, // [N, 2]  fp16
    const unsigned char* __restrict__ c2,  // [N, 16] uint8
    const float* __restrict__ cb1,         // [65536, 8] float32
    const float* __restrict__ cb2,         // [256, 8] float32
    unsigned char* __restrict__ out_q,     // [N, 16] uint8
    float* __restrict__ out_d64,           // [N, 2] float32 (exact optimal scale per 64-dim half)
    unsigned short* __restrict__ out_d128, // [N] fp16 (exact optimal scale per 128-dim row)
    float gamma,
    int N
) {
    const int tid    = threadIdx.x;
    const int row_in = tid >> 4;     // 0..15
    const int k      = tid & 15;     // 0..15 (sub-vector index)
    const int r      = blockIdx.x * 16 + row_in;
    if (r >= N) return;

    const size_t idx16 = (size_t)r * 16u + (size_t)k;
    const unsigned int code1 = ((unsigned int)(unsigned short)c1[idx16]);
    const unsigned int code2 = (unsigned int)c2[idx16];
    const float s = f16_to_f32(sc[(size_t)r * 2u + (k >> 3)]);

    const float* p1 = cb1 + (size_t)code1 * 8u;
    const float* p2 = cb2 + (size_t)code2 * 8u;

    float v[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        v[c] = (p1[c] + gamma * p2[c]) * s;
    }

    const float inv_s2 = 0.7071067811865475f;
    const float inv_s8 = 0.3535533905932738f;

    // Type-A (top-2 abs coords) + Type-C (top-1 abs coord)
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
    float score_c = a0;

    // Type-B (all 8 coords, even neg parity)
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
    float best_dot;
    if (score_c >= score_a && score_c >= score_b) {
        code = (unsigned char)(240u + ((unsigned int)i0 << 1) + (v[i0] < 0.0f ? 1u : 0u));
        best_dot = score_c;
    } else if (score_a >= score_b) {
        int a = (i0 < i1) ? i0 : i1;
        int b = (i0 < i1) ? i1 : i0;
        unsigned int pid = (unsigned int)(a * (15 - a) / 2 + (b - a - 1));
        unsigned int sa = (v[a] < 0.0f) ? 1u : 0u;
        unsigned int sb = (v[b] < 0.0f) ? 2u : 0u;
        code = (unsigned char)((pid << 2) | sa | sb);
        best_dot = score_a;
    } else {
        code = (unsigned char)(112u + (mask & 0x7Fu));
        best_dot = score_b;
    }
    out_q[idx16] = code;

    // Reduce best_dot across 8 threads (half-row 64 dims) and 16 threads (full row 128 dims)
    float s8 = best_dot;
    s8 += __shfl_xor_sync(0xFFFFFFFFu, s8, 4);
    s8 += __shfl_xor_sync(0xFFFFFFFFu, s8, 2);
    s8 += __shfl_xor_sync(0xFFFFFFFFu, s8, 1);
    if ((k & 7) == 0) {
        out_d64[(size_t)r * 2u + (k >> 3)] = s8 * 0.125f;
    }
    float s16 = s8 + __shfl_xor_sync(0xFFFFFFFFu, s8, 8);
    if (k == 0) {
        out_d128[r] = f32_to_f16(s16 * 0.0625f);
    }
}

// Direct FWHT-rotated FP32 [N, 128] -> 1.125-bit 256-unit E8 encoder (eliminates 3-bit intermediate noise!)
extern "C" __global__ void encode_ngram_f32_to_1bit_e8(
    const float* __restrict__ in_rot,      // [N, 128] float32 (already H128 FWHT-rotated)
    unsigned char* __restrict__ out_q,     // [N, 16] uint8
    float* __restrict__ out_d64,           // [N, 2] float32
    unsigned short* __restrict__ out_d128, // [N] fp16
    int N
) {
    const int tid    = threadIdx.x;
    const int row_in = tid >> 4;
    const int k      = tid & 15;
    const int r      = blockIdx.x * 16 + row_in;
    if (r >= N) return;

    const size_t idx16 = (size_t)r * 16u + (size_t)k;
    const float* src = in_rot + idx16 * 8u;
    float v[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) v[c] = src[c];

    const float inv_s2 = 0.7071067811865475f;
    const float inv_s8 = 0.3535533905932738f;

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
    float score_c = a0;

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
    float best_dot;
    if (score_c >= score_a && score_c >= score_b) {
        code = (unsigned char)(240u + ((unsigned int)i0 << 1) + (v[i0] < 0.0f ? 1u : 0u));
        best_dot = score_c;
    } else if (score_a >= score_b) {
        int a = (i0 < i1) ? i0 : i1;
        int b = (i0 < i1) ? i1 : i0;
        unsigned int pid = (unsigned int)(a * (15 - a) / 2 + (b - a - 1));
        unsigned int sa = (v[a] < 0.0f) ? 1u : 0u;
        unsigned int sb = (v[b] < 0.0f) ? 2u : 0u;
        code = (unsigned char)((pid << 2) | sa | sb);
        best_dot = score_a;
    } else {
        code = (unsigned char)(112u + (mask & 0x7Fu));
        best_dot = score_b;
    }
    out_q[idx16] = code;

    float s8 = best_dot;
    s8 += __shfl_xor_sync(0xFFFFFFFFu, s8, 4);
    s8 += __shfl_xor_sync(0xFFFFFFFFu, s8, 2);
    s8 += __shfl_xor_sync(0xFFFFFFFFu, s8, 1);
    if ((k & 7) == 0) {
        out_d64[(size_t)r * 2u + (k >> 3)] = s8 * 0.125f;
    }
    float s16 = s8 + __shfl_xor_sync(0xFFFFFFFFu, s8, 8);
    if (k == 0) {
        out_d128[r] = f32_to_f16(s16 * 0.0625f);
    }
}
"""


@torch.no_grad()
def compress_all_ngram(model_dir: Path, scale_mode: str = "fp8_64", batch_rows: int = 1_048_576):
    assert scale_mode in ("fp16_128", "fp8_64")
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    total_rows = int(manifest["ngram_total_rows"])
    gamma = float(manifest["ngram_gamma"])

    ctx = E8GPUContext("cuda")
    mod = CudaModule(_ENCODE_SRC)
    fn = mod.get_func("encode_ngram_3bit_to_1bit_e8")

    c1_mm = np.memmap(model_dir / "ngram_c1.bin", dtype=np.int16, mode="r", shape=(total_rows, 16))
    sc_mm = np.memmap(model_dir / "ngram_scales.bin", dtype=np.float16, mode="r", shape=(total_rows, 2))
    c2_mm = np.memmap(model_dir / "ngram_c2.bin", dtype=np.uint8, mode="r", shape=(total_rows, 16))

    q_path = model_dir / "ngram_e8_1bit_q.bin"
    d_path = model_dir / "ngram_e8_1bit_d.bin"
    meta_path = model_dir / "ngram_e8_1bit_meta.json"

    out_q_mm = np.memmap(q_path, dtype=np.uint8, mode="w+", shape=(total_rows, 16))
    if scale_mode == "fp16_128":
        out_d_mm = np.memmap(d_path, dtype=np.float16, mode="w+", shape=(total_rows, 1))
    else:
        out_d_mm = np.memmap(d_path, dtype=np.uint8, mode="w+", shape=(total_rows, 2))

    # Preallocate pinned staging + GPU buffers (zero per-batch alloc!)
    c1_gpu = torch.empty((batch_rows, 16), dtype=torch.int16, device="cuda")
    sc_gpu = torch.empty((batch_rows, 2), dtype=torch.float16, device="cuda")
    c2_gpu = torch.empty((batch_rows, 16), dtype=torch.uint8, device="cuda")
    oq_gpu = torch.empty((batch_rows, 16), dtype=torch.uint8, device="cuda")
    od64_gpu = torch.empty((batch_rows, 2), dtype=torch.float32, device="cuda")
    od128_gpu = torch.empty((batch_rows,), dtype=torch.float16, device="cuda")

    print(
        f"Compressing {total_rows:,} x 128 N-gram PLE rows -> 1.125-bit E8 ({scale_mode}, 2.880 GB)...",
        flush=True,
    )
    t0 = time.perf_counter()
    done = 0

    for st in range(0, total_rows, batch_rows):
        en = min(st + batch_rows, total_rows)
        n = en - st
        c1_gpu[:n].copy_(torch.from_numpy(np.array(c1_mm[st:en], copy=False)), non_blocking=True)
        sc_gpu[:n].copy_(torch.from_numpy(np.array(sc_mm[st:en], copy=False)), non_blocking=True)
        c2_gpu[:n].copy_(torch.from_numpy(np.array(c2_mm[st:en], copy=False)), non_blocking=True)

        grid = ((n + 15) // 16, 1, 1)
        stream = torch.cuda.current_stream().cuda_stream
        mod.launch(
            fn, grid, (256, 1, 1), 0, stream,
            (
                ctypes.c_uint64(c1_gpu.data_ptr()),
                ctypes.c_uint64(sc_gpu.data_ptr()),
                ctypes.c_uint64(c2_gpu.data_ptr()),
                ctypes.c_uint64(ctx.cb_inv_f32.data_ptr()),
                ctypes.c_uint64(ctx.cb256_f32.data_ptr()),
                ctypes.c_uint64(oq_gpu.data_ptr()),
                ctypes.c_uint64(od64_gpu.data_ptr()),
                ctypes.c_uint64(od128_gpu.data_ptr()),
                ctypes.c_float(gamma),
                ctypes.c_int32(n),
            ),
        )

        out_q_mm[st:en] = oq_gpu[:n].cpu().numpy()
        if scale_mode == "fp16_128":
            out_d_mm[st:en, 0] = od128_gpu[:n].cpu().numpy()
        else:
            d_fp8 = od64_gpu[:n].to(torch.float8_e4m3fn).view(torch.uint8)
            out_d_mm[st:en] = d_fp8.cpu().numpy()

        done = en
        if (done // batch_rows) % 32 == 0 or done == total_rows:
            dt = time.perf_counter() - t0
            print(
                f"  {done:11,d}/{total_rows:,d} ({100.0*done/total_rows:5.1f}%) | "
                f"{dt:5.1f}s ({done/1e6/max(dt,1e-3):.2f} M rows/s)",
                flush=True,
            )

    out_q_mm.flush()
    out_d_mm.flush()
    del out_q_mm, out_d_mm

    q_sz = q_path.stat().st_size
    d_sz = d_path.stat().st_size
    meta = {
        "format": "e8_256unit_1bit",
        "scale_mode": scale_mode,
        "total_rows": total_rows,
        "dim": 128,
        "q_file": q_path.name,
        "d_file": d_path.name,
        "bytes_total": q_sz + d_sz,
        "bpp": (q_sz + d_sz) * 8.0 / (total_rows * 128),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    dt = time.perf_counter() - t0
    print(
        f"Done in {dt:.2f}s! Wrote {q_path.name} ({q_sz/1e9:.3f} GB) + {d_path.name} ({d_sz/1e9:.3f} GB) "
        f"= {(q_sz+d_sz)/1e9:.3f} GB ({meta['bpp']:.3f} bpp)!",
        flush=True,
    )

    # Quick mathematical sanity check on first 8,192 rows vs PyTorch reference!
    from eval_ppl_quality import quantize_e8_256unit_1bit_sim
    N_chk = 8192
    c1_chk = torch.from_numpy(np.array(c1_mm[:N_chk], copy=True)).cuda()
    sc_chk = torch.from_numpy(np.array(sc_mm[:N_chk], copy=True)).cuda()
    c2_chk = torch.from_numpy(np.array(c2_mm[:N_chk], copy=True)).cuda()
    X3 = ctx.decode_rotated(c1_chk, sc_chk, c2_chk, gamma, "e8_3bit", out_dtype=torch.float32)
    X_ref = quantize_e8_256unit_1bit_sim(X3, scale_mode=scale_mode)

    # Decode from written disk files via analytical table!
    q_chk = torch.from_numpy(np.array(np.memmap(q_path, np.uint8, "r", shape=(total_rows, 16))[:N_chk], copy=True)).cuda()
    if scale_mode == "fp16_128":
        d_chk = torch.from_numpy(np.array(np.memmap(d_path, np.float16, "r", shape=(total_rows, 1))[:N_chk], copy=True)).cuda().float()
    else:
        d_u8 = torch.from_numpy(np.array(np.memmap(d_path, np.uint8, "r", shape=(total_rows, 2))[:N_chk], copy=True)).cuda()
        d_chk = d_u8.view(torch.float8_e4m3fn).float()

    # Build exact 256-pt unit codebook matching kernel codes 0..255!
    cb = torch.zeros((256, 8), dtype=torch.float32, device="cuda")
    inv_s2 = 0.7071067811865475
    inv_s8 = 0.3535533905932738
    pairs = [(a, b) for a in range(8) for b in range(a + 1, 8)]
    for pid, (a, b) in enumerate(pairs):
        for s_bits in range(4):
            code = (pid << 2) | s_bits
            cb[code, a] = -inv_s2 if (s_bits & 1) else inv_s2
            cb[code, b] = -inv_s2 if (s_bits & 2) else inv_s2
    for m7 in range(128):
        bit7 = bin(m7).count("1") & 1
        mask = m7 | (bit7 << 7)
        for c in range(8):
            cb[112 + m7, c] = -inv_s8 if ((mask >> c) & 1) else inv_s8
    for c in range(8):
        cb[240 + 2 * c, c] = 1.0
        cb[240 + 2 * c + 1, c] = -1.0

    X_dec = cb[q_chk.long()]  # [N_chk, 16, 8]
    if scale_mode == "fp16_128":
        X_dec = X_dec.view(N_chk, 128) * d_chk
    else:
        X_dec = (X_dec.view(N_chk, 2, 64) * d_chk.unsqueeze(-1)).view(N_chk, 128)

    rel_ref = float(torch.linalg.norm(X3 - X_ref) / torch.linalg.norm(X3))
    rel_dec = float(torch.linalg.norm(X3 - X_dec) / torch.linalg.norm(X3))
    max_diff = float((X_ref - X_dec).abs().max())
    print(f"Verification (8,192 rows): ref rel_err={rel_ref:.5f}, disk CUDA rel_err={rel_dec:.5f}, max_diff={max_diff:.6f}", flush=True)


@torch.no_grad()
def compress_all_ngram_bf16(
    model_dir: Path,
    scale_mode: str = "fp16_128",
    batch_rows: int = 312_507,
    conns: int = 8,
):
    """
    Stream all 128 unquantized BF16 N-gram PLE shards (160,003,584 x 128 = 40.96 GB) via HTTP Range
    requests from `Qwen/Qwen4-35B-A3B`, apply exact H128 FWHT on GPU, and encode directly into
    1.125-bit 256-unit spherical E8 (2.880 GB, zero 3-bit double-quantization error!).
    """
    assert scale_mode in ("fp16_128", "fp8_64")
    repo_dir = Path(__file__).resolve().parent
    shard_rows = 1_250_028
    n_shards = 128
    total_rows = n_shards * shard_rows
    expected_shard_bytes = shard_rows * 128 * 2

    streamer = BF16MoEStreamer(
        index_path=repo_dir / "model_meta" / "model.safetensors.index.json",
        cache_dir=repo_dir / "tmp_shards" / "bf16_ngram_tmp",
        n_conns=conns,
        keep_cache=False,
    )

    mod = CudaModule(_ENCODE_SRC)
    fn = mod.get_func("encode_ngram_f32_to_1bit_e8")

    q_path = model_dir / "ngram_e8_1bit_q.bin"
    d_path = model_dir / "ngram_e8_1bit_d.bin"
    meta_path = model_dir / "ngram_e8_1bit_meta.json"

    out_q_mm = np.memmap(q_path, dtype=np.uint8, mode="w+", shape=(total_rows, 16))
    if scale_mode == "fp16_128":
        out_d_mm = np.memmap(d_path, dtype=np.float16, mode="w+", shape=(total_rows, 1))
    else:
        out_d_mm = np.memmap(d_path, dtype=np.uint8, mode="w+", shape=(total_rows, 2))

    oq_gpu = torch.empty((batch_rows, 16), dtype=torch.uint8, device="cuda")
    od64_gpu = torch.empty((batch_rows, 2), dtype=torch.float32, device="cuda")
    od128_gpu = torch.empty((batch_rows,), dtype=torch.float16, device="cuda")

    def _fetch_ngram_shard(shard_idx: int) -> np.ndarray:
        hf_key = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard_idx}.weight"
        shard_name = streamer.weight_map[hf_key]
        final_url, data_base, hdr = streamer._get_shard_meta(shard_name)
        info = hdr[hf_key]
        assert info["dtype"] == "BF16" and tuple(info["shape"]) == (shard_rows, 128)
        o0, o1 = info["data_offsets"]
        assert (o1 - o0) == expected_shard_bytes
        abs_start = data_base + o0
        buf = bytearray(expected_shard_bytes)
        mv = memoryview(buf)
        chunk_sz = math.ceil(expected_shard_bytes / conns)
        spans = [(i * chunk_sz, min((i + 1) * chunk_sz, expected_shard_bytes)) for i in range(conns) if i * chunk_sz < expected_shard_bytes]

        def _get(a: int, b: int):
            mv[a:b] = streamer._fetch_bytes(final_url, abs_start + a, abs_start + b)

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(spans)) as ex:
            for fut in [ex.submit(_get, a, b) for a, b in spans]:
                fut.result()
        return np.frombuffer(buf, dtype=np.uint16).reshape(shard_rows, 128)

    print(
        f"Streaming {n_shards} direct-BF16 N-gram shards ({total_rows:,} x 128) -> 1.125-bit E8 ({scale_mode}, 2.880 GB)...",
        flush=True,
    )
    t0 = time.perf_counter()
    dl_exec = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    next_fut = dl_exec.submit(_fetch_ngram_shard, 0)

    for s in range(n_shards):
        raw_u16 = next_fut.result()
        if s + 1 < n_shards:
            next_fut = dl_exec.submit(_fetch_ngram_shard, s + 1)

        base_row = s * shard_rows
        for st in range(0, shard_rows, batch_rows):
            en = min(st + batch_rows, shard_rows)
            n = en - st
            x_bf = torch.from_numpy(np.array(raw_u16[st:en], copy=True)).view(torch.bfloat16).to("cuda", dtype=torch.float32)
            x_rot = fwht_last_dim(x_bf).contiguous()
            del x_bf
            grid = ((n + 15) // 16, 1, 1)
            stream = torch.cuda.current_stream().cuda_stream
            mod.launch(
                fn, grid, (256, 1, 1), 0, stream,
                (
                    ctypes.c_uint64(x_rot.data_ptr()),
                    ctypes.c_uint64(oq_gpu.data_ptr()),
                    ctypes.c_uint64(od64_gpu.data_ptr()),
                    ctypes.c_uint64(od128_gpu.data_ptr()),
                    ctypes.c_int32(n),
                ),
            )
            del x_rot
            out_q_mm[base_row + st : base_row + en] = oq_gpu[:n].cpu().numpy()
            if scale_mode == "fp16_128":
                out_d_mm[base_row + st : base_row + en, 0] = od128_gpu[:n].cpu().numpy()
            else:
                out_d_mm[base_row + st : base_row + en] = od64_gpu[:n].to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()

        if (s + 1) % 16 == 0 or s == n_shards - 1:
            dt = time.perf_counter() - t0
            print(f"  [Direct-BF16 PLE] shard {s+1:3d}/{n_shards} ({100.0*(s+1)/n_shards:5.1f}%) | {dt:5.1f}s", flush=True)

    dl_exec.shutdown(wait=True)
    out_q_mm.flush()
    out_d_mm.flush()
    del out_q_mm, out_d_mm

    q_sz = q_path.stat().st_size
    d_sz = d_path.stat().st_size
    meta = {
        "format": "e8_256unit_1bit",
        "scale_mode": scale_mode,
        "total_rows": total_rows,
        "dim": 128,
        "q_file": q_path.name,
        "d_file": d_path.name,
        "bytes_total": q_sz + d_sz,
        "bpp": (q_sz + d_sz) * 8.0 / (total_rows * 128),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"Done direct-BF16 PLE in {time.perf_counter()-t0:.1f}s! Wrote {q_path.name} ({q_sz/1e9:.3f} GB) + "
        f"{d_path.name} ({d_sz/1e9:.3f} GB) = {(q_sz+d_sz)/1e9:.3f} GB ({meta['bpp']:.3f} bpp)!",
        flush=True,
    )


if __name__ == "__main__":
    repo_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=str, default=str(repo_dir / "qwen4_35b_e8_3bit"))
    p.add_argument("--source", choices=["bf16", "3bit"], default="bf16", help="'bf16' streams true unquantized BF16 shards (v2.3); '3bit' re-encodes local 3-bit memmaps")
    p.add_argument("--scale-mode", choices=["fp16_128", "fp8_64"], default="fp16_128")
    p.add_argument("--batch-rows", type=int, default=1_048_576)
    p.add_argument("--conns", type=int, default=8)
    args = p.parse_args()
    if args.source == "bf16":
        compress_all_ngram_bf16(Path(args.model_dir), scale_mode=args.scale_mode, conns=args.conns)
    else:
        compress_all_ngram(Path(args.model_dir), scale_mode=args.scale_mode, batch_rows=args.batch_rows)
