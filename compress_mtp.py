"""
Download ONLY the 31 native Qwen4-35B-A3B MTP tensors via parallel HTTP Range requests (~1.72 GB)
and compress them with our exact FWHT + E8 codec (quantize_large_tensor) into:
  - qwen4_35b_e8_3bit/mtp_backbone.safetensors (~28 MB)
  - qwen4_35b_e8_3bit/moe_tensors/mtp_0_gate_up.safetensors (~223 MB)
  - qwen4_35b_e8_3bit/moe_tensors/mtp_0_down.safetensors (~112 MB)
  - qwen4_35b_e8_3bit/mtp_manifest.json
"""
import concurrent.futures
import json
import math
import struct
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from compress_qwen4 import quantize_large_tensor
from e8_codec import E8GPUContext

HF_BASE = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/"
MTP_SHARDS = [
    "model-00031-of-00033.safetensors",
    "model-00032-of-00033.safetensors",
    "model-00033-of-00033.safetensors",
]
OUT_DIR = Path(__file__).resolve().parent / "qwen4_35b_e8_3bit"


def resolve_redirect(url: str) -> str:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "qwen4-e8-mtp/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.geturl()


def fetch_range_single(url: str, start: int, end_exclusive: int) -> bytes:
    hi = end_exclusive - 1
    for attempt in range(8):
        try:
            req = urllib.request.Request(
                url, headers={"Range": f"bytes={start}-{hi}", "User-Agent": "qwen4-e8-mtp/1.0"}
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) != (end_exclusive - start):
                raise IOError(f"Short read {start}-{hi}: got {len(data)}, expected {end_exclusive - start}")
            return data
        except Exception as e:
            if attempt == 7:
                raise
            time.sleep(min(20.0, 1.5 * (attempt + 1)))
    raise RuntimeError("unreachable")


def fetch_range_parallel(url: str, start: int, end_exclusive: int, n_conns: int = 8) -> bytes:
    total = end_exclusive - start
    if total <= 16 * 1024 * 1024:
        return fetch_range_single(url, start, end_exclusive)
    chunk = math.ceil(total / n_conns)
    spans = [(start + i * chunk, min(start + (i + 1) * chunk, end_exclusive)) for i in range(n_conns)]
    spans = [(a, b) for a, b in spans if a < b]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(spans)) as ex:
        parts = list(ex.map(lambda ab: fetch_range_single(url, ab[0], ab[1]), spans))
    return b"".join(parts)


def fetch_mtp_tensors() -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    t0 = time.time()
    for shard in MTP_SHARDS:
        final_url = resolve_redirect(HF_BASE + shard)
        raw0 = fetch_range_single(final_url, 0, 131072)
        hlen = struct.unpack("<Q", raw0[:8])[0]
        hdr_bytes = raw0[8 : 8 + hlen] if 8 + hlen <= len(raw0) else fetch_range_single(final_url, 8, 8 + hlen)
        hdr = json.loads(hdr_bytes.decode("utf-8"))
        data_base = 8 + hlen

        mtp_keys = sorted(k for k in hdr if "mtp" in k.lower())
        print(f"[{shard}] Downloading {len(mtp_keys)} MTP tensors...", flush=True)
        for k in mtp_keys:
            info = hdr[k]
            o0, o1 = info["data_offsets"]
            sz = o1 - o0
            t1 = time.time()
            buf = fetch_range_parallel(final_url, data_base + o0, data_base + o1, n_conns=8)
            assert info["dtype"] == "BF16", f"Unexpected dtype {info['dtype']}"
            arr = np.frombuffer(buf, dtype=np.uint16).copy()
            tensors[k] = torch.from_numpy(arr).view(torch.bfloat16).reshape(info["shape"])
            dt = time.time() - t1
            if sz >= 1_000_000:
                print(f"  GET {k:58s} {str(info['shape']):18s} {sz/1e6:7.2f} MB in {dt:.1f}s ({sz/1e6/max(dt,1e-3):.1f} MB/s)", flush=True)
    print(f"Downloaded all {len(tensors)} MTP tensors in {time.time()-t0:.1f}s!", flush=True)
    return tensors


@torch.no_grad()
def compress_mtp():
    tensors = fetch_mtp_tensors()
    ctx = E8GPUContext("cuda")

    bb_out: dict[str, torch.Tensor] = {}
    meta: dict[str, dict] = {}
    moe_dir = OUT_DIR / "moe_tensors"
    moe_dir.mkdir(parents=True, exist_ok=True)

    for name, w_cpu in sorted(tensors.items()):
        shape = list(w_cpu.shape)
        if name.endswith("experts.gate_up_proj") or name.endswith("experts.down_proj"):
            short = "mtp_0_gate_up.safetensors" if "gate_up" in name else "mtp_0_down.safetensors"
            print(f"Compressing {name} {shape} -> e8_3bit ...", flush=True)
            t0 = time.time()
            res, rel_err = quantize_large_tensor(ctx, w_cpu, mode="e8_3bit", row_chunk=32768)
            save_file(
                {
                    "c1": res["c1"].contiguous(),
                    "scales": res["scales"].contiguous(),
                    "c2": res["c2"].contiguous(),
                },
                str(moe_dir / short),
            )
            meta[name] = {
                "cat": "MTP_MOE",
                "mode": "e8_3bit",
                "shape": shape,
                "gamma": float(res["gamma"]),
                "file": f"moe_tensors/{short}",
                "rel_err": float(rel_err),
            }
            print(f"  saved {short} in {time.time()-t0:.1f}s: gamma={res['gamma']:.5f}, rel_err={rel_err:.4f}", flush=True)
        elif (
            w_cpu.ndim == 2
            and w_cpu.shape[0] >= 256
            and w_cpu.shape[1] >= 256
            and not name.endswith(".mlp.gate.weight")
            and "block_inject_weight" not in name
            and "shared_expert_gate" not in name
        ):
            res, rel_err = quantize_large_tensor(ctx, w_cpu, mode="e8_vor4", row_chunk=32768)
            bb_out[f"{name}.__c1"] = res["c1"].contiguous()
            bb_out[f"{name}.__scales"] = res["scales"].contiguous()
            meta[name] = {
                "cat": "MTP_MAT",
                "mode": "e8_vor4",
                "shape": shape,
                "gamma": 0.0,
                "rel_err": float(rel_err),
            }
            print(f"  {name:60s} e8_vor4 rel_err={rel_err:.4f}", flush=True)
        else:
            bb_out[name] = w_cpu.contiguous()
            meta[name] = {"cat": "MTP_EXACT", "mode": "bf16", "shape": shape}
            print(f"  {name:60s} exact BF16 {shape}", flush=True)

    bb_path = OUT_DIR / "mtp_backbone.safetensors"
    save_file(bb_out, str(bb_path))
    manifest_path = OUT_DIR / "mtp_manifest.json"
    manifest_path.write_text(json.dumps({"tensors": meta, "block_size": 64}, indent=2), encoding="utf-8")

    bb_mb = bb_path.stat().st_size / 1e6
    gu_mb = (moe_dir / "mtp_0_gate_up.safetensors").stat().st_size / 1e6
    dn_mb = (moe_dir / "mtp_0_down.safetensors").stat().st_size / 1e6
    print(
        f"\nDONE! MTP compressed total = {bb_mb + gu_mb + dn_mb:.1f} MB "
        f"(backbone={bb_mb:.1f} MB + MoE 3-bit={gu_mb+dn_mb:.1f} MB vs 1717.2 MB BF16!)",
        flush=True,
    )


if __name__ == "__main__":
    compress_mtp()
