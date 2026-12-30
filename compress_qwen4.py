"""
GPU-Accelerated Streaming Shard-by-Shard FWHT + E8 Compressor (v2) for Qwen/Qwen4-35B-A3B.

Default profile `e8_3bit` (~23.0 GB total, progressive nested bitstream!):
  - Backbone (3.56 GB) + Embed/LMHead (2.03 GB) -> E8-Voronoi R=4 (4.25 bpp, rel_err = 0.0853!) -> 1.55 GB
  - MoE Experts (64.43 GB) -> Progressive E8S-3bit (c1 int16 + c2 uint8, 3.25 bpp, rel_err = 0.1644!) -> 13.09 GB
  - 160M N-gram PLE (40.96 GB) -> Progressive E8S-3bit (c1 int16 + c2 uint8, 3.25 bpp, rel_err = 0.1644!) -> 8.32 GB
  - Routers & small 1D norms/conv1d/biases (0.06 GB) -> Exact BF16 -> 0.06 GB
  - TOTAL = 23.0 GB (AND because c1 + c2 is progressively nested, the runtime can instantly run as
    16.4 GB 2-bit, 20.4 GB hybrid, or 23.0 GB 3-bit from the EXACT SAME compressed directory!)
"""

import argparse
import concurrent.futures
import json
import math
import shutil
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from e8_codec import E8GPUContext, fwht_last_dim

HF_REPO = "Qwen/Qwen4-35B-A3B"
HF_BASE = f"https://huggingface.co/{HF_REPO}/resolve/main"
REPO_DIR = Path(__file__).resolve().parent
META_DIR = REPO_DIR / "model_meta"
NGRAM_SHARD_ROWS = 1_250_028
NGRAM_TOTAL_ROWS = 128 * NGRAM_SHARD_ROWS  # 160,003,584
NGRAM_DIM = 128
BLOCK_SIZE = 64

PROFILES = {
    "e8_2bit":   {"backbone": "e8_vor4", "embed": "e8_vor4", "moe": "e8_2bit", "ngram": "e8_2bit"},
    "e8_hybrid": {"backbone": "e8_vor4", "embed": "e8_vor4", "moe": "e8_3bit", "ngram": "e8_2bit"},
    "e8_3bit":   {"backbone": "e8_vor4", "embed": "e8_vor4", "moe": "e8_3bit", "ngram": "e8_3bit"},
}


def classify_tensor(name: str, shape: tuple[int, ...]) -> str:
    if name.startswith("model.visual."):
        return "SKIP_VISION"
    if name.startswith("mtp."):
        return "SKIP_MTP"
    if "ngram_embedding.shard_" in name:
        return "NGRAM"
    if ".mlp.experts." in name:
        return "MOE_EXPERT"
    if name.endswith(".mlp.gate.weight"):
        return "EXACT_ROUTER"
    if (
        len(shape) == 1
        or "conv1d" in name
        or "norm" in name
        or "A_log" in name
        or "dt_bias" in name
        or "shared_expert_gate" in name
        or "block_inject_weight" in name
        or "in_proj_a" in name
        or "in_proj_b" in name
    ):
        return "EXACT_SMALL"
    if "embed_tokens" in name or name == "lm_head.weight":
        return "EMBED_LMHEAD"
    return "BACKBONE_MAT"


def strip_text_prefix(name: str) -> str:
    if name.startswith("model.language_model."):
        return "model." + name[len("model.language_model."):]
    return name


def download_shard_parallel(shard_name: str, dest_path: Path, n_conns: int = 8) -> Path:
    url = f"{HF_BASE}/{shard_name}"
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "qwen4-e8-compressor/2.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        total_size = int(resp.headers["Content-Length"])
        final_url = resp.geturl()

    if dest_path.exists() and dest_path.stat().st_size == total_size:
        return dest_path

    tmp_path = dest_path.with_suffix(".part")
    with open(tmp_path, "wb") as f:
        f.truncate(total_size)

    chunk_size = math.ceil(total_size / n_conns)
    ranges = [(i * chunk_size, min((i + 1) * chunk_size - 1, total_size - 1)) for i in range(n_conns) if i * chunk_size < total_size]

    def fetch_range(start: int, end: int):
        cur = start
        for attempt in range(10):
            try:
                r = urllib.request.Request(
                    final_url,
                    headers={"Range": f"bytes={cur}-{end}", "User-Agent": "qwen4-e8-compressor/2.0"},
                )
                with urllib.request.urlopen(r, timeout=60) as resp:
                    with open(tmp_path, "r+b") as f:
                        f.seek(cur)
                        while cur <= end:
                            buf = resp.read(min(1024 * 1024, end - cur + 1))
                            if not buf:
                                break
                            f.write(buf)
                            cur += len(buf)
                if cur > end:
                    return
                raise IOError(f"Short read {start}-{end}: stopped at {cur}")
            except Exception:
                if attempt == 9:
                    raise
                time.sleep(min(30.0, 2.0 * (attempt + 1)))

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(ranges)) as ex:
        futs = [ex.submit(fetch_range, a, b) for a, b in ranges]
        for fut in futs:
            fut.result()

    if tmp_path.stat().st_size != total_size:
        raise RuntimeError(f"Size mismatch for {shard_name}: {tmp_path.stat().st_size} != {total_size}")
    tmp_path.replace(dest_path)
    dt = time.time() - t0
    print(f"  [DL] {shard_name} ({total_size/1e9:.2f} GB) in {dt:.1f}s ({total_size/1e6/dt:.1f} MB/s)", flush=True)
    return dest_path


def quantize_large_tensor(
    ctx: E8GPUContext,
    tensor_cpu: torch.Tensor,
    mode: str,
    row_chunk: int = 32768,
    forced_gamma: float | None = None,
) -> tuple[dict, float]:
    """Compress CPU BF16 tensor of shape (..., K) on GPU in row chunks (peak VRAM < 3 GB)."""
    orig_shape = tuple(tensor_cpu.shape)
    K = orig_shape[-1]
    assert K % BLOCK_SIZE == 0 and (K & (K - 1)) == 0, f"Invalid last dim {K} for shape {orig_shape}"
    flat = tensor_cpu.reshape(-1, K)
    N_rows = flat.shape[0]

    c1_dtype = torch.int32 if mode == "e8_vor4" else torch.int16
    c1_all = torch.empty((N_rows, K // 8), dtype=c1_dtype)
    c2_all = torch.empty((N_rows, K // 8), dtype=torch.uint8) if mode == "e8_3bit" else None
    scales_all = torch.empty((N_rows, K // BLOCK_SIZE), dtype=torch.float16)

    fixed_gamma = forced_gamma
    sum_err2 = 0.0
    sum_ref2 = 0.0

    for st in range(0, N_rows, row_chunk):
        en = min(st + row_chunk, N_rows)
        W = flat[st:en].to(device=ctx.device, dtype=torch.float32)
        W_rot = fwht_last_dim(W)
        out = ctx.quantize_tensor_rotated(W_rot, mode=mode, block_size=BLOCK_SIZE, fixed_gamma=fixed_gamma)
        if fixed_gamma is None and mode == "e8_3bit":
            fixed_gamma = out["gamma"]
        c1_all[st:en] = out["c1"].cpu()
        scales_all[st:en] = out["scales"].cpu()
        if c2_all is not None:
            c2_all[st:en] = out["c2"].cpu()

        sum_err2 += float((W_rot - out["W_hat"]).square().sum())
        sum_ref2 += float(W_rot.square().sum())

    rel_err = math.sqrt(sum_err2 / (sum_ref2 + 1e-12))
    res = {
        "c1": c1_all.reshape(orig_shape[:-1] + (K // 8,)),
        "scales": scales_all.reshape(orig_shape[:-1] + (K // BLOCK_SIZE,)),
        "gamma": float(fixed_gamma or 0.0),
        "mode": mode,
        "shape": list(orig_shape),
    }
    if c2_all is not None:
        res["c2"] = c2_all.reshape(orig_shape[:-1] + (K // 8,))
    return res, rel_err


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=list(PROFILES.keys()), default="e8_3bit")
    parser.add_argument("--out-dir", type=str, default="")
    parser.add_argument("--tmp-dir", type=str, default=str(REPO_DIR / "tmp_shards"))
    parser.add_argument("--conns", type=int, default=8)
    parser.add_argument("--keep-shards", action="store_true")
    parser.add_argument("--max-shards", type=int, default=33)
    args = parser.parse_args()

    out_dir = Path(args.out_dir or str(REPO_DIR / f"qwen4_35b_{args.profile}"))
    tmp_dir = Path(args.tmp_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "moe_tensors").mkdir(parents=True, exist_ok=True)
    (out_dir / "backbone_parts").mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)

    meta_files = (
        "config.json", "generation_config.json", "tokenizer_config.json",
        "tiktoken.model", "tokenization_qwen4.py", "encoding_qwen4.py",
        "qwen4_detector.py", "model.safetensors.index.json",
    )
    for fn in meta_files:
        src = META_DIR / fn
        if not src.exists():
            url = f"{HF_BASE}/{fn}"
            req = urllib.request.Request(url, headers={"User-Agent": "qwen4-e8-compressor/2.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                src.write_bytes(resp.read())
        if fn != "model.safetensors.index.json":
            dst = out_dir / fn
            if not dst.exists():
                shutil.copy2(src, dst)

    profile_cfg = PROFILES[args.profile]
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"Resuming compression in {out_dir} ({len(manifest['completed_shards'])}/33 shards done)", flush=True)
    else:
        manifest = {
            "codec_version": 2,
            "source_repo": HF_REPO,
            "profile": args.profile,
            "profile_cfg": profile_cfg,
            "block_size": BLOCK_SIZE,
            "ngram_total_rows": NGRAM_TOTAL_ROWS,
            "ngram_shard_rows": NGRAM_SHARD_ROWS,
            "ngram_dim": NGRAM_DIM,
            "ngram_gamma": 0.0,
            "completed_shards": [],
            "tensors": {},
        }

    ngram_mode = profile_cfg["ngram"]
    ng_c1_path = out_dir / "ngram_c1.bin"
    ng_sc_path = out_dir / "ngram_scales.bin"
    ng_c2_path = out_dir / "ngram_c2.bin" if ngram_mode == "e8_3bit" else None

    ng_c1_mm = np.memmap(ng_c1_path, dtype=np.int16, mode="r+" if ng_c1_path.exists() else "w+",
                         shape=(NGRAM_TOTAL_ROWS, NGRAM_DIM // 8))
    ng_sc_mm = np.memmap(ng_sc_path, dtype=np.float16, mode="r+" if ng_sc_path.exists() else "w+",
                         shape=(NGRAM_TOTAL_ROWS, NGRAM_DIM // BLOCK_SIZE))
    ng_c2_mm = None
    if ng_c2_path is not None:
        ng_c2_mm = np.memmap(ng_c2_path, dtype=np.uint8, mode="r+" if ng_c2_path.exists() else "w+",
                             shape=(NGRAM_TOTAL_ROWS, NGRAM_DIM // 8))

    idx_data = json.loads((META_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx_data["weight_map"]
    shards_to_tensors: dict[str, list[str]] = {}
    for tname, sname in weight_map.items():
        shards_to_tensors.setdefault(sname, []).append(tname)

    all_shards = sorted(shards_to_tensors.keys())[: args.max_shards]
    todo_shards = [s for s in all_shards if s not in manifest["completed_shards"]]
    # Compress already-cached shards in tmp_dir FIRST!
    todo_shards.sort(key=lambda s: (0 if (tmp_dir / s).exists() else 1, s))
    print(f"Profile: {args.profile} -> {profile_cfg} | Shards to process: {len(todo_shards)}/{len(all_shards)}", flush=True)

    ctx = E8GPUContext("cuda")
    print(f"RTX GPU ready: {torch.cuda.get_device_name(0)}", flush=True)

    t_global = time.time()
    dl_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    next_fut = dl_executor.submit(download_shard_parallel, todo_shards[0], tmp_dir / todo_shards[0], args.conns) if todo_shards else None

    for i, shard_name in enumerate(todo_shards):
        shard_path = next_fut.result()
        if i + 1 < len(todo_shards):
            nxt = todo_shards[i + 1]
            next_fut = dl_executor.submit(download_shard_parallel, nxt, tmp_dir / nxt, args.conns)
        else:
            next_fut = None

        t_sh = time.time()
        backbone_tensors: dict[str, torch.Tensor] = {}
        shard_errs = []

        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for orig_name in sorted(f.keys()):
                sl = f.get_slice(orig_name)
                shape = tuple(sl.get_shape())
                cat = classify_tensor(orig_name, shape)
                if cat in ("SKIP_VISION", "SKIP_MTP"):
                    continue

                t_cpu = f.get_tensor(orig_name)
                clean_name = strip_text_prefix(orig_name)

                if cat == "NGRAM":
                    sh_idx = int(orig_name.split("ngram_embedding.shard_")[1].split(".")[0])
                    row_start = sh_idx * NGRAM_SHARD_ROWS
                    row_end = row_start + shape[0]
                    # Hold ONE universal ngram_gamma across all 128 shards so single-memmap decode is exact!
                    forced_g = manifest["ngram_gamma"] if manifest["ngram_gamma"] != 0.0 else None
                    res, rerr = quantize_large_tensor(ctx, t_cpu, ngram_mode, row_chunk=262144, forced_gamma=forced_g)
                    ng_c1_mm[row_start:row_end] = res["c1"].numpy()
                    ng_sc_mm[row_start:row_end] = res["scales"].numpy()
                    if ng_c2_mm is not None:
                        ng_c2_mm[row_start:row_end] = res["c2"].numpy()
                    if manifest["ngram_gamma"] == 0.0 and res["gamma"] != 0.0:
                        manifest["ngram_gamma"] = res["gamma"]
                    manifest["tensors"][f"ngram_shard_{sh_idx}"] = {
                        "cat": "NGRAM", "mode": ngram_mode, "rel_err": round(rerr, 5), "gamma": round(res["gamma"], 6)
                    }
                    shard_errs.append(("NGRAM", rerr))

                elif cat == "MOE_EXPERT":
                    parts = clean_name.split(".")
                    layer_idx = int(parts[2])
                    kind = parts[-1]
                    moe_mode = profile_cfg["moe"]
                    res, rerr = quantize_large_tensor(ctx, t_cpu, moe_mode, row_chunk=32768)
                    save_dict = {"c1": res["c1"], "scales": res["scales"]}
                    if "c2" in res:
                        save_dict["c2"] = res["c2"]
                    out_file = out_dir / "moe_tensors" / f"layer_{layer_idx:02d}_{kind}.safetensors"
                    save_file(save_dict, str(out_file))
                    manifest["tensors"][clean_name] = {
                        "cat": "MOE_EXPERT",
                        "file": f"moe_tensors/layer_{layer_idx:02d}_{kind}.safetensors",
                        "mode": moe_mode,
                        "shape": res["shape"],
                        "gamma": res["gamma"],
                        "rel_err": round(rerr, 5),
                    }
                    shard_errs.append((f"L{layer_idx}.{kind}", rerr))

                elif cat in ("BACKBONE_MAT", "EMBED_LMHEAD"):
                    bmode = profile_cfg["embed"] if cat == "EMBED_LMHEAD" else profile_cfg["backbone"]
                    res, rerr = quantize_large_tensor(ctx, t_cpu, bmode, row_chunk=32768)
                    backbone_tensors[f"{clean_name}.__c1"] = res["c1"]
                    backbone_tensors[f"{clean_name}.__scales"] = res["scales"]
                    if "c2" in res:
                        backbone_tensors[f"{clean_name}.__c2"] = res["c2"]
                    manifest["tensors"][clean_name] = {
                        "cat": cat,
                        "mode": bmode,
                        "shape": res["shape"],
                        "gamma": res["gamma"],
                        "rel_err": round(rerr, 5),
                    }
                    shard_errs.append((clean_name.split(".")[-2], rerr))

                elif cat in ("EXACT_ROUTER", "EXACT_SMALL"):
                    backbone_tensors[clean_name] = t_cpu.contiguous()
                    manifest["tensors"][clean_name] = {
                        "cat": cat,
                        "mode": "exact",
                        "shape": list(shape),
                        "dtype": str(t_cpu.dtype),
                    }

        if backbone_tensors:
            save_file(backbone_tensors, str(out_dir / "backbone_parts" / shard_name))

        ng_c1_mm.flush()
        ng_sc_mm.flush()
        if ng_c2_mm is not None:
            ng_c2_mm.flush()

        manifest["completed_shards"].append(shard_name)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        if not args.keep_shards:
            try:
                shard_path.unlink()
            except OSError:
                pass

        dt_sh = time.time() - t_sh
        avg_e = sum(e for _, e in shard_errs) / max(len(shard_errs), 1)
        done_n = len(manifest["completed_shards"])
        elapsed = time.time() - t_global
        eta = (elapsed / (i + 1)) * (len(todo_shards) - (i + 1))
        print(
            f"[{done_n:2d}/{len(all_shards)}] {shard_name} GPU-compressed in {dt_sh:5.1f}s | "
            f"{len(shard_errs)} tensors avg_err={avg_e:.4f} | total_elapsed={elapsed/60:.1f}m ETA={eta/60:.1f}m",
            flush=True,
        )

    dl_executor.shutdown(wait=True)

    if len(manifest["completed_shards"]) == 33:
        print("\nConsolidating backbone_parts -> backbone.safetensors ...", flush=True)
        merged = {}
        for pf in sorted((out_dir / "backbone_parts").glob("*.safetensors")):
            merged.update(load_file(str(pf)))
        save_file(merged, str(out_dir / "backbone.safetensors"))
        total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file() and "backbone_parts" not in str(p))
        print(f"DONE! Total compressed Qwen4-35B-A3B ({args.profile}) size = {total_bytes/1e9:.2f} GB in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
