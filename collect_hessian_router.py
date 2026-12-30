"""
Collect Exact FWHT-Basis MoE Input Hessians (H_gu, per-expert H_dn) and Router Statistics
for Qwen4-35B-A3B on a balanced multilingual calibration corpus (EN WikiText-2 train + RU Wiki + Python/CUDA code).

Memory-smart design for 12 GB RTX 4080:
  - Uses lru_experts=512 (0.67 GB VRAM) since sequential 512-tok prefill sweeps all 10,240 experts anyway.
  - Accumulates exact float32 H_gu [40, 2048, 2048] (671 MB) + router_counts/w2 [40, 256] directly on GPU/CPU.
  - Accumulates exact router-weighted float32 per-expert H_dn [256, 512, 512] directly on GPU in two 20-layer
    passes (5.36 GB VRAM peak per pass -> total VRAM <= 9.2 GB, ZERO WDDM spill, ZERO per-chunk PCIe overhead!).
  - Saves compact upper-triangular float32 H_dn per layer (134 MB/layer, lossless!).
"""

import argparse
import gc
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from qwen4_e8_runtime import load_qwen4_e8


def build_diverse_calib_chunks(tokenizer, calib_dir: Path, qwen_code_dir: Path, seq_len: int = 512, n_chunks: int = 96) -> tuple[list[torch.Tensor], dict]:
    """
    Build a strictly held-out (NO wiki.test.raw!) diverse multilingual calibration batch:
      - 50% English WikiText-2 train (wiki.train.raw)
      - 25% Russian Wikipedia (ru_wiki_calib.txt)
      - 25% Python & CUDA source code (qwen4_e8/*.py)
    """
    n_en = n_chunks // 2
    n_ru = n_chunks // 4
    n_code = n_chunks - n_en - n_ru

    def slice_chunks(text: str, count: int, stride_mult: int = 1) -> list[torch.Tensor]:
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        step = seq_len * stride_mult
        out = []
        pos = 0
        while len(out) < count and pos + seq_len <= ids.numel():
            out.append(ids[pos : pos + seq_len].clone())
            pos += step
        # Wrap with stride=seq_len if needed
        pos = seq_len // 2
        while len(out) < count and pos + seq_len <= ids.numel():
            out.append(ids[pos : pos + seq_len].clone())
            pos += seq_len
        return out

    en_text = (calib_dir / "wiki.train.raw").read_text(encoding="utf-8")[:1_500_000]
    ru_text = (calib_dir / "ru_wiki_calib.txt").read_text(encoding="utf-8")[:1_500_000]

    code_parts = []
    for fp in sorted(qwen_code_dir.glob("*.py")):
        try:
            code_parts.append(f"# === FILE: {fp.name} ===\n" + fp.read_text(encoding="utf-8"))
        except Exception:
            pass
    # Also include transformers qwen4 modeling code for rich Python/ML diversity
    try:
        import transformers.models.qwen4_moe.modeling_qwen4_moe as qm
        code_parts.append(Path(qm.__file__).read_text(encoding="utf-8"))
    except Exception:
        pass
    code_text = "\n\n".join(code_parts)

    ch_en = slice_chunks(en_text, n_en, stride_mult=3)
    ch_ru = slice_chunks(ru_text, n_ru, stride_mult=3)
    ch_code = slice_chunks(code_text, n_code, stride_mult=1)

    chunks = ch_en + ch_ru + ch_code
    info = {
        "seq_len": seq_len,
        "n_en": len(ch_en),
        "n_ru": len(ch_ru),
        "n_code": len(ch_code),
        "total_chunks": len(chunks),
        "total_tokens": len(chunks) * seq_len,
    }
    return chunks, info


@torch.no_grad()
def run_collection():
    repo_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=str, default=str(repo_dir / "qwen4_35b_e8_3bit"))
    p.add_argument("--calib-dir", type=str, default=str(repo_dir / "calib_data"))
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--n-chunks", type=int, default=96)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--pass-layers", type=int, default=20, help="Layers of per-expert H_dn kept in VRAM per pass (20 = 5.36 GB)")
    args = p.parse_args()

    calib_dir = Path(args.calib_dir)
    dn_dir = calib_dir / "hessians_dn"
    dn_dir.mkdir(parents=True, exist_ok=True)

    # Load model with compact 512-slot slab (~3.3 GB VRAM -> ~7.5 GB free for GPU float32 Hessian buffers!)
    model, tokenizer, slab = load_qwen4_e8(
        args.model_dir,
        lru_experts=512,
        quality_mode="3bit",
        prewarm_ngram=True,
        backbone_w8=True,
        reserve_mtp=False,
    )

    chunks, info = build_diverse_calib_chunks(
        tokenizer, calib_dir, repo_dir, seq_len=args.seq_len, n_chunks=args.n_chunks
    )
    print(f"Built calibration set: {info}", flush=True)

    num_layers = len(model.model.layers)
    num_experts = 256
    triu_idx = torch.triu_indices(512, 512)

    # H_gu accumulated once on Pass 0 (only 671 MB CPU, computed on GPU per layer!)
    H_gu_cpu = torch.zeros((num_layers, 2048, 2048), dtype=torch.float32)
    router_counts = torch.zeros((num_layers, num_experts), dtype=torch.int64)
    router_w2 = torch.zeros((num_layers, num_experts), dtype=torch.float64)

    orig_fwds = [layer.mlp.experts.forward for layer in model.model.layers]

    for p_start in range(0, num_layers, args.pass_layers):
        p_end = min(p_start + args.pass_layers, num_layers)
        collect_gu = (p_start == 0)
        n_active = p_end - p_start
        print(
            f"\n{'='*72}\nPass layers [{p_start}..{p_end-1}] (collect_gu={collect_gu}) | "
            f"Allocating H_dn [{n_active}, 256, 512, 512] f32 ({n_active*268.4/1000:.2f} GB VRAM)...",
            flush=True,
        )
        H_dn_gpu = torch.zeros((n_active, num_experts, 512, 512), dtype=torch.float32, device="cuda")
        print(f"  VRAM alloc={torch.cuda.memory_allocated()/1e9:.2f} GB, res={torch.cuda.memory_reserved()/1e9:.2f} GB", flush=True)

        # Hook every layer's E8MoEExperts.forward cleanly
        for L in range(num_layers):
            em = model.model.layers[L].mlp.experts
            in_pass = (p_start <= L < p_end)
            if not collect_gu and not in_pass:
                em.forward = orig_fwds[L]
                continue

            def make_hooked_fwd(layer_idx: int, mod, do_gu: bool, dn_slot: int):
                def hooked_fwd(hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
                    orig_dtype = hidden_states.dtype
                    x_rot_all = mod.ker.fwht_bf16(hidden_states.to(mod.compute_dtype))

                    if do_gu:
                        xf = x_rot_all.float()
                        H_gu_cpu[layer_idx].add_((xf.T @ xf).cpu())

                    final_hidden_states = torch.zeros_like(hidden_states)
                    expert_mask = F.one_hot(top_k_index, num_classes=mod.num_experts + 1).permute(2, 1, 0)
                    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().squeeze(-1).tolist()
                    if isinstance(expert_hit, int):
                        expert_hit = [expert_hit]

                    for eidx in expert_hit:
                        if eidx == mod.num_experts:
                            continue
                        top_k_pos, token_idx = torch.where(expert_mask[eidx])
                        slot = mod.slab.get_or_load(mod.layer_idx, eidx, mod)

                        gu_c2 = mod.slab.gu_c2[slot] if (mod.use_3bit and mod.slab.gu_c2 is not None) else None
                        w_gu = mod.ctx.decode_rotated(
                            mod.slab.gu_c1[slot], mod.slab.gu_sc[slot], gu_c2, mod.gu_gamma, mod.gu_mode, out_dtype=mod.compute_dtype
                        )
                        gate, up = F.linear(x_rot_all[token_idx], w_gu).chunk(2, dim=-1)
                        h_rot = mod.ker.fwht_bf16(F.silu(gate) * up)

                        w_e = top_k_weights[token_idx, top_k_pos]
                        if do_gu:
                            router_counts[layer_idx, eidx] += token_idx.numel()
                            router_w2[layer_idx, eidx] += float(w_e.float().square().sum().item())
                        if dn_slot >= 0:
                            hw = h_rot.float() * w_e.float().unsqueeze(1)
                            H_dn_gpu[dn_slot, eidx].addmm_(hw.T, hw)

                        dn_c2 = mod.slab.dn_c2[slot] if (mod.use_3bit and mod.slab.dn_c2 is not None) else None
                        w_dn = mod.ctx.decode_rotated(
                            mod.slab.dn_c1[slot], mod.slab.dn_sc[slot], dn_c2, mod.dn_gamma, mod.dn_mode, out_dtype=mod.compute_dtype
                        )
                        out = F.linear(h_rot, w_dn)
                        out = out * w_e.unsqueeze(1).to(mod.compute_dtype)
                        final_hidden_states.index_add_(0, token_idx, out.to(orig_dtype))

                    return final_hidden_states
                return hooked_fwd

            em.forward = make_hooked_fwd(L, em, collect_gu, (L - p_start) if in_pass else -1)

        t0 = time.perf_counter()
        bsz = args.batch_size
        for st in range(0, len(chunks), bsz):
            en = min(st + bsz, len(chunks))
            batch_ids = torch.stack(chunks[st:en], dim=0).to("cuda")
            _ = model.model(input_ids=batch_ids, use_cache=False)
            dt = time.perf_counter() - t0
            print(
                f"  [Pass {p_start:02d}-{p_end-1:02d}] chunks {en:3d}/{len(chunks)} | "
                f"{en*args.seq_len:,} tok | {dt:.1f}s ({en*args.seq_len/max(dt,1e-3):.0f} tok/s)",
                flush=True,
            )

        # Save compact upper-triangular float32 H_dn for layers [p_start..p_end-1]
        for L in range(p_start, p_end):
            mat = H_dn_gpu[L - p_start].cpu()  # [256, 512, 512]
            triu = mat[:, triu_idx[0], triu_idx[1]].contiguous()  # [256, 131328]
            torch.save(
                {
                    "layer": L,
                    "triu": triu,
                    "counts": router_counts[L].clone(),
                    "w2": router_w2[L].clone(),
                },
                dn_dir / f"layer_{L:02d}.pt",
            )
        print(f"  Saved H_dn layers [{p_start:02d}..{p_end-1:02d}] to {dn_dir}", flush=True)

        del H_dn_gpu
        gc.collect()
        torch.cuda.empty_cache()

    # Save H_gu & router stats
    meta_path = calib_dir / "hessians_meta.pt"
    torch.save(
        {
            "H_gu": H_gu_cpu,
            "router_counts": router_counts,
            "router_w2": router_w2,
            "info": info,
        },
        meta_path,
    )
    print(f"\nSaved H_gu & router stats to {meta_path}!", flush=True)

    # Print quick Router-Zipf concentration report!
    tot_hits = router_counts.sum().item()
    for frac in [0.1, 0.2, 0.3, 0.5]:
        k = int(256 * frac)
        top_mass = router_counts.topk(k, dim=1).values.sum().item() / max(tot_hits, 1)
        print(f"  Router Zipf: top {frac*100:4.0f}% experts ({k:3d}/256) carry {top_mass*100:5.2f}% of activations!", flush=True)
    min_c = int(router_counts.min().item())
    med_c = int(router_counts.median().item())
    max_c = int(router_counts.max().item())
    print(f"  Per-expert hits across {info['total_tokens']:,} tok: min={min_c}, median={med_c}, max={max_c}", flush=True)


if __name__ == "__main__":
    run_collection()
