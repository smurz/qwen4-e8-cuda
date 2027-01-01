"""
Interactive streaming terminal chat for E8 & 24D Leech (Λ₂₄) Qwen4-35B-A3B:
  - FWHT + 8D E8 / 24D Leech (L24S) compressed weights (13.5 – 23.0 GB)
  - W8A16 Group-128 INT8 fused backbone + 5,100–7,600 slot GPU MoE slab
  - Native Qwen4 MTP Speculative Decoding (45–77 tok/s on 12 GB RTX 4080!)
  - PhaseAttn Biphasic KV Compression (128K default in ~356 MB VRAM, up to 1M!) + /save & /load .phasepkt

Examples:
  python chat_qwen4_e8.py                            # 23.0 GB 3-bit + MTP K=2 + PhaseAttn 128K
  python chat_qwen4_e8.py --quality-mode 19gb_leech  # 18.9 GB 24D Leech + 3-bit NG (PPL 9.73!)
  python chat_qwen4_e8.py --quality-mode 16gb_leech  # 16.4 GB 24D Leech + 2-bit NG (PPL 9.83, beats 3b 17gb!)
  python chat_qwen4_e8.py --quality-mode 16gb        # 16.4 GB BF16 E8S-LDLQ (fastest: 72-77 tok/s!)
  python chat_qwen4_e8.py --quality-mode 14gb_leech  # 13.7 GB L24A-38 + 2-bit NG (100% ALL-40L VRAM on 12 GB GPU!)
  python chat_qwen4_e8.py --quality-mode 13gb_leech  # 13.5 GB 24D Leech + 1.125-bit NG (PPL 10.26, fits 16 GB RAM!)
  python chat_qwen4_e8.py --quality-mode 13gb        # 13.5 GB BF16 E8S-LDLQ (fastest compact: 71-74 tok/s!)
  python chat_qwen4_e8.py --quality-mode 11gb_leech  # 10.8 GB L24A-38 + 1.125-bit NG (10.25x, 100% ALL-40L VRAM!)
  python chat_qwen4_e8.py --draft-steps 3            # MTP K=3 (fastest on code!)
"""
import argparse
from pathlib import Path
import torch
from transformers import TextStreamer
from qwen4_e8_runtime import fast_decode_generate, load_qwen4_e8


@torch.no_grad()
def main():
    repo_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=str, default=str(repo_dir / "qwen4_35b_e8_3bit"))
    p.add_argument("--quality-mode", choices=["3bit", "19gb_leech", "17gb", "16gb_leech", "16gb", "14gb_leech", "13gb_leech", "13gb", "11gb_leech", "hybrid", "2bit"], default="3bit")
    p.add_argument("--lru-experts", type=int, default=0, help="0 = auto-size safely for GPU VRAM")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--max-ctx", type=int, default=131072)
    p.add_argument("--kv-mode", choices=["leech24", "e8"], default="leech24", help="PhaseAttn archive codec: leech24 (default, -25% MSE, 2.2x faster at 128K) or e8 (legacy)")
    p.add_argument("--draft-steps", type=int, default=2, choices=[1, 2, 3])
    p.add_argument("--think", action="store_true")
    p.add_argument("--low-vram", action="store_true")
    p.add_argument("--no-cudagraph", action="store_true")
    p.add_argument("--no-mtp", action="store_true")
    p.add_argument("--bf16-backbone", action="store_true")
    p.add_argument("--no-prewarm", action="store_true")
    p.add_argument("--temp", type=float, default=0.0, help="0.0 = greedy, >0 = sampling")
    args = p.parse_args()

    use_mtp = (not args.low_vram) and (not args.no_cudagraph) and (not args.no_mtp) and (Path(args.model_dir) / "mtp_manifest.json").exists()
    model, tokenizer, slab = load_qwen4_e8(
        args.model_dir,
        lru_experts=args.lru_experts,
        dequant_backbone=not args.low_vram,
        quality_mode=args.quality_mode,
        prewarm_ngram=not args.no_prewarm,
        backbone_w8=not args.bf16_backbone,
        reserve_mtp=use_mtp,
        max_ctx=args.max_ctx,
    )
    if use_mtp:
        from qwen4_mtp_phase import Qwen4MTPPhaseDecoder
        model._mtp_decoder = Qwen4MTPPhaseDecoder(
            model, args.model_dir, draft_steps=args.draft_steps, max_ctx=args.max_ctx, kv_mode=args.kv_mode
        )
        model._mtp_decoder.ensure_captured()
    elif not args.low_vram and not args.no_cudagraph:
        from qwen4_cudagraph import Qwen4CUDAGraphDecoder
        model._cg_decoder = Qwen4CUDAGraphDecoder(model, max_seq_len=2048)
        model._cg_decoder.ensure_captured()

    history = []
    print(
        "\nQwen4-35B-A3B (All-E8 CUDA + MTP + PhaseAttn 32K) ready!\n"
        "Commands: 'exit' to quit | 'clear' to reset | '/save file.phasepkt' | '/load file.phasepkt'\n",
        flush=True,
    )
    while True:
        try:
            user_msg = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_msg:
            continue
        if user_msg.lower() in ("exit", "quit"):
            break
        if user_msg.lower() == "clear":
            history.clear()
            print("[Chat history cleared]")
            continue
        if user_msg.startswith("/save ") and hasattr(model, "_mtp_decoder"):
            fp = user_msg[6:].strip()
            info = model._mtp_decoder.save_phasepkt(fp)
            print(f"[Saved .phasepkt -> {fp}: {info['bytes']/1e6:.2f} MB, pos={info['cur_pos']}, sha256={info['sha256'][:12]}...]")
            continue
        if user_msg.startswith("/load ") and hasattr(model, "_mtp_decoder"):
            fp = user_msg[6:].strip()
            info = model._mtp_decoder.load_phasepkt(fp)
            print(f"[Loaded .phasepkt <- {fp}: {info['bytes']/1e6:.2f} MB, pos={info['cur_pos']}, 0 re-prefill tokens!]")
            print("Qwen4-E8 (resumed)> ", end="", flush=True)
            streamer = TextStreamer(tokenizer, skip_prompt=False, skip_special_tokens=True)
            gen_ids, _, t_dec, st = model._mtp_decoder.generate(
                None, max_new_tokens=args.max_tokens, temperature=args.temp, streamer=streamer, resume_from_state=True
            )
            print(f"  [{len(gen_ids)} tok | decode={len(gen_ids)/max(t_dec,1e-6):.2f} tok/s | avg={st['avg_tok_per_cycle']:.2f} tok/cyc]\n", flush=True)
            continue

        history.append({"role": "user", "content": user_msg})
        batch = tokenizer.apply_chat_template(
            history,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            enable_thinking=args.think,
            reasoning_effort="low" if args.think else "off",
        )
        input_ids = batch["input_ids"].to("cuda")

        print("Qwen4-E8> ", end="", flush=True)
        streamer = TextStreamer(tokenizer, skip_prompt=False, skip_special_tokens=True)
        h0, m0 = slab.hits, slab.misses
        gen_ids, t_pre, t_dec = fast_decode_generate(
            model,
            input_ids,
            max_new_tokens=args.max_tokens,
            temperature=args.temp,
            streamer=streamer,
            use_cudagraph=not args.no_cudagraph,
            use_mtp=use_mtp,
            draft_steps=args.draft_steps,
            max_seq_len=args.max_ctx,
            kv_mode=args.kv_mode,
        )
        ans = tokenizer.decode(gen_ids, skip_special_tokens=True)
        history.append({"role": "assistant", "content": ans})
        n_gen = len(gen_ids)
        dh, dm = slab.hits - h0, slab.misses - m0
        hit = 100.0 * dh / max(dh + dm, 1)
        dec_tps = max(n_gen - 1, 1) / max(t_dec, 1e-6)
        st = getattr(model, "_last_decode_stats", None)
        extra = f" | avg={st['avg_tok_per_cycle']:.2f} tok/cyc | KV={st['main_arch_len']}arch+{st['main_front_len']}f" if st else ""
        print(f"  [{n_gen} tok | decode={dec_tps:.2f} tok/s | prefill={t_pre:.2f}s{extra} | Slab hit={hit:.1f}%]\n", flush=True)


if __name__ == "__main__":
    main()
