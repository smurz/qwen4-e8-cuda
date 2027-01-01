"""
Reproducible Downstream Benchmark Suite for All-E8 Qwen4-35B-A3B:
  1. ARC-Challenge (test split, zero-shot MCQ via exact batched right-padded logprobs)
  2. MMLU (stratified 12-domain test split, zero-shot MCQ via exact batched logprobs)
  3. HumanEval (official OpenAI Python tasks, greedy MTP K=2 decode + real subprocess unit tests -> pass@1)
  4. GSM8K (official test split, greedy MTP K=2 CoT decode + exact numeric match)

Smart load sharing for MCQ:
  - Load 1 (3-bit MoE): evaluates '3bit' (22.95 GB) then switches N-gram in-memory -> '17gb' (17.51 GB)
  - Load 2 (LDLQ 2-bit MoE): evaluates '16gb' (16.36 GB) then switches N-gram in-memory -> '13gb' (13.48 GB)
"""

import argparse
import gc
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from qwen4_e8_runtime import fast_decode_generate, load_qwen4_e8


# ---------------------------------------------------------------------------
# 1. MCQ Evaluation (ARC-Challenge & MMLU) via Exact Right-Padded Batching
# ---------------------------------------------------------------------------

def _format_mcq_prompt(tokenizer, question: str, choices: list[str], labels: list[str], subject: str = "") -> list[int]:
    lines = []
    if subject:
        lines.append(f"Subject: {subject.replace('_', ' ')}.")
    lines.append("Choose the single best answer. Reply with ONLY the single letter (A, B, C, or D).")
    lines.append("")
    lines.append(f"Question: {question}")
    for lbl, txt in zip(labels, choices):
        lines.append(f"{lbl}. {txt}")
    user_msg = "\n".join(lines)
    batch = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_msg}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        enable_thinking=False,
        reasoning_effort="off",
    )
    ids = batch["input_ids"]
    if isinstance(ids, torch.Tensor):
        ids = ids.reshape(-1).tolist()
    elif ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


def _get_letter_token_ids(tokenizer) -> dict[str, list[int]]:
    out = {}
    for ch in ("A", "B", "C", "D", "E"):
        ids = []
        for s in (ch, f" {ch}"):
            toks = tokenizer.encode(s, add_special_tokens=False)
            if len(toks) == 1 and toks[0] not in ids:
                ids.append(toks[0])
        out[ch] = ids
    return out


@torch.no_grad()
def eval_mcq_dataset(
    model,
    tokenizer,
    items: list[dict],
    kind: str,
    batch_size: int = 16,
) -> dict:
    """
    Evaluate ARC-Challenge or MMLU with exact right-padded batching (causal layers guarantee
    positions < real_len[i] are bit-identical to batch_size=1!).
    """
    letter_toks = _get_letter_token_ids(tokenizer)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id or 0

    # Pre-tokenize and sort by length so batches have minimal padding waste!
    prepared = []
    for idx, row in enumerate(items):
        if kind == "arc":
            raw_labels = row["choices"]["label"]
            raw_texts = row["choices"]["text"]
            # Normalize numeric ARC labels ('1','2','3','4') -> ('A','B','C','D')
            num_map = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
            labels = [num_map.get(l, l) for l in raw_labels]
            gold = num_map.get(row["answerKey"], row["answerKey"])
            if gold not in labels:
                continue
            toks = _format_mcq_prompt(tokenizer, row["question"], raw_texts, labels)
            prepared.append((len(toks), idx, toks, labels, gold))
        else:  # mmlu
            labels = ["A", "B", "C", "D"]
            gold = labels[int(row["answer"])]
            toks = _format_mcq_prompt(tokenizer, row["question"], row["choices"], labels, subject=row.get("subject", ""))
            prepared.append((len(toks), idx, toks, labels, gold))

    prepared.sort(key=lambda x: x[0])

    correct = 0
    total = 0
    t0 = time.perf_counter()

    st = 0
    while st < len(prepared):
        # Dynamic token-budget batching (max ~6144 tokens -> NEVER spills VRAM on long MMLU law prompts!)
        cur_bsz = batch_size
        while cur_bsz > 4:
            cand = prepared[st : st + cur_bsz]
            ml = ((max(x[0] for x in cand) + 7) // 8) * 8
            if ml * len(cand) <= 6144:
                break
            cur_bsz //= 2
        chunk = prepared[st : st + cur_bsz]
        bsz = len(chunk)
        st += bsz
        max_len = ((max(x[0] for x in chunk) + 7) // 8) * 8

        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device="cuda")
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device="cuda")
        last_pos = torch.empty((bsz,), dtype=torch.long, device="cuda")

        for bi, (L, _, toks, _, _) in enumerate(chunk):
            input_ids[bi, :L] = torch.tensor(toks, dtype=torch.long, device="cuda")
            attn_mask[bi, :L] = 1
            last_pos[bi] = L - 1

        base_out = model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        h_last = base_out.last_hidden_state[torch.arange(bsz, device="cuda"), last_pos, :]  # [B, 2048]
        logits = model.lm_head(h_last).float()  # [B, V]
        logp = F.log_softmax(logits, dim=-1)

        for bi, (_, _, _, labels, gold) in enumerate(chunk):
            best_lbl = None
            best_lp = -1e30
            for lbl in labels:
                tids = letter_toks.get(lbl, [])
                if not tids:
                    continue
                lp = float(torch.logsumexp(logp[bi, tids], dim=0).item())
                if lp > best_lp:
                    best_lp = lp
                    best_lbl = lbl
            if best_lbl == gold:
                correct += 1
            total += 1

        del base_out, h_last, logits, logp
        if total % 64 < bsz or total >= len(prepared):
            dt = time.perf_counter() - t0
            print(
                f"  [{kind.upper()}] {total:4d}/{len(prepared)} | acc = {100.0*correct/max(total,1):5.2f}% "
                f"({correct}/{total}) | {dt:.1f}s",
                flush=True,
            )

    dt = time.perf_counter() - t0
    return {
        "correct": correct,
        "total": total,
        "accuracy": 100.0 * correct / max(total, 1),
        "seconds": round(dt, 1),
    }


def _swap_ngram_mode_in_memory(model, model_dir: Path, target_ng_mode: str):
    """Switch E8NgramEmbedding between e8_3bit / e8_2bit / e8_1bit in-place (zero MoE reload!)."""
    ng = model.model.layers[1].ple.ple_embedding.ngram_embedding
    man = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    total_rows = int(man["ngram_total_rows"])
    dim = int(man["ngram_dim"])
    block_size = int(man["block_size"])
    ng.mode = target_ng_mode
    ng.gamma = float(man["ngram_gamma"]) if target_ng_mode == "e8_3bit" else 0.0
    if target_ng_mode == "e8_1bit":
        if ng.q1b_mm is None:
            ng.q1b_mm = np.memmap(model_dir / "ngram_e8_1bit_q.bin", dtype=np.uint8, mode="r", shape=(total_rows, dim // 8))
            ng.d1b_mm = np.memmap(model_dir / "ngram_e8_1bit_d.bin", dtype=np.float16, mode="r", shape=(total_rows, 1))
    else:
        if ng.c1_mm is None:
            ng.c1_mm = np.memmap(model_dir / "ngram_c1.bin", dtype=np.int16, mode="r", shape=(total_rows, dim // 8))
            ng.sc_mm = np.memmap(model_dir / "ngram_scales.bin", dtype=np.float16, mode="r", shape=(total_rows, dim // block_size))
        if target_ng_mode == "e8_3bit" and ng.c2_mm is None:
            ng.c2_mm = np.memmap(model_dir / "ngram_c2.bin", dtype=np.uint8, mode="r", shape=(total_rows, dim // 8))
        elif target_ng_mode == "e8_2bit":
            ng.c2_mm = None


# ---------------------------------------------------------------------------
# 2. HumanEval (Python Code Generation + Sandboxed Subprocess Unit Tests)
# ---------------------------------------------------------------------------

def _extract_python_code(response: str, task_prompt: str, entry_point: str) -> str:
    # Prefer fenced ```python ... ``` or ``` ... ``` blocks
    m = re.search(r"```(?:python)?\s*\n(.*?)```", response, flags=re.DOTALL | re.IGNORECASE)
    code = m.group(1) if m else response

    # If model wrote only the body (indented, no def entry_point), prepend task_prompt!
    if f"def {entry_point}" not in code:
        return task_prompt + "\n" + code

    # Ensure top-level imports from task_prompt (e.g. `from typing import List`) are present!
    import_lines = [ln for ln in task_prompt.splitlines() if ln.startswith(("import ", "from "))]
    missing_imports = [ln for ln in import_lines if ln not in code]
    if missing_imports:
        code = "\n".join(missing_imports) + "\n\n" + code
    return code


def _run_humaneval_test(full_code: str, test_code: str, entry_point: str, timeout_s: float = 4.0) -> tuple[bool, str]:
    script = f"{full_code}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        tmp_path = tf.name
    try:
        res = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if res.returncode == 0:
            return True, "PASS"
        err = (res.stderr or res.stdout).strip().splitlines()
        return False, (err[-1] if err else f"rc={res.returncode}")[:120]
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    except Exception as e:
        return False, str(e)[:120]
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


@torch.no_grad()
def eval_humaneval(model, tokenizer, tasks: list[dict], max_new_tokens: int = 320, draft_steps: int = 2) -> dict:
    passed = 0
    total = 0
    tot_gen_toks = 0
    tot_dec_s = 0.0
    t0 = time.perf_counter()
    failures = []

    for idx, task in enumerate(tasks, 1):
        user_msg = (
            "Complete the following Python function. Output ONLY a single ```python ... ``` code block "
            "containing the complete working function (including any necessary imports and the function signature), "
            "with no extra text or explanation.\n\n"
            f"```python\n{task['prompt']}\n```"
        )
        batch = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            enable_thinking=False,
            reasoning_effort="off",
        )
        input_ids = batch["input_ids"].to("cuda")
        gen_ids, _, t_dec = fast_decode_generate(
            model,
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            use_cudagraph=True,
            use_mtp=True,
            draft_steps=draft_steps,
        )
        ans = tokenizer.decode(gen_ids, skip_special_tokens=True)
        code = _extract_python_code(ans, task["prompt"], task["entry_point"])
        ok, msg = _run_humaneval_test(code, task["test"], task["entry_point"])
        if ok:
            passed += 1
        else:
            failures.append({"task_id": task["task_id"], "err": msg})
        total += 1
        tot_gen_toks += max(len(gen_ids) - 1, 1)
        tot_dec_s += t_dec

        if idx % 10 == 0 or idx == len(tasks):
            dt = time.perf_counter() - t0
            print(
                f"  [HumanEval] {idx:3d}/{len(tasks)} | pass@1 = {100.0*passed/total:5.1f}% ({passed}/{total}) | "
                f"avg decode = {tot_gen_toks/max(tot_dec_s,1e-6):.1f} tok/s | {dt:.1f}s",
                flush=True,
            )

    dt = time.perf_counter() - t0
    return {
        "passed": passed,
        "total": total,
        "pass_at_1": 100.0 * passed / max(total, 1),
        "avg_decode_tps": round(tot_gen_toks / max(tot_dec_s, 1e-6), 2),
        "seconds": round(dt, 1),
        "sample_failures": failures[:8],
    }


# ---------------------------------------------------------------------------
# 3. GSM8K (Grade School Math CoT + Exact Numeric Answer Extraction)
# ---------------------------------------------------------------------------

def _parse_number(s: str) -> float | None:
    s = s.replace(",", "").replace("$", "").strip()
    m = re.search(r"[-+]?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def _extract_gsm8k_pred(text: str) -> float | None:
    # 1. Explicit #### marker
    m = re.findall(r"####\s*([^\n]+)", text)
    if m:
        v = _parse_number(m[-1])
        if v is not None:
            return v
    # 2. LaTeX \boxed{...}
    m = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m:
        v = _parse_number(m[-1])
        if v is not None:
            return v
    # 3. Fallback: last number in text
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        return _parse_number(nums[-1])
    return None


@torch.no_grad()
def eval_gsm8k(model, tokenizer, problems: list[dict], max_new_tokens: int = 384, draft_steps: int = 2) -> dict:
    correct = 0
    total = 0
    tot_gen_toks = 0
    tot_dec_s = 0.0
    t0 = time.perf_counter()

    for idx, prob in enumerate(problems, 1):
        gold = _parse_number(prob["answer"].split("####")[-1])
        user_msg = (
            "Solve this math problem step by step concisely. "
            "On the final line, write ONLY `#### <number>` with the exact final numeric answer.\n\n"
            f"Problem: {prob['question']}"
        )
        batch = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            enable_thinking=False,
            reasoning_effort="off",
        )
        input_ids = batch["input_ids"].to("cuda")
        gen_ids, _, t_dec = fast_decode_generate(
            model,
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            use_cudagraph=True,
            use_mtp=True,
            draft_steps=draft_steps,
        )
        ans = tokenizer.decode(gen_ids, skip_special_tokens=True)
        pred = _extract_gsm8k_pred(ans)
        if pred is not None and gold is not None and abs(pred - gold) < 1e-3:
            correct += 1
        total += 1
        tot_gen_toks += max(len(gen_ids) - 1, 1)
        tot_dec_s += t_dec

        if idx % 10 == 0 or idx == len(problems):
            dt = time.perf_counter() - t0
            print(
                f"  [GSM8K] {idx:3d}/{len(problems)} | acc = {100.0*correct/total:5.1f}% ({correct}/{total}) | "
                f"avg decode = {tot_gen_toks/max(tot_dec_s,1e-6):.1f} tok/s | {dt:.1f}s",
                flush=True,
            )

    dt = time.perf_counter() - t0
    return {
        "correct": correct,
        "total": total,
        "accuracy": 100.0 * correct / max(total, 1),
        "avg_decode_tps": round(tot_gen_toks / max(tot_dec_s, 1e-6), 2),
        "seconds": round(dt, 1),
    }


def main():
    repo_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=str, default=str(repo_dir / "qwen4_35b_e8_3bit"))
    p.add_argument("--bench-dir", type=str, default=str(repo_dir / "bench_data"))
    p.add_argument("--suite", choices=["mcq", "humaneval", "gsm8k", "gen"], required=True)
    p.add_argument("--modes", type=str, default="3bit,17gb,16gb,13gb")
    p.add_argument("--n-arc", type=int, default=256)
    p.add_argument("--n-mmlu", type=int, default=256)
    p.add_argument("--n-he", type=int, default=41, help="41 = tasks[0::4] (25% stratified of 164)")
    p.add_argument("--n-gsm", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()

    model_dir = Path(args.model_dir)
    bench_dir = Path(args.bench_dir)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    out_file = bench_dir / f"results_{args.suite}.json"
    results = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}

    if args.suite == "mcq":
        arc_all = json.loads((bench_dir / "arc_challenge_test.json").read_text(encoding="utf-8"))
        mmlu_all = json.loads((bench_dir / "mmlu_test_strat.json").read_text(encoding="utf-8"))
        # Deterministic evenly-spaced stratified slices
        arc_step = max(len(arc_all) // args.n_arc, 1)
        arc_sub = arc_all[::arc_step][: args.n_arc]
        mmlu_step = max(len(mmlu_all) // args.n_mmlu, 1)
        mmlu_sub = mmlu_all[::mmlu_step][: args.n_mmlu]
        print(f"MCQ Suite: {len(arc_sub)} ARC-Challenge + {len(mmlu_sub)} MMLU (batch_size={args.batch_size})", flush=True)

        # Group modes that share the same MoE weights to avoid reloading 13 GB!
        groups = [
            ("3bit", [("3bit", "e8_3bit"), ("17gb", "e8_1bit")]),
            ("16gb", [("16gb", "e8_2bit"), ("13gb", "e8_1bit")]),
            ("16gb_leech", [("19gb_leech", "e8_3bit"), ("16gb_leech", "e8_2bit"), ("13gb_leech", "e8_1bit")]),
            ("14gb_leech", [("14gb_leech", "e8_2bit"), ("11gb_leech", "e8_1bit")]),
        ]
        for base_mode, sub_modes in groups:
            active_subs = [(m, ngm) for m, ngm in sub_modes if m in modes]
            if not active_subs:
                continue
            model, tokenizer, slab = load_qwen4_e8(
                model_dir, lru_experts=512, quality_mode=base_mode, prewarm_ngram=True, backbone_w8=True, reserve_mtp=False
            )
            for m_name, ng_mode in active_subs:
                print(f"\n{'='*72}\nEvaluating MCQ [{m_name}] (ng={ng_mode})\n{'='*72}", flush=True)
                _swap_ngram_mode_in_memory(model, model_dir, ng_mode)
                r_arc = eval_mcq_dataset(model, tokenizer, arc_sub, "arc", batch_size=args.batch_size)
                r_mmlu = eval_mcq_dataset(model, tokenizer, mmlu_sub, "mmlu", batch_size=args.batch_size)
                results[m_name] = {"arc_challenge": r_arc, "mmlu": r_mmlu}
                out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
            del model, slab
            gc.collect()
            torch.cuda.empty_cache()

        print(f"\n{'='*72}\nMCQ BENCHMARK SUMMARY\n{'='*72}", flush=True)
        for m in modes:
            if m in results:
                a = results[m]["arc_challenge"]
                mm = results[m]["mmlu"]
                print(f"  {m:<12s} | ARC-Challenge: {a['accuracy']:5.2f}% ({a['correct']}/{a['total']}) | MMLU: {mm['accuracy']:5.2f}% ({mm['correct']}/{mm['total']})", flush=True)
        return

    if args.suite == "gen":
        he_all = [json.loads(l) for l in (bench_dir / "humaneval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        he_step = max(len(he_all) // args.n_he, 1)
        tasks = he_all[::he_step][: args.n_he]
        gsm_all = [json.loads(l) for l in (bench_dir / "gsm8k_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        gsm_step = max(len(gsm_all) // args.n_gsm, 1)
        probs = gsm_all[::gsm_step][: args.n_gsm]
        he_file = bench_dir / "results_humaneval.json"
        gsm_file = bench_dir / "results_gsm8k.json"
        he_res = json.loads(he_file.read_text(encoding="utf-8")) if he_file.exists() else {}
        gsm_res = json.loads(gsm_file.read_text(encoding="utf-8")) if gsm_file.exists() else {}
        print(f"Combined Gen Suite: {len(tasks)} HumanEval + {len(probs)} GSM8K across {modes}", flush=True)
        for m_name in modes:
            print(f"\n{'='*72}\nLoading [{m_name}] for HumanEval ({len(tasks)}) + GSM8K ({len(probs)})\n{'='*72}", flush=True)
            model, tokenizer, slab = load_qwen4_e8(
                model_dir, quality_mode=m_name, prewarm_ngram=True, backbone_w8=True, reserve_mtp=True
            )
            he_res[m_name] = eval_humaneval(model, tokenizer, tasks)
            he_file.write_text(json.dumps(he_res, indent=2), encoding="utf-8")
            gsm_res[m_name] = eval_gsm8k(model, tokenizer, probs)
            gsm_file.write_text(json.dumps(gsm_res, indent=2), encoding="utf-8")
            del model, slab
            gc.collect()
            torch.cuda.empty_cache()

        print(f"\n{'='*72}\nGENERATION BENCHMARK SUMMARY\n{'='*72}", flush=True)
        for m in modes:
            hr = he_res.get(m, {})
            gr = gsm_res.get(m, {})
            print(
                f"  {m:<12s} | HumanEval pass@1: {hr.get('pass_at_1',0):5.1f}% ({hr.get('passed',0)}/{hr.get('total',0)}, {hr.get('avg_decode_tps',0):.1f} tok/s) | "
                f"GSM8K: {gr.get('accuracy',0):5.1f}% ({gr.get('correct',0)}/{gr.get('total',0)}, {gr.get('avg_decode_tps',0):.1f} tok/s)",
                flush=True,
            )
        return

    if args.suite == "humaneval":
        he_all = [json.loads(l) for l in (bench_dir / "humaneval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        step = max(len(he_all) // args.n_he, 1)
        tasks = he_all[::step][: args.n_he]
        print(f"HumanEval Suite: {len(tasks)} stratified Python tasks (stride={step})", flush=True)
        for m_name in modes:
            print(f"\n{'='*72}\nEvaluating HumanEval [{m_name}]\n{'='*72}", flush=True)
            model, tokenizer, slab = load_qwen4_e8(
                model_dir, quality_mode=m_name, prewarm_ngram=True, backbone_w8=True, reserve_mtp=True
            )
            results[m_name] = eval_humaneval(model, tokenizer, tasks)
            out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
            del model, slab
            gc.collect()
            torch.cuda.empty_cache()

        print(f"\n{'='*72}\nHUMANEVAL PASS@1 SUMMARY ({len(tasks)} tasks)\n{'='*72}", flush=True)
        for m in modes:
            if m in results:
                r = results[m]
                print(f"  {m:<8s} | pass@1 = {r['pass_at_1']:5.1f}% ({r['passed']}/{r['total']}) | decode = {r['avg_decode_tps']:.1f} tok/s | {r['seconds']:.0f}s", flush=True)
        return

    if args.suite == "gsm8k":
        gsm_all = [json.loads(l) for l in (bench_dir / "gsm8k_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        step = max(len(gsm_all) // args.n_gsm, 1)
        probs = gsm_all[::step][: args.n_gsm]
        print(f"GSM8K Suite: {len(probs)} stratified math problems (stride={step})", flush=True)
        for m_name in modes:
            print(f"\n{'='*72}\nEvaluating GSM8K [{m_name}]\n{'='*72}", flush=True)
            model, tokenizer, slab = load_qwen4_e8(
                model_dir, quality_mode=m_name, prewarm_ngram=True, backbone_w8=True, reserve_mtp=True
            )
            results[m_name] = eval_gsm8k(model, tokenizer, probs)
            out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
            del model, slab
            gc.collect()
            torch.cuda.empty_cache()

        print(f"\n{'='*72}\nGSM8K MATH SUMMARY ({len(probs)} problems)\n{'='*72}", flush=True)
        for m in modes:
            if m in results:
                r = results[m]
                print(f"  {m:<8s} | acc = {r['accuracy']:5.1f}% ({r['correct']}/{r['total']}) | decode = {r['avg_decode_tps']:.1f} tok/s | {r['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
