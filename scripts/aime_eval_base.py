#!/usr/bin/env python3
"""
AIME 2024 + 2025 Evaluation — BASE MODEL variant (no chat template).
Standardized for independent benchmarking.

- Loads problems from verified public datasets (no hardcoded answer keys):
    2024: Maxwell-Jia/AIME_2024   (fields: Problem, Answer)
    2025: opencompass/AIME2025    (fields: question, answer)  [fallback: math-ai/AIME_2025]
- Base model: raw prompt completion, NO chat template.
- Greedy (temperature=0.0) for reproducibility.
- Reports 2024-only, 2025-only, and combined pass@1.
- Saves full transcripts to JSON for auditability.

Usage:
    python aime_eval_base.py --model HuggingFaceTB/SmolLM3-3B-Base
"""

import re, json, time, argparse
from datasets import load_dataset
from vllm import LLM, SamplingParams
import sys
sys.set_int_max_str_digits(100000)

# Few-shot-free completion prompt for a BASE model. No chat template, no system role.
# Base models continue text, so we frame it as a worked-problem completion.
PROMPT_TEMPLATE = """Solve the following math competition problem. The answer is an integer between 0 and 999. Show your reasoning, then write your final answer on its own line as "ANSWER: <number>".

Problem: {problem}

Solution:"""


def clean_int(v):
    """Pull the integer out of a possibly LaTeX-decorated answer like '336^\\circ'."""
    import re as _re
    m = _re.search(r'\d+', str(v))
    return int(m.group()) if m else None


def extract_answer(text):
    """Extract integer answer from model output. Cascade of patterns, last-number fallback."""
    patterns = [
        r'ANSWER:\s*(\d+)',
        r'\\boxed\{(\d+)\}',
        r'answer is\s*[\$\\]*(\d+)',
        r'answer:\s*(\d+)',
        r'final answer[:\s]*(\d+)',
        r'=\s*(\d+)\s*$',
    ]
    for pattern in patterns:
        m = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if m:
            return int(m.group(1))
    nums = re.findall(r'\b(\d+)\b', text)
    for n in reversed(nums):
        if len(n) <= 6:
            return int(n)
    return None


def load_problems():
    """Load 2024 and 2025 problems from verified datasets, normalize to {id, problem, answer, year}."""
    problems = []

    # ---- 2024: Maxwell-Jia/AIME_2024 (Problem / Answer / ID) ----
    ds24 = load_dataset("Maxwell-Jia/AIME_2024", split="train")
    for i, r in enumerate(ds24):
        problems.append({
            "id": f"2024_{r.get('ID', i)}",
            "problem": r["Problem"],
            "answer": clean_int(r["Answer"]),
            "year": 2024,
        })

    # ---- 2025: opencompass/AIME2025 (question / answer), fallback math-ai/AIME_2025 ----
    try:
        ds25 = load_dataset("opencompass/AIME2025", split="train")
        for i, r in enumerate(ds25):
            problems.append({
                "id": f"2025_{i}",
                "problem": r["question"],
                "answer": clean_int(r["answer"]),
                "year": 2025,
            })
    except Exception as e:
        print(f"opencompass/AIME2025 load failed ({e}); falling back to math-ai/AIME_2025")
        ds25 = load_dataset("math-ai/AIME_2025", split="test")
        for i, r in enumerate(ds25):
            # field names vary; try common ones
            prob = r.get("problem") or r.get("question")
            ans = r.get("answer") or r.get("Answer")
            problems.append({
                "id": f"2025_{i}",
                "problem": prob,
                "answer": int(ans),
                "year": 2025,
            })

    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--download_dir", default="/workspace/hf_cache/hub")
    ap.add_argument("--max_tokens", type=int, default=3072)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    print("=" * 64)
    print("AIME 2024 + 2025 Independent Evaluation  (BASE MODEL, no chat template)")
    print(f"Model: {args.model}")
    print("=" * 64)

    problems = load_problems()
    n24 = sum(1 for p in problems if p["year"] == 2024)
    n25 = sum(1 for p in problems if p["year"] == 2025)
    print(f"Loaded {len(problems)} problems: {n24} from 2024, {n25} from 2025\n")

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        download_dir=args.download_dir,
        max_model_len=4096,
        gpu_memory_utilization=0.85,
    )
    params = SamplingParams(max_tokens=args.max_tokens, temperature=0.0)

    prompts = [PROMPT_TEMPLATE.format(problem=p["problem"]) for p in problems]

    print("Generating solutions (greedy)...")
    start = time.time()
    outputs = llm.generate(prompts, params)
    elapsed = time.time() - start
    print(f"Generation took {elapsed:.1f}s ({elapsed/len(problems):.1f}s per problem)\n")

    results = []
    correct = {2024: 0, 2025: 0}
    total = {2024: n24, 2025: n25}
    truncated = 0

    for p, out in zip(problems, outputs):
        resp = out.outputs[0].text
        # crude truncation flag: hit the token ceiling with no answer extracted
        finish = out.outputs[0].finish_reason
        pred = extract_answer(resp)
        is_correct = (pred == p["answer"])
        if is_correct:
            correct[p["year"]] += 1
        if finish == "length" and pred is None:
            truncated += 1
        mark = "✓" if is_correct else "✗"
        print(f"{mark} {p['id']}: pred={pred}, actual={p['answer']}  (finish={finish})")
        results.append({
            "id": p["id"], "year": p["year"], "answer": p["answer"],
            "predicted": pred, "correct": is_correct,
            "finish_reason": finish, "response": resp,
        })

    acc24 = correct[2024] / total[2024] if total[2024] else 0.0
    acc25 = correct[2025] / total[2025] if total[2025] else 0.0
    accall = (correct[2024] + correct[2025]) / len(problems)

    print("\n" + "=" * 64)
    print(f"AIME 2024 : {correct[2024]}/{total[2024]} = {acc24*100:.1f}%")
    print(f"AIME 2025 : {correct[2025]}/{total[2025]} = {acc25*100:.1f}%")
    print(f"COMBINED  : {correct[2024]+correct[2025]}/{len(problems)} = {accall*100:.1f}%")
    if truncated:
        print(f"WARNING: {truncated} responses hit the token ceiling with no extractable answer "
              f"(consider raising --max_tokens)")
    print("=" * 64)

    out_path = args.out or f"/workspace/results/{args.model.split('/')[-1]}/aime_2024_2025.json"
    import os
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "model": args.model,
            "max_tokens": args.max_tokens,
            "temperature": 0.0,
            "aime_2024": {"correct": correct[2024], "total": total[2024], "acc": acc24},
            "aime_2025": {"correct": correct[2025], "total": total[2025], "acc": acc25},
            "combined":  {"correct": correct[2024]+correct[2025], "total": len(problems), "acc": accall},
            "truncated_no_answer": truncated,
            "results": results,
        }, f, indent=2)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
