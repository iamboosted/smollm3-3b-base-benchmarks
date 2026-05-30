# Full benchmark results — SmolLM3-3B-Base

All runs: NVIDIA A40 (48 GB), vLLM 0.9.1, transformers 4.53.2, torch 2.7.0, base
checkpoint, BF16, no quantization, `lm-evaluation-harness` (AIME via custom script).

## Summary

| Benchmark | Metric | Value | Stderr | Vendor (base) |
|---|---|:---:|:---:|:---:|
| GSM8K (5-shot) | strict-match | 67.48 | ±1.29 | 67.63 ✅ |
| GSM8K (5-shot) | flexible-extract | 67.32 | ±1.29 | — |
| GPQA Diamond (0-shot) | acc / acc_norm | 35.35 | ±3.41 | — |
| MMLU-Pro (5-shot CoT) | exact_match | 35.10 | ±0.43 | — |
| HumanEval+ (0-shot) | pass@1 | 29.27 | ±3.56 | 30.48 ✅ |
| AIME 2024 (0-shot) | acc | 0.0 | — | — |
| AIME 2025 (0-shot) | acc | 3.3 | — | — |
| AIME 2024+2025 | acc | 1.7 | — | — |

Two benchmarks have direct vendor base-model references; both reproduce within stderr
(GSM8K 67.48 vs 67.63; HumanEval+ 29.27 vs 30.48). The rest are independent contributions
with no published base comparison.

## MMLU-Pro per-category (5-shot, generative CoT, custom-extract)

| Category | exact_match | stderr |
|---|:---:|:---:|
| biology          | 0.4798 | ±0.0187 |
| business         | 0.3599 | ±0.0171 |
| chemistry        | 0.2376 | ±0.0127 |
| computer_science | 0.3634 | ±0.0238 |
| economics        | 0.4443 | ±0.0171 |
| engineering      | 0.3199 | ±0.0150 |
| health           | 0.3545 | ±0.0167 |
| history          | 0.3255 | ±0.0240 |
| law              | 0.1626 | ±0.0111 |
| math             | 0.3879 | ±0.0133 |
| other            | 0.3539 | ±0.0157 |
| philosophy       | 0.4028 | ±0.0220 |
| physics          | 0.3426 | ±0.0132 |
| psychology       | 0.5038 | ±0.0177 |
| **AGGREGATE**    | **0.3510** | **±0.0043** |

Spread is wide and informative: knowledge-heavy categories (psychology 50.4, biology
48.0, economics 44.4) hold up; the reasoning/format-heavy `law` category (16.3) is the
single biggest drag — a base model on generative CoT with letter extraction is exactly the
format where law-style verbose answers lose points to the extractor. No category collapsed
to zero (contrast with the Moonlight run), confirming SmolLM3 generates cleanly throughout.

## AIME detail (2024 + 2025, greedy, max_tokens=3072)

| Set | Correct | Total | Accuracy |
|---|:---:|:---:|:---:|
| AIME 2024 | 0 | 30 | 0.0% |
| AIME 2025 | 1 | 30 | 3.3% |
| Combined  | 1 | 60 | 1.7% |

Only 1/60 responses hit the token ceiling; the rest terminated normally. Spot-check of
transcripts confirmed the model genuinely attempts problems, emits answers in the expected
`ANSWER: N` format (extraction working correctly), and simply gets the math wrong — i.e.
this is an honest base-model AIME score, not an extraction or truncation artifact. A
non-reasoning 3B base model scoring near zero on competition math is expected; the
instruct model in thinking mode reaches 36.7 (AIME 2025), illustrating how much of AIME
performance comes from reasoning post-training rather than the base.
