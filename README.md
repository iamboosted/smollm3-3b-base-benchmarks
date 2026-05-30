# Independent benchmarks: HuggingFace SmolLM3-3B (Base)

Independent, reproducible third-party evaluation of HuggingFace's **SmolLM3-3B base
model** — a fully-open 3B dense decoder (GQA + NoPE, 11.2T pretraining tokens) — run on
the *base* checkpoint, not the instruct variant. Every number here was generated on
rented hardware with pinned, documented tooling, and every result is in
[`/results`](./results).

Part of an ongoing independent benchmarking series. Methodology is standardized as **v2**:
single tool (`lm-evaluation-harness`), single backend (vLLM), fully documented version
pins, identical task suite across models.

**Author:** iAmBoosted — [HuggingFace](https://huggingface.co/iAmBoosted) · [GitHub](https://github.com/iamboosted)

---

## Why this exists

SmolLM3 ships strong published numbers for a 3B model, but the vendor reports them across
three different evaluation modes (base, instruct no-thinking, instruct extended-thinking)
using their own harness (`lighteval`). Mixing those modes makes the "3B that punches above
its class" claim hard to pin down. This repo isolates the **base model** under one
consistent, community-standard harness and publishes honest, reproducible numbers —
including a direct check against the vendor's own base-model figures where they exist.

A base model will underperform on reasoning benchmarks that reward instruction-following;
that's expected and flagged per-task. The value is a clean, single-mode baseline that
other models in the series can be compared against on identical footing.

## Model

| | SmolLM3-3B-Base |
|---|---|
| Architecture | Dense decoder (GQA, NoPE 3:1) |
| Params | 3.08B |
| Pretraining tokens | 11.2T |
| Context | 64k (128k via YaRN) |
| Post-training | none (base checkpoint) |
| License | Apache-2.0 |

## Headline results

All scores single-run, BF16, no quantization, on the **base** checkpoint.

| Benchmark | SmolLM3-3B-Base | Vendor (base) | Match |
|---|:---:|:---:|:---:|
| GSM8K (5-shot, strict) | **67.48%** | 67.63% | ✅ within stderr |
| GPQA Diamond (0-shot, loglikelihood) | **35.35%** | — | — |
| MMLU-Pro (5-shot, generative CoT) | **35.10%** | — | — |
| HumanEval+ (0-shot, pass@1) | **29.27%** | 30.48% | ✅ within stderr |
| AIME 2024 (0-shot, greedy) | **0.0%** | — | — |
| AIME 2025 (0-shot, greedy) | **3.3%** | — | — |
| AIME 2024+2025 combined | **1.7%** | — | — |

Full per-benchmark detail and the MMLU-Pro category breakdown are in
[`results/`](./results).

## Self-reported vs. independent

The vendor model card publishes base-model figures for only two of these benchmarks
(GSM8K and HumanEval+); the rest are reported only for the instruct variants, so there is
no apples-to-apples base comparison for GPQA Diamond, MMLU-Pro, or AIME.

Where a direct base reference exists, the independent run reproduces it cleanly:

- **GSM8K:** 67.48% vs **67.63%** vendor — 0.15 pts, well inside ±1.29 stderr.
- **HumanEval+:** 29.27% vs **30.48%** vendor — 1.2 pts, inside ±3.56 stderr.

Two clean reproductions against the vendor's own base numbers is strong evidence the
harness, version pins, and prompting are sound — which lends credibility to the three
benchmarks where no base reference exists.

**Caveat on task format.** GPQA Diamond is loglikelihood-scored (format-free), where the
base model reaches 35.35% — coincidentally close to the vendor's *instruct* no-thinking
figure (35.7%), because loglikelihood scoring doesn't require instruction-following.
MMLU-Pro and AIME are *generative* (the model must emit an answer a parser can extract);
base models underperform their latent knowledge here because they don't reliably follow
the answer format. The MMLU-Pro `law` subscore (16.3%) is the clearest example of that
format penalty compounding genuine difficulty.

## Reproduce it

Hardware used: NVIDIA A40 (48 GB), RunPod. Any GPU with ≥16 GB VRAM works for a 3B model.

```bash
# Matched version triple for the pod's CUDA 12.8 driver
pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
pip install vllm==0.9.1 transformers==4.53.2
git clone https://github.com/EleutherAI/lm-evaluation-harness.git
cd lm-evaluation-harness && pip install -e ".[math,vllm]" && cd ..

# GSM8K (generative)
lm_eval --model vllm \
  --model_args pretrained=HuggingFaceTB/SmolLM3-3B-Base,dtype=bfloat16,max_model_len=4096,gpu_memory_utilization=0.85 \
  --tasks gsm8k --batch_size auto --log_samples --output_path results/

# GPQA Diamond (loglikelihood — note OOM-avoidance flags)
lm_eval --model vllm \
  --model_args pretrained=HuggingFaceTB/SmolLM3-3B-Base,dtype=bfloat16,max_model_len=4096,gpu_memory_utilization=0.80,enforce_eager=True \
  --tasks gpqa_diamond_zeroshot --batch_size auto --log_samples --output_path results/

# MMLU-Pro (generative CoT — long run, nohup recommended)
lm_eval --model vllm \
  --model_args pretrained=HuggingFaceTB/SmolLM3-3B-Base,dtype=bfloat16,max_model_len=4096,gpu_memory_utilization=0.85 \
  --tasks mmlu_pro --batch_size auto --log_samples --output_path results/

# HumanEval+ (code execution — needs both opt-ins)
HF_ALLOW_CODE_EVAL=1 lm_eval --model vllm \
  --model_args pretrained=HuggingFaceTB/SmolLM3-3B-Base,dtype=bfloat16,max_model_len=4096,gpu_memory_utilization=0.85 \
  --tasks humaneval_plus --batch_size auto --confirm_run_unsafe_code --log_samples --output_path results/

# AIME 2024+2025 (custom script, base-model variant, loads verified datasets)
python scripts/aime_eval_base.py --model HuggingFaceTB/SmolLM3-3B-Base
```

### Two memory profiles

- **Generative tasks** (GSM8K, MMLU-Pro, HumanEval+): `gpu_memory_utilization=0.85`.
- **Loglikelihood tasks** (GPQA Diamond): `gpu_memory_utilization=0.80, enforce_eager=True` —
  full-vocab prompt-logprob scoring spikes memory and will OOM at default settings even on a 48 GB card.

## Repository layout

```
results/         per-benchmark scores, MMLU-Pro category breakdown, AIME per-year detail
scripts/         aime_eval_base.py (base-model AIME, verified-dataset loader)
reinit.sh        one-shot environment setup for a fresh GPU pod
```

## Limitations

Single run per benchmark; small-n benchmarks (GPQA n=198, AIME n=60) carry real variance
— see stderr in `results/`. The base model is evaluated on generative reasoning tasks
(MMLU-Pro, AIME) where lack of instruction-tuning depresses scores below latent
knowledge; this is a property of evaluating a base checkpoint, flagged per-task. AIME uses
a custom script loading the public `Maxwell-Jia/AIME_2024` and `opencompass/AIME2025`
datasets; the AIME score reflects honest base-model performance (the model attempts
problems and gets them wrong, with clean answer extraction confirmed by spot-check).

## Citation

```bibtex
@misc{boosted2026smollm3base,
  author = {iAmBoosted},
  title  = {Independent Benchmarks: HuggingFace SmolLM3-3B (Base)},
  year   = {2026},
  url    = {https://github.com/iamboosted/smollm3-3b-base-benchmarks}
}
```

## License

MIT — see [LICENSE](./LICENSE). The model is Apache-2.0 licensed by HuggingFace.
