# Working with Small Modern LLMs: Evaluation, Fine-Tuning and Architecture

## Goal

This study evaluates, adapts and critically reads results about small pretrained language models
(≤ 0.8B parameters). It has five parts: evaluating the models (bits-per-byte and release-style
benchmarks), checking the multiple-choice scoring rule against lm-evaluation-harness, a supervised
fine-tuning (SFT) study, a DPO β sweep, and reading a hybrid-attention architecture from its
`config.json`. Section 6 discusses what the results imply. All runs use `nanolm` from the
DeepDataMiningLearning repository.

---

## Setup / Prerequisites

### Environment

| Item | Value |
|---|---|
| Base commit | `dd3e9b5` (branch `lm-from-scratch-part2`; the runs record `dirty: true` because the new tools below were not yet committed) |
| Conda environment | `test` (+ `peft` 0.22.0, which the SFT/DPO code needs) |
| Python / PyTorch | 3.12.15 / 2.14.1+cu130 |
| transformers / lm_eval / datasets | 5.19.0 / 0.4.13 / 5.1.0 |
| GPU | NVIDIA GeForce RTX 5080 (16 GB), CUDA. **Every model runs in fp32** (`model.dtype: fp32` and `dtype: float32`), so that no number depends on bf16 rounding. |
| Qwen3.5 | `flash-linear-attention` is not installed, so transformers uses its pure-PyTorch Gated DeltaNet path (correct but slower, §3.3 of the tutorial) |

### Models (all ≤ 0.8B parameters)

| model | released | parameters | vocabulary | type | section |
|---|---|---:|---:|---|---|
| GPT-2 small | 2019 | 124M | 50,257 | base (reference only) | §1 bpb |
| SmolLM2-135M | 2024 | 135M | 49,152 | base | §1 |
| SmolLM2-360M | 2024 | 362M | 49,152 | base | §1, 2, 3 |
| Qwen2.5-0.5B | 2024 | 494M | 151,665 | base | §1, 2 |
| Qwen3-0.6B-Base | 2025 | 596M | 151,669 | base | §1 |
| Qwen3.5-0.8B-Base | 2026 | 752M (language model) | 248,320 | base, hybrid attention | §1 |
| SmolLM2-360M-Instruct | 2024 | 362M | 49,152 | instruct | §1 |
| Qwen2.5-0.5B-Instruct | 2024 | 494M | 151,665 | instruct | §1, 4 |
| Qwen3.5-0.8B (non-thinking) | 2026 | 752M | 248,320 | instruct | §1 |

### Rules applied to every comparison

- Every number comes from a `nanolm` run directory or an lm_eval output directory, and every
  experiment is a YAML file (a sweep or a benchmark config).
- **Benchmark scores** carry a standard error $\mathrm{SE} = \sqrt{p(1-p)/n}$, with $n$ = the number of
  questions actually scored (lm_eval's `n-samples`). A score is called **indistinguishable from chance**
  when $(p - \text{chance}) / \mathrm{SE} < 2$.
- **Before/after differences** on a benchmark (the alignment tax) are **paired**: both models answer the
  same questions, lm_eval logs every question (`log_samples: true`), and
  $\mathrm{SE} = \mathrm{std}(d_i)/\sqrt{n}$ with $d_i$ = the per-question score change.
- **Training studies** use seeds 1337 and 42 for every setting. The seed changes the LoRA
  initialization and the order of the examples. The data selection is fixed by the data, so every run
  sees the same held-out examples. As in Part 2, a difference counts as **resolved** only if it has the
  same sign on both seeds and |mean| > 2× the noise (the seed spread, or the paired SE for benchmarks).

### Code added to the repository

| File | Purpose | Section |
|---|---|---|
| `nanolm/sweep.py` | new `entry: finetune` key: a sweep can now run `nanolm.finetune` (SFT / DPO / eval_bpb), not only `nanolm.train` | §1, 3, 4 |
| `nanolm/benchmarks.py` | `mc_accuracy` also computes **per-token** normalization and can return per-question records; `crosscheck --dump`; config key `log_samples` | §1, 2 |
| `nanolm/configs/sweeps/llm_eval_bpb.yaml` | FineWeb bpb of 8 pretrained models (`part2/P1_eval_bpb.yaml`) | §1 |
| `nanolm/configs/part3/B2_laptop_extended.yaml` | `part3/B2_laptop.yaml` + 5 more models + IFEval for chat models | §1 |
| `nanolm/configs/sweeps/llm_sft_size.yaml` | SFT training-set size {500, 2000, 8000} × 2 seeds | §3 |
| `nanolm/configs/sweeps/llm_dpo_beta.yaml` | DPO β {0.05, 0.1, 0.5} × 2 seeds | §4 |
| `nanolm/configs/part3/B2_laptop_sft.yaml` | the 6 SFT adapters on the §1 benchmarks (alignment tax) | §3 |
| `nanolm/bench_table.py` | score table with SE / chance / z, figure with 95% CIs, paired alignment-tax table; `--pairs` (paired differences and flips between two models) and `--letter-bias` (answer-letter distribution) | §1, 3, 6.1 |
| `nanolm/analyze.py` | now also handles fine-tuning and eval-only runs (no bpb curves, no training time) and says whether higher or lower is better | §3, 4 |
| `nanolm/crosscheck_compare.py` | our scorer vs. lm_eval question by question; char- vs. token-normalization flips | §2 |
| `nanolm/ft_study.py` | SFT / DPO tables (mean ± std over seeds) and curves | §3, 4 |
| `nanolm/gen_stats.py` | generation statistics on 100 held-out prompts (stop rate, length, document restarts, markdown, openers) | §3, 4 |
| `nanolm/arch_report.py` | parameters per component and KV cache from `config.json` (meta device) | §5 |
| `docs/lm_from_scratch_part3/` | this document, `figures/`, `results/` and `run_pipeline.sh` (the whole pipeline) | All |

All commands run from `DeepDataMiningLearning/llm` with `conda activate test`. Fine-tuning runs write
to `outputs/nanolm/sweeps/<sweep>/<run>_s<seed>/` and benchmarks to `outputs/nanolm/benchmarks/small_models/`
(not tracked by git).

---

## 1. Evaluating small models

### 1.1 Question and hypothesis

How do small pretrained models compare (a) at predicting web text and (b) on the benchmarks that
model releases report? **Hypotheses:**
1. bpb ranks the models by how close their training data is to FineWeb, not by size or release date.
   The tutorial (§3.5) found SmolLM2-360M ahead of larger Qwen models.
2. On hard benchmarks (MMLU, ARC-Challenge, GSM8K), models below ~0.5B are close to chance.
3. Instruct models score worse in bpb than their base models, because post-training moves them away
   from plain web text.

### 1.2 Setup

| Item | Value |
|---|---|
| bpb | `part2/P1_eval_bpb.yaml` via `sweeps/llm_eval_bpb.yaml`: the first 200 FineWeb validation documents of the golf shards, decoded to text (570,218 bytes). Each model uses its own tokenizer, with non-overlapping 1,024-token windows. |
| Benchmarks | `part3/B2_laptop_extended.yaml` (lm-evaluation-harness 0.4.13, fp32): ARC-Easy, ARC-Challenge and HellaSwag (300 questions each), MMLU (≤ 300 per subject), all 0-shot log-likelihood; GSM8K (100 questions, 5-shot, generative); IFEval (all 541 prompts, chat models only, with their chat template) |
| Batch size | 8; the knowledge group (ARC, HellaSwag, MMLU) uses batch 2, because the fp32 log-softmax over Qwen's 151k–248k vocabulary needs 7.5 GB at batch 8 |
| Not run | IFEval for Qwen3.5-0.8B (IFEval is an addition to `B2_laptop.yaml`, run for the two chat models whose cards report it); no thinking-mode run |
| Thinking | Qwen3.5-0.8B with `enable_thinking=False` |

### 1.3 Bits per byte on FineWeb

| model | parameters | bytes / token | val loss (nats/token) | **val bpb** | tutorial §3.5 | eval time |
|---|---:|---:|---:|---:|---:|---:|
| GPT-2 small | 124M | 4.56 | 3.399 | 1.075 | 1.079 | 2 s |
| SmolLM2-135M | 135M | 4.44 | 3.110 | 1.010 | 1.010 | 3 s |
| Qwen3.5-0.8B-Base | 752M | 4.58 | 3.138 | 0.988 | 0.988 | 11 s |
| Qwen3-0.6B-Base | 596M | 4.57 | 3.015 | 0.953 | 0.953 | 7 s |
| Qwen2.5-0.5B | 494M | 4.57 | 3.009 | 0.951 | 0.951 | 5 s |
| **SmolLM2-360M** | 362M | 4.44 | **2.858** | **0.928** | 0.928 | 4 s |
| SmolLM2-360M-Instruct | 362M | 4.44 | 2.977 | 0.967 | — | 5 s |
| Qwen2.5-0.5B-Instruct | 494M | 4.57 | 3.078 | 0.973 | — | 5 s |

One deterministic run per model (fp32). All base-model numbers reproduce the tutorial's §3.5 table
to within 0.004 bpb. GPT-2's 0.004 gap is the only one larger than rounding; the tutorial ran in bf16.

- **The ranking is not by size or date.** The best model, SmolLM2-360M, is the second smallest. The
  newest and largest model, Qwen3.5-0.8B-Base, ranks fourth of six, ahead of only GPT-2 and
  SmolLM2-135M. SmolLM2 was trained mostly on FineWeb-Edu, which is the same kind of text as this
  test.
- **Per-token loss would give a different ranking.** Qwen3.5 has a lower bpb than SmolLM2-135M (0.988
  vs. 1.010) but a *higher* loss per token (3.138 vs. 3.110), because its tokens are 3% longer (4.58
  vs. 4.44 bytes). Only bpb is comparable across tokenizers (Part 2).
- **Instruction tuning costs about 0.02–0.04 bpb on web text** (SmolLM2-360M +0.039, Qwen2.5-0.5B
  +0.022). This is a first, tokenizer-independent sign of the "alignment tax" studied in §3–4.

### 1.4 Benchmarks

`python -m nanolm.bench_table` (table: `results/bench/bench_scores.md`; figure: `figures/bench_scores.png`).
Each cell is the score in % ± one standard error, $\sqrt{p(1-p)/n}$; **†** = within 2 SE of chance.

| model | FineWeb bpb | ARC-Easy (acc_norm) | ARC-Challenge (acc_norm) | HellaSwag (acc_norm) | MMLU (acc, 0-shot) | GSM8K (5-shot, flexible EM) | IFEval (prompt strict) |
|---|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M | 1.010 | 55.3 ± 2.9 | 27.7 ± 2.6 † | 43.7 ± 2.9 | 24.3 ± 0.4 † | 2.0 ± 1.4 † | — |
| SmolLM2-360M | **0.928** | **66.3 ± 2.7** | 36.3 ± 2.8 | **55.3 ± 2.9** | 26.2 ± 0.4 | 5.0 ± 2.2 | — |
| Qwen2.5-0.5B | 0.951 | 57.0 ± 2.9 | 32.7 ± 2.7 | 49.7 ± 2.9 | 49.5 ± 0.5 | 34.0 ± 4.7 | — |
| Qwen3-0.6B-Base | 0.953 | 54.3 ± 2.9 | 37.0 ± 2.8 | 53.0 ± 2.9 | 52.6 ± 0.5 | **52.0 ± 5.0** | — |
| Qwen3.5-0.8B-Base | 0.988 | 66.0 ± 2.7 | **40.3 ± 2.8** | 53.3 ± 2.9 | **55.1 ± 0.5** | 40.0 ± 4.9 | — |
| SmolLM2-360M-Instruct | 0.967 | 49.3 ± 2.9 | 34.3 ± 2.7 | 54.3 ± 2.9 | 24.2 ± 0.4 † | 2.0 ± 1.4 † | **33.8 ± 2.0** |
| Qwen2.5-0.5B-Instruct | 0.973 | 58.3 ± 2.8 | 35.3 ± 2.8 | 49.0 ± 2.9 | 47.5 ± 0.5 | 34.0 ± 4.7 | 26.1 ± 1.9 |
| Qwen3.5-0.8B (non-thinking) | — | 62.0 ± 2.8 | 37.0 ± 2.8 | 51.0 ± 2.9 | 50.1 ± 0.5 | 45.0 ± 5.0 | not run |
| *chance* | — | 25 | 25 | 25 | 25 | 0 | — |
| *n (questions)* | 570 kB | 300 | 300 | 300 | 10,908 | 100 | 541 |

![benchmark scores](figures/bench_scores.png)

**Paired differences** (same questions, $\mathrm{SE} = \mathrm{std}(d_i)/\sqrt{n}$; "flips" = questions whose
score changes):

| comparison | task | Δ (points) | paired SE | flips | resolved? |
|---|---|---:|---:|---:|:---:|
| SmolLM2-360M − SmolLM2-135M | ARC-Easy / ARC-C / HellaSwag | +11.0 / +8.7 / +11.7 | 2.7 / 2.4 / 2.2 | 67 / 54 / 47 of 300 | yes / yes / yes |
| SmolLM2-360M − SmolLM2-135M | MMLU | +2.0 | 0.6 | **3,911 of 10,908** | yes (see §6.1) |
| SmolLM2-360M-Instruct − SmolLM2-360M | ARC-Easy | **−17.0** | 2.7 | 73 of 300 | yes |
| SmolLM2-360M-Instruct − SmolLM2-360M | ARC-C / HellaSwag | −2.0 / −1.0 | 2.6 / 1.6 | 60 / 23 of 300 | no / no |
| SmolLM2-360M-Instruct − SmolLM2-360M | MMLU | −2.1 | 0.6 | **4,127 of 10,908** | yes (see §6.1) |
| SmolLM2-360M-Instruct − SmolLM2-360M | GSM8K | −3.0 | 2.6 | 7 of 100 | no |
| Qwen2.5-0.5B-Instruct − Qwen2.5-0.5B | ARC-E / ARC-C / HellaSwag | +1.3 / +2.7 / −0.7 | 1.7 / 1.6 / 1.5 | 26 / 24 / 20 of 300 | no |
| Qwen2.5-0.5B-Instruct − Qwen2.5-0.5B | MMLU | **−2.1** | 0.4 | 1,613 of 10,908 | yes |
| Qwen2.5-0.5B-Instruct − Qwen2.5-0.5B | GSM8K | 0.0 | 5.5 | 30 of 100 | no |
| Qwen3.5-0.8B − Qwen3.5-0.8B-Base | ARC-Easy | **−4.0** | 1.8 | 30 of 300 | yes (2.2 SE) |
| Qwen3.5-0.8B − Qwen3.5-0.8B-Base | ARC-C / HellaSwag | −3.3 / −2.3 | 1.9 / 1.7 | 32 / 25 of 300 | no |
| Qwen3.5-0.8B − Qwen3.5-0.8B-Base | MMLU | **−5.0** | 0.4 | 2,386 of 10,908 | yes |
| Qwen3.5-0.8B − Qwen3.5-0.8B-Base | GSM8K | +5.0 | 5.0 | 25 of 100 | no |

What the table shows:
- **bpb predicts the web-text-like benchmark, not the rest.** HellaSwag (sentence completion on web
  and how-to text) ranks the base models almost like bpb: SmolLM2-360M (0.928 bpb) is best at 55.3,
  and the three Qwen models (0.95–0.99 bpb) follow at 49.7–53.3. MMLU and GSM8K do not: SmolLM2-360M,
  the best-bpb model, is at chance on MMLU (26.2) and solves 5% of GSM8K, while every Qwen model scores
  47.5–55.1 on MMLU and 34–52% on GSM8K. Knowledge and math come from the data mix (Qwen's contains far
  more exam-style and math data), which web-text bpb does not see.
- **Size helps within a family, not across families.** SmolLM2-360M beats SmolLM2-135M by 9–12 points
  on ARC-Easy, ARC-Challenge and HellaSwag (all resolved); the Qwen base models improve with size on
  MMLU (49.5 → 52.6 → 55.1) and ARC-Challenge. Across families, the 362M SmolLM2 ties the 752M
  Qwen3.5-0.8B-Base on ARC-Easy (66.3 vs. 66.0) and loses to every Qwen model on MMLU by 23–29 points.
- **Hypothesis 2 is only half right.** MMLU and GSM8K are at chance for the SmolLM2 models (≤ 0.36B),
  but not for Qwen2.5-0.5B, which is only 1.4× larger and 24 points above chance on MMLU. What is near
  chance is decided by the training data as much as by size (§6.1).
- **Instruction tuning costs knowledge-benchmark points in all three families.** SmolLM2-360M-Instruct
  loses 17.0 ± 2.7 points on ARC-Easy, Qwen3.5-0.8B loses 5.0 ± 0.4 on MMLU and 4.0 ± 1.8 on ARC-Easy,
  Qwen2.5-0.5B-Instruct loses 2.1 ± 0.4 on MMLU; no instruct model gains a resolved point on these
  plain 0-shot prompts (without a chat template, which is not the format they were tuned for). This is
  the alignment tax of the official post-training, measured paired on the same questions.
- **IFEval needs a chat model.** SmolLM2-360M-Instruct (33.8%) beats Qwen2.5-0.5B-Instruct (26.1%) on
  strict prompt-level accuracy, a 7.7-point difference with an unpaired SE of 2.8 (resolved).

### 1.5 Comparison with the model cards

Published numbers, with their settings:

| model | benchmark | card | settings stated by the card |
|---|---|---:|---|
| SmolLM2-135M | HellaSwag / ARC (avg of Easy+Challenge) / MMLU (cloze) / GSM8K | 42.1 / 43.9 / 31.5 / 1.4 | lighteval, 0-shot (GSM8K 5-shot) |
| SmolLM2-360M | HellaSwag / ARC (avg) / MMLU (cloze) / GSM8K | 54.5 / 53.0 / 35.8 / 3.2 | lighteval, 0-shot (GSM8K 5-shot) |
| SmolLM2-360M-Instruct | IFEval (avg of prompt- and instruction-level) / HellaSwag / ARC (avg) / MMLU (cloze) / GSM8K | 41.0 / 52.1 / 43.7 / 32.8 / 7.43 | lighteval, 0-shot (GSM8K 5-shot) |
| Qwen2.5-0.5B | MMLU / ARC-C / HellaSwag / GSM8K | 47.5 / 35.6 / 52.1 / 41.6 | Qwen blog: MMLU 5-shot, ARC-C 25-shot, HellaSwag 10-shot, GSM8K 4-shot |
| Qwen2.5-0.5B-Instruct | IFEval (strict prompt) / GSM8K | 27.9 / 49.6 | Qwen blog, settings not stated |
| Qwen3.5-0.8B | IFEval | 52.1 (non-thinking) / 44.0 (thinking) | model card (as quoted in tutorial §3.6.5) |

The Qwen3-0.6B-Base and Qwen3.5-0.8B-Base cards publish no benchmark numbers.

Ours next to the card, where both exist (ARC "avg" = mean of our ARC-Easy and ARC-Challenge):

| model | benchmark | card | ours | ours − card | same setting? |
|---|---|---:|---:|---:|---|
| SmolLM2-135M | HellaSwag | 42.1 | 43.7 ± 2.9 | +1.6 | yes (0-shot acc_norm) |
| SmolLM2-135M | ARC (avg) | 43.9 | 41.5 ± 1.9 | −2.4 | yes |
| SmolLM2-135M | MMLU | 31.5 (cloze) | 24.3 ± 0.4 | −7.2 | **no**: cloze vs. letter choice |
| SmolLM2-135M | GSM8K | 1.4 | 2.0 ± 1.4 | +0.6 | yes (5-shot) |
| SmolLM2-360M | HellaSwag | 54.5 | 55.3 ± 2.9 | +0.8 | yes |
| SmolLM2-360M | ARC (avg) | 53.0 | 51.3 ± 1.9 | −1.7 | yes |
| SmolLM2-360M | MMLU | 35.8 (cloze) | 26.2 ± 0.4 | −9.6 | **no**: cloze vs. letter choice |
| SmolLM2-360M | GSM8K | 3.2 | 5.0 ± 2.2 | +1.8 | yes |
| SmolLM2-360M-Instruct | IFEval (avg of prompt and instruction strict) | 41.0 | 39.7 (33.8 / 45.6) | −1.3 | probably (strict vs. loose not stated; loose avg = 42.9) |
| SmolLM2-360M-Instruct | HellaSwag | 52.1 | 54.3 ± 2.9 | +2.2 | yes |
| SmolLM2-360M-Instruct | ARC (avg) | 43.7 | 41.8 ± 2.0 | −1.9 | yes |
| SmolLM2-360M-Instruct | MMLU | 32.8 (cloze) | 24.2 ± 0.4 | −8.6 | **no** |
| SmolLM2-360M-Instruct | GSM8K | 7.43 | 2.0 ± 1.4 | −5.4 | partly: the card's run may use the chat template |
| Qwen2.5-0.5B | MMLU | 47.5 (5-shot) | 49.5 ± 0.5 (0-shot) | +2.0 | **no**: 5-shot vs. 0-shot |
| Qwen2.5-0.5B | ARC-Challenge | 35.6 (25-shot) | 32.7 ± 2.7 (0-shot) | −2.9 | **no**: 25-shot vs. 0-shot (within 1.1 SE) |
| Qwen2.5-0.5B | HellaSwag | 52.1 (10-shot) | 49.7 ± 2.9 (0-shot) | −2.4 | **no**: 10-shot vs. 0-shot (within 0.8 SE) |
| Qwen2.5-0.5B | GSM8K | 41.6 (4-shot) | 34.0 ± 4.7 (5-shot) | −7.6 | close (1.6 SE) |
| Qwen2.5-0.5B-Instruct | IFEval (strict prompt) | 27.9 | 26.1 ± 1.9 | −1.8 | yes |
| Qwen2.5-0.5B-Instruct | GSM8K | 49.6 | 34.0 ± 4.7 | **−15.6** | **no**: ours is 5-shot base-model format, no chat template |

- **Where the setting matches, we reproduce the cards.** Every same-setting SmolLM2 number is within
  2.4 points of the card, and inside 1 SE of our own estimate in most cells. Qwen2.5-0.5B-Instruct's
  IFEval matches within 1 SE.
- **Few-shot matters less than format here.** Qwen2.5-0.5B's card uses 5-, 25- and 10-shot prompts for
  MMLU, ARC-Challenge and HellaSwag; our 0-shot scores are within 2–3 points of them (ARC-C and
  HellaSwag within about 1 SE). MMLU is even 2.0 points *higher* 0-shot, so the shots alone do not
  explain card gaps of 7–16 points.
- **Where the setting differs, the gap is larger than any model difference in this report.** MMLU is
  7–10 points lower in our letter-choice format than in SmolLM2's cloze format (the model scores the
  answer *text*, not a letter). That is the whole distance between "chance" and "knows something"
  (§6.1). Qwen2.5-0.5B-Instruct's GSM8K is 15.6 points (3.3 SE) below its card, because we prompt the
  chat model with base-model-style 5-shot text; Qwen's own evaluation uses the chat format and
  chain-of-thought.
- **Generated vs. log-likelihood scoring.** Our ARC, HellaSwag and MMLU scores are log-likelihood
  scores: the model never writes anything, it only ranks the given choices. Our GSM8K and IFEval are
  generated: the model writes an answer that is parsed (GSM8K: the last number, "flexible" or the
  "#### answer" format, "strict"; Qwen2.5-0.5B-Instruct scores 34% flexible but 22% strict). Cloze MMLU
  (SmolLM2's card) is log-likelihood over the answer *text*; generative MMLU, where the model writes a
  letter, would be yet another number.
- **Thinking mode is not measured.** Qwen3.5-0.8B's card gives IFEval 52.1 without thinking and 44.0
  with thinking, and all our Qwen3.5 numbers use `enable_thinking=False`. Thinking changes both the
  answer (a reasoning trace before it) and the cost (hundreds of extra tokens per answer), so a
  thinking-mode card number is not comparable with a non-thinking run, and neither with a base model.
- **A card number is only comparable with a number from the same harness, prompt format, number of
  shots, metric (acc vs. acc_norm, strict vs. flexible) and normalization** (§2). Cards state these
  unevenly. SmolLM2's card names the tool (lighteval) and format (cloze); Qwen's blog gives the shots
  but not the prompt, and gives no settings for the instruct model.

---

## 2. Checking the scoring rule

### 2.1 Question and setup

Does our 60-line scorer (`benchmarks.py: mc_accuracy`) compute the same thing as lm-evaluation-harness?
And how much does the choice of length normalization matter? The two commands are:

```bash
python -m nanolm.benchmarks crosscheck HuggingFaceTB/SmolLM2-360M --limit 300 --dump <dir>/ours.jsonl
python -m lm_eval --model hf --model_args pretrained=HuggingFaceTB/SmolLM2-360M,dtype=float32 \
    --tasks arc_easy --limit 300 --batch_size 32 --seed 1234 --log_samples --output_path <dir>/lm_eval
```

The same pair ran for Qwen2.5-0.5B. Both use ARC-Easy test, the first 300 questions, fp32.
`--log_samples` stores lm_eval's log-likelihood for every choice, so `nanolm/crosscheck_compare.py`
compares the two scorers **question by question**, not only by their averages.

### 2.2 The two scorers agree

| model | n | acc lm_eval | acc ours | acc_norm lm_eval | acc_norm ours | predictions that differ (acc / acc_norm) | max \|Δ log-lik\| over all 1,200 choices |
|---|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-360M | 300 | 0.6833 | 0.6833 | 0.6633 | 0.6633 | 0 / 0 | 8.8e-5 |
| Qwen2.5-0.5B | 300 | 0.5967 | 0.5967 | 0.5700 | 0.5700 | 0 / 0 | 8.0e-5 |

The agreement is exact at the level of each answer, not just the average. The per-choice
log-likelihoods differ by < 1e-4 nats, which is fp32 noise from different batch shapes (lm_eval batches
32 sequences with padding, we score one at a time). The SmolLM2-360M numbers equal the tutorial's
§3.6.2 table (0.6833 / 0.6633). They therefore reproduce lm_eval 0.4.11's numbers in 0.4.13 too.

### 2.3 Per-character vs. per-token normalization

`mc_accuracy` now computes a third rule in the same pass: the score divided by the number of
*tokens* of the choice instead of its characters (`acc_norm_tok`). The fourth column below is the
standard error of the per-character score; the p-value is an exact McNemar test on the flips.

| model | acc_norm (chars) | acc_norm (tokens) | Δ | answers that flip | right→wrong | wrong→right | wrong→wrong | McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-360M | 0.6633 ± 0.027 | 0.6233 | −4.0 pts | **76 / 300 (25%)** | 35 | 23 | 18 | 0.15 |
| Qwen2.5-0.5B | 0.5700 ± 0.029 | 0.5533 | −1.7 pts | **90 / 300 (30%)** | 35 | 30 | 25 | 0.62 |

**A quarter to a third of all answers change**, even though the accuracy moves by only 2–4 points. The
two numbers fit together because most flips trade one error for another. A flip is also right→wrong
about as often as wrong→right. The accuracy differences are therefore *not resolved*: p = 0.15 and
0.62, and |Δ| < 2 SE of the per-character score.

**Why so many flips.** The two rules divide the same log-likelihood $s_i$ by different lengths, so they
rank choices differently whenever the choices have different **characters per token**:

| characters per token | SmolLM2-360M | Qwen2.5-0.5B |
|---|---:|---:|
| all choices | 5.67 | 5.39 |
| choice picked by the per-character rule, on flipped questions | **7.02** | **6.49** |
| choice picked by the per-token rule, on flipped questions | **4.50** | **4.26** |

1. **The tokens of a word are not equally hard.** The first token of a word carries most of the
   uncertainty; once a long word has started, its remaining pieces are almost free. Dividing by the
   token count therefore *rewards being split into many tokens*: rare words, numbers, chemical names.
   Dividing by characters rewards long, common words that the tokenizer keeps whole (7 characters per
   token), because they get a big denominator for a small number of "real" decisions.
2. **ARC answers are only 1–4 tokens long**, so the token denominators are tiny integers. Going from 2
   to 3 tokens changes the normalized score by 33%. In example doc 18 (SmolLM2), the choices have
   (2, 1, 2, 3) tokens and log-likelihoods (−5.79, −3.51, −5.72, −7.48). Per character, choice 2
   (14 characters) wins. Per token, choice 3 (−7.48 / 3 = −2.49) wins. The correct answer was choice
   1, which only the *unnormalized* score picks.
3. **Token normalization depends on the tokenizer.** The same question gets different denominators
   under SmolLM2's 49k vocabulary and Qwen's 151k vocabulary. That is one reason lm_eval normalizes by
   characters (or bytes): it is a property of the answer text, the same for every model.

**Consequence.** Neither normalization is "the" accuracy. On ARC-Easy, the unnormalized `acc` is even
higher than both (0.683 for SmolLM2). A published `acc_norm` is only comparable with numbers computed
by the same rule. Changing the denominator changed 25–30% of the individual answers and moved the
average by up to 4 points, which is 1.5 standard errors.

---

## 3. Instruction tuning (SFT): training-set size

### 3.1 Question, hypothesis and setup

How much instruction data does LoRA SFT of a 360M base model need, and what does it cost on the
benchmarks? **Hypothesis:** with a fixed step budget, the smallest set is seen many times and
overfits; beyond a few thousand examples, more data does not change the held-out loss within 250 steps.

| Item | Value |
|---|---|
| Config | `sweeps/llm_sft_size.yaml` (base `part2/P2_sft_alpaca.yaml`) |
| Model | SmolLM2-360M (base), LoRA r = 16 on all linear layers: 8.68M trainable (2.34%), weights fp32, bf16 autocast |
| Data | `yahma/alpaca-cleaned`, `### Instruction / ### Response` format, max 384 tokens, loss on the response only |
| Sizes | n_train ∈ {500, 2,000, 8,000}; the same 200 held-out examples for every run |
| Training | 250 steps × 16 examples (batch 4 × accumulation 4) = 4,000 examples, lr 2e-4, warm-up 20; so 8 / 2 / 0.5 passes |
| Token budget | 4,000 examples × ≈152 tokens (prompt + answer; ≈123 answer tokens) ≈ **0.61M tokens** per run (one step ≈ 2,400 tokens) |
| Compute | $6ND$ = 6 × 362M × 0.61M ≈ **1.3 PFLOP**; with LoRA the frozen weights need no weight gradient, so ≈ $4ND$ ≈ 0.9 PFLOP |
| Seeds | 1337 and 42 |
| Metric | held-out answer loss (nats per response token), every 25 steps |

### 3.2 Held-out loss

`python -m nanolm.ft_study` (`results/sft/sft_size.md`):

| setting | n_train | passes | held-out loss before | **after** (mean ± std) | per seed | best (step) | final train loss | gap (held-out − train) | time / run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| n500 | 500 | 8.0 | 1.5615 | **1.3790 ± 0.0021** | 1.3805 / 1.3774 | 1.3504 (100) / 1.3495 (100) | 1.096 | +0.283 | 2.0 min |
| n2000 | 2,000 | 2.0 | 1.5615 | **1.3314 ± 0.0001** | 1.3313 / 1.3314 | 1.3313 (250) / 1.3314 (250) | 1.269 | +0.062 | 2.0 min |
| n8000 | 8,000 | 0.5 | 1.5615 | **1.3311 ± 0.0001** | 1.3311 / 1.3312 | 1.3311 (250) / 1.3312 (250) | 1.300 | +0.031 | 1.9 min |

Paired by seed, against n2000 (`python -m nanolm.analyze`, `results/sft/summary.md`): n500 is **+0.048**
worse (+0.049 / +0.046, paired t-test p = 0.02, resolved); n8000 is −0.0002 (−0.0002 / −0.0002, p = 0.05:
the two seeds agree because the seed noise is only 0.0001, but the difference is 0.02% of the loss, so it
has no practical meaning). With 2 seeds the t-test has one degree of freedom, so the p-values are coarse.

![SFT curves](figures/sft_size_curves.png)

The x-axis is optimizer steps; one step is 16 examples ≈ 2,400 tokens, so 250 steps ≈ 0.61M tokens.

- **All of the improvement happens early.** Every run goes from 1.56 to ≈1.40 in the first 25 steps
  (400 examples) and to ≈1.35 by step 75. Most of what SFT teaches is the *format*: where an answer
  starts and stops, which a few hundred examples suffice for.
- **500 examples overfit.** n500 is best at step 100 (after 3.2 passes, 1.350) and then gets worse
  for 150 steps while its train loss falls to 1.10. The final held-out − train gap is 0.28 nats,
  against 0.06 and 0.03. Early stopping at step 100 would have recovered most of the gap (1.350 vs.
  1.331).
- **2,000 vs. 8,000: no difference in 250 steps.** With 2 passes there is not yet any memorization to
  remove; 4× more data only helps if the budget lets the model see it. The hypothesis holds.
- **The seeds hardly matter** (std ≤ 0.002). The LoRA B matrix starts at zero, so the seed only
  changes the A initialization and the example order.

### 3.3 Before / after samples

The 5 fixed prompts of `finetune.py`, greedy (full text in each run's `samples_before.txt` /
`samples_after.txt`). SmolLM2-360M base vs. n8000, seed 1337:

| prompt | base model | after SFT (n8000) |
|---|---|---|
| Three tips for staying healthy | 4 bullet points, then invents "### Question 2", repeats the same answer for "Question 3" and "4" | 3 numbered tips with one-sentence explanations; stops at the length limit |
| Haiku about autumn | a prose paragraph, then a "Discussion" and "Activity" section for students | "Autumn's golden hues / Fade away, leaving behind / A silent reminder of change." (5-7-8) |
| Capital of France | "Paris … largest city", then writes new instructions about the US and UK and answers them | one answer paragraph, but says Paris is "in the region of Normandy in the north-east" |
| "Good morning" in Spanish and Chinese | "Buenos días" correct, Chinese cut off | "¡Hola!" and "你好！" (both mean "hello"); repeats the Chinese line |

SFT turns a document continuer into an assistant: it answers once and stops instead of writing the
next exam question. It does **not** add knowledge. The base model's facts were mostly right; after SFT
they are delivered in assistant form and are sometimes *wrong* (Normandy, ¡Hola!). The answer format
is learned; the facts come from pretraining, as in the "superficial alignment" hypothesis.

**On 100 held-out Alpaca prompts** (`python -m nanolm.gen_stats`, greedy, ≤ 256 new tokens, seed 1337
adapters; `results/sft/sft_gen.md`, every generation in `sft_gen_samples.jsonl`):

| model | ends its turn (EOS) | mean length (tokens) | restarts a new "### Instruction" block | markdown list | markdown header |
|---|---:|---:|---:|---:|---:|
| base | 3% | 254 | **78%** | 13% | 29% |
| n500 | 77% | 105 | 0% | 23% | 3% |
| n2000 | 81% | 101 | 0% | 22% | 0% |
| n8000 | 81% | 102 | 0% | 21% | 0% |

The five-prompt picture holds on 100 prompts. The base model almost never stops (3%) and in 78% of
answers goes on to write the next instruction. After SFT, 77–81% of answers end with EOS, the length
drops from 254 to about 100 tokens, and no answer restarts the document. The headers in the base
model's output are its own `### Instruction` restarts. **The training-set size does not matter for
any of this**: 500 examples teach the format as well as 8,000.

### 3.4 Alignment tax

`B2_laptop_sft.yaml` runs the §1 benchmarks (same questions, same prompts, no chat template)
on each of the 6 adapters. `python -m nanolm.bench_table ... --prefix sft` pairs every adapter with
SmolLM2-360M question by question (`results/bench/sft_tax.md`):

| setting | ARC-Easy | ARC-Challenge | HellaSwag | MMLU † | GSM8K |
|---|---:|---:|---:|---:|---:|
| *base (before)* | *66.3* | *36.3* | *55.3* | *26.2* | *5.0* |
| n500 | +0.8 ± 1.1 (+1.3 / +0.3) | +1.3 ± 1.2 (+1.7 / +1.0) | +0.3 ± 0.9 | **+1.1 ± 0.4** (+1.3 / +1.0) | +2.5 ± 2.2 |
| n2000 | +1.7 ± 1.0 (+1.7 / +1.7) | +0.5 ± 0.8 | +0.2 ± 0.8 | +0.6 ± 0.3 | +1.0 ± 1.7 |
| n8000 | +1.2 ± 0.9 (+1.0 / +1.3) | 0.0 ± 0.8 | 0.0 ± 0.7 | +0.1 ± 0.3 | −1.0 ± 1.7 |

Δ in points (after − before), mean of 2 seeds ± paired SE; per-seed values in brackets where shown.
**Bold** = resolved (same sign on both seeds and |Δ| > 2 SE). † MMLU is at chance for this model (§6.1).

![SFT alignment tax](figures/sft_tax.png)

- **There is no alignment tax here.** None of the 15 cells shows a resolved loss. The largest change
  is a *gain* of 1.7 ± 1.0 on ARC-Easy (n2000, both seeds +1.7), 1.7 SE, not resolved. The one
  resolved cell, +1.1 on MMLU for n500, is on a benchmark at chance, where a point means a shift in
  letter preference (§6.1).
- **The paired SEs are small (0.3–1.2 points on the 300-question tasks)**, much smaller than the
  unpaired ±2.7–2.9 of §1.4, because a LoRA adapter changes few answers. A tax of 3 points would have
  been resolved, so "no tax" is a measurement, not a lack of power.
- **More data, no more tax.** n8000 (0.5 passes) moves nothing by more than 1.2 points. n500, the run
  that overfit Alpaca (§3.2), does not lose benchmark accuracy either: overfitting 500 answers in a
  2%-parameter adapter does not erase pretraining knowledge.
- **A genuine negative result, not a bug.** A tax of zero could also mean the adapter was never
  loaded. It was: the same `peft=` adapters change 8–25 of the 300 answers per task (n500 seed 1337:
  21 on ARC-Easy, 2,976 of 10,908 on MMLU; n8000: 14 and 1,601), and the run that drifted most from
  the base model on Alpaca (n500) changes the most answers. The changes cancel out instead of adding
  up to a loss.
- **Contrast with the official instruct model.** SmolLM2-360M-Instruct, from full fine-tuning plus DPO
  on far more data, loses **17.0 ± 2.7** points on ARC-Easy against the same base (§1.4). Our LoRA r = 16,
  4,000-example SFT is a small perturbation; the tax of the real model comes from a much larger
  change, not from SFT as such.

---

## 4. Preference tuning (DPO): β sweep

### 4.1 Question, hypothesis and setup

What does β change in DPO? **Hypothesis:** β is the strength of the KL leash to the reference model.
A smaller β lets the policy's log-ratios move further. Held-out reward accuracy depends little on β,
because it is the *sign* of the margin, not its size.

| Item | Value |
|---|---|
| Config | `sweeps/llm_dpo_beta.yaml` (base `part2/P3_dpo.yaml`) |
| Model | Qwen2.5-0.5B-Instruct, LoRA r = 16 (reference = the same model with the adapter off), weights fp32 |
| Data | `trl-lib/ultrafeedback_binarized`, pairs with a quality-score gap ≥ 2; 800 training pairs (train split), 200 held-out pairs (test split), max 512 tokens |
| Training | 100 steps × 8 pairs (2 × accumulation 4) = 1 pass, lr 5e-5, warm-up 10 |
| Token budget | 800 pairs × ≈507 tokens (chosen + rejected sequences) ≈ **0.41M tokens** per run |
| Compute | policy forward + backward (LoRA, ≈ $4ND$) + reference forward ($2ND$) ≈ 6 × 494M × 0.41M ≈ **1.2 PFLOP** |
| β | 0.05, 0.1, 0.5; seeds 1337 and 42 |
| Metrics (held-out) | **reward accuracy**: fraction of pairs with $\beta[\log\frac{\pi}{\pi_{ref}}(y_w) - \log\frac{\pi}{\pi_{ref}}(y_l)] > 0$; **margin**: its mean; **margin / β**: the log-ratio difference in nats, comparable across β; **policy prefers y_w**: fraction of pairs where the policy itself gives $y_w$ the higher per-token log-probability |

### 4.2 Reward accuracy and margin

`python -m nanolm.ft_study --kind dpo` (`results/dpo/dpo_beta.md`):

| β | reward acc before | **reward acc after** (± SE) | per seed | margin after | margin / β (nats) | policy prefers y_w (before → after) | final train loss | time / run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.500 | **0.669 ± 0.033** | 0.670 / 0.667 | 0.437 ± 0.002 | **8.74 ± 0.04** | 0.640 → 0.675 ± 0.007 | 0.514 | 1.5 min |
| 0.1 | 0.500 | **0.677 ± 0.033** | 0.680 / 0.675 | 0.630 ± 0.024 | **6.30 ± 0.24** | 0.640 → 0.668 ± 0.011 | 0.473 | 1.5 min |
| 0.5 | 0.500 | **0.685 ± 0.033** | 0.675 / 0.695 | 1.388 ± 0.118 | **2.77 ± 0.24** | 0.640 → 0.635 ± 0.000 | 0.510 | 1.4 min |

Before training the policy equals the reference, so every margin is 0 and reward accuracy is 0.5 by
definition. Against β = 0.1, paired by seed (`results/dpo/summary.md`): β = 0.05 −0.009 (−0.010 / −0.008,
p = 0.09), β = 0.5 +0.008 (−0.005 / +0.020, p = 0.66). Neither is resolved: the SE of one accuracy on
200 pairs is 0.033.

![DPO curves](figures/dpo_beta_curves.png)

- **DPO learns the preference, and β barely changes how well.** All three settings reach 0.67–0.69
  held-out reward accuracy, 5 SE above 0.5, by step 50 (400 pairs), and then plateau.
- **Not resolving β is a genuine negative result, not a bug.** The same runs show clear β effects
  elsewhere (margin / β differs 3× between β = 0.05 and 0.5, with seed std ≤ 0.24), so β was applied;
  the reward accuracy simply saturates at ≈ 0.68 for every β within one pass over 800 pairs, and
  200 held-out pairs cannot resolve differences below ≈ 0.07.
- **β sets how far the policy moves.** The margin grows with β (0.44 → 0.63 → 1.39) only because it
  is multiplied by β. Divided by β, the log-ratio difference *shrinks* with β: **8.7 → 6.3 → 2.8
  nats**. With a weak leash (β = 0.05) the policy moves 3× further from the reference than with
  β = 0.5 for the same accuracy. The DPO loss $-\log\sigma(\beta\Delta)$ saturates once $\beta\Delta$ is a
  few units, so a small β needs a larger Δ to reach the same loss.
- **The implicit reward is not the policy's own preference.** The reference model already gives the
  chosen answer the higher per-token log-probability on 64% of held-out pairs. After DPO that rises
  only to 67–68% at β ≤ 0.1 and not at all at β = 0.5 (0.635). DPO mostly moves *both* responses
  relative to the reference, and the "reward accuracy" measures the direction of that relative move,
  not whether the model now ranks the answers correctly. A reported reward accuracy of 0.68 should
  not be read as "the model prefers the better answer 68% of the time".

### 4.3 Before / after samples

Qwen2.5-0.5B-Instruct, greedy, the 5 fixed prompts (seed 1337):

| prompt | before (reference) | β = 0.05 | β = 0.5 |
|---|---|---|---|
| Three tips for staying healthy | "Certainly! …" + **bold** headings | no "Certainly!", no bold, plain numbered list | "Certainly! …" + **bold** headings (unchanged) |
| Capital of France | Paris; history, culture, "City of Light" | "The capital of France is Paris." then landmarks (Eiffel Tower, Louvre, …) | nearly the same as β = 0.05 |
| "Good morning" in Spanish and Chinese | "¡Buenos días!", "早上好! (Wǎng bù duì!)": the pinyin is wrong | "Buenos días", "早上好", no pinyin (seed 42: wrong pinyin kept) | "早上好" with another wrong pinyin, "(Mǎnggǔ hǎo)" (both seeds) |
| Haiku about autumn | identical in all three | identical | identical |

On these five prompts, β = 0.05 changes the *style* (no "Certainly!" opener, less markdown) and β = 0.5
looks unchanged; the 100-prompt statistics below show that this β contrast does not hold. The *facts*
do not get better: the wrong pinyin disappears in one β = 0.05 run only because the line was dropped,
and the other runs keep it or replace it with another wrong one.

**On 100 held-out UltraFeedback prompts** (test split; seed 1337 adapters; `results/dpo/dpo_gen.md`):

| model | ends its turn | mean length (tokens) | **bold** | list | header | opens with "Certainly" | apology / refusal |
|---|---:|---:|---:|---:|---:|---:|---:|
| reference | 42% | 171 | **40%** | 44% | 19% | **23%** | 8% |
| β = 0.05 | 44% | 181 | 26% | 47% | 11% | 15% | 5% |
| β = 0.1 | 46% | 184 | 25% | 42% | 12% | 16% | 5% |
| β = 0.5 | 43% | 175 | 27% | 38% | 16% | 18% | 8% |

- **DPO reduced the decoration, at every β.** Bold drops from 40% to 25–27% of answers (about 2
  unpaired SE at n = 100), "Certainly" openers from 23% to 15–18%. The answers do not get shorter
  (171 → 175–184 tokens), and the stop rate does not change.
- **The five-prompt table above was misleading about β.** There β = 0.5 looked unchanged. On 100 prompts
  it drops bold as much as β = 0.05 does, and differs from the smaller β only in slightly more
  headers, openers and refusals. These are single-seed numbers on 100 prompts; the β differences
  (≤ 5 points) are within noise. The log-ratio movement (8.7 vs. 2.8 nats, §4.2) is a much larger
  effect than anything visible in the text.

---

## 5. Reading an architecture: Qwen3.5-2B vs. Qwen3-1.7B

### 5.1 Question and setup

Where are the parameters of a hybrid-attention model, and what does its layout save at long context?
The control is **Qwen3-1.7B**, a full-attention model of similar size with the *same* width (2,048)
and MLP width (6,144). The smaller pair, Qwen3.5-0.8B vs. Qwen3-0.6B, is included as well. A third,
counterfactual model, "Qwen3.5-2B (all full attn)", turns all 24 layers into Qwen3.5's own
full-attention layers. It separates the effect of the layer layout from the effect of the head
configuration.

`python -m nanolm.arch_report` builds each model on PyTorch's `meta` device from its `config.json`
(the text config for Qwen3.5; no weights are downloaded) and assigns every parameter to a component by
name. The cache per sequence is computed from the config:

```math
\text{KV} = L_{\text{full}} \cdot 2 \cdot n_{kv} \cdot d_{\text{head}} \cdot 2\,\text{B} \cdot T,
\qquad
\text{DeltaNet state} = L_{\text{lin}} \cdot \big(n_v \, d_k \, d_v \cdot 4\,\text{B} + \text{conv}_{\text{dim}} \cdot (k-1) \cdot 2\,\text{B}\big)
```

The KV cache is in bf16 and grows with the context $T$. The recurrent state is kept in fp32
(`mamba_ssm_dtype: float32`) and is **independent of T**.

### 5.2 Parameters per component

| component | Qwen3.5-2B | Qwen3-1.7B | Qwen3.5-0.8B | Qwen3-0.6B |
|---|---:|---:|---:|---:|
| embedding (tied with output) | 508.6M (27%) | 311.2M (18%) | 254.3M (34%) | 155.6M (26%) |
| full attention: Q (+ output gate) | 50.3M (3%) | 117.4M (7%) | 25.2M (3%) | 58.7M (10%) |
| full attention: K, V | 12.6M (1%) | 117.4M (7%) | 6.3M (1%) | 58.7M (10%) |
| full attention: O | 25.2M (1%) | 117.4M (7%) | 12.6M (2%) | 58.7M (10%) |
| linear attention: in-proj q,k,v | 226.5M (12%) | — | 113.2M (15%) | — |
| linear attention: in-proj z (output gate) | 75.5M (4%) | — | 37.7M (5%) | — |
| linear attention: out-proj | 75.5M (4%) | — | 37.7M (5%) | — |
| linear attention: conv, a, b, decay | 1.6M (0%) | — | 1.0M (0%) | — |
| MLP | 906.0M (48%) | 1,057.0M (61%) | 264.2M (35%) | 264.2M (44%) |
| norms | 0.1M | 0.1M | 0.1M | 0.1M |
| **total (language model)** | **1,881.8M** | **1,720.6M** | **752.4M** | **596.0M** |
| layers (full / linear) | 24 (6 / 18) | 28 (28 / 0) | 24 (6 / 18) | 28 (28 / 0) |
| Q / KV heads × head dim (full attn) | 8 / 2 × 256 | 16 / 8 × 128 | 8 / 2 × 256 | 16 / 8 × 128 |
| vocabulary / native context | 248,320 / 262,144 | 151,936 / 40,960 | 248,320 / 262,144 | 151,936 / 40,960 |

![parameters per component](figures/arch_params.png)

Reading the table:
- **The "2B" is 1.88B in the language model.** The checkpoint also holds a vision encoder and one MTP
  layer. `AutoModelForCausalLM` on the text config builds neither, so they are not counted.
  Qwen3.5-0.8B's 752M and 254M embedding match the tutorial (§3.3).
- **Attention costs about the same number of parameters in both designs:** 467M (25%) for Qwen3.5-2B,
  of which 379M are Gated DeltaNet and 88M full attention, against 352M (20%) for Qwen3-1.7B. The
  hybrid design does *not* save parameters. It saves cache (§5.3).
- **The vocabulary is the big structural difference.** A 248k vocabulary puts 27% of Qwen3.5-2B (34%
  of the 0.8B) in the embedding. Qwen3.5-2B has 4 fewer layers and 151M fewer MLP parameters than
  Qwen3-1.7B, and still has 161M more parameters in total.
- Each full-attention Q projection is twice the query size (4,096 = 8 × 256 × 2) because it also
  produces the **output gate** (`attn_output_gate: true`). The DeltaNet layers have their own output
  gate, `in_proj_z`.

### 5.3 KV cache at 32k and 262k context

| model | full / linear layers | KV per token | context | KV cache (bf16) | linear-attn state | **total cache** | cache / weights |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-2B | 6 / 18 | 12 KiB | 32,768 | 0.38 GiB | 18.6 MiB | **0.39 GiB** | 0.11× |
| Qwen3.5-2B | 6 / 18 | 12 KiB | 262,144 | 3.00 GiB | 18.6 MiB | **3.02 GiB** | 0.86× |
| Qwen3.5-2B (all full attn) | 24 / 0 | 48 KiB | 32,768 | 1.50 GiB | — | **1.50 GiB** | 0.43× |
| Qwen3.5-2B (all full attn) | 24 / 0 | 48 KiB | 262,144 | 12.00 GiB | — | **12.00 GiB** | 3.42× |
| Qwen3-1.7B | 28 / 0 | 112 KiB | 32,768 | 3.50 GiB | — | **3.50 GiB** | 1.09× |
| Qwen3-1.7B | 28 / 0 | 112 KiB | 262,144 | 28.00 GiB | — | **28.00 GiB** | 8.74× |

Per sequence; weights in bf16. Qwen3.5-0.8B and Qwen3-0.6B have *exactly* the same caches as their
larger siblings (same layer counts and attention heads), so the cache is a far larger multiple of their
weights: 2.15× and 25.2× at 262k (`results/arch/arch_kv.md`). Qwen3-1.7B's native context is 40,960
tokens. Its 262k row is the memory it *would* need, the comparison the hybrid design is built for.

![KV cache vs context](figures/arch_kv_cache.png)

**Where the 9.3× comes from.** Qwen3-1.7B stores 112 KiB per token, Qwen3.5-2B 12 KiB, a ratio of 9.33.
That factors exactly into:
- **4.67× from the layer layout:** 28 full-attention layers vs. 6. The counterfactual isolates the
  hybrid part: the same model with all 24 layers full attention needs 4.0× more (12.0 vs. 3.0 GiB).
- **2× from the head configuration:** 2 KV heads × 256 = 512 values per layer for K, against
  8 × 128 = 1,024.

The 18 DeltaNet layers add a fixed 18.6 MiB, which is **0.6% of the cache at 262k**.

**What it means on real hardware** (estimates from these numbers, not measured):
- **Memory, 80 GB GPU (74.5 GiB).** Qwen3.5-2B can hold **23** sequences of 262k tokens next to its
  weights. Qwen3-1.7B can hold **2**. At 32k the counts are about 180 vs. 20.
- **Memory, our 16 GB RTX 5080.** Qwen3.5-2B fits 4 sequences of 262k. Qwen3-1.7B cannot fit even one
  (28 GiB).
- **Decode bandwidth.** Each generated token must read the weights plus the whole cache. At 262k that
  is 3.5 + 3.0 = 6.5 GiB for Qwen3.5-2B and 3.2 + 28.0 = 31.2 GiB for Qwen3-1.7B, so **4.8× less
  memory traffic per token** when decoding is bandwidth-bound.
- **Attention FLOPs** per token at context $T$ are $4 \, T \, n_q \, d_{\text{head}}$ per full layer:
  $49{,}152\,T$ for Qwen3.5-2B and $229{,}376\,T$ for Qwen3-1.7B. At 262k that is 12.9 vs. 60.1 GFLOP per
  token. The weight matmuls cost about $2N_{\text{non-emb}} \approx 2.8$ GFLOP for both models, so
  attention is 4.7× the weight cost for the hybrid and 21× for the full-attention model. A DeltaNet
  layer's per-token cost is a few multiply-adds per state element (16 × 128 × 128), about 0.03 GFLOP
  over all 18 layers, at any context.

---

## 6. Discussion

### 6.1 Which benchmarks are below or near chance for small models, and what does that imply?

**Which.** With the rule "within 2 SE of chance" (Rules, above):

| benchmark | at chance (†) | barely above | clearly above |
|---|---|---|---|
| MMLU, 0-shot letter choice | SmolLM2-135M (24.3, z = −1.7), SmolLM2-360M-Instruct (24.2, z = −2.0) | SmolLM2-360M (26.2, z = 2.9) | all five Qwen models (47.5–55.1, z ≥ 45) |
| GSM8K, 5-shot | SmolLM2-135M (2.0), SmolLM2-360M-Instruct (2.0) | SmolLM2-360M (5.0, z = 2.3) | all Qwen models (34–52) |
| ARC-Challenge | SmolLM2-135M (27.7, z = 1.0) | — | every other model (32.7–40.3, z ≥ 2.8) |
| ARC-Easy, HellaSwag | — | — | all models (43–66, z ≥ 6.5) |

The near-chance cells are all SmolLM2 models: the same benchmarks are far above chance for Qwen models
of 0.5–0.8B.

**MMLU at chance is a format failure, not proof of zero knowledge.** The per-question logs show what
the models do instead of answering (`results/bench/bench_letter_bias.md`):

| model | MMLU acc | picks A | picks B | picks C | picks D |
|---|---:|---:|---:|---:|---:|
| SmolLM2-135M | 24.3 | 53.5% | **0.8%** | 25.3% | 20.4% |
| SmolLM2-360M | 26.2 | 20.4% | 23.9% | 38.1% | 17.6% |
| SmolLM2-360M-Instruct | 24.2 | **76.2%** | 1.0% | 8.7% | 14.1% |
| Qwen2.5-0.5B | 49.5 | 26.6% | 28.7% | 22.5% | 22.1% |
| Qwen3-0.6B-Base | 52.6 | 25.6% | 31.3% | 18.9% | 24.2% |
| Qwen3.5-0.8B-Base | 55.1 | 19.3% | 30.3% | 25.6% | 24.8% |
| Qwen2.5-0.5B-Instruct | 47.5 | 35.3% | 26.6% | 23.6% | 14.6% |
| Qwen3.5-0.8B | 50.1 | 29.0% | 23.5% | 36.0% | 11.5% |
| *gold answers* | — | *22.8%* | *24.4%* | *25.4%* | *27.3%* |

The models score the tokens " A"/" B"/" C"/" D". For the SmolLM2 models the **prior over letters** is
larger than the evidence from the question; the Qwen models spread their picks close to the gold
distribution (19–31% per letter), as a model that reads the question should. Post-training skews the
letter prior in both families (Qwen3.5-0.8B: D falls from 24.8% to 11.5%), which is part of their MMLU tax. SmolLM2-360M-Instruct answers "A" three times in four;
SmolLM2-135M almost never says "B". The same models score 31.5–35.8 on the card's *cloze* MMLU,
where the answer text itself is scored (§1.5). The knowledge is partly there; the letter-mapping
skill is not.

**What it implies:**
1. **A near-chance benchmark cannot rank models or measure a change.** SmolLM2-360M vs. 135M differ by
   2.0 points on MMLU, but 3,911 of 10,908 answers (36%) change; base vs. instruct differ by 2.1
   points with 4,127 changes (38%). On ARC-Easy, an 11-point gain changes 22% of answers. At chance,
   the answers are reshuffled, not improved: the "resolved" ±2-point MMLU differences measure a shift
   in letter preference (A: 20% → 76%), not in knowledge.
2. **The standard error understates the uncertainty at chance.** $\sqrt{p(1-p)/n}$ with n = 10,908
   gives ±0.4, so z = 2.9 for SmolLM2-360M looks significant. But the answers are driven by one
   shared bias, not 10,908 independent judgments, so "statistically above chance" here means "a letter
   prior that happens to match the gold distribution slightly better".
3. **Pick benchmarks (or formats) with headroom for the models compared.** ARC-Easy, HellaSwag and bpb
   are 6–15 SE above chance for every model here and resolve differences of a few points. Letter-format
   MMLU and GSM8K work for the Qwen models but not for SmolLM2; to compare across both families, MMLU
   should be run in cloze form (as SmolLM2 reports it). Comparing SmolLM2 and Qwen on letter MMLU
   (26 vs. 50) measures the letter-mapping skill as much as knowledge.
4. **"Below chance" is a red flag for the evaluation, not for the model.** A score significantly
   *below* 25% (SmolLM2-360M-Instruct, z = −2.0) is only possible if the model is systematically
   steered away from the right letters, which here is the letter bias meeting a slightly non-uniform
   gold distribution (A is the rarest gold answer, 22.8%).
5. **Alignment tax is unmeasurable on such benchmarks.** §3 measures the SFT tax on SmolLM2-360M;
   only ARC-Easy, ARC-Challenge and HellaSwag can resolve it.

### 6.2 What did SFT and DPO change, and what didn't they change?

**SFT changed the format, not the knowledge** (§3, SmolLM2-360M, LoRA r = 16):
- *Changed.* The model now answers and stops: 77–81% of answers end their turn (base 3%), none starts
  a new `### Instruction` block (base 78%), and answers are 2.5× shorter (≈100 vs. 254 tokens). The
  held-out answer loss falls from 1.56 to 1.33 nats/token, and 70% of that fall happens in the first
  25 steps (400 examples).
- *Not changed.* Benchmark knowledge: no resolved change on ARC-Easy, ARC-Challenge, HellaSwag or
  GSM8K, with paired SEs of about 1 point (no alignment tax, and no gain). Facts: SFT answers are
  fluent and sometimes wrong where the base model was right (Paris "in Normandy", "¡Hola!" for good
  morning). The amount of data beyond 2,000 examples: 2,000 and 8,000 give the same loss to 0.0002
  nats, and 500 give the same format but overfit (best at step 100, +0.048 nats at the end).

**DPO changed the relative log-probabilities and some style, not the model's own ranking**
(§4, Qwen2.5-0.5B-Instruct):
- *Changed.* The implicit reward ranks 67–69% of held-out pairs correctly (0.5 before, by definition).
  The policy moved 2.8–8.7 nats away from the reference in log-ratio, more for a smaller β. Less
  decoration: bold 40% → 25–27%, "Certainly" 23% → 15–18%.
- *Not changed.* How often the policy itself prefers the chosen answer: 64% before, 63.5–67.5% after,
  so DPO moved both answers rather than reordering them. Reward accuracy across β (0.669 / 0.677 /
  0.685, SE 0.033, not resolved). Answer length and stop rate. Factual errors (the wrong pinyin
  survives in most runs).

**Common thread.** Both methods, as run here (a 2% LoRA adapter, 4,000 examples or 800 pairs, minutes
of training), are small perturbations. They change *how* the model answers, which a few hundred
examples can do, and leave *what it knows* (benchmarks, facts) where pretraining put it. The large
changes seen in the official instruct models (−17 points on ARC-Easy for SmolLM2-360M-Instruct, +0.04
bpb on web text) come from far larger post-training, not from these methods as such.

### 6.3 Why do hybrid-attention models exist? Answer quantitatively.

Because at long context the **KV cache, not the weights, sets the memory and the decode cost**, and
linear attention removes most of it at a parameter cost similar to the attention it replaces
(§5):

1. **Cache.** A full-attention model of the same width (Qwen3-1.7B) needs **28 GiB per 262k-token
   sequence, 8.7× its own weights**. Qwen3.5-2B needs 3.0 GiB (0.86× its weights), 9.3× less. 4.67× of
   that comes from replacing 3 of every 4 attention layers with Gated DeltaNet, whose state is a fixed
   18.6 MiB at any length. The other 2× comes from fewer, wider KV heads.
2. **Throughput.** Concurrent 262k sequences on an 80 GB GPU: 23 vs. 2. Memory traffic per decoded
   token at 262k: 6.5 vs. 31.2 GiB (4.8× less). Attention FLOPs per token at 262k: 12.9 vs. 60.1
   GFLOP.
3. **Parameters are not the reason.** The hybrid spends 467M parameters on attention (DeltaNet +
   full) against 352M for the full-attention model. The win is *O(1) state per layer* instead of
   *O(T)*.
4. **Why not 100% linear?** A fixed-size state cannot store an arbitrarily long context exactly. The 6
   full-attention layers keep exact token retrieval, at the 3.0 GiB price. 1 in 4 is Qwen's choice of
   the trade-off (`full_attention_interval: 4`). This report does not measure the quality side of the
   trade-off.

At short context the advantage is small in absolute terms: at 4k tokens Qwen3-1.7B's cache is
0.44 GiB, only 14% of its weights. Hybrids exist for the 32k–262k regime that agents, long documents
and long chains of thought need.

---

## 7. Conclusion and limitations

**Conclusions.**
1. **bpb and benchmarks measure different things.** SmolLM2-360M has the best FineWeb bpb (0.928) and
   the best HellaSwag, but is at chance on MMLU and solves 5% of GSM8K, where the Qwen models reach
   47.5–55.1 and 34–52%. bpb tracks how close the training data is to web text; knowledge and math
   track the data mix; neither tracks size or release date.
2. **Letter-format MMLU and GSM8K are at chance for the SmolLM2 models** (≤ 0.36B) and measure letter
   preference (76% "A" for SmolLM2-360M-Instruct), not knowledge; the same benchmarks are 24–30 points
   above chance for the 0.5–0.8B Qwen models. Near-chance benchmarks cannot rank models or show a tax.
3. **The official instruct models pay an alignment tax** on 0-shot knowledge benchmarks (SmolLM2-360M:
   −17 on ARC-Easy; Qwen3.5-0.8B: −5.0 on MMLU; Qwen2.5-0.5B: −2.1 on MMLU), while our small LoRA SFT
   pays none.
4. **Settings decide the comparison with model cards.** Same setting: within 2.4 points of the card.
   Different setting (cloze vs. letter MMLU, chat vs. plain GSM8K): 7–16 points apart. Our scorer
   reproduces lm_eval exactly (0 of 300 answers differ), but the choice of length normalization alone
   flips 25–30% of the answers.
5. **LoRA SFT learns the format from a few hundred examples and costs nothing on the benchmarks**;
   with a fixed budget, 500 examples overfit and 2,000 = 8,000.
6. **DPO's reward accuracy (≈0.68) barely depends on β; β controls how far the policy moves** (8.7 →
   2.8 nats). The implicit reward is not the policy's own ranking (64% → ≤ 67.5%).
7. **Hybrid attention exists for the KV cache**: Qwen3.5-2B needs 9.3× less cache than Qwen3-1.7B
   (3.0 vs. 28 GiB at 262k), at no saving in parameters.

**Limitations.**
- **IFEval only for two chat models**, not for Qwen3.5-0.8B, and no thinking-mode run (§1.5).
- **Subsets.** 300 questions per task (SE ≈ 2.8 points), 100 for GSM8K (SE ≈ 5): only differences of
  ~6 (unpaired) or ~2–3 points (paired) can be resolved. MMLU's SE treats 10,908 answers as independent,
  which overstates the precision when a shared letter bias drives them (§6.1).
- **No chat template on knowledge and math tasks**, also for the instruct models. This is lm_eval's
  default and the setting of the SmolLM2 card, but not of Qwen's instruct numbers (§1.5).
- **Two seeds** per training setting; the seed spread is an estimate from two values. The generation
  statistics use one seed and 100 prompts.
- **Small post-training.** LoRA r = 16 for 250 (SFT) or 100 (DPO) steps. The "no alignment tax" result
  is for this scale; full fine-tuning or longer training could behave differently (the official
  SmolLM2-360M-Instruct does pay a tax).
- **The DPO tax was not measured** (the DPO study reports reward accuracy, margin and samples only), and the
  DPO samples were judged by simple statistics, not by a reward model or human raters.
- **§5 is computed from configs**, not measured on hardware; the quality cost of linear attention
  is not measured.

---

## 8. Reproduce

The whole pipeline is [`run_pipeline.sh`](run_pipeline.sh). Every step skips the runs that are already done.

```bash
conda activate test
cd DeepDataMiningLearning/llm
pip install peft
bash docs/lm_from_scratch_part3/run_pipeline.sh
```

Analysis (tables print to stdout and are written to `results/`, figures to `figures/`):

```bash
D=docs/lm_from_scratch_part3; S=outputs/nanolm/sweeps
# §1: score table + figure, paired model comparisons, MMLU answer-letter distribution
python -m nanolm.bench_table outputs/nanolm/benchmarks/small_models --bpb $S/llm_eval_bpb \
    --models SmolLM2-135M SmolLM2-360M Qwen2.5-0.5B Qwen3-0.6B-Base Qwen3.5-0.8B-Base \
             SmolLM2-360M-Instruct Qwen2.5-0.5B-Instruct Qwen3.5-0.8B \
    --pairs SmolLM2-135M:SmolLM2-360M SmolLM2-360M:SmolLM2-360M-Instruct \
            Qwen2.5-0.5B:Qwen2.5-0.5B-Instruct Qwen3.5-0.8B-Base:Qwen3.5-0.8B \
    --letter-bias SmolLM2-135M SmolLM2-360M SmolLM2-360M-Instruct \
    --figdir $D/figures --outdir $D/results/bench
python -m nanolm.analyze $S/llm_eval_bpb --metric val_bpb --out $D/results/bpb
# §2: question-by-question comparison with lm_eval
python -m nanolm.crosscheck_compare outputs/nanolm/crosscheck/SmolLM2-360M outputs/nanolm/crosscheck/Qwen2.5-0.5B \
    --out $D/results/crosscheck/crosscheck.md
# §3: SFT table + curves, alignment tax, generation statistics
python -m nanolm.ft_study $S/llm_sft_size --kind sft --order n500 n2000 n8000 --ref n2000 \
    --figdir $D/figures --outdir $D/results/sft --prefix sft_size
python -m nanolm.analyze $S/llm_sft_size --metric after_val_response_nll --baseline n2000 --out $D/results/sft
python -m nanolm.bench_table outputs/nanolm/benchmarks/small_models --models SmolLM2-360M \
    --figdir $D/figures --outdir $D/results/bench --prefix sft
python -m nanolm.gen_stats --base HuggingFaceTB/SmolLM2-360M --prompts alpaca \
    --runs $S/llm_sft_size/*_s1337 --out $D/results/sft/sft_gen
# §4: DPO table + curves, generation statistics
python -m nanolm.ft_study $S/llm_dpo_beta --kind dpo --order beta0.05 beta0.1 beta0.5 --ref beta0.1 \
    --figdir $D/figures --outdir $D/results/dpo --prefix dpo_beta
python -m nanolm.analyze $S/llm_dpo_beta --metric after_val_reward_acc --baseline beta0.1 --out $D/results/dpo
python -m nanolm.gen_stats --base Qwen/Qwen2.5-0.5B-Instruct --prompts ultrafeedback \
    --runs $S/llm_dpo_beta/*_s1337 --out $D/results/dpo/dpo_gen
# §5
python -m nanolm.arch_report Qwen/Qwen3.5-2B Qwen/Qwen3-1.7B Qwen/Qwen3.5-0.8B Qwen/Qwen3-0.6B --all-full \
    --figdir $D/figures --outdir $D/results/arch
```

Wall-clock on the RTX 5080: bpb 1 min; benchmarks about 1.5 h (14 jobs); SFT sweep 12 min (6 × 2 min);
DPO sweep 9 min (6 × 1.5 min); alignment tax about 35 min (12 jobs); generation statistics about 10 min.
