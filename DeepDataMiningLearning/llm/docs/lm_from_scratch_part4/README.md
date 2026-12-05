# Parameter Golf on a Laptop: Ablation, Leave-One-Out and Bytes

## Goal

This study runs an architecture-research loop under a fixed budget. The challenge (HW 4 of the
tutorial, Parts 4–5): reach the lowest validation bits-per-byte (bpb) with a model whose compressed
artifact is at most **6.5 MB**, trained on no more than the `laptop/L5_golf_mini.yaml` budget
(41M tokens), evaluated on the first 2,097,152 validation tokens. Sliding-window evaluation is
allowed; training on validation data is not.

The study has four parts:
1. reproduce the L5 baseline with 3 seeds;
2. switch on each technique **alone** (3 seeds each), including two ideas that are not in the
   tutorial, implemented as new config keys: **multi-token prediction (MTP)** and a **Canon layer**;
3. combine the techniques that helped into a final stack and run a **leave-one-out** ablation of it,
   to test whether the effects add up;
4. measure the artifact size as a quantization-bits × compressor table, with the bpb cost of each.

**Leaderboard row**

| final bpb (mean ± std, 3 seeds) | artifact (MB) | config |
|---|---|---|
| **1.5453 ± 0.0033** (int6 + lzma round trip, sliding stride 64) | **5.96** (max of 3 seeds; 5,958,554 bytes incl. 26 kB code) | [`nanolm/configs/part4/G1_final_stack.yaml`](../../nanolm/configs/part4/G1_final_stack.yaml) |

The baseline, measured the same way, scores about 1.5886 (stride 64: 1.5885 ± 0.0026, plus its int8 round-trip cost of +0.0001). The final
stack is 0.043 bpb better, with the same 41M training tokens and a smaller artifact.

---

## Setup / Prerequisites

### Environment

| Item | Value |
|---|---|
| Base commit | `0e93a19` (branch `lm-from-scratch-part4`); every run records `dirty: true` because the new code below was not yet committed |
| Conda environment | `test` (+ `pytest`; `reportlab` only for the PDF) |
| Python / PyTorch | 3.12.15 / 2.14.1+cu130 |
| GPU | NVIDIA GeForce RTX 5080 (16 GB), CUDA, bfloat16, uncompiled (`train.compile: false`, as in L5). `compile=yes` in the `device` string only means compilation is supported. |
| Runs | 66 training runs (42 single-technique + 24 leave-one-out) + 6 `nanolm.compress` evaluations; never two at a time |
| GPU time | 2.30 h of training (sum of `train_time_sec`); about 2.9 h wall-clock with evaluation and compression |
| Machine note | The NVIDIA driver was upgraded without a reboot, so NVML failed. All runs used `PYTORCH_ALLOC_CONF=expandable_segments:False`, which changes only how PyTorch allocates GPU memory, not the numbers. |

### Data, model and budget

| Item | Value |
|---|---|
| Data | FineWeb 10B, SentencePiece BPE with 1,024 tokens (`fineweb10B_sp1024`), 2.405 bytes/token on validation |
| Training budget | L5: 2,500 steps × 16,384 tokens = **40.96M tokens** in every run (checked in every `metrics.json`) |
| Evaluation | first 2,097,152 validation tokens (5.04 MB of text), context 512 |
| Baseline (L5) | 6 layers × 384, 6.60M parameters (6.21M non-embedding), Muon + WSD, int8 + lzma export (6.09 MB) |
| Final stack | 8 layers × 384, 8.68M parameters (8.29M non-embedding), int6 + lzma export (5.93 MB) |
| FLOPs (≈ 6ND, non-embedding) | baseline 1.5e15; final stack 2.0e15 (≈ 2.4e15 counting the 2 recurrent layer passes in the last 65% of training) |
| Training time per run | baseline 1.5 min, final stack 2.8 min |

### Rules applied to every comparison (fixed before running)

- **Seeds** 1337, 42 and 7 for every configuration; baseline and variant share seeds, so differences
  are **paired** (the data order is fixed by the data, not the seed).
- **Ablation metric:** `val_bpb` (non-overlapping windows, before quantization). **Final metric:**
  `quant_val_bpb`, i.e. bpb after the int-N + lzma round trip with sliding-window stride 64.
- **Noise floor:** median within-configuration seed std (0.0024 in the single-technique sweep, 0.0022
  in the leave-one-out sweep).
- A difference is **resolved** only if it has the same sign on all 3 seeds **and** |mean| > 2× the
  noise floor. The paired t-test p-value (2 degrees of freedom) is reported, but it does not decide.
  Same sign on all seeds but smaller than 2× noise is called "consistent, not resolved".
- Before calling anything negative, the §5.2 checks: the parameter count changed when it should,
  the log shows the switch taking effect, and every run saw the same tokens.

### Code added to the repository

| File | Purpose | Section |
|---|---|---|
| `nanolm/models/gpt.py`, `nanolm/config.py` | **new keys** `model.mtp_heads`, `model.mtp_weight` (multi-token prediction) and `model.canon_kernel` (Canon layer) | §2.2 |
| `nanolm/train.py` | adds the weighted MTP loss to the training loss; drops the MTP heads before the final evaluation and export | §2.2 |
| `nanolm/tests/test_nanolm.py` | `canon`, `canon_golf`, `mtp` added to `test_causality`; 3 new MTP tests (causal in training mode, head k scored against token t+1+k, heads dropped before eval/export without changing the next-token logits). **44 passed** (38 before). | §2.2 |
| `nanolm/configs/sweeps/laptop_golf_single.yaml` | baseline, fp32 control and 12 single-technique variants × 3 seeds (42 runs) | §1, §2 |
| `nanolm/configs/part4/G1_final_stack.yaml` | the final stack | §3 |
| `nanolm/configs/sweeps/laptop_golf_loo.yaml` | the stack, and the stack minus each of its 7 techniques × 3 seeds (24 runs) | §3 |
| `nanolm/golf_study.py` | leave-one-out vs. single-effect (additivity) table and figure, stride table and figure, bits × compressor table and MB-vs-bpb figure | §2.3, §3, §4 |
| `docs/lm_from_scratch_part4/` | this document, `figures/`, `results/`, `run_pipeline.sh`, `HW4_Report.pdf` | All |

All commands run from `DeepDataMiningLearning/llm` with `conda activate test`. Runs are written to
`outputs/nanolm/sweeps/laptop_golf_{single,loo}/<run>_s<seed>/` (not tracked by git).

---

## 1. Baseline

### 1.1 Question and hypothesis

Does `L5_golf_mini` reproduce the tutorial's reference (1.6338 bpb, fp32, 2 seeds) in bf16, and how
large is the seed noise? **Hypothesis:** bf16 matches fp32 to within the noise.

### 1.2 Results

| run | val bpb (mean ± std) | per seed (1337 / 42 / 7) | train time |
|---|---:|---|---:|
| **L5 baseline, bf16** | **1.6351 ± 0.0026** | 1.6380 / 1.6342 / 1.6329 | 1.5 min |
| L5 baseline, fp32 control | 1.6367 ± 0.0032 | 1.6403 / 1.6353 / 1.6344 | 2.3 min |
| tutorial reference (fp32, 2 seeds) | 1.6338 | | |

- **The baseline reproduces:** it is 0.0013 above the tutorial's number, about half a seed std.
- **bf16 vs. fp32:** fp32 is +0.0016 worse (same sign on all seeds, p = 0.045), below 2× noise, so not
  resolved. bf16 is 1.5× faster, so every other run uses bf16.
- **Noise floor = 0.0024 bpb**, larger than the tutorial's 0.0018. The resolution threshold is
  therefore |Δ| > 0.0048.
- The int8 + lzma artifact is 6.09 MB, with a round-trip cost of +0.0001 bpb.

---

## 2. Single-technique ablation

### 2.1 Question and hypothesis

Which techniques help on their own at the laptop budget (41M tokens)? **Hypotheses:**
1. Sliding-window evaluation is the largest single lever (−0.03 at lab scale, tutorial §4.6).
2. The tutorial's laptop wins (LeakyReLU², depth recurrence, value residual) reproduce with 3 seeds.
3. Lab-scale optimizer tricks (Muon momentum 0.97, EMA) need a longer run and do not help here.
4. int6 saves enough bytes for 2 more layers, and the larger model wins despite the coarser weights.
5. MTP and Canon (new) help a little, at no artifact cost.

### 2.2 The two new ideas (not in the tutorial)

**Multi-token prediction** (`model.mtp_heads`, `model.mtp_weight`), after DeepSeek-V3. Each extra
head k takes the last hidden state at position t, applies a small residual MLP
(h + W₂·relu(W₁·rms(h))², 0.3M parameters) and the shared tied unembedding, and is trained to predict
token t+1+k. The loss is `CE(next token) + mtp_weight · mean_k CE(head k)`. The heads only shape the
training signal: `GPT.drop_mtp()` removes them before the final evaluation and export, so they cost
**0 artifact bytes** and do not change how the model is evaluated. DeepSeek-V3 uses a full transformer
block per head; a 1× MLP keeps it cheap at this size.

**Canon layer** (`model.canon_kernel`), after Allen-Zhu's "Physics of Language Models, Part 4.1". A
causal depthwise 1-D convolution over the last k tokens, applied to each block's attention input:
h_t ← h_t + Σ_{j<k} w_j ⊙ h_{t−j}. It gives every layer a cheap learnable look-back, so attention
heads need not spend capacity on local n-gram mixing. It is zero-initialized (each block starts as
without it) and costs D·k = 1,536 parameters per block (9k at 6 layers). Causality comes from padding
only the past; `test_causality` checks it.

**Tests.** Both keys are in `GOLF_FEATURES`, so `test_causality` checks that changing token t+1
leaves logits at ≤ t unchanged, with each feature alone and with all golf features on. Three new
MTP tests check that the MTP logits are causal in training mode, that head k is scored against token
t+1+k, and that dropping the heads leaves the next-token logits unchanged and removes them from the
checkpoint and the artifact.

### 2.3 Results

Sweep `laptop_golf_single.yaml`; `python -m nanolm.paired_diffs` (table:
[`results/laptop_golf_single/golf_single_diffs.md`](results/laptop_golf_single/golf_single_diffs.md)).

| technique | config change | val bpb | Δ vs. baseline | per seed | paired p | verdict |
|---|---|---:|---:|---|---:|---|
| baseline | — | 1.6351 ± 0.0026 | — | | | |
| 8 layers + int6 | `n_layers: 8`, `quant_bits: 6` | 1.6239 ± 0.0031 | **−0.0112** | −0.0120 / −0.0139 / −0.0076 | 0.027 | **resolved, helps** |
| XSA, last 3 layers | `xsa_last_n: 3` | 1.6278 ± 0.0005 | **−0.0073** | −0.0097 / −0.0068 / −0.0055 | 0.028 | **resolved, helps** |
| LeakyReLU² | `mlp: leaky_relu2` | 1.6296 ± 0.0022 | **−0.0055** | −0.0063 / −0.0045 / −0.0057 | 0.009 | **resolved, helps** |
| value residual | `value_residual: true` | 1.6306 ± 0.0019 | −0.0045 | −0.0060 / −0.0030 / −0.0045 | 0.035 | consistent, < 2× noise |
| Canon k = 4 (**new**) | `canon_kernel: 4` | 1.6309 ± 0.0031 | −0.0042 | −0.0035 / −0.0054 / −0.0036 | 0.022 | consistent, < 2× noise |
| depth recurrence | `recur_layers: [2, 3]` from 35% | 1.6310 ± 0.0013 | −0.0041 | −0.0055 / −0.0043 / −0.0024 | 0.047 | consistent, < 2× noise |
| MTP, w = 0.1 (**new**) | `mtp_heads: 1, mtp_weight: 0.1` | 1.6311 ± 0.0019 | −0.0040 | −0.0078 / −0.0010 / −0.0032 | 0.19 | consistent, < 2× noise |
| MTP, w = 0.3 (**new**) | `mtp_heads: 1, mtp_weight: 0.3` | 1.6327 ± 0.0011 | −0.0023 | −0.0049 / −0.0027 / +0.0006 | 0.28 | no effect |
| MLP 3× | `mlp_mult: 3` | 1.6371 ± 0.0047 | +0.0020 | +0.0009 / −0.0025 / +0.0076 | 0.57 | no effect; 7.6 MB, over budget |
| EMA 0.997 | `ema_decay: 0.997` | 1.6384 ± 0.0025 | +0.0033 | +0.0031 / +0.0035 / +0.0033 | 0.001 | consistent (hurts), < 2× noise |
| Muon momentum 0.97 | `muon_momentum: 0.97` | 1.6411 ± 0.0028 | **+0.0060** | +0.0061 / +0.0065 / +0.0055 | 0.002 | **resolved, hurts** |
| QK-gain 4.0 | `qk_gain_init: 4.0` | 1.6415 ± 0.0022 | **+0.0064** | +0.0030 / +0.0097 / +0.0065 | 0.079 | **resolved, hurts** |

Per-seed order is 1337 / 42 / 7.

![single-technique ablation](figures/golf_single_bars.png)

![single-technique learning curves](figures/golf_single_curves.png)

**Sliding-window evaluation** (evaluation only: the same baseline weights, `nanolm.compress`;
[`results/golf/stride.md`](results/golf/stride.md)):

| stride | baseline val bpb | Δ | final stack val bpb | Δ | eval time (stack) |
|---|---:|---:|---:|---:|---:|
| 0 (non-overlapping, = 512) | 1.6351 ± 0.0026 | — | 1.5923 ± 0.0027 | — | 3.3 s |
| 256 | 1.5950 | −0.0401 | 1.5513 | −0.0411 | 6.0 s |
| 128 | 1.5901 | −0.0450 | 1.5461 | −0.0463 | 11.9 s |
| 64 | **1.5885** | **−0.0465** | **1.5443** | **−0.0480** | 23.7 s |

![bpb vs. stride](figures/golf_stride.png)

### 2.4 Analysis

- **Sliding-window evaluation is the largest lever (hypothesis 1 confirmed):** −0.047 at stride 64,
  more than all trained techniques combined (§3), at zero training cost. Each token is scored with
  ≥ 448 tokens of context instead of 0–511 (256 on average). Stride 256 already gets 86% of the
  gain at a quarter of the evaluation cost. The gain is the same for the final stack (−0.048).
- **The tutorial's laptop results reproduce in sign and size (hypothesis 2):** LeakyReLU² −0.0055
  (tutorial −0.0053), depth recurrence −0.0041 (−0.0053), value residual −0.0045 (−0.0033). Only
  LeakyReLU² clears 2× our noise floor; the other two are consistent on all seeds but not resolved.
- **int6 pays for depth (hypothesis 4 confirmed):** 8 layers at int6 (5.85 MB) beat 6 layers at
  int8 (6.09 MB) by 0.011, the largest trained effect. The int6 round trip costs only +0.001.
- **XSA**, never tested alone on the laptop before, is the second-largest effect (−0.0073) and has
  the smallest seed spread of any run (0.0005).
- **New ideas:** both are consistent on all 3 seeds and below 2× noise (Canon −0.0042, MTP w = 0.1
  −0.0040). A larger MTP weight (0.3) is worse than 0.1, which fits the auxiliary loss competing
  with the next-token loss at a small budget. Both were included in the stack so that the
  leave-one-out could test them in context.
- **Three techniques hurt.** Muon momentum 0.97 (+0.0060) and QK-gain 4.0 (+0.0064) are resolved;
  EMA (+0.0033) is consistent on all seeds. These are lab-scale tricks (7B tokens). Higher momentum
  averages gradients over more steps, which plausibly slows a 2,500-step run. EMA averages in weights
  from before the WSD decay, which plausibly already does the averaging job. Neither explanation was tested.
- **MLP 3× does nothing and does not fit** (7.6 MB at int8), matching the tutorial's laptop result.

**Bug or negative result?** (§5.2) Every run saw 40.96M tokens and was evaluated on the same
2,097,152 tokens. The parameter count changed where it should: Canon +9k, MLP 3× +1.8M, 8 layers
+2.1M; MTP trains 6.90M parameters and exports 6.60M ("MTP heads dropped"). The logs show
`depth recurrence ON -> layer schedule [0, 1, 2, 3, 2, 3, 4, 5]` at step 875,
`MTP ON: 1 head(s), weight 0.1`, and `[export] int6+lzma: 5.848 MB`. XSA, value residual, QK-gain,
momentum and EMA change no parameter count; their per-seed differences have one sign on all 3
seeds, which a switch that never ran would not produce. The harmful results are therefore genuine
negative results at this scale, not bugs.

---

## 3. Final stack and leave-one-out

### 3.1 Question and hypothesis

The final stack ([`G1_final_stack.yaml`](../../nanolm/configs/part4/G1_final_stack.yaml)) is L5
plus every technique that was negative on all 3 seeds in §2: 8 layers + int6, XSA (last 3 layers),
LeakyReLU², value residual, Canon k = 4, depth recurrence on layers [3, 4] (the middle of 8 layers)
from 35% of training, MTP w = 0.1, and sliding stride 64. Removing a technique from the stack, one at
a time, gives its effect *in context*: Δ_LOO(i) = bpb(stack) − bpb(stack − i).

**Question:** do the effects add up? **Hypothesis**, from the tutorial (§4.8: verified stack −0.033
vs. Σ parts −0.014): they are **super-additive**.

### 3.2 Results

Sweep `laptop_golf_loo.yaml`; `python -m nanolm.golf_study` (tables:
[`results/golf/loo_additivity.md`](results/golf/loo_additivity.md),
[`results/laptop_golf_loo/golf_loo_diffs.md`](results/laptop_golf_loo/golf_loo_diffs.md)).

| run | val bpb | final metric (quant + stride 64) | artifact |
|---|---:|---:|---:|
| **stack** | **1.5923 ± 0.0027** | **1.5453 ± 0.0033** | 5.95 MB |
| stack − 8 layers + int6 (6 layers, int8, recurrence on [2, 3]) | 1.6096 ± 0.0027 | 1.5615 ± 0.0027 | 6.15 MB |
| stack − value residual | 1.6014 ± 0.0007 | 1.5563 ± 0.0011 | 5.94 MB |
| stack − LeakyReLU² | 1.5988 ± 0.0023 | 1.5510 ± 0.0029 | 5.94 MB |
| stack − depth recurrence | 1.5952 ± 0.0030 | 1.5483 ± 0.0034 | 5.95 MB |
| stack − XSA | 1.5953 ± 0.0008 | 1.5476 ± 0.0011 | 5.95 MB |
| stack − MTP | 1.5933 ± 0.0015 | 1.5459 ± 0.0017 | 5.94 MB |
| stack − Canon | 1.5918 ± 0.0014 | 1.5447 ± 0.0013 | 5.93 MB |

**Additivity table** (effect = bpb with the technique − bpb without it; negative = helps; seeds
1337 / 42 / 7):

| technique | alone (Δ val bpb) | verdict | in the stack (Δ val bpb) | per seed | p | verdict | in stack / alone |
|---|---:|---|---:|---|---:|---|---:|
| 8 layers + int6 | −0.0112 | helps | **−0.0173** | −0.0155 / −0.0185 / −0.0179 | 0.003 | **helps** | **1.55** |
| value residual | −0.0045 | consistent | **−0.0090** | −0.0067 / −0.0075 / −0.0128 | 0.042 | **helps** | **2.02** |
| LeakyReLU² | −0.0055 | helps | **−0.0065** | −0.0056 / −0.0067 / −0.0070 | 0.004 | **helps** | 1.18 |
| depth recurrence | −0.0041 | consistent | −0.0028 | −0.0032 / −0.0028 / −0.0025 | 0.005 | consistent | 0.70 |
| XSA | −0.0073 | helps | −0.0029 | −0.0018 / −0.0004 / −0.0066 | 0.26 | consistent | 0.40 |
| MTP w = 0.1 (new) | −0.0040 | consistent | −0.0009 | +0.0023 / −0.0001 / −0.0049 | 0.71 | no effect | 0.23 |
| Canon k = 4 (new) | −0.0042 | consistent | +0.0005 | +0.0036 / +0.0010 / −0.0031 | 0.81 | no effect | −0.13 |
| **Σ of effects** | **−0.0406** | | **−0.0389** | | | | |
| **measured total, stack − baseline** | | | **−0.0427 ± 0.0021** | −0.0442 / −0.0403 / −0.0437 | 0.0008 | | **1.05 × Σ alone** |

On the final metric (int6 round trip + stride 64) the picture is the same: value residual −0.0110
(2.5× its single effect), 8 layers + int6 −0.0161, LeakyReLU² −0.0057, depth recurrence −0.0029,
XSA −0.0023 (mixed signs), MTP −0.0005 and Canon +0.0006 (both mixed).

![leave-one-out vs. single effect](figures/golf_loo_vs_single.png)

![leave-one-out learning curves](figures/golf_loo_curves.png)

### 3.3 Analysis

- **In total, the effects add up almost exactly; individually, they do not.** The stack beats the
  baseline by 0.0427, 1.05× the sum of the single effects (−0.0406). The tutorial's strong
  super-additivity (−0.033 vs. −0.014, ×2.4) does **not** reproduce in aggregate. Behind the
  near-perfect total, the techniques trade places:
  - **Super-additive:** value residual (×2.0) and 8 layers + int6 (×1.55). Value residual was
    designed for deep networks: it lets every layer reuse the first layer's values. The stack has 10
    effective layers (8 + 2 recurrent) instead of 6, so it plausibly gains more there. This
    interaction is a hypothesis; the run that would test it (value residual on the 8-layer model
    alone) was not made.
  - **Sub-additive (redundant):** XSA (×0.40), depth recurrence (×0.70), MTP (×0.23) and Canon (≈ 0).
    XSA and value residual both act on the attention values (XSA removes each token's own value
    from its attention output; value residual mixes in the first layer's values), which is a
    plausible reason for their overlap.
  - The leave-one-out effects sum to −0.0389, less than the measured total (−0.0427). This is what
    partial redundancy predicts: when one technique is removed, the others compensate for part of
    it, so each one looks smaller in context.
- **Both new ideas vanish in the stack.** MTP and Canon each helped consistently alone (−0.004) but
  have mixed signs and |Δ| < 0.001 inside the stack.
  - **Bug check:** the stack logs show `MTP ON` and the heads being dropped (8.98M trained → 8.68M
    exported); Canon's 12.3k parameters (8 × 384 × 4) are the parameter difference between `stack`
    and `no_canon`. The causality and MTP target tests pass.
  - **Verdict:** a genuine negative result at this scale. Their small single gains are absorbed by
    the other changes. A plausible reason for Canon is that its local mixing is redundant with a
    deeper model and XSA. MTP's reported gains come from much larger models and budgets.
- **Should anything be dropped?** The rule fixed in advance was to drop a technique only if it
  *hurts* inside the stack (resolved, positive Δ). None does, so the final configuration is G1
  unchanged, and no extra re-run was needed. `stack − Canon` (1.5447 ± 0.0013) and `stack − MTP`
  (1.5459 ± 0.0017) are indistinguishable from the stack. A simpler model without both is
  therefore just as good. I did not switch the leaderboard entry to one of them, because choosing
  the best of 8 configurations after seeing their validation scores would be a selection on the
  test metric.

---

## 4. Bytes: quantization bits × compressor

### 4.1 Question and hypothesis

How small can the final model be stored, and what does each bit width cost? **Hypothesis:** int6 is
nearly free (the tutorial's int6 cost was ~0.001), int4 is too expensive, and lzma beats zlib.

### 4.2 Results

`python -m nanolm.compress <stack run> --bits 8 6 5 4 --compressors zlib lzma --strides 0 256 128 64
--eval-tokens 2097152` on the 3 final seeds ([`results/golf/bytes.md`](results/golf/bytes.md)). The
round-trip bpb uses non-overlapping windows, so the cost is that of quantization alone. The artifact
adds 26.1 kB of code.

| bits | compressor | model MB (mean) | artifact MB (max of 3 seeds) | bits / param | round-trip bpb | quantization cost | fits 6.5 MB |
|---:|---|---:|---:|---:|---:|---:|:---:|
| 8 | zlib | 8.044 | 8.072 | 7.41 | 1.5924 ± 0.0027 | +0.0001 | no |
| 8 | lzma | 8.059 | 8.086 | 7.42 | 1.5924 ± 0.0027 | +0.0001 | no |
| 6 | zlib | 6.102 | 6.129 | 5.62 | 1.5934 ± 0.0028 | +0.0010 | yes |
| **6** | **lzma** | **5.926** | **5.959** | **5.46** | **1.5934 ± 0.0028** | **+0.0010** | **yes (chosen)** |
| 5 | zlib | 5.388 | 5.415 | 4.96 | 1.5970 ± 0.0027 | +0.0047 | yes |
| 5 | lzma | 4.955 | 5.008 | 4.57 | 1.5970 ± 0.0027 | +0.0047 | yes |
| 4 | zlib | 4.284 | 4.312 | 3.95 | 1.6123 ± 0.0026 | +0.0199 | yes |
| 4 | lzma | 3.996 | 4.034 | 3.68 | 1.6123 ± 0.0026 | +0.0199 | yes |

The quantization cost has a seed std of ≤ 0.0004 at every bit width, so all costs are well measured.
For reference, the baseline at int8 + lzma: 6.091 MB, cost +0.0001.

![MB vs. bpb](figures/golf_bytes.png)

### 4.3 Analysis

- **int8 does not fit the 8-layer model** (8.09 MB). int6 + lzma is the smallest bit width with a
  negligible cost (+0.0010, half the noise floor) and leaves 0.54 MB of the budget unused.
- **Below 6 bits, the cost grows about 4–5× per bit removed:** 0.0001 → 0.0010 → 0.0047 → 0.0199 for
  8 → 6 → 5 → 4 bits. int5 saves another 0.97 MB for +0.0037 more, which is about the size of one
  of the smaller techniques. That 1.5 MB of headroom (at int5) could pay for a wider or deeper model,
  as int6 did for 8 layers. That is the next experiment I would run.
- **lzma beats zlib by 3–8% at ≤ 6 bits, but not at 8 bits** (8.059 vs. 8.044 MB, 0.2% larger). With 6 or fewer
  bits per stored byte, the unused high bits are redundancy that lzma's larger window and better
  entropy model remove; full 8-bit values are close to incompressible for both. This explanation is a hypothesis; the byte statistics were not measured.
- The sliding window, not the bit width, dominates the final number: stride 64 is worth −0.048 and
  int6 costs +0.001.

---

## 5. What we learned that we did not expect

The two ideas I added myself both looked like small, reliable wins on their own, negative on every
seed, and both disappeared completely once combined with the other techniques. Meanwhile value
residual, which was not even resolved alone, became the second-most valuable part of the stack,
doubling its effect. Most surprising of all, these reshufflings cancelled out. The sum of the single
effects (−0.041) predicted the stack's total (−0.043) almost exactly, even though it got almost
every individual term wrong. The tutorial's ×2.4 super-additivity did not appear at all in
aggregate. So the total of an ablation table is a much better predictor than its parts, and only a
leave-one-out shows which parts actually carry the stack. I also did not expect the cheapest change
of all, scoring each token with more context at evaluation time, to be worth more (−0.047) than all
seven trained techniques combined (−0.043). Nor did I expect zlib to beat lzma, if only slightly, on 8-bit weights.

---

## 6. Conclusion and limitations

**Conclusion.** Under the laptop budget (41M tokens, ≤ 6.5 MB), the final stack reaches
**1.5453 ± 0.0033 bpb** with a **5.96 MB** artifact, against 1.5886 for the baseline evaluated the
same way (≈ −0.043) and 1.6351 for the baseline's plain metric (−0.090). The gain splits into two
roughly equal halves:
- **Evaluation:** sliding stride 64, −0.047.
- **Training:** trained changes, −0.043. Most of it comes from three techniques that hold up inside
  the stack: spending int6's saved bytes on 8 layers, value residual and LeakyReLU².

Of the 12 single techniques, 3 resolved helps, 2 resolved hurts, and the rest were within 2× noise.
Both new ideas (MTP and Canon) gave small consistent gains alone and nothing inside the stack.

**Limitations.**
- **Three seeds** per configuration; most single effects (0.004) are below 2× the noise floor
  (0.0048). Five seeds would resolve several of them.
- **One budget.** All effects are measured at 41M tokens. Techniques built for long runs (EMA, Muon
  momentum, MTP) may behave differently at the competition's 7B tokens.
- **Interactions are inferred, not isolated.** The super-additivity of value residual with depth is
  a hypothesis; a 2 × 2 run (value residual × 6/8 layers) would test it.
- **No hyperparameter search inside the stack.** Each technique kept its single-run setting (e.g.
  recurrence on [3, 4] from 35%, MTP weight 0.1). Settings tuned for the stack could change the
  leave-one-out numbers.
- **The first 2.1M validation tokens only** (the challenge's evaluation set). Absolute numbers are
  not comparable with the 16 MB / full-validation competition leaderboard.
- **Unused bytes.** The final artifact leaves 0.54 MB of the 6.5 MB unused.

---

## 7. Reproduce

The whole pipeline is [`run_pipeline.sh`](run_pipeline.sh) (tests → 2 sweeps → compression →
analysis). Every sweep skips runs that are already done.

```bash
conda activate test
cd DeepDataMiningLearning/llm
bash docs/lm_from_scratch_part4/run_pipeline.sh
```

The individual steps:

```bash
D=docs/lm_from_scratch_part4; S=outputs/nanolm/sweeps
python -m pytest -q nanolm/tests                                             # 44 passed
python -m nanolm.sweep --sweep nanolm/configs/sweeps/laptop_golf_single.yaml   # §1-2: 42 runs, ~80 min
python -m nanolm.sweep --sweep nanolm/configs/sweeps/laptop_golf_loo.yaml      # §3: 24 runs, ~85 min
for s in 1337 42 7; do                                                         # §2.3 stride, §4 bytes
  python -m nanolm.compress $S/laptop_golf_single/baseline_s$s --bits 8 --compressors lzma \
      --strides 0 256 128 64 --eval-tokens 2097152
  python -m nanolm.compress $S/laptop_golf_loo/stack_s$s --bits 8 6 5 4 --compressors zlib lzma \
      --strides 0 256 128 64 --eval-tokens 2097152
done
python -m nanolm.analyze $S/laptop_golf_single --baseline baseline --metric val_bpb --out $D/results/laptop_golf_single
python -m nanolm.analyze $S/laptop_golf_loo --baseline stack --metric quant_val_bpb --out $D/results/laptop_golf_loo/quant_val_bpb
python -m nanolm.golf_study --single $S/laptop_golf_single --loo $S/laptop_golf_loo \
    --map deeper8_int6:no_deeper8_int6 xsa3:no_xsa leaky_relu2:no_leaky_relu2 value_residual:no_value_residual \
          canon4:no_canon depth_recur:no_depth_recur mtp1_w01:no_mtp \
    --figdir $D/figures --outdir $D/results/golf
```

`run_pipeline.sh` also runs `nanolm.paired_diffs` for the per-seed tables and the curve and bar
figures. Results: `results/laptop_golf_single/` and `results/laptop_golf_loo/{val_bpb,quant_val_bpb}/`
(`summary.{csv,md}` from `nanolm.analyze`, `*_diffs.md` from `nanolm.paired_diffs`), and
`results/golf/` (additivity, stride, bytes). The PDF is built from these numbers by
`python docs/lm_from_scratch_part4/build_report.py docs/lm_from_scratch_part4` (needs `reportlab`). Wall-clock on the RTX 5080: 1.5 min per baseline run,
2.8 min per stack run, about 1 min per `nanolm.compress` call.
