#!/usr/bin/env bash
# Small-LLM study, end to end (run from DeepDataMiningLearning/llm with `conda activate test`). Every step resumes.
set -euo pipefail
PY=${PY:-python}
L=outputs/nanolm/llm_logs; mkdir -p $L
# FineWeb bpb of 8 pretrained models
$PY -m nanolm.sweep --sweep nanolm/configs/sweeps/llm_eval_bpb.yaml                    > $L/eval_bpb.log 2>&1
# Scorer check: our scorer vs. lm_eval on ARC-Easy (first 300), char- vs. token-normalization
C=outputs/nanolm/crosscheck
for M in HuggingFaceTB/SmolLM2-360M Qwen/Qwen2.5-0.5B; do
  T=$(basename $M)
  $PY -m nanolm.benchmarks crosscheck $M --limit 300 --dump $C/$T/ours.jsonl             > $L/crosscheck_$T.log 2>&1
  [ -n "$(ls $C/$T/lm_eval 2>/dev/null)" ] || \
  $PY -m lm_eval --model hf --model_args pretrained=$M,dtype=float32 --tasks arc_easy --limit 300 \
      --batch_size 32 --device cuda --seed 1234 --log_samples --output_path $C/$T/lm_eval  > $L/lm_eval_$T.log 2>&1
done
# Benchmarks (B2_laptop + our models). SKIP_BENCH=1 skips it (it would retry failed jobs)
[ "${SKIP_BENCH:-0}" = 1 ] || \
$PY -m nanolm.benchmarks run -c nanolm/configs/part3/B2_laptop_extended.yaml                > $L/bench.log 2>&1
# SFT training-set size sweep, DPO beta sweep
$PY -m nanolm.sweep --sweep nanolm/configs/sweeps/llm_sft_size.yaml                    > $L/sft.log 2>&1
$PY -m nanolm.sweep --sweep nanolm/configs/sweeps/llm_dpo_beta.yaml                    > $L/dpo.log 2>&1
# Alignment tax: the 6 SFT adapters on the same benchmarks
$PY -m nanolm.benchmarks run -c nanolm/configs/part3/B2_laptop_sft.yaml           > $L/bench_post.log 2>&1
# Architecture report (CPU, configs only)
$PY -m nanolm.arch_report Qwen/Qwen3.5-2B Qwen/Qwen3-1.7B Qwen/Qwen3.5-0.8B Qwen/Qwen3-0.6B --all-full \
    --figdir docs/lm_from_scratch_part3/figures --outdir docs/lm_from_scratch_part3/results/arch > $L/arch.log 2>&1
echo pipeline done
