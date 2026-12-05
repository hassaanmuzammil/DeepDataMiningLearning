#!/usr/bin/env bash
# HW 4 (Parameter Golf on a laptop), end to end. Run from DeepDataMiningLearning/llm with `conda activate test`.
# Every sweep skips the runs that are already done; the analysis steps are cheap and always re-run.
set -euo pipefail
PY=${PY:-python}
D=docs/lm_from_scratch_part4; S=outputs/nanolm/sweeps; L=outputs/nanolm/golf_logs; mkdir -p $L
# Tests (causality of every golf feature, incl. the new MTP and Canon keys)
$PY -m pytest -q nanolm/tests                                                         > $L/pytest.log 2>&1
# Phases 1-2: baseline (bf16 + fp32 control) and every technique alone, 3 seeds each (42 runs, ~80 min)
$PY -m nanolm.sweep --sweep nanolm/configs/sweeps/laptop_golf_single.yaml             > $L/single.log 2>&1
# Phase 3: final stack and the stack minus each technique, 3 seeds each (24 runs, ~85 min)
$PY -m nanolm.sweep --sweep nanolm/configs/sweeps/laptop_golf_loo.yaml                > $L/loo.log 2>&1
# Evaluation stride (baseline) and bits x compressor x stride (final stack): no retraining
for s in 1337 42 7; do
  $PY -m nanolm.compress $S/laptop_golf_single/baseline_s$s --bits 8 --compressors lzma \
      --strides 0 256 128 64 --eval-tokens 2097152                                    > $L/stride_baseline_s$s.log 2>&1
  $PY -m nanolm.compress $S/laptop_golf_loo/stack_s$s --bits 8 6 5 4 --compressors zlib lzma \
      --strides 0 256 128 64 --eval-tokens 2097152                                    > $L/compress_stack_s$s.log 2>&1
done
# Analysis: summaries, paired differences, figures
$PY -m nanolm.analyze $S/laptop_golf_single --baseline baseline --metric val_bpb --out $D/results/laptop_golf_single
$PY -m nanolm.paired_diffs $S/laptop_golf_single --figdir $D/figures --prefix golf_single \
    --order baseline baseline_fp32 deeper8_int6 xsa3 leaky_relu2 value_residual canon4 depth_recur mtp1_w01 mtp1 \
            mlp3x ema muon_mom97 qk_gain4 \
    --pairs baseline_fp32-baseline leaky_relu2-baseline depth_recur-baseline value_residual-baseline \
            xsa3-baseline mlp3x-baseline qk_gain4-baseline deeper8_int6-baseline muon_mom97-baseline \
            ema-baseline mtp1-baseline mtp1_w01-baseline canon4-baseline
for M in val_bpb quant_val_bpb; do
  $PY -m nanolm.analyze $S/laptop_golf_loo --baseline stack --metric $M --out $D/results/laptop_golf_loo/$M
done
$PY -m nanolm.paired_diffs $S/laptop_golf_loo --metric quant_val_bpb --figdir $D/figures --prefix golf_loo \
    --order stack no_deeper8_int6 no_xsa no_leaky_relu2 no_value_residual no_canon no_depth_recur no_mtp \
    --pairs no_deeper8_int6-stack no_xsa-stack no_leaky_relu2-stack no_value_residual-stack no_canon-stack \
            no_depth_recur-stack no_mtp-stack
$PY -m nanolm.golf_study --single $S/laptop_golf_single --loo $S/laptop_golf_loo \
    --map deeper8_int6:no_deeper8_int6 xsa3:no_xsa leaky_relu2:no_leaky_relu2 value_residual:no_value_residual \
          canon4:no_canon depth_recur:no_depth_recur mtp1_w01:no_mtp \
    --figdir $D/figures --outdir $D/results/golf
cp $S/laptop_golf_single/golf_single_diffs.md $D/results/laptop_golf_single/
cp $S/laptop_golf_loo/golf_loo_diffs.md $D/results/laptop_golf_loo/
echo pipeline done
