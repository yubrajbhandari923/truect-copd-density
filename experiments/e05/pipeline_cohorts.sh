#!/bin/bash
# E05 part 3: zero-shot evaluation on LungLesions/LiverLesions VAL (+ COPD VAL reference with identical code)
set -uo pipefail
W=/scratch/railabs/yb107/research-output/truect-copd-density; OUT=$W/results/e05/cohort_eval
mkdir -p $OUT/copd; ln -sfn $W/results/e05/organ_eval/pred $OUT/copd/pred
IFS=, read -ra G <<< "$CUDA_VISIBLE_DEVICES"
for c in lunglesions liverlesions; do
  for r in 0 1 2 3; do CUDA_VISIBLE_DEVICES=${G[$r]} python cohort_eval.py predict $c $OUT $r 4 > $OUT/pred_${c}_$r.log 2>&1 & done; wait
done
for c in copd lunglesions liverlesions; do python cohort_eval.py metrics $c $OUT > $OUT/metrics_$c.log 2>&1 & done; wait
ls $OUT/*/organ_metrics.json
