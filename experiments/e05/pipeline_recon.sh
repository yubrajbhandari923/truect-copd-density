#!/bin/bash
# E05 part 3b: challenge-entry reconstructions of the 10 COPD VAL subjects; 4 GPU ranks
set -uo pipefail
OUT=/scratch/railabs/yb107/research-output/truect-copd-density/results/e05/recon_shift; mkdir -p $OUT
IFS=, read -ra G <<< "$CUDA_VISIBLE_DEVICES"
for r in 0 1 2 3; do CUDA_VISIBLE_DEVICES=${G[$r]} python recon_shift.py $OUT $r 4 > $OUT/rank$r.log 2>&1 & done; wait
grep -h "^done" $OUT/rank*.log | wc -l
