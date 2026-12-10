#!/bin/bash
OUT=/scratch/railabs/yb107/research-output/truect-copd-density/results/e05/calib_stress; mkdir -p $OUT
IFS=, read -ra G <<< "$CUDA_VISIBLE_DEVICES"
for r in "${!G[@]}"; do CUDA_VISIBLE_DEVICES=${G[$r]} python calib_stress.py $OUT $r ${#G[@]} > $OUT/rank$r.log 2>&1 & done; wait
ls $OUT/*.json | wc -l
