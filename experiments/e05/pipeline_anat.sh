#!/bin/bash
# E05 parts 1+2 in one job (4 GPUs, 64 CPUs): predictions + TotalSegmentator on COPD TRAIN+VAL CT (GPU),
# real-CT organ distributions (CPU, from saved predictions) in parallel; then organ metrics and COPD distributions.
set -uo pipefail
W=/scratch/railabs/yb107/research-output/truect-copd-density
OUT=$W/results/e05; TSC=$OUT/totalseg_copd; NIFTI=/scratch/railabs/yb107/Datasets/TrueCT/derived/copd_nifti
mkdir -p $OUT/organ_eval $TSC
IFS=, read -ra G <<< "$CUDA_VISIBLE_DEVICES"
# real CT needs no GPU: 12 processes
for r in $(seq 0 11); do python organ_dist.py real $OUT/dist $r 12 > $OUT/dist_real_$r.log 2>&1 & done
gpu() {  # $1 = rank
  CUDA_VISIBLE_DEVICES=${G[$1]} python organ_eval.py predict $OUT/organ_eval $1 4
  mapfile -t S < <(python -c "from truect.data import split; s=split(); print('\n'.join(sorted(s['train']+s['val'])))")
  for ((i=$1; i<${#S[@]}; i+=4)); do s=${S[$i]}; mkdir -p $TSC/$s
    [ -s $TSC/$s/total.nii.gz ] || CUDA_VISIBLE_DEVICES=${G[$1]} $W/envs/totalseg/bin/TotalSegmentator -i $NIFTI/$s/ct.nii.gz \
      -o $TSC/$s/total.nii.gz --ml -ta total -q > $TSC/$s/total.log 2>&1 || echo "TS FAILED $s"
    echo "ts done $s"
  done; }
for r in 0 1 2 3; do gpu $r & done; wait
python organ_eval.py metrics $OUT/organ_eval
for r in $(seq 0 11); do python organ_dist.py copd $OUT/dist $TSC $r 12 > $OUT/dist_copd_$r.log 2>&1 & done; wait
ls $OUT/dist/real/cases | wc -l; ls $OUT/dist/copd/cases | wc -l
python summarize.py $OUT $OUT/summary > $OUT/summary.log 2>&1 || echo "SUMMARY FAILED"
python figs_maps.py $OUT $OUT/maps > $OUT/maps.log 2>&1 || echo "MAPS FAILED"
