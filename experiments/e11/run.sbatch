#!/bin/bash
# E11: several DDP trainings side by side in one job (owner preference), GPUs split evenly between configs.
# Usage (from staged snapshot root): sbatch --gres=gpu:N -c C -w node experiments/e11/run.sbatch cfg1.json [cfg2.json ...]
#SBATCH --partition=defq
#SBATCH --mem=400G
#SBATCH --time=4-00:00:00
#SBATCH --requeue
#SBATCH --job-name=e11train
#SBATCH --output=/scratch/railabs/yb107/research-output/truect-copd-density/logs/%x-%j.out
set -uo pipefail
W=/scratch/railabs/yb107/research-output/truect-copd-density
export TMPDIR=/tmp/yb107-$SLURM_JOB_ID XDG_CACHE_HOME=$W/cache MPLCONFIGDIR=$W/cache/mpl PYTHONPYCACHEPREFIX=$W/cache/pyc TORCH_HOME=$W/cache/torch
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$SLURM_SUBMIT_DIR PATH=$W/.venv/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $TMPDIR; trap "rm -rf $TMPDIR" EXIT
cd "$SLURM_SUBMIT_DIR/experiments/e11"
echo "snapshot=$SLURM_SUBMIT_DIR job=$SLURM_JOB_ID host=$(hostname) restarts=${SLURM_RESTART_COUNT:-0} configs=$*"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
IFS=, read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
n=$#; k=$(( ${#GPUS[@]} / n )); pids=(); i=0
for cfg in "$@"; do
  devs=$(IFS=,; echo "${GPUS[*]:$((i*k)):$k}")
  CUDA_VISIBLE_DEVICES=$devs torchrun --standalone --nproc_per_node=$k --master_port=$((29500+i)) train.py "$cfg" \
    > "$W/logs/e11train-$SLURM_JOB_ID-$(basename "$cfg" .json).log" 2>&1 &
  pids+=($!); i=$((i+1))
done
rc=0
for j in "${!pids[@]}"; do wait "${pids[$j]}"; s=$?; echo "run ${@:$((j+1)):1} exit $s"; [ $s -eq 0 ] || rc=1; done
exit $rc
