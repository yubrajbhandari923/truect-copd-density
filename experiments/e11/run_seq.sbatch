#!/bin/bash
# E11: one job, all GPUs of one node, configs trained one after another (each resumes from its own checkpoint, so a
# requeue/resubmit continues where it stopped; finished runs exit immediately). First builds the training cache.
# Usage (from staged snapshot root): sbatch --gres=gpu:8 -c 64 experiments/e11/run_seq.sbatch cfg1.json [cfg2.json ...]
#SBATCH --partition=defq
#SBATCH --mem=400G
#SBATCH --time=4-00:00:00
#SBATCH --requeue
#SBATCH --job-name=e11seq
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
python prep.py 16 || exit 1
python inventory.py $W/results/e11/inventory.csv
NG=$(nvidia-smi -L | wc -l)
for cfg in "$@"; do
  echo "start $cfg $(date)"
  torchrun --standalone --nproc_per_node=$NG train_mc.py "$cfg" > "$W/logs/e11seq-$SLURM_JOB_ID-$(basename "$cfg" .json).log" 2>&1
  echo "end $cfg exit $? $(date)"
  name=$(basename "$cfg" .json)
  for r in $(seq 0 $((NG - 1))); do  # VAL inference of every cohort, one process per GPU
    CUDA_VISIBLE_DEVICES=$r python predict.py m_copd,$name $r $NG > "$W/logs/e11seq-$SLURM_JOB_ID-$name-pred$r.log" 2>&1 &
  done
  wait
  echo "predicted $name $(date)"
done
