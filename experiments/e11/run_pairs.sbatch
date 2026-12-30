#!/bin/bash
# E11: one job, 8 A6000 GPUs split into two groups of 4; each group trains its config queue in turn (4 GPUs x batch 4
# = global batch 16, as E02 u5a_wide), then runs VAL inference on its 4 GPUs. Resumable: finished runs exit at once.
# Usage: sbatch --gres=gpu:a6000:8 -c 64 experiments/e11/run_pairs.sbatch "cfgA1 cfgA2 ..." "cfgB1 cfgB2 ..."
#SBATCH --partition=defq
#SBATCH --mem=400G
#SBATCH --time=4-00:00:00
#SBATCH --requeue
#SBATCH --job-name=e11pair
#SBATCH --output=/scratch/railabs/yb107/research-output/truect-copd-density/logs/%x-%j.out
set -uo pipefail
W=/scratch/railabs/yb107/research-output/truect-copd-density
export TMPDIR=/tmp/yb107-$SLURM_JOB_ID XDG_CACHE_HOME=$W/cache MPLCONFIGDIR=$W/cache/mpl PYTHONPYCACHEPREFIX=$W/cache/pyc TORCH_HOME=$W/cache/torch
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$SLURM_SUBMIT_DIR PATH=$W/.venv/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $TMPDIR; trap "rm -rf $TMPDIR" EXIT
cd "$SLURM_SUBMIT_DIR/experiments/e11"
echo "snapshot=$SLURM_SUBMIT_DIR job=$SLURM_JOB_ID host=$(hostname) restarts=${SLURM_RESTART_COUNT:-0} A=[$1] B=[$2]"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
python prep.py 16 || exit 1
IFS=, read -ra G <<< "$CUDA_VISIBLE_DEVICES"
queue() {  # $1 = GPU list "a,b,c,d", $2 = port offset, rest = configs
  local devs=$1 port=$2; shift 2
  IFS=, read -ra D <<< "$devs"
  for cfg in "$@"; do
    local name=$(basename "$cfg" .json)
    echo "start $name on $devs $(date)"
    CUDA_VISIBLE_DEVICES=$devs torchrun --nproc_per_node=4 --master_port=$port train_mc.py "$cfg" > "$W/logs/e11pair-$SLURM_JOB_ID-$name.log" 2>&1
    echo "end $name exit $? $(date)"
    for r in 0 1 2 3; do
      CUDA_VISIBLE_DEVICES=${D[$r]} python predict.py m_copd,$name $r 4 > "$W/logs/e11pair-$SLURM_JOB_ID-$name-pred$r.log" 2>&1 &
    done
    wait
    echo "predicted $name $(date)"
  done
}
queue "${G[0]},${G[1]},${G[2]},${G[3]}" 29510 $1 &
queue "${G[4]},${G[5]},${G[6]},${G[7]}" 29520 $2 &
wait
