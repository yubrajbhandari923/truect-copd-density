#!/bin/bash
# Usage (from the staged snapshot dir): sbatch [opts] experiments/e05/run.sbatch <cmd...>
#SBATCH --partition=defq
#SBATCH --nodelist=node004
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=480G
#SBATCH --time=1-00:00:00
#SBATCH --output=/scratch/railabs/yb107/research-output/truect-copd-density/logs/%x-%j.out
set -euo pipefail
W=/scratch/railabs/yb107/research-output/truect-copd-density
export TMPDIR=/tmp/yb107-$SLURM_JOB_ID XDG_CACHE_HOME=$W/cache MPLCONFIGDIR=$W/cache/mpl PYTHONPYCACHEPREFIX=$W/cache/pyc TORCH_HOME=$W/cache/torch
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$SLURM_SUBMIT_DIR PATH=$W/.venv/bin:$PATH TOTALSEG_HOME_DIR=$W/cache/totalseg
mkdir -p $TMPDIR; trap "rm -rf $TMPDIR" EXIT
cd "$SLURM_SUBMIT_DIR/experiments/e05"
echo "snapshot=$SLURM_SUBMIT_DIR job=$SLURM_JOB_ID host=$(hostname) cmd=$*"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
"$@"
