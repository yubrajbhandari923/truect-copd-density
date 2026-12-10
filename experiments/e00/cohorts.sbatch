#!/bin/bash
# E05: alignment + CT-grid targets + sanity checks for non-COPD cohorts, subjects in parallel inside one job.
# Usage (from the staged snapshot root): sbatch [opts] experiments/e00/cohorts.sbatch <P> <cohort>:<sid> [<cohort>:<sid> ...]
#SBATCH --partition=defq
#SBATCH --job-name=e05cohorts
#SBATCH --output=/scratch/railabs/yb107/research-output/truect-copd-density/logs/%x-%j.out
set -euo pipefail
W=/scratch/railabs/yb107/research-output/truect-copd-density
export TMPDIR=/tmp/yb107-$SLURM_JOB_ID XDG_CACHE_HOME=$W/cache MPLCONFIGDIR=$W/cache/mpl PYTHONPYCACHEPREFIX=$W/cache/pyc
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$SLURM_SUBMIT_DIR
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
P=$1; shift
export SLURM_CPUS_PER_TASK=$(( SLURM_CPUS_ON_NODE / P ))  # FFT workers per subject in align.py
cd "$SLURM_SUBMIT_DIR/experiments/e00"
echo "snapshot=$SLURM_SUBMIT_DIR job=$SLURM_JOB_ID host=$(hostname) P=$P workers=$SLURM_CPUS_PER_TASK items=$*"
one() {
  local c=${1%%:*} s=${1#*:} py=$W/.venv/bin/python
  export TRUECT_COHORT=$c
  { $py align.py "$s" && $py build_targets.py "$s" && $py cohort_check.py "$s"; } > "$W/logs/e05cohorts-$SLURM_JOB_ID-$c-$s.log" 2>&1 \
    && echo "OK $1" || echo "FAIL $1 (see e05cohorts-$SLURM_JOB_ID-$c-$s.log)"
}
export -f one; export W
printf '%s\n' "$@" | xargs -P "$P" -I{} bash -c 'one {}'
