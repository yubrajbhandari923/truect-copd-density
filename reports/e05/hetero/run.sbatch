#!/bin/bash
#SBATCH -J het -w node004 -c 12 --mem=110G -t 4:00:00 -o /scratch/railabs/yb107/research-output/truect-copd-density/results/e05/hetero/logs/%j.out
cd /scratch/railabs/yb107/research-output/truect-copd-density/code/het-97198af; export PYTHONPATH=/scratch/railabs/yb107/research-output/truect-copd-density/code/het-97198af:/scratch/railabs/yb107/research-output/truect-copd-density/code/het-97198af/experiments/e05 OMP_NUM_THREADS=2
/scratch/railabs/yb107/research-output/truect-copd-density/.venv/bin/python experiments/e05/hetero.py run /scratch/railabs/yb107/research-output/truect-copd-density/results/e05/hetero val 6
/scratch/railabs/yb107/research-output/truect-copd-density/.venv/bin/python experiments/e05/hetero.py run /scratch/railabs/yb107/research-output/truect-copd-density/results/e05/hetero train 6
