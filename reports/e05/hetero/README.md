# Patient-specific physics (2026-12-17, exploratory)

Three analyses on saved u5a_wide COPD VAL predictions (no retraining, no test subjects): interpatient organ-mean
recovery, spatial intra-organ heterogeneity (mean-centred fields, interior voxels, smoothing scales), emphysema burden.

- `val/<sid>.json`, `train/<sid>.json`: per-subject output of `experiments/e05/hetero.py run` (job 214296, node004,
  code snapshot `$W/code/het-97198af`, env `$W/.venv`; 10379 from the identical-code smoke run). `logs/`, `run.sbatch`.
- `val/<sid>_slice.npz`: display slices (synthetic phantom data; branch experiment/e05-anatomy only).
- `summary.json`: all statistics, from `experiments/e05/hetero_figs.py reports/e05/hetero <fig> <md> summary.json`.
- Report: docs/report/chapters/report.qmd, section "Patient-specific physics" (#sec-physics); figures docs/report/figures/hetero.

Checks: hetero.py and hetero_figs.py self-tests; per-subject lung means match reports/e05/pres/organ_copd.json exactly
(10379: 22,734,274 voxels, 0.28896 / 0.28330); interior emphysema truth 0.0834 = pure-voxel label density in meta.
