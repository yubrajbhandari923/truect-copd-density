# E05 quick fixes (2026-12-10)

Job 212867 (node004): `cohort_eval.py metrics` with `SHELL_VOXELS=exclude` for copd / lunglesions / liverlesions (5
models, VAL), code snapshot `code/e05q-67cc47e`, outputs `$W/results/e05/cohort_eval_noshell/`; `realct_thorax.py`
(TotalSegmentator env) → `$W/results/e05/realct_thorax.json` (case names: cluster only). Summaries:
`summarize_q.py` (snapshot `e05q-e770f19`). Smoke test: the unchanged definition reproduced the saved metrics exactly
(subject 10379, all organs).

- `organ_noshell_vs_reported.csv`: subject-median Dice / MAE / bias per cohort × model × organ, corrected (`_new`)
  vs as first reported (`_old`). Only airways change (and skin Dice ≤0.01); LiverLesions has no airway voxels left.
- `quickfix.json`:
  - `blood_pool_liver`: organ ID 25 scored against predicted aorta OR vessel. The median Dice stays 0.064.
  - `density_vs_labels`: per truth class, network MAE vs label-implied MAE (mean COPD-TRAIN density of the
    predicted class, `$W/results/e05/class_density_copd_train.json`), plus the organ-mean regression.
  - `realct_thorax`: real-CT agreement whole-body vs thorax slices only (aggregates).
  - `changed_by_shell_exclusion`: rows whose values changed.
- `density_vs_labels.png`: the report figure.
