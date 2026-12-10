# Airway metric check (correction to E05 parts 1 and 3)

Code `experiments/e05/airway_check.py`, snapshot `code/e05aw-5645efa`, job 212858 (main venv, CPU). VAL subjects only.

Truth class `air` in the evaluation region also includes body-surface voxels: `cls` is the box-majority class, but
`eval_mask` keeps voxels by the organ ID at the voxel centre (`organ_pt != 0`). A voxel centred in skin whose box is
mostly outside air is labelled `air`. Found in the 3D renders (`reports/e05/failure3d`, LungLesions 18515).

Variants (pooled over voxels; the report's organ tables are subject means, so A differs slightly from them):
A as reported (cls == air); B airway = centre organ ID 70 (the only ID whose pure voxels are air, every subject);
C = B without 5 slices at each end of the valid slab (phantom end caps, where the model predicts air on skin).

| cohort | model | A MAE / bias / Dice | B | C |
|---|---|---|---|---|
| COPD | u5a_wide | 0.060 / +0.036 / 0.904 | 0.054 / +0.028 / 0.900 | 0.051 / +0.024 / 0.905 |
| COPD | u3_s11 | 0.089 / +0.065 / 0.882 | 0.073 / +0.044 / 0.906 | 0.069 / +0.041 / 0.908 |
| COPD | B3B4 | 0.104 / +0.064 / 0.064 | 0.095 / +0.066 / 0.065 | 0.094 / +0.065 / 0.065 |
| LungLesions | u5a_wide | 0.052 / +0.028 / 0.906 | 0.046 / +0.022 / 0.902 | 0.046 / +0.022 / 0.903 |

Shell = 7.5% (COPD) and 6.1% (LungLesions) of the `air` truth voxels. All models: `copd.json`, `lunglesions.json`.
