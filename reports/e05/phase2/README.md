# Phase II: capabilities and limits of u5a_wide (2026-12-27/28)

Existing predictions only; no training; no test subjects. Report: `docs/report/chapters/report.qmd` (main) and `supplement.qmd#sec-s-phase2`.

| File | Content |
|---|---|
| `organ_subject.csv` | subject × organ × erosion (0, 0.6, 1.2, 1.8, 3.0 mm) × method (unet, b3, b0, label, population=LOO mean): n, means, SDs, MAE, RMSE, bias, voxel r, Dice (unet, erosion 0) |
| `organ_patient.csv` | across subjects: r, slope, R², variance ratio (+ bootstrap CIs at 0 and 1.2 mm), subject-mean MAE, median voxel MAE |
| `organ_distribution.csv` | P5–P95 of truth and U-Net, Wasserstein-1 (0 and 1.2 mm) |
| `spatial_bands.csv`, `spatial_acf.csv` | band-pass agreement and amplitude; autocorrelation (texture organs, interior) |
| `lesions.csv` | per lesion component: volume, lesion/core/host-ring means for truth, U-Net, CT, class-mean; predicted class fractions |
| `joint_lungs.npz` | truth × U-Net 2D histograms inside lungs per cohort |
| `native_resampling.csv` | COPD VAL, every 8th slice, vs the 0.25 mm phantom: native/grid SD and percentiles, floor MAE (target vs native), U-Net MAE vs native; `_check` rows = centre-average vs target |
| `external_*` | CT-RATE (emphysema) and Merlin (steatosis) case lists (public IDs), selection counts, per-case organ measures |
| `phase2_derived.json` | numbers quoted in the report text (disease, external group differences) |

Code (branch `experiment/e05-anatomy`): `experiments/e05/phase2.py`, `external.py`, `phase2_summary.py`, `phase2_figs.py`, `cpu.sbatch`.
Cluster: snapshot `$W/code/p2-da7872b` (+ `experiments/e00/common.py` from `experiment/e00-qualification`); jobs 214975 (phantom), 214976 (selection), 214979–214989 (inference; OOM cases rerun on A6000), 214990 (measures + summary). Outputs `$W/results/e05/{phase2,external,phase2_summary}`.
External images and predictions stay on the cluster (CT-RATE CC BY-NC-SA 4.0; Merlin Stanford AIMI terms).
