# E05 failure-mode volumes and 3D renders

Code: `experiments/e05/failure3d.py` (branch experiment/e05-anatomy). Phantom cases: snapshot `code/e05f3d-36a1745`, job
212855 (rerun identically in 212856). Real-CT cases: snapshot `code/e05f3d-55344d7` (voxel-size fix), job 212856. Env:
`$W/envs/totalseg` (scikit-image marching cubes, matplotlib). Model: u5a_wide (3D wide); u3_s11 (2D) also for the
real-CT aorta. Only official TrueCT phantom/recon pairs and the anonymised DUHS cases; no challenge submissions.

## Cases
| set | case | why |
|---|---|---|
| LiverLesions VAL | pt152 | worst aorta-label Dice (0.004) and cartilage bias (−0.079) |
| LiverLesions VAL | pt89 | example used elsewhere in the report |
| LungLesions VAL | 18430 | worst lung-lesion and pulmonary-vessel bias |
| LungLesions VAL | 18515 | worst airway Dice (0.797) |
| Real CT | RealCT-P26-s04 | worst sternum + scapula agreement with TotalSegmentator |
| Real CT | RealCT-P34-s06 | worst esophagus agreement |
| Real CT | RealCT-P51-s04 | closest to the median on all four agreement Dice (typical case) |

## Files (on the cluster, not in git)
- Phantom: `$W/results/e05/failure3d/<cohort>_<sid>/` — `ct, truth_class, pred_class, truth_density, pred_density,
  density_error (pred − truth, 0 outside the evaluation region), eval_mask, failure_<organ>` (.nii.gz).
  Voxel size from the recon grid (0.6 mm; liver slices 0.6 × s_z ≈ 1.2 mm). Axes are the phantom/recon array axes,
  not a verified RAS orientation. Class indices: `summary.json` → `classes_truth` / `classes_pred`.
- Real CT: `$W/private/e05_failure3d/<anon id>/` — `ct, totalseg_organs (1 sternum 2 esophagus 3 scapula 4 aorta
  5 trachea 6 heart), pred_class_{u5a_wide,u3_s11}, pred_density_u5a_wide, failure_<organ>` in the 0.6 mm
  training orientation with a valid affine. Renders of real CT stay there (patient-derived images: never committed).
- `failure_<organ>` labels: 1 both, 2 reference only (missed), 3 prediction only (false positive). On real CT the
  reference is TotalSegmentator, so these maps show agreement, not accuracy.

In git: `phantom/*.json` and `realct_summaries/*.json` (counts, Dice, what missed voxels were predicted as, which
TotalSegmentator label false positives fall on), phantom renders in `docs/report/figures/e05/failure3d/`.

Render colour for density: truth surface coloured by the local mean signed error inside the organ (normalised
Gaussian average, σ = 1.2 mm), so boundary voxels do not dominate the colour.
