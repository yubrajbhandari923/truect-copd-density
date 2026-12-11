# CVIT presentation inputs (2026-12-11)

Figures: `docs/report/figures/present/`, produced by `experiments/e05/pres_figs.py reports/e05/pres <npz_dir> docs/report/figures/present docs/report/chapters/_present`.
Page: `docs/report/chapters/presentation.qmd`. Model: u5a_wide (E02, step 75k). Validation only; COPD test untouched.

| file | content | source |
|---|---|---|
| `tables.json` | Fixed-HU-threshold baseline metrics (COPD VAL); COPD-TRAIN organ mean densities (46 subjects, every 4th slice); per-subject cross-cohort overall MAE and material Dice (catalogue voxels only; u5a_wide, B3B4); real-CT thorax Dice per anonymised case | `pres_data.py tables`, job 212876 (node004), snapshot `code/pres-f35b7a9` |
| `organ_<cohort>.json` | subject × organ metrics, shell-corrected (u5a_wide, B3B4) | `$W/results/e05/cohort_eval_noshell/<cohort>/organ_metrics.json` (job 212867) |
| `u5a_wide_val_75000.json` | E02 per-subject validation metrics | `$W/results/e02/u5a_wide/val_75000.json` |

- **Slices and meshes** (not in git, 3–4 MB each) are in `$W/results/e05/pres/*.npz`, from `pres_data.py case` with snapshot `pres-88f1f54`.
- **Meshes:** marching cubes on 2× downsampled volumes (block-any; block-majority for lungs).
  - Airway mesh = the air component with the largest cranio-caudal extent, inside a 6-voxel-eroded evaluation region.
  - The renderer drops surface pieces with fewer than 60 faces.
  - The same rules apply to truth and prediction.
- **Real CT:** slices, panels and renders are in `$W/private/cvit_pres/<RealCT-ID>/` and are never committed.
  - The axial slice is chosen from CT intensity (the largest lung-range area).
  - `real_failure_slice.png` is the slice with the most predicted lung. In P51 it is the last slice of the scan (an edge effect).
- **Checks:**
  - Self-tests in both scripts passed.
  - The HU baseline density matches E01 B0 to within 1e-4 (B0 also clamps at 0.0012).
  - No DUHS names in `tables.json`; an assert in the code and a grep both checked this.
- **Statements in the page were checked against the data:**
  - lesion confusion: lung lesions → vessel 84%; liver lesions → muscle 94%;
  - boundary fractions: vessels 0.46, spine 0.10;
  - per-material Dice of LiverLesions.
