# CVIT presentation assets (2026-12-17)

Code: `experiments/e05/cvit_assets.py`. The public assets come from the final commit on this branch (the only later change is the position of a label in one clinical plot). The clinical job ran from cluster snapshot `code/cvit-235081c`. Model: u5a_wide (frozen). No training, no COPD test data.

Public images: `docs/report/figures/cvit/` on main, built locally with `cvit_assets.py public <pres_npz> <acc> <out> <md>`. Inputs:
- `pres_npz`: `$W/results/e05/pres/*.npz`, the slices and meshes from `pres_data.py case` (snapshot pres-88f1f54).
- `acc`: `$W/results/e05/cohort_eval_noshell/<cohort>/acc/u5a_wide__*.npz`, per-class voxel sums with the airway shell corrected (job 212867).
- `reports/e05/realct/realct_organ_per_case.csv` and `reports/e05/pres/tables.json`, which carry anonymous IDs only.

| file | content |
|---|---|
| `icru_subject_values.csv` | Per subject and tissue: mean phantom true and predicted density over pure voxels (purity 255, ≥100 voxels), and the clinical mean predicted density in the eroded TotalSegmentator organ |
| `icru_summary.csv` | Per tissue and source: n, mean, SD, median, IQR, range, the ICRU 46 value, and the difference |
| `icru46_reference.csv` | The ICRU 46 values used, each with its ICRU entry and the source quoting it (ICRU 46 itself was not accessed) |
| `clinical_dice.csv`, `clinical_density.csv` | 3D-U-Net-only clinical agreement (Dice vs TotalSegmentator, thorax slices) and per-scan organ mean density |

Clinical renders (job 214315, `envs/totalseg` python, because skimage is not in the base .venv): `$W/private/cvit_pres/<RealCT-ID>/cvit_assets/`. They are never committed or published. `mesh_ts.npz` holds the TotalSegmentator surface groups (lungs, trachea, large vessels, bone), meshed with `pres_data.meshes` exactly as the prediction was.

Checks:
- Self-test passed.
- No DUHS series name appears in any public file. This was checked against the private ID map, piped and never written locally.
- The phantom bone densities agree with the E00 material tables (`reports/e00/dukesim_contract.md`): rib cortex 0.96, spine cortex 1.38, sternum 1.18.

**Ground-truth 3D renders (2026-12-18).**
- **Code:** `experiments/e05/gt_render.py`, run in an isolated render environment (pyvista 0.49, offscreen VTK).
- **Input:** COPD 21400 truth from `$W/results/e00/targets/21400`, valid slices, on a 1.2 mm grid (labels every second voxel, density a 2×2×2 mean).
- **Compositions:** read from TrueCT `phantoms/COPD/material_tables/challenge_materials_copd_smeared_21400.xlsx` (read-only) into `material_composition.csv`.
- **Findings:** lung (MC 5) and skin (MC 8) compositions sum to 0.968 and 0.962, not 1. Air's 1.28% sits in the Cl column and is probably argon.
