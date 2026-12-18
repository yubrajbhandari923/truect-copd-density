# Clinical CT: what transfers, what fails, and why (2026-12-18)

- **Code:** `experiments/e05/clinical.py` (cluster job 214318, node004, snapshot `code/clin-775b26e`, `envs/totalseg` python). Figures come from `experiments/e05/clinical_figs.py <data> <figdir> <mddir>`, run locally.
- **Model:** u5a_wide, using saved predictions. Nothing was retrained or re-inferred.
- **Reference:** saved TotalSegmentator outputs. TS is an anatomical comparator, not ground truth.
- **Thorax slab:** identical to `realct_thorax.py`. The per-scan thorax Dice reproduces `reports/e05/pres/tables.json` (checked on P01, P03, P06).

| file | content |
|---|---|
| `clin_agreement.csv` | Per structure: clinical Dice (median, IQR), in-domain Dice (U-Net vs TS on 10 synthetic COPD validation CTs), TS vs phantom Dice (definition ceiling), and the median missed and extra fractions of the TS volume |
| `clin_confusion.csv` | Mean share of each predicted material inside each TS structure (thorax), the most common wrong prediction, and the number of scans where it is the top error |
| `clin_false_positive_location.csv` | TS labels under each predicted structure's false-positive voxels (mean share per scan) |
| `clin_density_plausibility.csv` | Organ-core mean density: COPD train truth, COPD val U-Net, clinical U-Net, and the ICRU 46 value |
| `clin_hu_quantiles.csv` | Pooled HU percentiles per organ core: synthetic COPD (46 train) vs clinical (54, thorax) |
| `clin_per_scan.csv` | Per anonymous scan: covariates (slice spacing, thorax slices, fraction of body outside the thorax, aorta/heart/lung HU, LAA-950), Dice per structure, organ mean density |
| `clin_drivers.json` | Spearman correlations and slopes quoted in the report |
| `copd_ts_organs.json`, `copd_dice.json` | COPD reference: per-subject TS-organ means (truth, HU, val prediction) and the per-subject Dice controls |

- **Private (cluster only):** per-scan histograms (`$W/results/e05/clinical/stats/*_hist.npz`, anonymous names) and case images (`$W/private/clinical/RealCT-P43-s04`, `RealCT-P18-s03`).
- **Fix after the run:** the 3D-disagreement `_transparent.png` files had an opaque background (a code bug, now fixed). They were rebuilt from the white renders (pure white → alpha 0) and cropped to content.
- **Privacy check:** no DUHS series name appears in any public file, checked against the private ID map (piped, not stored).
