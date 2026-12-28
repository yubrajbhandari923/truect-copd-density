# HU variability: TrueCT phantoms vs clinical CT (2026-12-28)

Question: does TrueCT's "±15 HU" inter-patient variability (Abadi 2025, doi 10.1002/mp.17619) match clinical populations, and do phantom tissue-model gaps explain the U-Net's clinical failures? No model, no training, no test subjects (train+val phantoms only). Report: `docs/report/chapters/report.qmd#sec-huvar`, details `supplement.qmd#sec-s-huvar`.

| File | Content |
|---|---|
| `materials.csv` | every train+val phantom × organ ID: density, μ(64 keV), HU64, iodine mass fraction, iodine-free HU64 |
| `materials_spread.csv` | per cohort × material: SD and range of HU64 across phantoms |
| `clinical_cases.csv` | CT-RATE series and Merlin studies measured (public IDs, public metadata and report labels) |
| `population_organs.csv` | per population × organ: median, between-patient SD and robust SD (bootstrap CIs), within-organ SDs, boundary shift |
| `domain_gap.csv` | clinical − TrueCT median difference and SD ratio with CIs |
| `truect_imaging.csv` | TrueCT reconstruction − 64 keV truth on the same voxels |
| `control_kernel_paired.csv`, `control_inflation.csv`, `control_resolution.csv` | acquisition controls |
| `derived.json` | numbers quoted in the text (phase counts, disease effects, controls) |

Code (branch `experiment/e05-anatomy`): `experiments/e05/huvar.py` (measure; `flatten`), `huvar_rev.py` (helper pool), `huvar_summary.py` (statistics, figures, tables).
Cluster: snapshot `$W/code/huv-9b87a78`; jobs 215002 (TrueCT), 215003/215004 (clinical), 215005 (helper); per-case npz and `flat/` in `$W/results/e05/huvar/`.
Clinical images stay on the cluster (CT-RATE CC BY-NC-SA 4.0; Merlin Stanford AIMI terms).
