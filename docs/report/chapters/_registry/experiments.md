## 1. Data qualification and geometry (E00)

| ID | What was tried | Status | Outcome | Jobs | Code | Evidence |
|---------|--------------------|------------|----------------------------------|-------------|--------------|----------------------|
| **E00-inv** | File inventory and content statistics for all 67 COPD pairs | DONE | 67/67 paired, no duplicates; DICOMs carry no geometry or rescale tags; 53 organ IDs, 19 names, 9 materials, 8 compositions shared by all subjects | 204679, 204680 | `experiment/e00-qualification` | `reports/e00/subjects_67.json`, `cohort_facts.json`, `ontology.json` |
| **E00-align** | CT-to-phantom registration (48 orientations, then translation + 3 scales) | DONE | 67/67 fitted, r 0.964-0.990, same orientation everywhere, scale 0.998-1.004; 8 overlays checked by eye | 204681-204762 | `experiment/e00-alignment` | `reports/e00/alignment_validation.json` |
| **E00-spacing** | Alternative 0.5476 mm slice spacing | REJECTED | Fits worse than 0.6 mm in every subject | same | same | `alignment_validation.json` |
| **E00-targets** | Exact box-average density, majority class, purity, valid mask on the CT grid | DONE, 1 bug fixed | `organ_pt` was 0 instead of 255 outside the phantom (7ace4e9); training masks unaffected | 204709 (smoke), array, 204981 | `experiment/e00-qualification` | `$W/results/e00/targets/` |
| **E00-nifti** | Reusable NIfTI dataset of the 67 pairs | DONE | Affine self-check 99.95-100% label agreement | 204881, 204981 | `experiment/e00-qualification` | `reports/e00/copd_nifti/` |
| **E00-fov** | Reconstruction field of view | DONE | Recon is a disc; region limited to r < 375 px before any model result | srun | `main` 2d6bcc4 | `state/experiments/e00.md` |
| **E00-export** | DukeSim-format export writer and validator | PARTIAL | Works on source packages of 5 subjects and on 5 negative cases. Never run on a predicted phantom; never simulated | 204684 | `experiment/e00-export` | `reports/e00/dukesim_export_validation.json` |
| **E00-split** | 46/10/11 split stratified on emphysema fraction | DONE | Frozen; 10313 forced into TRAIN | - | `main` 36769a3 | `configs/splits_copd.json` |

## 2. Intensity baselines (E01)

| ID | What was tried | Status | Outcome | Jobs | Code | Evidence |
|---------|--------------------|------------|----------------------------------|-------------|--------------|----------------------|
| **B0** | Physical formula 1 + HU/1000 | DONE | MAE 0.084 | 204991 | `experiment/e01-baselines` | `reports/e01/validation.json` |
| **B1** | Isotonic map on raw CT | DONE | MAE 0.060 | 204991 | same | same |
| **B2** | Two-layer MLP on raw CT (capacity control) | DONE, negative | MAE 0.065, worse than B1 | 204991 | same | same |
| **B3** | Isotonic map on smoothed CT (sigma 1, chosen on VAL) | DONE | Best intensity density model: MAE 0.053 | 204991 | same | same; frozen in `frozen_comparators.json` |
| **B4** | Majority material per CT bin | DONE | Material Dice 0.345 | 204991 (204989 superseded by the metric change) | same | same |
| **HU-thr** | Fixed HU windows, untrained | DONE | Material Dice 0.319 | 212876 | `experiment/e05-anatomy` | `reports/e05/pres/tables.json` |

## 3. 3D U-Nets (E02) - main track

| ID | What was tried | Status | Outcome | Jobs | Code | Evidence |
|---------|--------------------|------------|----------------------------------|-------------|--------------|----------------------|
| **u5_s11** | 3D U-Net, 31.2M parameters, 150k steps | DONE | MAE 0.0207, material Dice 0.958 | 205033 (smoke), 205034 | `experiment/e02-unet` 5bbcdf5 | `reports/e02/per_subject/` |
| **u5a_ref75k** | Same at 75k steps: reference for all 3D ablations | DONE | MAE 0.0213; 0.0006 behind 150k | 205319 | `experiment/e02-unet` 553b875 | same |
| **u5a_wide** | Filters x1.5 (70.2M) | DONE, **best model** | MAE 0.0201, material Dice 0.961; better than the reference in 10/10 on both | 205979 | `experiment/e02-unet` 7501a67 | same |
| **u5a_small** | Filters halved (7.8M) | DONE, negative | MAE 0.0253; worse in 10/10: capacity matters | 205319 | `experiment/e02-unet` 553b875 | same |
| **u5a_dice** | Added soft Dice loss (A06) | DONE, not adopted | MAE +0.0022 (0/10 better); 19-class Dice +0.016 (9/10) | 205399 | `experiment/e02-unet` 6b2b6e3 | same |
| **u5a_wcls03** | Class-loss weight 0.3 | DONE, no clear effect | MAE -0.0003, 95% CI spans 0 | 205399 | `experiment/e02-unet` 6b2b6e3 | same |
| **u5a_p160** | 160^3 patches | DONE, negative | MAE +0.0032 (0/10). Cause not investigated | 205446 | `experiment/e02-unet` cdc552e | same |
| **u5a_lr3e4** | Learning rate 3e-4 instead of 1e-3 | DONE, negative | MAE +0.0012 (0/10) | 205980 | `experiment/e02-unet` 7501a67 | same |
| **u5a_res** | Residual blocks (A13) | DONE, no gain | MAE +0.0005, material Dice -0.004 | 205980 | `experiment/e02-unet` 7501a67 | same |
| **u5a_huber, u5a_grad** | Huber and L1 + gradient losses (A05) | NOT RUN | Cancelled by the owner before start. Not a negative result | 206017, 206018, 206020 (cancelled) | `experiment/e02-unet` 90b89ad | config only |
| **u5a_n10, n20, n40** | Training-set size (A11) | NOT RUN | Cancelled by the owner before start | same | same | config only |
| **u5a_att** | 3D attention U-Net (A13) | NOT RUN | Cancelled by the owner before start | same | same | config only |

## 4. 3D conditional diffusion (E03)

| ID | What was tried | Status | Outcome | Jobs | Code | Evidence |
|---------|--------------------|------------|----------------------------------|-------------|--------------|----------------------|
| **D1 pilot** | 3D DDPM, epsilon prediction, linear schedule, 41.3M | **FAILED** | MAE 0.37: global density offset at every step count and seed | 206016-206022 (smokes), 206023 | `experiment/e03-diffusion` 7d9ba63 | `reports/e03/d1_pilot_eval_80000.json` |
| **D1 diag** | One-step x0 recovery by noise level | DONE | Model has almost no x0 signal at high noise; not a code bug (oracle sampler test passes) | 206091, 206116 | `experiment/e03-diffusion` 425b47f | `state/experiments/e03.md` |
| **D1b** | Same network, v-prediction + zero terminal SNR | DONE as a pilot, INCOMPLETE as a comparison | Mean of 4 at DDIM-100: MAE 0.0258 vs 0.0232 for U5 (U5 better in 9/10). Closer to truth in histogram and sharpness. Smaller batch than U5; not run against u5a_wide | 206105 | `experiment/e03-diffusion` b8b6321 | `reports/e03/d1b_eval_80000.json` |

## 5. Anatomy, generalisation and robustness (E05, exploratory)

| ID | What was tried | Status | Outcome | Jobs | Code | Evidence |
|---------|--------------------|------------|----------------------------------|-------------|--------------|----------------------|
| **E05-1** | Organ-wise COPD evaluation | DONE, metric corrected | Large organs Dice >= 0.96; vessels, skin and airways worst. Body-surface shell removed from airway scoring | 212805, 212807, 212858, 212867 | `experiment/e05-anatomy` | `reports/e05/organ/`, `quickfix/`, `pres/organ_copd.json` |
| **E05-lung** | Zero-shot on LungLesions | DONE | MAE 0.0214 vs 0.0200 on COPD; lesions called vessel (84%) | 212808, 212818, 212841, 212867 | `experiment/e05-cohorts` (registration), `experiment/e05-anatomy` | `reports/e05/cohorts/` |
| **E05-liver** | Zero-shot on LiverLesions | DONE | MAE 0.0174 but material Dice 0.728; abdominal organs and blood called muscle. pt93 excluded for failed registration | 212808 (superseded), 212813, 212818, 212831, 212841, 212867 | same | `reports/e05/cohorts/` |
| **E05-calib** | Calibration shift, +40 HU and white noise on COPD VAL CT | DONE | 3D wide almost unaffected (<= 0.003 g/cm3 under calibration shift). Blur or kernel not tested | 212822 | `experiment/e05-anatomy` | `reports/e05/calib/` |
| **E05-label** | Does density add information beyond the label? | DONE | In uniform soft tissue almost none; in thin or mixed structures about 2x better than the label density | 212867 | `experiment/e05-anatomy` | `reports/e05/quickfix/` |
| **E05-iodine** | Simulated contrast of predicted liver phantoms | DONE, negative | Iodine cannot be represented: 78-132 HU too dark in enhanced tissue | srun 2026-12-10 | `experiment/e05-anatomy` 7466436 | `reports/e05/iodine_check/` |
| **E05-3d** | 3D failure renders | DONE, qualitative | 4 phantom cases public; 3 clinical cases private | 212855, 212856 | `experiment/e05-anatomy` | `reports/e05/failure3d/` |
| **E05-recon** | Reconstruction shift using challenge participants' images | **DROPPED by the owner** | Outside the permitted data; numbers are not used here. First run also had a cache bug | 212810, 212836 | `experiment/e05-anatomy` | journal only (`state/experiments/e05.md`) |

## 6. Clinical CT (exploratory, no ground truth)

| ID | What was tried | Status | Outcome | Jobs | Code | Evidence |
|---------|--------------------|------------|----------------------------------|-------------|--------------|----------------------|
| **RC-infer** | Inference on 54 thin-slice chest CT series | DONE, plausibility only | 3D models give sensible anatomy on contrast CT; aorta agreement 0.76 | 206032, 206049, 206080, 206110 | `experiment/realct-inference` | `reports/realct/` |
| **RC-organ** | Organ densities and agreement against TotalSegmentator | DONE, plausibility only | Lungs 0.94, aorta 0.77; sternum, scapula, esophagus 0.25-0.40 (thorax) | 212807, 212867 | `experiment/e05-anatomy` | `reports/e05/realct/`, `pres/tables.json` |
| **RC-sim** | Predicted phantom to simulated CT to real CT | DONE, PRELIMINARY | Muscle about 65 HU below the real scan; no iodine; noise about 2x. LEAP-based simulator, not DukeSim | 206106-206108, 206111 | `experiment/realct-inference` | `reports/realct/simct_u5a_wide/` |
| **RC-show** | Showcase package and renders | DONE, qualitative | 3 TrueCT + 3 clinical cases; banding from slab seams seen in predicted density, unresolved | 206226-206304 | `experiment/realct-inference` | `$W/results/realct/showcase/` |

## 7. Held-out evaluation (E04)

| ID | What was tried | Status | Outcome | Jobs | Code | Evidence |
|---------|--------------------|------------|----------------------------------|-------------|--------------|----------------------|
| **E04** | Locked test on 11 blinded COPD subjects | **NOT STARTED** | No test metric exists. No frozen-model file was written. No model output for any test subject was found on the cluster | - | - | `state/experiments/e04.md` |

## 8. Archive: 2D and 2.5D U-Nets (E02)

| ID | What was tried | Status | Outcome | Jobs | Code | Evidence |
|---------|--------------------|------------|----------------------------------|-------------|--------------|----------------------|
| **u1_s11, u2_s11, u3_s11** | 2D U-Nets: density, class, joint (A01) | DONE | Joint: MAE 0.0233, material Dice 0.934 | 204988, 204990, 204992 (smokes), 204993, 204994 | `experiment/e02-unet` | `reports/e02/per_subject/` |
| **u1f, u2f, u3f (seeds 11, 22, 33)** | Loss also on outside-body air | DONE, negative | Material Dice -0.024 in 10/10; seed SD about 0.0005 in MAE and Dice | 204996 (stalled), 205119 | `experiment/e02-unet` | same |
| **u4f_s11** | 2.5D, 5 slices, fov loss (A04) | DONE | Compare with u3f_s11 only: MAE -0.0025, material Dice +0.022, 10/10 | 204996, 205119 | `experiment/e02-unet` | same |

## 9. Plan ablations: final disposition

| ID | What was tried | Status | Outcome | Jobs | Code | Evidence |
|---------|--------------------|------------|----------------------------------|-------------|--------------|----------------------|
| **A01** | Target representation | DONE | 2D only: joint heads match or slightly beat single heads | - | - | - |
| **A02** | Point baselines vs U-Net | DONE | U-Net better in 10/10 | - | - | - |
| **A03** | Filtered calibration vs U-Net | DONE | U-Net better in 10/10 | - | - | - |
| **A04** | 2D, 2.5D, 3D context | DONE, confounded | 3D differs from 2D in network, normalisation, sampling and voxels seen; u5a_small controls parameter count only | - | - | - |
| **A05** | Density loss | NOT RUN | Owner decision 2026-11-16 | - | - | - |
| **A06** | CE vs CE + Dice | DONE | u5a_dice | - | - | - |
| **A07** | Label-to-table density | PARTIAL | Not run as planned; E05-label is an exploratory proxy | - | - | - |
| **A08** | U-Net vs diffusion | DONE as a pilot | Not compute-matched | - | - | - |
| **A09** | DDIM steps | DONE | 25 > 50 > 100 in error; 100 not saturated | - | - | - |
| **A10** | One sample vs mean of 4 | DONE | Mean lowers MAE by 0.006 at 100 steps | - | - | - |
| **A11** | Training-set size | NOT RUN | Owner decision | - | - | - |
| **A12** | Noise and blur robustness | PARTIAL | Noise and HU shift on VAL (E05-calib); blur never run; TEST version belongs to E04 | - | - | - |
| **A13** | Residual, attention | PARTIAL | Residual: no gain; attention not run | - | - | - |
| **A14** | Resolution | NOT RUN | Conditional; never triggered | - | - | - |
| **A15** | Target construction | NOT RUN | Conditional; never run | - | - | - |
| **A16** | Reconstruction variant | NOT APPLICABLE | One reconstruction per subject | - | - | - |
| **A17** | Noise and blur augmentation | NOT RUN | No model used any augmentation | - | - | - |
| **A18** | Metadata conditioning | NOT RUN | Recons carry no metadata | - | - | - |
| **A19** | Seeds | PARTIAL | Three seeds for 2D fov models only; waived for 3D by the owner | - | - | - |

## 10. Phase III: phantom physics (E06-E11)

| ID | What was tried | Status | Outcome | Jobs | Code | Evidence |
|---|---|---|---|---|---|---|
| **E06** | Literature tissue table; attenuation engine; sensitivity | DONE | 127 rows; DukeSim tables reproduced < 0.005 HU; soft-tissue HU = density | 215042 | `experiment/e11-multicohort` | `reports/e06/` |
| **E07** | Reference vs learned personalisation, R0-R8, 7 models | DONE | Whole-lung recovery is anatomy; real personalisation for emphysema and fat only | 215043, 215052, 215055, 215060, 215274, 215277 | `experiment/e11-multicohort` | `reports/e07/personalization.csv` |
| **E08** | Recon audit, clinical confounders, organ covariance | PARTIAL | Recon ~74 keV + per-phantom offset; homogeneous-insert simulations (E08.1) not run | - | `experiment/e11-multicohort` | `reports/e08/` |
| **E09** | Organ calibration, empirical Bayes, local heterogeneity, LOO calibration | DONE | Offset-only calibration safe; soft tissue not recoverable (recon error > true spread) | 215276 | `experiment/e11-multicohort` | `reports/e09/`, `reports/e11/calibration_loo.csv` |
| **E10** | Emphysema sensitivity, paired virtual imaging, lesions | DONE | LAA-950 moves 4.6 pp on identical anatomy; +5.6-9.4 pp after noise; iodine read as mass | 215044, 215045, 215275, 215278 | `experiment/e11-multicohort` | `reports/e10/` |
| **E11** | Multi-cohort training: 6 new models (M-LUNG..M-ALL-long@125k), matrix, clinical transfer | DONE | Diversity teaches added anatomy only; disease personalisation needs diseased patients; multi-cohort models more kernel-dependent clinically | 215058, 215271-215293 | `experiment/e11-multicohort` | `reports/e11/` |
| **E04** | Locked held-out evaluation | NOT RUN | Protocol recommended on the Phase III page; awaiting authorisation | - | - | - |
