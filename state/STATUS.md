# TrueCT COPD density research — current status

**Plan:** `plans/plan-001.yaml`. **Updated:** 2026-12-30.

## Current phase: Phase III — patient-specific physical modelling of phantoms (owner request 2026-12-30)

Experiments E06–E11 (owner brief: E11 multi-cohort training, E06 tissue variability, E07 reference vs learned,
E08 biological vs imaging variability, E09 reference-informed estimation, E10 disease modelling). E04 not authorised.
Branch `experiment/e11-multicohort` (worktree `.worktrees/e11`; code `experiments/e06..e11`), evidence `reports/e06..e11`.

| Exp | State | Jobs / evidence |
|---|---|---|
| E11.0 data audit | Done: targets for all cohort TRAIN subjects; QC rule (revised before model output); final 46/10, 45/10, 44/9 | 215040/41/48; `reports/e11`, journal p3.md |
| E11.2 training | Running: two 4-GPU queues on node003 (A: M-ALL, M-LUNG done; M-MIX46 running; B: M-CHEST, M-LIVER done; M-ALL-long running), 0.70 s/it, ~14.6 h per model; VAL inference after each | 215058 |
| E11.3/E07/E10.5 for M-CHEST, M-ALL | Done 2026-12-31: M-CHEST ≈ M-COPD on COPD, learns lesion class; M-ALL fixes LiverLesions (MAE −35%, organ iodine) but +11% MAE on COPD (exposure confound; M-ALL-long/M-MIX46 pending). Report §Multi-cohort | 215078–215081; `reports/e11`, `reports/e07`, `reports/e10/lesions_*` |
| E11 M-LUNG, M-LIVER eval | Done 2026-12-31: specialists win on own cohort; M-ALL = M-LIVER on liver; liver specialist fixes lesion iodine, M-ALL does not | 215130/31, 215136/37 |
| E10.4 paired virtual imaging | Done: 10 COPD val, 3 arms × 7 acquisitions; LAA−950 depends on tissue model × dose × kernel | srun overlap in 215058; `reports/e10/vit_*` |
| F15 clinical transfer | Running: 4 e11 models on 60 Phase II external cases (`experiments/e11/clin.py`, snapshot e11-<clin commit>, steps in 215058 with --overlap) | 215058 steps |
| Plan change (owner OK 2026-12-31) | Evaluate M-ALL-long at ≈115k updates (COPD exposure > M-CHEST) instead of waiting for 225k | — |
| E06 | Done: literature table, attenuation engine (exact vs DukeSim), sensitivity, F03/F04 | `reports/e06` |
| E08 | Done: recon = 74 keV + offset −35 HU + gain 0.93; offsets in projections, E_eff rises with body size; clinical confounders; covariance | `reports/e08` |
| E09 organ level | Done: CT reveals per-patient density only for emphysema (gain 0.78), fat, partly muscle; σ ≫ τ elsewhere | `reports/e09` |
| E10.1–.3 | Done: emphysema one density per phantom; LAA−950 of truth is a threshold test; clinical-calibrated lungs overshoot tail | `reports/e10` |
| E07 | M-COPD stats done (215060); analysis running; new models after training | `reports/e07` |
| E10.4 / E08.1 sim | Pending GPU (drishya v3 + LEAP) | — |

Report page `docs/report/chapters/phantoms.qmd` (published incrementally).

## Previous phase (2026-12-28)

**HU variability, TrueCT vs clinical CT (owner request 2026-12-28): done.** Report `report.qmd#sec-huvar`, details
`supplement.qmd#sec-s-huvar`, evidence `reports/e05/huvar/` (branch `experiment/e05-anatomy`, `huvar.py`, `huvar_summary.py`).
- Phantoms follow "±15 HU" (soft tissue SD 7–10 HU, independent organs; emphysema −950 ± 18; iodine fixed; no fatty liver).
- Clinical (CT-RATE NC n=1,180; Merlin venous n=2,590) differ by organ: blood/spleen/kidney spread 0.6–0.7× TrueCT,
  muscle/fat/lungs 1.5–1.9×, bone 6.6×; steatosis −32 HU; phantom lungs ~150 HU too dense at matched volume;
  TrueCT recon reads soft tissue −31 to −35 HU and bone −142 HU vs its own 64 keV truth and adds more spread than the
  tissue model. Training-data limits explain much of the clinical failure; network shrinkage is a separate limit.
- **Next:** decide between phantom re-parameterisation (lung density, bone/muscle spread, fatty liver, variable iodine)
  and HU harmonisation of input; shrinkage fixes on saved predictions; then E04.


**Earlier (Phase II, owner request 2026-12-27): characterise the wide 3D U-Net on existing predictions. Done.** Report restructured:
`docs/report/chapters/report.qmd` (question-organised), `supplement.qmd` (old sections, full tables), `assets.qmd` (slides).
Evidence `reports/e05/phase2/` (branch `experiment/e05-anatomy`); journal `experiments/e05.md` (Phase II section).

- Key results: grid floor dominates textured-tissue error vs the 0.25 mm phantom; patient differences shrunk (emphysema slope
  0.46, soft tissue 0-0.3) although raw CT carries them (fat, emphysema slope ~1); constant beats U-Net inside uniform tissue;
  small lesions lose contrast; CT-RATE: ~16% of normal lung labelled emphysema (phantom lung HU calibration); Merlin: steatosis
  lowers liver HU by 25 but not predicted density.
- **Next:** test shrinkage fixes without new architecture (post-hoc calibration of subject means, organ-mean loss term,
  label-aware smoothing) on saved predictions; then freeze and run E04.

## Earlier phase

**Consolidation (owner request 2026-12-15): done.** No new experiments. Start from `docs/report/chapters/report.qmd`
(full report) and `findings.qmd`; registries in `reports/registry/`. Site rendered locally; not yet published.

- **E04 was never started: there is no held-out result.** No model output exists for any test subject.
- E03 diversity, histogram and sharpness metrics are **not** pending: they are in `reports/e03/d1b_eval_80000.json`.
  D1b loses on MAE but is closer to truth in density histogram and sharpness (report, section on diffusion).
- E02 reference learning rate is 1e-3 (the e02 journal's "keep lr 1e-4" is a slip).
- Other corrections to older text: report, section "Discrepancies found in this audit".

**Next:** freeze models and the corrected airway definition in writing, then run E04 once. Text below is the state
before consolidation.

## Established (evidence in `reports/e00/`, details in `experiments/e00.md`)

- 67/67 subjects paired; recon DICOMs carry no geometry → geometry from registration to phantom.
- Alignment fitted for all 67 (same orientation everywhere, r 0.964–0.990); 8 overlays checked by eye, all aligned.
  No exclusions.
- CT-grid training targets built for all 67 (`$W/results/e00/targets/`, 162 GB): density, majority class,
  purity, point label, valid mask. CT vs ideal 70 keV r 0.946–0.985.
- Reusable NIfTI dataset written to `/scratch/railabs/yb107/Datasets/TrueCT/derived/copd_nifti/` (owner-
  authorized; README, subjects.tsv, labels.tsv, code). Copies of the docs in `reports/e00/copd_nifti/`.
- Bug fixed: organ_pt was 0 instead of 255 outside the phantom (7ace4e9; training masks unaffected).

## Next action (history before consolidation)

1. ~~Freeze split~~ done: `configs/splits_copd.json` (46/10/11, stratified, seed 20261112, 10313 in train, no exclusions). Test IDs are not to be looked at until E04.
2. ~~FOV check~~ done: recon is a disc; eval/training region limited to r < 375 px (2d6bcc4).
3. E01 done (B3 density MAE 0.053, B4 material Dice 0.345). E02 seed-11 U3: 0.023 / 0.934. E02 2D runs done (reports/e02/validation_compare.json): fov loss costs in-body accuracy (material Dice -0.024, 10/10) -> keep body loss; 2.5D context and 3D help most on thin structures; U5 3D final (job 205034): density MAE 0.0207, material Dice 0.958, 19-class 0.839, best so far (10/10 density vs 2D). U5 ablations: capacity matters; Dice loss, w_cls 0.3 and 160^3 patches do not help the primary metrics; Batch 3 (2026-11-17): u5a_wide (filters x1.5) is the new best, 0.0201 / 0.961 / 0.845 at 75k (10/10 better than ref on density and material); lr 3e-4 and residual blocks do not help. A05/A11/A13-att cancelled by owner (material Dice > 0.95; focus on methods). E03 D1 pilot trained (80k) but sampling fails: MAE ~0.3 vs U5 0.02 (eps-prediction + linear schedule, high-t x0 not learned; diag 206091); D1b (v-prediction + zero-terminal-SNR) training, 206105 on node004; at 10k steps the offset is gone (one-patch DDIM100 MAE 0.031 vs D1 ~0.3). Real-CT plausibility test done (54 DUHS series, [realct](experiments/realct.md)): orientation correct 53/53; 3D models transfer to contrast CT (aorta Dice vs TotalSeg 0.78, soft-tissue densities ~1.0-1.05), 2D models do not (call 24-29% of aorta bone); lung density ~0.075 above 1+HU/1000, cause unknown. u5a_wide added; drishya-v3 simulated CT from u5a_wide predictions (54 cases): soft tissue ~55-65 HU below real (model ~-28, simulator ~-30 vs ideal 70 keV), no iodine, noisy-sim noise ~2x real. D1b done (MAE 0.0258 vs U5 0.0232, e03.md). Next: E03 diversity/boundary/histogram metrics, A07 lookup-density eval, freeze E02 models (u5a_wide candidate).
   HPC style: one job reserving many cores/GPUs, parallel inside (owner preference).

## Experiments

| Study | Current state | Journal |
|---|---|---|
| E00 data qualification | Targets + NIfTI done; split frozen | [e00](experiments/e00.md) |
| E01 calibration | Done (validation) | [e01](experiments/e01.md) |
| E02 U-Net | Done (validation); best u5a_wide; not frozen | [e02](experiments/e02.md) |
| E03 conditional diffusion | D1b done: DDIM100 4-sample mean MAE 0.0258 vs U5 0.0232 (U5 better 9/10); metrics complete; not compute-matched, not frozen | [e03](experiments/e03.md) |
| E04 held-out evaluation | Not started | [e04](experiments/e04.md) |
| E05 anatomy/generalisation (exploratory) | Done (exploratory; CVIT presentation page 2026-12-11; patient-specific physics 2026-12-17: emphysema density ranked r 0.98 on interior voxels but shrunk, slope 0.44; ~1% soft-tissue differences not recovered; texture placed correctly, amplitude ~0.5; CVIT assets + ICRU 46 comparison 2026-12-17: phantom soft tissue within 1% of ICRU 46, phantom bone labels are NOT ICRU bone (rib cortex 0.96 vs 1.92, trabecular 0.97 vs spongiosa 1.18); clinical transfer analysis 2026-12-18: lungs transfer, spine/ribs/trachea definition-limited, sternum/esophagus/scapula/aorta fail; drivers contrast, missing anatomy classes, dense lungs, bone HU shift, lung prior regression): organ-wise VAL, real-CT organ distributions, LungLesions/LiverLesions zero-shot, calibration stress, 3D failure renders + airway-metric correction; challenge-participant recons dropped (owner) | [e05](experiments/e05.md) |

## Open owner questions

`questions.md` (Q1–Q9); defaults are being followed. 10313 is development-exposed: never in validation/test.
