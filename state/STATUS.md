# TrueCT COPD density research — current status

**Plan:** `plans/plan-001.yaml`. **Updated:** 2027-01-01.

## Current phase: Phase III — patient-specific physical modelling of phantoms (owner briefs 2026-12-30, 2027-01-01)

**State: analysis complete, report published; E04 not authorised (blinded, unrun). No training running.**
Branch `experiment/e11-multicohort` (worktree `.worktrees/e11`; code `experiments/e06..e11`), evidence `reports/e06..e11`;
journal `state/experiments/p3.md`; report `docs/report/chapters/phantoms.qmd` (+ supplement §sec-s-p3, findings).

| Item | State | Evidence |
|---|---|---|
| E11 models | 7 done: M-COPD (u5a_wide), M-LUNG, M-LIVER, M-CHEST, M-ALL, M-MIX46, M-ALL-long stopped at 125k (`step_125000.pt`, sha256 in journal; LR not annealed) | `checkpoints/e11/`, 215058 |
| E11.3 matrix, H1–H7 | Done; design table says what each comparison isolates (one seed) | `reports/e11/paired_vs_ref.csv`, report §sec-p3-size |
| E07/E09 personalisation + ρ = ρ_ref + Δρ + ε decomposition, LOO calibration, E09.3 local heterogeneity | Done, 7 models, same 29 VAL phantoms | `reports/e11/pers_summary.csv`, `calibration_loo.csv`, `reports/e07/personalization.csv` |
| E10.5 lesions | Done, 7 models | `reports/e10/lesion_size_summary.csv` |
| F15 clinical | Done for M-COPD, M-CHEST, M-ALL (60 cases); M-MIX46 + M-ALL-long running (215291 → measures 215292/3, `results/e11/clinx`) | `reports/e11/clin_*.csv` |
| Figures | F01–F20 (F19 = matched model views; 3D renders from Phase II) | `docs/report/figures/e06..e11` |
| Final assessment, costs, E04 protocol | Written (report §sec-p3-final) | — |

**Key results:** better MAE ≠ better personalisation (M-MIX46 ≈ M-ALL MAE; emphysema gain −0.01 vs 0.60); whole-lung
recovery is anatomy; real personalisation only for emphysema/fat (slope ≈ 0.45); uniform soft tissue: reference enough
(true spread ±1.5% < recon per-scan offset); M-ALL-long closes 65% of M-ALL's chest gap; offset-only calibration
de-shrinks safely; clinical behaviour of multi-cohort models is kernel-driven.

**Next (owner decision):** authorise E04 with the recommended protocol, or run the ranked next experiments
(1 residual learning around references + offset calibration; 2 phantom variability; 3 seeds/annealing).
Open cleanup: registry builder (`scripts/build_registry.py`) fails on 126 unregistered slide/CVIT figures; Phase III rows added by hand.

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
| E04 held-out evaluation | Not started; protocol recommended (phantoms.qmd §sec-p3-final) | [e04](experiments/e04.md) |
| E05 anatomy/generalisation (exploratory) | Done (exploratory; CVIT presentation page 2026-12-11; patient-specific physics 2026-12-17: emphysema density ranked r 0.98 on interior voxels but shrunk, slope 0.44; ~1% soft-tissue differences not recovered; texture placed correctly, amplitude ~0.5; CVIT assets + ICRU 46 comparison 2026-12-17: phantom soft tissue within 1% of ICRU 46, phantom bone labels are NOT ICRU bone (rib cortex 0.96 vs 1.92, trabecular 0.97 vs spongiosa 1.18); clinical transfer analysis 2026-12-18: lungs transfer, spine/ribs/trachea definition-limited, sternum/esophagus/scapula/aorta fail; drivers contrast, missing anatomy classes, dense lungs, bone HU shift, lung prior regression): organ-wise VAL, real-CT organ distributions, LungLesions/LiverLesions zero-shot, calibration stress, 3D failure renders + airway-metric correction; challenge-participant recons dropped (owner) | [e05](experiments/e05.md) |

## Open owner questions

`questions.md` (Q1–Q9); defaults are being followed. 10313 is development-exposed: never in validation/test.
