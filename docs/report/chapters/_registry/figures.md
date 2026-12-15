## Model comparison (3D)

![3D U-Net ablations: paired difference from the 75k reference, with 95% bootstrap intervals over subjects. *COPD VAL, 10 subjects.* [SVG](../figures/registry/e02_3d_ablations.svg).](../figures/registry/e02_3d_ablations.png){loading="lazy" group="Model co"}

![Validation curves of the three main 3D U-Nets. *COPD VAL, 10 subjects.* [SVG](../figures/registry/e02_3d_curves.svg).](../figures/registry/e02_3d_curves.png){loading="lazy" group="Model co"}

![Diffusion against the 3D U-Net: error, histogram distance and sharpness by number of DDIM steps. *COPD VAL, 64-slice slab.* **Caution:** Pilot; not compute-matched. Not comparable with whole-volume numbers. [SVG](../figures/registry/e03_diffusion.svg).](../figures/registry/e03_diffusion.png){loading="lazy" group="Model co"}

## COPD phantoms: qualitative

![CT, material and density, truth against the 3D U-Net: lowest density MAE (0.0145), almost no emphysema. *COPD VAL, subject 19228.* [SVG](../figures/present/fig1_qualitative_copd_19228.svg).](../figures/present/fig1_qualitative_copd_19228.png){loading="lazy" group="COPD pha"}

![CT, material and density, truth against the 3D U-Net: severe emphysema (61% of lung). *COPD VAL, subject 21400.* [SVG](../figures/present/fig1_qualitative_copd_21400.svg).](../figures/present/fig1_qualitative_copd_21400.png){loading="lazy" group="COPD pha"}

![CT, material and density, truth against the 3D U-Net: highest density MAE (0.0235). *COPD VAL, subject 14023.* [SVG](../figures/present/fig1_qualitative_copd_14023.svg).](../figures/present/fig1_qualitative_copd_14023.png){loading="lazy" group="COPD pha"}

![3D surfaces of the phantom truth (left) and the phantom recovered by the 3D U-Net (right). *COPD VAL, subject 21400.*](../figures/present/render_copd_21400.png){loading="lazy" group="COPD pha"}

![3D surfaces of the phantom truth (left) and the phantom recovered by the 3D U-Net (right). *COPD VAL, subject 19228.*](../figures/present/render_copd_19228.png){loading="lazy" group="COPD pha"}

![3D U-Net prediction, phantom truth and TotalSegmentator, with surface and density renders. *COPD VAL, subject 24803.*](../figures/e05/render_24803_oblique.jpg){loading="lazy" group="COPD pha"}

## COPD phantoms: quantitative

![3D U-Net against the intensity baselines: material Dice and density MAE per subject. *COPD VAL, 10 subjects.* [SVG](../figures/present/fig2_baselines.svg).](../figures/present/fig2_baselines.png){loading="lazy" group="COPD pha"}

![Dice and density MAE per structure, with the corrected airway definition. *COPD VAL, 10 subjects.* [SVG](../figures/present/fig3_organs.svg).](../figures/present/fig3_organs.png){loading="lazy" group="COPD pha"}

![Subject-mean density, predicted against true, with the constant baseline. *COPD, LungLesions and LiverLesions VAL.* [SVG](../figures/present/fig6_individual_density.svg).](../figures/present/fig6_individual_density.png){loading="lazy" group="COPD pha"}

![Subject-level recovery of mean density in pure voxels. *COPD VAL, 10 subjects.* **Caution:** Pure voxels only, so values differ from the figure above, which uses all voxels.](../figures/e05/organ_recovery.png){loading="lazy" group="COPD pha"}

![Distributions of true and predicted density by organ. *COPD VAL, 10 subjects.*](../figures/e05/organ_hist_val.png){loading="lazy" group="COPD pha"}

## Other phantom cohorts

![Material Dice and density MAE per subject in three cohorts, without retraining. *COPD, LungLesions, LiverLesions VAL.* **Caution:** LiverLesions Dice covers 75% of voxels; its MAE is dominated by uniform abdomen. [SVG](../figures/present/fig4_cohorts.svg).](../figures/present/fig4_cohorts.png){loading="lazy" group="Other ph"}

![The same structures across cohorts. *COPD, LungLesions, LiverLesions VAL.* [SVG](../figures/present/fig4_cohorts_structures.svg).](../figures/present/fig4_cohorts_structures.png){loading="lazy" group="Other ph"}

![Zero-shot slices through the largest lesion. *LungLesions VAL, 22405.* [SVG](../figures/present/fig4_qualitative_lunglesions_22405.svg).](../figures/present/fig4_qualitative_lunglesions_22405.png){loading="lazy" group="Other ph"}

![Truth and recovered phantom; the lesion is labelled as vessel. *LungLesions VAL, 22405.*](../figures/present/render_lunglesions_22405.png){loading="lazy" group="Other ph"}

![Zero-shot slices; abdominal organs (grey) are predicted as soft tissue. *LiverLesions VAL, pt89.* [SVG](../figures/present/fig4_qualitative_liverlesions_pt89.svg).](../figures/present/fig4_qualitative_liverlesions_pt89.png){loading="lazy" group="Other ph"}

![Failure case: the iodinated blood pool is lost and bone appears on the kidneys. *LiverLesions VAL, pt89.*](../figures/present/render_liverlesions_pt89.png){loading="lazy" group="Other ph"}

![Shared organs in three cohorts (E05 version). *COPD, LungLesions, LiverLesions VAL.* **Caution:** Check against the corrected tables: liver airway values were a scoring artefact.](../figures/e05/cohorts_shared_organs.png){loading="lazy" group="Other ph"}

![Predicted against true density by organ; abdominal organs all land near the muscle value. *COPD and LiverLesions VAL.*](../figures/e05/density_vs_labels.png){loading="lazy" group="Other ph"}

## Failure modes in 3D

![Truth surface of aorta coloured by mean density error (±0.1 g/cm³). *LiverLesions VAL, pt152.* **Caution:** "Aorta" is organ ID 25, a whole iodinated blood-pool tree.](../figures/e05/failure3d/liverlesions_pt152__density_aorta.png){loading="lazy" group="Failure "}

![Truth surface of cartilage coloured by mean density error (±0.1 g/cm³). *LiverLesions VAL, pt152.*](../figures/e05/failure3d/liverlesions_pt152__density_cartilage.png){loading="lazy" group="Failure "}

![Truth surface of kidney coloured by mean density error (±0.1 g/cm³). *LiverLesions VAL, pt152.*](../figures/e05/failure3d/liverlesions_pt152__density_kidney.png){loading="lazy" group="Failure "}

![Truth surface of liver lesion coloured by mean density error (±0.1 g/cm³). *LiverLesions VAL, pt152.*](../figures/e05/failure3d/liverlesions_pt152__density_liver_lesion.png){loading="lazy" group="Failure "}

![Segmentation of aorta: grey both, red missed, blue false positive. *LiverLesions VAL, pt152.* **Caution:** "Aorta" is organ ID 25, a whole iodinated blood-pool tree.](../figures/e05/failure3d/liverlesions_pt152__seg_aorta.png){loading="lazy" group="Failure "}

![Truth surface of aorta coloured by mean density error (±0.1 g/cm³). *LiverLesions VAL, pt89.* **Caution:** "Aorta" is organ ID 25, a whole iodinated blood-pool tree.](../figures/e05/failure3d/liverlesions_pt89__density_aorta.png){loading="lazy" group="Failure "}

![Truth surface of cartilage coloured by mean density error (±0.1 g/cm³). *LiverLesions VAL, pt89.*](../figures/e05/failure3d/liverlesions_pt89__density_cartilage.png){loading="lazy" group="Failure "}

![Truth surface of kidney coloured by mean density error (±0.1 g/cm³). *LiverLesions VAL, pt89.*](../figures/e05/failure3d/liverlesions_pt89__density_kidney.png){loading="lazy" group="Failure "}

![Truth surface of liver lesion coloured by mean density error (±0.1 g/cm³). *LiverLesions VAL, pt89.*](../figures/e05/failure3d/liverlesions_pt89__density_liver_lesion.png){loading="lazy" group="Failure "}

![Segmentation of aorta: grey both, red missed, blue false positive. *LiverLesions VAL, pt89.* **Caution:** "Aorta" is organ ID 25, a whole iodinated blood-pool tree.](../figures/e05/failure3d/liverlesions_pt89__seg_aorta.png){loading="lazy" group="Failure "}

![Truth surface of lung lesion coloured by mean density error (±0.1 g/cm³). *LungLesions VAL, 18430.*](../figures/e05/failure3d/lunglesions_18430__density_lung_lesion.png){loading="lazy" group="Failure "}

![Truth surface of pulmonary vessels coloured by mean density error (±0.1 g/cm³). *LungLesions VAL, 18430.*](../figures/e05/failure3d/lunglesions_18430__density_pulmonary_vessels.png){loading="lazy" group="Failure "}

![Segmentation of airways: grey both, red missed, blue false positive. *LungLesions VAL, 18430.* **Caution:** Speckle on the torso is the body-surface shell, not airway.](../figures/e05/failure3d/lunglesions_18430__seg_airways.png){loading="lazy" group="Failure "}

![Segmentation of pulmonary vessels: grey both, red missed, blue false positive. *LungLesions VAL, 18430.*](../figures/e05/failure3d/lunglesions_18430__seg_pulmonary_vessels.png){loading="lazy" group="Failure "}

![Truth surface of lung lesion coloured by mean density error (±0.1 g/cm³). *LungLesions VAL, 18515.*](../figures/e05/failure3d/lunglesions_18515__density_lung_lesion.png){loading="lazy" group="Failure "}

![Truth surface of pulmonary vessels coloured by mean density error (±0.1 g/cm³). *LungLesions VAL, 18515.*](../figures/e05/failure3d/lunglesions_18515__density_pulmonary_vessels.png){loading="lazy" group="Failure "}

![Segmentation of airways: grey both, red missed, blue false positive. *LungLesions VAL, 18515.* **Caution:** Speckle on the torso is the body-surface shell, not airway.](../figures/e05/failure3d/lunglesions_18515__seg_airways.png){loading="lazy" group="Failure "}

![Segmentation of pulmonary vessels: grey both, red missed, blue false positive. *LungLesions VAL, 18515.*](../figures/e05/failure3d/lunglesions_18515__seg_pulmonary_vessels.png){loading="lazy" group="Failure "}

## Robustness

![Change in mean predicted density per organ under HU shift and noise. *COPD VAL, 10 subjects.* **Caution:** Includes the 2D model.](../figures/e05/calib_stress.png){loading="lazy" group="Robustne"}

## Clinical CT: aggregate plots only

![Agreement with TotalSegmentator per scan, thorax slices. *54 clinical series.* **Caution:** Agreement, not accuracy. [SVG](../figures/present/fig5_realct_dice.svg).](../figures/present/fig5_realct_dice.png){loading="lazy" group="Clinical"}

![Predicted density in clinical organs against synthetic training truth. *54 clinical series and 46 training phantoms.* **Caution:** No density truth exists for clinical CT. [SVG](../figures/present/fig5_realct_density.svg).](../figures/present/fig5_realct_density.png){loading="lazy" group="Clinical"}

![Density distributions in TotalSegmentator organ cores. *54 clinical series, COPD TRAIN and VAL.* **Caution:** Includes the 2D model; no clinical truth.](../figures/e05/dist_density_ts_organs.png){loading="lazy" group="Clinical"}

![CT-value distributions in the same organ cores. *54 clinical series, COPD TRAIN.*](../figures/e05/dist_hu_ts_organs.png){loading="lazy" group="Clinical"}

![Contrast level and lung HU against predicted density. *54 clinical series.*](../figures/e05/realct_covariates.png){loading="lazy" group="Clinical"}

## Archive: figures that include 2D models

![Density, error and class for truth, lookup table, 2D and 3D models. *COPD VAL, subject 14023.*](../figures/e05/maps_14023_axial.jpg){loading="lazy" group="Archive:"}

![Density, error and class for truth, lookup table, 2D and 3D models. *COPD VAL, subject 19228.*](../figures/e05/maps_19228_axial_low.jpg){loading="lazy" group="Archive:"}

![Density, error and class for truth, lookup table, 2D and 3D models. *COPD VAL, subject 21400.*](../figures/e05/maps_21400_coronal.jpg){loading="lazy" group="Archive:"}

![Zero-shot maps through the largest lesion, 2D and 3D. *LungLesions VAL, 22405.*](../figures/e05/cohort_lunglesions_22405_axial.jpg){loading="lazy" group="Archive:"}

![Zero-shot maps, axial, 2D and 3D. *LiverLesions VAL, pt89.*](../figures/e05/cohort_liverlesions_pt89_axial.jpg){loading="lazy" group="Archive:"}

![Zero-shot maps, coronal, 2D and 3D. *LiverLesions VAL, pt89.*](../figures/e05/cohort_liverlesions_pt89_coronal.jpg){loading="lazy" group="Archive:"}

![Organ Dice, MAE and bias for all models. *COPD VAL, 10 subjects.* **Caution:** Made before the airway correction; airway column is outdated.](../figures/e05/organ_heatmap.png){loading="lazy" group="Archive:"}

![Per-subject spread by organ. *COPD VAL, 10 subjects.* **Caution:** Made before the airway correction; airway values are outdated.](../figures/e05/organ_subjects.png){loading="lazy" group="Archive:"}

![Error against boundary fraction, pure and boundary error, Dice against material recall. *COPD VAL, 10 subjects.* **Caution:** Made before the airway correction.](../figures/e05/organ_explain.png){loading="lazy" group="Archive:"}

## Not on this website

- `reports/e05/figures/maps_14023_axial_low.jpg`: Additional map plane, in the repository only. *COPD VAL, subject 14023.* **Caution:** Includes the 2D model.

- `reports/e05/figures/maps_14023_coronal.jpg`: Additional map plane, in the repository only. *COPD VAL, subject 14023.* **Caution:** Includes the 2D model.

- `reports/e05/figures/maps_19228_axial.jpg`: Additional map plane, in the repository only. *COPD VAL, subject 19228.* **Caution:** Includes the 2D model.

- `reports/e05/figures/maps_19228_coronal.jpg`: Additional map plane, in the repository only. *COPD VAL, subject 19228.* **Caution:** Includes the 2D model.

- `reports/e05/figures/maps_21400_axial.jpg`: Additional map plane, in the repository only. *COPD VAL, subject 21400.* **Caution:** Includes the 2D model.

- `reports/e05/figures/maps_21400_axial_low.jpg`: Additional map plane, in the repository only. *COPD VAL, subject 21400.* **Caution:** Includes the 2D model.

- `$W/results/e02/<run>/overlay_<step>_10379.png`: Training-time overlay for every run and validation step. *COPD VAL, subject 10379.*

- `$W/results/realct/showcase/renders/`: Composed showcase figures and panels. *3 TrueCT VAL and 3 clinical cases.* **Caution:** Contains clinical cases: do not publish.

- `$W/private/cvit_pres/`: Clinical slices and renders for talks. *RealCT-P26-s04, RealCT-P51-s04.* **Caution:** Patient-derived: never commit or upload.

- `$W/private/e05_failure3d/`: Clinical failure volumes and renders. *RealCT-P26-s04, P34-s06, P51-s04.* **Caution:** Patient-derived: never commit or upload.
