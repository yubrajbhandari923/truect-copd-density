These are standalone images for the CVIT talk, to be placed into Google Slides one at a time. All come from data and predictions that already existed; nothing was retrained.

- **Model:** the frozen 3D U-Net `u5a_wide`.
- **Subjects:** COPD validation subjects only, so the COPD test set is untouched. LungLesions and LiverLesions are zero-shot.
- **Colour scales:** the same density scale is used everywhere (magma, 0–1.6 g/cm³, square-root stretch so lung detail stays visible). Every material map uses the material palette of the earlier presentation figures.
- **Files:** each image comes as a PNG on white and a PNG with a transparent background. Plots also come as PDF and SVG, and every number in them is in a CSV.
- **Code:** `experiments/e05/cvit_assets.py` on branch `experiment/e05-anatomy` (commit 5ad75cd). The CSVs are also in `reports/e05/cvit/`.

## Motivation: CT → physical properties {#sec-cvit-motivation}

The subject is COPD validation phantom **21400**, with severe emphysema (61 % of the lung). All three images show the 3D U-Net run on the simulated CT.

- **CT:** the coronal slice through the middle of the body.
- **3D structures:** the predicted lungs, airways, aorta and vessels, and bone, as surfaces (marching cubes on the 1.2 mm grid).
- **Density:** the same coronal slice of the predicted mass density, shown with a colour bar.

![](../figures/cvit/s1_motivation/copd21400_ct_coronal.png){width=30%} ![](../figures/cvit/s1_motivation/copd21400_structures3d_pred_transparent.png){width=30%} ![](../figures/cvit/s1_motivation/copd21400_density_pred_coronal.png){width=30%}

Downloads:

  - CT, coronal: [PNG](../figures/cvit/s1_motivation/copd21400_ct_coronal.png), [transparent PNG](../figures/cvit/s1_motivation/copd21400_ct_coronal_transparent.png)
  - 3D predicted structures: [PNG](../figures/cvit/s1_motivation/copd21400_structures3d_pred.png), [transparent PNG](../figures/cvit/s1_motivation/copd21400_structures3d_pred_transparent.png)
  - Predicted density, with colour bar: [PNG](../figures/cvit/s1_motivation/copd21400_density_pred_coronal.png), [transparent PNG](../figures/cvit/s1_motivation/copd21400_density_pred_coronal_transparent.png)
  - Predicted density, image only: [no colourbar](../figures/cvit/s1_motivation/copd21400_density_pred_coronal_bare.png), [no colourbar, transparent](../figures/cvit/s1_motivation/copd21400_density_pred_coronal_bare_transparent.png)
  - 3D legend: [PNG](../figures/cvit/s1_motivation/legend_3d.png), [transparent PNG](../figures/cvit/s1_motivation/legend_3d_transparent.png)
  - Density colour bar: [PNG](../figures/cvit/s1_motivation/colorbar_density.png), [transparent PNG](../figures/cvit/s1_motivation/colorbar_density_transparent.png)

An earlier one-slice version of this slide (phantom 16747, axial and coronal, with a 7-group material map) is in @sec-slide-assets.

## The TrueCT phantom populations {#sec-cvit-dataset}

There is one phantom per population. The truth 3D renders use the same camera (anterior, 8° elevation) and the same millimetres per pixel, so relative sizes are real. LiverLesions phantoms cover the upper abdomen, which is why that render is smaller and shows the liver.

| Population | Subject | Ground-truth phantom (3D) | Reconstructed CT (coronal) |
|---|---|---|---|
| COPD (validation) | 21400 | ![](../figures/cvit/s2_dataset/copd_phantom3d_truth_transparent.png){width=100%} | ![](../figures/cvit/s2_dataset/copd_ct_coronal.png){width=100%} |
| LungLesions (zero-shot) | 22405 | ![](../figures/cvit/s2_dataset/lunglesions_phantom3d_truth_transparent.png){width=100%} | ![](../figures/cvit/s2_dataset/lunglesions_ct_coronal.png){width=100%} |
| LiverLesions (zero-shot) | pt89 | ![](../figures/cvit/s2_dataset/liverlesions_phantom3d_truth_transparent.png){width=100%} | ![](../figures/cvit/s2_dataset/liverlesions_ct_coronal.png){width=100%} |

- **COPD:** the coronal slice is the middle of the volume.
- **Lesion cohorts:** the coronal slice passes through the largest lesion.
- **Colours:**
  - lungs: translucent blue
  - airways: dark grey
  - aorta and vessels: red
  - bone: translucent beige
  - lesions: green
  - liver: translucent brown

Downloads:

  - COPD 21400 ground-truth 3D: [PNG](../figures/cvit/s2_dataset/copd_phantom3d_truth.png), [transparent PNG](../figures/cvit/s2_dataset/copd_phantom3d_truth_transparent.png)
  - LungLesions 22405 ground-truth 3D: [PNG](../figures/cvit/s2_dataset/lunglesions_phantom3d_truth.png), [transparent PNG](../figures/cvit/s2_dataset/lunglesions_phantom3d_truth_transparent.png)
  - LiverLesions pt89 ground-truth 3D: [PNG](../figures/cvit/s2_dataset/liverlesions_phantom3d_truth.png), [transparent PNG](../figures/cvit/s2_dataset/liverlesions_phantom3d_truth_transparent.png)
  - COPD 21400 CT, coronal: [PNG](../figures/cvit/s2_dataset/copd_ct_coronal.png), [transparent PNG](../figures/cvit/s2_dataset/copd_ct_coronal_transparent.png)
  - LungLesions 22405 CT, coronal: [PNG](../figures/cvit/s2_dataset/lunglesions_ct_coronal.png), [transparent PNG](../figures/cvit/s2_dataset/lunglesions_ct_coronal_transparent.png)
  - LiverLesions pt89 CT, coronal: [PNG](../figures/cvit/s2_dataset/liverlesions_ct_coronal.png), [transparent PNG](../figures/cvit/s2_dataset/liverlesions_ct_coronal_transparent.png)
  - 3D legend: [PNG](../figures/cvit/s2_dataset/legend_3d.png), [transparent PNG](../figures/cvit/s2_dataset/legend_3d_transparent.png)

## Tissue densities against ICRU Report 46 {#sec-cvit-icru}

![Subject-level mean density per tissue. Dashed line: ICRU Report 46 adult reference. Open markers are phantom ground truth and filled markers are the 3D U-Net. Box: interquartile range; whiskers: full range.](../figures/cvit/s3_icru/icru_comparison.png){#fig-cvit-icru}

Three different things are compared here, and they should not be confused:

- **Physical ground truth** (open markers): the density the phantom was built with.
- **A reference value** (dashed line): ICRU 46's adult population value, which is not a measurement of these subjects.
- **Clinical plausibility** (purple): the U-Net's prediction on clinical CT, which has no density truth.

How each source was measured:

- **Phantoms:** one value per subject per tissue. It is the mean over *pure* voxels of the tissue label (purity 255: the 0.6 mm voxel lies entirely inside the label, so there is no partial volume). The prediction is averaged over the same voxels. A subject needs at least 100 such voxels.
- **Clinical CT** (54 scans, anonymous IDs): the mean predicted density inside the TotalSegmentator organ, eroded by 2 voxels.
- **Tissue mapping:**
  - muscle = phantom `muscle` / clinical back muscle (TotalSegmentator `autochthon`)
  - adipose = `body`
  - blood = aorta
  - lung = parenchyma + emphysema + lung
  - liver and kidney: LiverLesions phantoms and clinical CT only
- **Not comparable** (marked "no such tissue"): the COPD and LungLesions phantoms have no liver or kidney label. Clinical CT has no adipose mask in TotalSegmentator's `total` task.

**Reference values and how they were checked.** I could not read ICRU Report 46 itself (ICRU 1992, Table A1), because it is paywalled. Each value was taken from a source that quotes it as ICRU 46, and no value was taken from another reference:

| Tissue | ICRU 46 entry | ρ (g/cm³) | Checked against |
|---|---|---|---|
| Skeletal muscle | Muscle, skeletal (adult #2) | 1.05 | FitzGerald et al. 2017, *Med Phys*, doi:10.1002/mp.12617, Table 1 ("all data from ICRU Report 46") |
| Adipose | Adipose tissue (adult #2) | 0.95 | same; adult #3 is 0.93 |
| Blood | Blood, whole (adult) | 1.06 | same |
| Liver | Liver (adult #2) | 1.06 | same |
| Kidney | Kidney (adult #2) | 1.05 | same |
| Cortical bone | Cortical bone (adult) | 1.92 | ICRP Publication 110 (2009), Table 4.1: mineral bone 1.92 g/cm³, densities from ICRU (1992) |
| Spongiosa | Spongiosa (adult); 33 % cortical bone + 67 % marrow by mass | 1.18 | Sinclair, Pafundi & Bolch, DOE NEER final report (2010), OSTI 978474: "In ICRU Report 46, Table A1, the only reference spongiosa density listed is that for the adult, namely 1.18 g cm⁻³" |
| Lung | Lung tissue (adult, healthy) | 1.05 | ICRU 44/46 tables; this is tissue without air, so it is **not comparable** to a CT lung voxel |
| Lung, inflated | — | 0.26 | Tabulated "according to ICRU 44 and 46" (QRM ICRU-tissue catalogue). **Not confirmed in Report 46 itself.** It is shown only as an orientation line. |

**Are the tissue definitions comparable?**

- **Lung:** a phantom or CT lung voxel is a mix of air and tissue, so only an inflated-lung value is comparable at all. ICRU's lung *tissue* density (1.05) is not. The inflated value depends on breath-hold and disease, so it is a weak reference.
- **Bone:** the phantom's bone labels are not ICRU cortical bone:
  - The phantom tables (E00, `reports/e00/dukesim_contract.md`) give rib cortex 0.96, spine cortex 1.38 and sternum 1.18 g/cm³. The trabecular bins are about 0.90–1.01.
  - At 0.6 mm, only the rib cortex has pure voxels. So the "cortical" panel is rib cortex, and spine cortex (1.38) does not enter it.
  - The clinical "trabecular" value is the whole eroded vertebra, which is mostly cancellous bone.
- **Muscle:** in the COPD and LungLesions phantoms, `muscle` also contains heart and other unlabelled viscera.
- **Contrast:** the LiverLesions phantoms and the clinical aorta and liver are contrast-enhanced. Iodine raises attenuation without matching the ICRU blood composition.

{{< include _present/icru.md >}}

**What the comparison shows.**

1. **Phantom soft tissue follows ICRU 46.**
   - Phantom truth for muscle (1.050–1.053), blood (1.059–1.065), liver (1.061) and kidney (1.057) is within 1 % of ICRU 46 in every cohort.
   - Phantom adipose is 0.917–0.923, which is 3 % below ICRU adipose #2 (0.95) and also below adult #3 (0.93).
   - This agrees with the challenge description: densities from ICRU 46, varied between patients by about ±15 HU.
2. **Phantom bone is not ICRU bone.**
   - Pure rib-cortex voxels are 0.96 g/cm³, half of ICRU cortical bone (1.92).
   - Trabecular labels are 0.97–0.99 g/cm³, 16–18 % below ICRU spongiosa (1.18).
   - TrueCT's bone labels behave like bone–marrow mixtures at much lower density. They get their high attenuation from composition (calcium), not density.
   - So a bone density learned from TrueCT is the phantom's convention, not a physical bone density. This is a limitation of the dataset, not of the model.
3. **On phantoms, the U-Net reproduces the phantom values,** including the zero-shot cohorts: the subject mean is within 0.01 g/cm³ for most tissues. The exceptions are in LiverLesions:
   - lung: 0.262 vs 0.304
   - kidney: 1.037 vs 1.057
   - contrast-enhanced aorta: 1.048 vs 1.065
4. **On clinical CT the predictions are plausible but not validated.**
   - **Plausible:** median aorta 1.047, liver 1.044 and lung 0.275 g/cm³.
   - **Below every phantom value:**
     - Back muscle: median 1.008, which is 4 % below ICRU and below every phantom. Fatty infiltration of real paraspinal muscle is one possible explanation; this was not checked.
     - Vertebrae: 0.967, which matches the phantom bone convention, not ICRU spongiosa.
   - Nothing here measures accuracy on patients.

Downloads:

  - Figure: [PNG](../figures/cvit/s3_icru/icru_comparison.png), [PDF](../figures/cvit/s3_icru/icru_comparison.pdf), [SVG](../figures/cvit/s3_icru/icru_comparison.svg)
  - Data: [icru_subject_values.csv](../figures/cvit/s3_icru/icru_subject_values.csv), [icru_summary.csv](../figures/cvit/s3_icru/icru_summary.csv), [icru46_reference.csv](../figures/cvit/s3_icru/icru46_reference.csv)

## Cross-cohort predictions, including failures {#sec-cvit-qualitative}

There are five images per case, all from the same axial slice: input CT, true material, predicted material, true density and predicted density. Colours and density scale are the same across cohorts, and the legend and colour bars are separate files.

| Case | Input CT | Material: truth | Material: U-Net | Density: truth | Density: U-Net |
|---|---|---|---|---|---|
| COPD 21400 (validation, severe emphysema) | ![](../figures/cvit/s4_qualitative/copd_21400_ax_ct_transparent.png){width=100%} | ![](../figures/cvit/s4_qualitative/copd_21400_ax_material_truth_transparent.png){width=100%} | ![](../figures/cvit/s4_qualitative/copd_21400_ax_material_pred_transparent.png){width=100%} | ![](../figures/cvit/s4_qualitative/copd_21400_ax_density_truth_transparent.png){width=100%} | ![](../figures/cvit/s4_qualitative/copd_21400_ax_density_pred_transparent.png){width=100%} |
| COPD 14023 (validation, the highest density MAE of the 10) | ![](../figures/cvit/s4_qualitative/copd_14023_ax_ct_transparent.png){width=100%} | ![](../figures/cvit/s4_qualitative/copd_14023_ax_material_truth_transparent.png){width=100%} | ![](../figures/cvit/s4_qualitative/copd_14023_ax_material_pred_transparent.png){width=100%} | ![](../figures/cvit/s4_qualitative/copd_14023_ax_density_truth_transparent.png){width=100%} | ![](../figures/cvit/s4_qualitative/copd_14023_ax_density_pred_transparent.png){width=100%} |
| LungLesions 22405 (zero-shot; slice through the largest lesion) | ![](../figures/cvit/s4_qualitative/lunglesions_22405_ax_ct_transparent.png){width=100%} | ![](../figures/cvit/s4_qualitative/lunglesions_22405_ax_material_truth_transparent.png){width=100%} | ![](../figures/cvit/s4_qualitative/lunglesions_22405_ax_material_pred_transparent.png){width=100%} | ![](../figures/cvit/s4_qualitative/lunglesions_22405_ax_density_truth_transparent.png){width=100%} | ![](../figures/cvit/s4_qualitative/lunglesions_22405_ax_density_pred_transparent.png){width=100%} |
| LiverLesions pt89 (zero-shot; slice through the largest liver lesion) | ![](../figures/cvit/s4_qualitative/liverlesions_pt89_ax_ct_transparent.png){width=100%} | ![](../figures/cvit/s4_qualitative/liverlesions_pt89_ax_material_truth_transparent.png){width=100%} | ![](../figures/cvit/s4_qualitative/liverlesions_pt89_ax_material_pred_transparent.png){width=100%} | ![](../figures/cvit/s4_qualitative/liverlesions_pt89_ax_density_truth_transparent.png){width=100%} | ![](../figures/cvit/s4_qualitative/liverlesions_pt89_ax_density_pred_transparent.png){width=100%} |

![](../figures/cvit/s4_qualitative/legend_materials.png){width=70%}

![](../figures/cvit/s4_qualitative/colorbar_density.png){width=35%} ![](../figures/cvit/s4_qualitative/colorbar_ct.png){width=35%}

- **COPD 21400 (validation, severe emphysema):** The model gets the large emphysematous regions and the vessel tree right in both material and density.
- **COPD 14023 (validation, the highest density MAE of the 10):** The materials look right. The error is in density: the predicted parenchyma is smoother than the true texture.
- **LungLesions 22405 (zero-shot; slice through the largest lesion):** **Failure:** a lung lesion is not a tissue the model knows (grey in the truth). It is labelled as blood/vessel; across all LungLesions subjects, 84 % of lesion voxels are labelled as vessel. Its density is roughly preserved, because density is predicted separately.
- **LiverLesions pt89 (zero-shot; slice through the largest liver lesion):** **Failures:**<br>- Abdominal organs (grey: liver, kidney, bowel) are outside the COPD material set. The liver becomes muscle/soft tissue, and in this slice parts of the contrast-enhanced kidney cortex become rib/scapula bone.<br>- In the predicted density, the contrast enhancement is lost (see the iodine check).

Downloads (each as a white-background PNG and a transparent PNG):

- **COPD 21400 (validation, severe emphysema)**
    - Input CT: [PNG](../figures/cvit/s4_qualitative/copd_21400_ax_ct.png), [transparent PNG](../figures/cvit/s4_qualitative/copd_21400_ax_ct_transparent.png)
    - Material: truth: [PNG](../figures/cvit/s4_qualitative/copd_21400_ax_material_truth.png), [transparent PNG](../figures/cvit/s4_qualitative/copd_21400_ax_material_truth_transparent.png)
    - Material: U-Net: [PNG](../figures/cvit/s4_qualitative/copd_21400_ax_material_pred.png), [transparent PNG](../figures/cvit/s4_qualitative/copd_21400_ax_material_pred_transparent.png)
    - Density: truth: [PNG](../figures/cvit/s4_qualitative/copd_21400_ax_density_truth.png), [transparent PNG](../figures/cvit/s4_qualitative/copd_21400_ax_density_truth_transparent.png)
    - Density: U-Net: [PNG](../figures/cvit/s4_qualitative/copd_21400_ax_density_pred.png), [transparent PNG](../figures/cvit/s4_qualitative/copd_21400_ax_density_pred_transparent.png)
- **COPD 14023 (validation, the highest density MAE of the 10)**
    - Input CT: [PNG](../figures/cvit/s4_qualitative/copd_14023_ax_ct.png), [transparent PNG](../figures/cvit/s4_qualitative/copd_14023_ax_ct_transparent.png)
    - Material: truth: [PNG](../figures/cvit/s4_qualitative/copd_14023_ax_material_truth.png), [transparent PNG](../figures/cvit/s4_qualitative/copd_14023_ax_material_truth_transparent.png)
    - Material: U-Net: [PNG](../figures/cvit/s4_qualitative/copd_14023_ax_material_pred.png), [transparent PNG](../figures/cvit/s4_qualitative/copd_14023_ax_material_pred_transparent.png)
    - Density: truth: [PNG](../figures/cvit/s4_qualitative/copd_14023_ax_density_truth.png), [transparent PNG](../figures/cvit/s4_qualitative/copd_14023_ax_density_truth_transparent.png)
    - Density: U-Net: [PNG](../figures/cvit/s4_qualitative/copd_14023_ax_density_pred.png), [transparent PNG](../figures/cvit/s4_qualitative/copd_14023_ax_density_pred_transparent.png)
- **LungLesions 22405 (zero-shot; slice through the largest lesion)**
    - Input CT: [PNG](../figures/cvit/s4_qualitative/lunglesions_22405_ax_ct.png), [transparent PNG](../figures/cvit/s4_qualitative/lunglesions_22405_ax_ct_transparent.png)
    - Material: truth: [PNG](../figures/cvit/s4_qualitative/lunglesions_22405_ax_material_truth.png), [transparent PNG](../figures/cvit/s4_qualitative/lunglesions_22405_ax_material_truth_transparent.png)
    - Material: U-Net: [PNG](../figures/cvit/s4_qualitative/lunglesions_22405_ax_material_pred.png), [transparent PNG](../figures/cvit/s4_qualitative/lunglesions_22405_ax_material_pred_transparent.png)
    - Density: truth: [PNG](../figures/cvit/s4_qualitative/lunglesions_22405_ax_density_truth.png), [transparent PNG](../figures/cvit/s4_qualitative/lunglesions_22405_ax_density_truth_transparent.png)
    - Density: U-Net: [PNG](../figures/cvit/s4_qualitative/lunglesions_22405_ax_density_pred.png), [transparent PNG](../figures/cvit/s4_qualitative/lunglesions_22405_ax_density_pred_transparent.png)
- **LiverLesions pt89 (zero-shot; slice through the largest liver lesion)**
    - Input CT: [PNG](../figures/cvit/s4_qualitative/liverlesions_pt89_ax_ct.png), [transparent PNG](../figures/cvit/s4_qualitative/liverlesions_pt89_ax_ct_transparent.png)
    - Material: truth: [PNG](../figures/cvit/s4_qualitative/liverlesions_pt89_ax_material_truth.png), [transparent PNG](../figures/cvit/s4_qualitative/liverlesions_pt89_ax_material_truth_transparent.png)
    - Material: U-Net: [PNG](../figures/cvit/s4_qualitative/liverlesions_pt89_ax_material_pred.png), [transparent PNG](../figures/cvit/s4_qualitative/liverlesions_pt89_ax_material_pred_transparent.png)
    - Density: truth: [PNG](../figures/cvit/s4_qualitative/liverlesions_pt89_ax_density_truth.png), [transparent PNG](../figures/cvit/s4_qualitative/liverlesions_pt89_ax_density_truth_transparent.png)
    - Density: U-Net: [PNG](../figures/cvit/s4_qualitative/liverlesions_pt89_ax_density_pred.png), [transparent PNG](../figures/cvit/s4_qualitative/liverlesions_pt89_ax_density_pred_transparent.png)
- **Shared:**
    - Material legend: [PNG](../figures/cvit/s4_qualitative/legend_materials.png), [transparent PNG](../figures/cvit/s4_qualitative/legend_materials_transparent.png)
    - Density colour bar: [PNG](../figures/cvit/s4_qualitative/colorbar_density.png), [transparent PNG](../figures/cvit/s4_qualitative/colorbar_density_transparent.png)
    - CT colour bar: [PNG](../figures/cvit/s4_qualitative/colorbar_ct.png), [transparent PNG](../figures/cvit/s4_qualitative/colorbar_ct_transparent.png)

## Ground-truth phantom in 3D: material type and mass density {#sec-cvit-gt3d}

These are two renders of the **same** COPD validation phantom (**21400**), from **phantom ground truth only**; no U-Net prediction is involved. Camera, orientation, cutaway and scale are identical, and both images have the same pixel size.

- **Render:** the phantom is drawn as 1.2 mm voxels. An anterior-left block above mid-height is removed, so the axial, coronal and sagittal cut faces show the interior. The top slice of the scanned slab is shown as an axial section too.
- **Outer surface:** smoothed. It is drawn in the skin material colour, and in the colour of the skin density.
- **Gaps:** internal air (trachea and bronchi) is not drawn and shows as holes.
- **Left: material map.** Each voxel is coloured by its **simulator material** (DukeSim Monte-Carlo material ID, 9 types), not by anatomical structure. Lung parenchyma and emphysema are one material; the heart is soft tissue.
- **Right: mass density.** The same voxels are coloured by true mass density (2×2×2 mean of the 0.6 mm ground truth), on the density scale used throughout this section. Lung texture, the low-density emphysema regions and the vessel tree all show on the cut faces.

![](../figures/cvit/s6_gt_render/gt_material3d_transparent.png){width=45%} ![](../figures/cvit/s6_gt_render/gt_density3d_transparent.png){width=45%}

![](../figures/cvit/s6_gt_render/legend_materials.png){width=70%}

![](../figures/cvit/s6_gt_render/colorbar_density.png){width=35%}

Downloads:

- Material map: [PNG](../figures/cvit/s6_gt_render/gt_material3d.png), [transparent PNG](../figures/cvit/s6_gt_render/gt_material3d_transparent.png)
- Density field: [PNG](../figures/cvit/s6_gt_render/gt_density3d.png), [transparent PNG](../figures/cvit/s6_gt_render/gt_density3d_transparent.png)
- Material legend: [PNG](../figures/cvit/s6_gt_render/legend_materials.png), [transparent PNG](../figures/cvit/s6_gt_render/legend_materials_transparent.png)
- Density colour bar: [PNG](../figures/cvit/s6_gt_render/colorbar_density.png), [transparent PNG](../figures/cvit/s6_gt_render/colorbar_density_transparent.png)
- Composition table: [CSV](../figures/cvit/s6_gt_render/material_composition.csv)

**The nine simulator materials and their elemental mass fractions (%)**, read from the TrueCT material table of subject 21400 (`phantoms/COPD/material_tables/challenge_materials_copd_smeared_21400.xlsx`):

- **Same in every subject:** the composition of each material is identical in all 67 COPD subjects (E00, `reports/e00/dukesim_contract.md`). Only the densities vary, by subject and by density bin.
- **Density column:** the range across the labels of that material in subject 21400.
- **Not shown:** iodine (53) is zero in every COPD material, so its column is left out.

| MC | Material | Labels | ρ in 21400 (g/cm³) | H | C | N | O | Na | Mg | P | S | Cl | K | Ca | Fe | Sum |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | air | air | 0.0012–0.0012 | – | 0.01 | 75.53 | 23.18 | – | – | – | – | 1.28 | – | – | – | 100.0 |
| 2 | body_fat | body | 0.9250–0.9250 | 12 | 64 | 0.8 | 22.9 | – | – | 0.2 | – | – | – | – | – | 99.9 |
| 3 | sternum_bone | sternum, sternum_trabecular | 0.8324–1.1694 | 3.4 | 15.5 | 4.2 | 43.5 | 0.1 | 0.2 | 10.3 | 0.3 | – | – | 22.5 | – | 100.0 |
| 4 | soft_tissue | esophagus, fissure, muscle | 1.0351–1.0610 | 10.2 | 14.3 | 3.4 | 71 | 0.1 | – | 0.2 | 0.3 | 0.1 | 0.4 | – | – | 100.0 |
| 5 | lung | emphysema, lung, lung_parenchyma | 0.0226–0.9413 | 9.9 | 10 | 2.8 | 74 | – | – | 0.1 | – | – | – | – | – | 96.8 |
| 6 | rib_scapula_bone | ribs_cortical, ribs_trabecular, scapulas, scapulas_trabecular | 0.8719–1.1168 | 3.4 | 15.5 | 4.2 | 43.5 | 0.1 | 0.2 | 10.3 | 0.3 | – | – | 22.5 | – | 100.0 |
| 7 | spine_bone | spine_cortical, spine_trabecular | 0.9396–1.3942 | 6.3 | 26.1 | 3.9 | 43.6 | 0.1 | 0.1 | 6.1 | 0.3 | 0.1 | 0.1 | 13.3 | – | 100.0 |
| 8 | skin | skin | 1.0911–1.0911 | 10 | 20.4 | 0.42 | 64.5 | 0.2 | – | 0.1 | 0.2 | 0.3 | 0.1 | – | – | 96.2 |
| 9 | blood | aorta, vessel | 1.0529–1.0565 | 10.2 | 11 | 3.3 | 74.5 | 0.1 | – | 0.1 | 0.2 | 0.3 | 0.2 | – | 0.1 | 100.0 |

Notes on the table:

- **Air:** the 1.28 % in the Cl column is almost certainly argon. Dry air contains 1.28 % Ar by mass, and the spreadsheet has no argon column.
- **Two compositions do not sum to 100 %:** lung (96.8 %) and skin (96.2 %).
  - For skin, nitrogen is 0.42 %, where tissue tables give about 4 %; it looks like a typo.
  - DukeSim only prints a warning when a sum is outside [0.999, 1.001].
  - Whether the simulator renormalises these two was not checked.
- **Bone:** the rib/scapula bone (MC 6) and the sternum bone (MC 3) share one composition, identical to ICRU 46 cortical bone (as quoted by Sinclair et al., OSTI 978474, Table 2). Their densities, however, are 0.83–1.17 g/cm³, not cortical bone's 1.92 (@sec-cvit-icru).
- **Soft tissue and blood:** soft tissue (MC 4) matches ICRU 46 skeletal muscle and blood (MC 9) matches ICRU 46 whole blood (FitzGerald et al. 2017, Table 1).
- **Fat:** body fat (MC 2) matches neither ICRU 46 adipose #2 nor adipose #3.

## Clinical chest CT {#sec-cvit-clinical}

The full clinical analysis is in the [supplement](supplement.qmd#sec-clinical-why): what "thorax only" means, agreement against an in-domain control, what the model predicts instead, density plausibility, failure drivers and the two private cases. Its figures are listed again at the end of this section.

TotalSegmentator is an **anatomical comparator, not density ground truth**. These results show anatomical agreement and plausibility on 54 anonymised DUHS chest CT scans. They do not show density accuracy.

![](../figures/cvit/s5_clinical/clinical_dice.png){width=48%} ![](../figures/cvit/s5_clinical/clinical_density.png){width=48%}

- **Left: agreement with TotalSegmentator.** Dice between the 3D U-Net and TotalSegmentator, per scan, on thorax slices only. Medians:
  - lungs 0.94
  - aorta 0.77
  - spine 0.73
  - ribs 0.70
  - sternum 0.40
  - esophagus 0.36
  - scapula 0.25
- **Right: predicted density per organ.** The mean predicted density inside each eroded TotalSegmentator organ, per scan. Dashed lines: ICRU 46, where a comparable entry exists. Medians:
  - lungs 0.275
  - back muscle 1.008
  - aorta 1.047
  - heart 1.038
  - liver 1.044
  - esophagus 0.950
  - vertebrae 0.967
  - ribs 0.912

  The liver is only partly inside the chest field of view.
- **Model:** these are the 3D U-Net only, replacing the earlier plots that also showed the synthetic training truth.

Downloads:

  - Dice figure: [PNG](../figures/cvit/s5_clinical/clinical_dice.png), [PDF](../figures/cvit/s5_clinical/clinical_dice.pdf), [SVG](../figures/cvit/s5_clinical/clinical_dice.svg)
  - Density figure: [PNG](../figures/cvit/s5_clinical/clinical_density.png), [PDF](../figures/cvit/s5_clinical/clinical_density.pdf), [SVG](../figures/cvit/s5_clinical/clinical_density.svg)
  - Data: [clinical_dice.csv](../figures/cvit/s5_clinical/clinical_dice.csv), [clinical_density.csv](../figures/cvit/s5_clinical/clinical_density.csv)

**Clinical renders are private.** There is no explicit permission to share these images publicly, and the project rule is that images of real patient CT are never committed or published. So the images below are **not** on this site. Each case has these files, as PNG on white and transparent PNG:

- input CT, coronal
- TotalSegmentator 3D anatomy
- 3D U-Net structures
- predicted density, coronal: with colour bar, and image only
- predicted material, coronal

They are on the cluster:

- `$W/private/cvit_pres/RealCT-P26-s04/cvit_assets/`: a typical case.
- `$W/private/cvit_pres/RealCT-P51-s04/cvit_assets/`: the case where the model predicts lung on the last scan slice, an edge effect.

`$W` is `/scratch/railabs/yb107/research-output/truect-copd-density`.

Both 3D renders of a case use the same groups (lungs, airways = trachea, large vessels, bone), the same camera and the same scale. TotalSegmentator has no bronchi, so its airway tree stops at the trachea.

### Clinical analysis figures (aggregate, anonymised; for slides)

| Slide | Figure | Files |
|---|---|---|
| Where does anatomical recovery fail? | Agreement vs in-domain control, missed/extra | [PNG](../figures/clinical/clin_agreement.png), [PDF](../figures/clinical/clin_agreement.pdf), [SVG](../figures/clinical/clin_agreement.svg), [CSV](../figures/clinical/clin_agreement.csv) |
| What does it predict instead? | Predicted class inside each TS structure | [PNG](../figures/clinical/clin_confusion.png), [PDF](../figures/clinical/clin_confusion.pdf), [SVG](../figures/clinical/clin_confusion.svg), [CSV](../figures/clinical/clin_confusion.csv), [false-positive locations CSV](../figures/clinical/clin_false_positive_location.csv) |
| Are predicted densities plausible? | Organ density: phantom truth, validation prediction, clinical prediction, ICRU 46 | [PNG](../figures/clinical/clin_density_plausibility.png), [PDF](../figures/clinical/clin_density_plausibility.pdf), [SVG](../figures/clinical/clin_density_plausibility.svg), [CSV](../figures/clinical/clin_density_plausibility.csv) |
| Why does transfer fail? (contrast) | Aorta HU against Dice and density | [PNG](../figures/clinical/clin_drivers_contrast.png), [PDF](../figures/clinical/clin_drivers_contrast.pdf), [SVG](../figures/clinical/clin_drivers_contrast.svg) |
| Why does transfer fail? (shift, prior) | HU shift per organ; HU against density | [PNG](../figures/clinical/clin_drivers_shift.png), [PDF](../figures/clinical/clin_drivers_shift.pdf), [SVG](../figures/clinical/clin_drivers_shift.svg), [HU quantiles CSV](../figures/clinical/clin_hu_quantiles.csv) |
| — | Per-scan covariates and metrics (anonymous IDs) | [CSV](../figures/clinical/clin_per_scan.csv), [statistics JSON](../figures/clinical/clin_drivers.json) |
