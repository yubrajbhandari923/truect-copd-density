::: {.callout-important}
## Validated phantom results vs clinical plausibility

Everything in this subsection is **plausibility and anatomical agreement on clinical CT, not validated accuracy**.

- **Model and data:** the model (`u5a_wide`) was trained only on 46 synthetic COPD phantoms. Clinical scans have no physical density ground truth.
- **TotalSegmentator (TS)** is used as an anatomical comparator. It is itself a model, and its label definitions differ from the phantom's.
- **Validated results** (phantom ground truth) are in the [report](report.qmd) and in @sec-physics.
:::

**Data.**

- 54 anonymised DUHS chest CT scans, all contrast-enhanced (aorta lumen at least 119 HU in all 53 scans where it can be measured), against the saved 3D U-Net predictions and saved TS segmentations. Nothing was retrained.
- Code: `experiments/e05/clinical.py` (cluster job 214318, snapshot `code/clin-775b26e`) and `experiments/e05/clinical_figs.py`, on branch `experiment/e05-anatomy`.
- Per-scan, anonymised numbers: `reports/e05/clinical/`.

### What "thorax only" means {#sec-thorax-only}

This is the definition in `experiments/e05/realct_thorax.py`, which `clinical.py` reproduces exactly; the per-scan Dice values match to the third decimal.

1. **Find the lung slab.** Take TotalSegmentator's lung labels (`lung_*`, all five lobes) on the clinical CT, inside the TS body mask, after resampling to the 0.6 mm training grid. The thorax is every axial slice from the most superior to the most inferior slice that contains any lung voxel, plus all slices in between.
2. **Keep the full in-plane field of view.** No in-plane mask is applied: arms, shoulders and the chest wall stay in.
3. **Cut both sides to the slab.** The prediction and the TS reference are both cut to these slices before Dice is computed.
4. **Same slab for densities.** The organ density and HU statistics in this subsection use organ cores (TS organ, eroded by 2 voxels) inside the same slab.

So it is a **slice-range heuristic taken from the reference's lung extent**. It is not based on the model's prediction, on a fixed slice index, or on a body-region classifier.

**Why it exists.** The training phantoms cover only the thorax, but clinical series often continue into the abdomen. A median of 21 % of each scan's body volume lies outside the slab (IQR 15–27 %, maximum 57 %). Outside it, the model meets anatomy it has never seen, such as contrast-enhanced kidneys and bowel gas.

**For a slide:** *"Thorax only = the axial slices between the top and the bottom of the lungs, as found by TotalSegmentator. Everything above and below is ignored for both the model and the reference."*

### From synthetic COPD to clinical CT: anatomical agreement {#sec-clin-agreement}

![Left: Dice between the 3D U-Net and TotalSegmentator, on synthetic COPD validation CT (blue; in-domain) and on clinical CT (purple; thorax slab). Right: per structure, the share of the TotalSegmentator volume the model agrees on (grey), misses (red), and the extra volume it predicts outside it (blue), each the median over scans.](../figures/clinical/clin_agreement.png){#fig-clin-agreement}

{{< include _present/clin_agreement.md >}}

The in-domain column is the key control. On synthetic CT, the model matches the phantom labels almost perfectly (Dice ≥ 0.97 for every bone group). Its Dice against TS there shows how far TS and the phantom simply *define* each structure differently. Read the clinical Dice against that control, not against 1.0.

- **Transfers:** lungs, 0.94 on clinical CT against 0.97 in-domain.
- **Limited by definitions, not transfer failures:** spine (0.73), ribs (0.70) and trachea (0.33) agree with TS as well on clinical CT as on synthetic CT.
  - TS vertebrae and ribs do not match the phantom's bone labels (0.72 and 0.65, TS against phantom).
  - TS has no bronchi, so the predicted bronchial tree counts as "extra" (+358 % of the TS trachea volume).
- **Real transfer failures:**
  - sternum: 0.92 → 0.40
  - esophagus: 0.79 → 0.36
  - scapula: 0.54 → 0.24
  - aorta: 0.87 → 0.77, a moderate drop.
- **How they fail differs.**
  - *Esophagus and scapula* are mostly **missed**: 76 % and 84 % of the TS volume.
  - The *sternum* is mostly **over-predicted**: the extra volume is 138 % of the TS sternum.
  - The *aorta* loses a third of its lumen (33 % missed).

### What does the model predict instead? {#sec-clin-confusion}

![Which predicted class fills each TotalSegmentator structure (thorax slab, mean over scans). Grey: the structure itself. The heart counts as correct when it is labelled muscle, because the phantom labels the whole heart, including chamber blood, as muscle.](../figures/clinical/clin_confusion.png){#fig-clin-confusion}

{{< include _present/clin_confusion.md >}}

Where the extra (false-positive) voxels of each predicted structure lie, by TotalSegmentator label (mean share per scan):

{{< include _present/clin_false_positive.md >}}

- **The failures are systematic, not random.** In almost every scan the main error is the same:
  - enhanced aorta lumen becomes soft tissue: 28 % of the lumen, top error in 53 of 53 scans;
  - scapula becomes soft tissue: top error in 52 of 54;
  - sternum becomes soft tissue: top error in 45 of 53.
- **Bone collapses to soft tissue,** and the esophagus to fat or soft tissue (35 % and 34 %). The model does not invent exotic classes; it falls back to the most common tissues in its training data.
- **Missing anatomy is absorbed into the nearest known class.**
  - Predicted "sternum" lands on clavicle (23 %), costal cartilage (13 %), humerus (7 %) and scapula (34 %). Predicted "scapula" lands on the humerus (36 %).
  - The 19-class phantom label set has no clavicle, humerus or costal-cartilage class. Whether the training phantoms contain arms at all was not checked.
- **Extra aorta is enhanced blood in the heart** (65 % of the extra volume). The phantom labels the heart muscle, so enhanced chamber blood is out of distribution too.

### Representative cases (private, not published) {#sec-clin-cases}

The two cases were chosen by mean thorax Dice over seven structures (lungs, aorta, spine, ribs, esophagus, sternum, scapula):

| Case | Role | Mean Dice | Lungs | Aorta | Esophagus | Sternum | Scapula | Mean lung HU | Body outside thorax |
|---|---|---|---|---|---|---|---|---|---|
| RealCT-P43-s04 | relatively successful (highest mean Dice) | 0.67 | 0.96 | 0.81 | 0.44 | 0.51 | 0.40 | −815 | 20 % |
| RealCT-P18-s03 | failure (lowest mean Dice) | 0.45 | 0.60 | 0.33 | 0.16 | 0.46 | 0.33 | **−352** | 32 % |

The failure case has very dense lungs: a mean HU of −352 inside the TS lungs, against a median of −776 over the 54 scans. That is consistent with consolidation, effusion, atelectasis or an expiratory scan; I did not inspect the scan itself to say which. No COPD phantom has lungs like this. Its predicted lung density (0.61 g/cm³) and its loss of lung, aorta and esophagus agreement follow from that, not from contrast: its aorta enhancement, 148 HU, is ordinary.

**Clinical images are private.** There is no explicit permission to publish images of patient CT, and the project rule is that they are never committed or put on this site. They were made for internal use only.

- **Location:** `$W/private/clinical/<case>/`, where `$W` = `/scratch/railabs/yb107/research-output/truect-copd-density`.
- **Format:** each image is a PNG on white plus `_transparent.png`. Every 3D render is anterior, and the TS and prediction renders use the same scale.
- **Files per case:**
  - Input CT: `axial_ct`, `coronal_ct`.
  - Predicted material map: `axial_material_pred`, `coronal_material_pred` (the material palette of this report).
  - Predicted density: `axial_density_pred` with a colour bar; `_bare` without.
  - TotalSegmentator labels in the same material palette: `axial_totalseg_material`, `coronal_totalseg_material`. TS labels with no phantom equivalent are drawn as soft tissue; light grey means not labelled by TS.
  - 3D anatomy: `totalseg3d` and `structures3d_pred` (lungs, airways, large vessels, bone), plus `legend_3d`.
  - 2D disagreement on lightened CT: `{axial,coronal}_disagreement_{all,lungs,aorta,sternum,scapula,esophagus}`. Grey = agreement, red = missed by the model, blue = extra prediction.
  - 3D disagreement: `disagreement3d_{lungs,aorta,sternum,scapula,esophagus}`, same colours.
- **Slices:** the axial slice is the slab slice where most of the five structures appear (ties broken by lung area). The coronal slice passes through the centre of the aorta.
- **Not yet looked at:** I checked only image sizes and coverage. Please review the images before using them on a slide.

To copy one case to your own machine (internal use only):

```
scp -r plp-drcc-login2:/scratch/railabs/yb107/research-output/truect-copd-density/private/clinical/RealCT-P43-s04 .
```

### Are the predicted densities physically plausible? {#sec-clin-density}

![Mean predicted density in organ cores (TotalSegmentator, eroded by 2 voxels; clinical: thorax slab), with COPD phantom truth and COPD validation predictions in the same organ definition. Dashed lines: ICRU 46 references ([ICRU comparison](assets.qmd#sec-cvit-icru)). Clinical values are plausibility only.](../figures/clinical/clin_density_plausibility.png){#fig-clin-density}

Medians, in g/cm³:

| Organ | COPD truth (46 train) | COPD U-Net (10 val) | Clinical U-Net (54) | ICRU 46 |
|---|---|---|---|---|
| Lungs | 0.295 | 0.282 | 0.275 | 0.26 (inflated) |
| Back muscle | 1.046 | 1.050 | **1.006** | 1.05 |
| Aorta / blood | 1.060 | 1.061 | 1.048 | 1.06 |
| Vertebrae | 1.003 | 0.998 | 0.967 | 1.18 (spongiosa) |

- **Lungs and aorta are plausible.** Both lie within or next to the training range and near the ICRU value. Iodine adds little mass density: in the contrast-enhanced LiverLesions phantoms, the true aorta density is 1.065–1.074, against about 1.060 without contrast. So an aorta near 1.05 is not implausible as a density, even though the *material* (iodinated blood) is not one the model knows.
- **Back muscle is implausibly low.** At 1.006 it is 4 % below ICRU and below every training phantom, although clinical back muscle has normal HU (median 43 HU, within the training range).
- **Vertebrae follow the phantom convention** (0.96–1.00), which is far below ICRU bone ([ICRU comparison](assets.qmd#sec-cvit-icru)). Neither the phantom nor the model has physically realistic bone density.

### Why does transfer fail? {#sec-clin-drivers}

![Contrast enhancement. Clinical aorta HU (lumen core) against aorta Dice, esophagus Dice and predicted aorta density. Grey band: aorta HU range of the synthetic COPD training CT.](../figures/clinical/clin_drivers_contrast.png){#fig-clin-contrast}

![Intensity shift and regression to the training prior. Left: HU percentiles per organ core, synthetic COPD CT against clinical CT. Middle and right: mean HU against mean density per subject or scan. Open circles: phantom truth (the synthetic physics); purple: clinical predictions. Grey band: HU range of the training subjects.](../figures/clinical/clin_drivers_shift.png){#fig-clin-shift}

The four hypotheses, each tested with data that already existed:

1. **Contrast enhancement and iodine: supported as a categorical shift, not as a dose effect.**
   - Every clinical aorta is enhanced: median 198 HU, against −21 to 58 HU in the training CT. The heart is enhanced too (median 155 HU).
   - The model has never seen iodine. In 53 of 53 scans, part of the lumen (28 %) becomes soft tissue, and the extra aorta lies in the heart.
   - *Within* the clinical scans, however, the degree of enhancement does not predict aorta Dice (Spearman ρ = −0.10, p = 0.47), esophagus Dice (ρ = −0.07) or predicted aorta density (ρ = 0.14, p = 0.31).
   - So enhancement explains the aorta and heart errors, but not why some scans fail more than others.
2. **Anatomical domain shift: supported.**
   - Bones and cartilage with no phantom class (clavicle, humerus, costal cartilage) are absorbed into sternum and scapula.
   - Scans with more body outside the thorax agree worse overall (ρ = −0.35, p = 0.009).
   - Scans with denser lungs agree much worse on the lungs (ρ = −0.76, p < 10⁻¹⁰; also ρ = −0.39 for the seven-structure mean). The COPD phantoms contain no consolidation, effusion or atelectasis.
   - Source slice thickness (0.5–0.625 mm) shows no effect (ρ = −0.12, p = 0.37).
3. **CT intensity shift: supported, and largest for bone and blood.**
   - Clinical bone is far brighter than synthetic bone:
     - vertebrae: median 243 HU and 95th percentile 808 HU, against 118 and 243 HU;
     - scapula: 383 against 168 HU.
   - This is the counterpart of the phantom's low bone densities ([ICRU comparison](assets.qmd#sec-cvit-icru)): the model never saw real cortical bone.
   - Blood is shifted by contrast. Clinical lungs are darker (median −828 against −703 HU), and soft tissue is close (back muscle 43 against 8 HU).
4. **Regression to the learned prior: supported for lung, and for muscle in a different form.**
   - *Lung:* predicted density rises with HU at 0.70 g/cm³ per 1000 HU, against the phantom slope of 0.93 (0.55 within the training HU range). Clinical lungs sit a median of +0.06 g/cm³ above the phantom HU-to-density line. The darkest clinical lungs, below the training range, are predicted denser than the phantom physics implies: they are pulled towards the training mean.
   - *Back muscle:* the prediction does not follow HU at all (slope ≈ 0, against 0.24 in phantoms) and sits 0.05 g/cm³ below the phantom line at the same HU. HU calibration was ruled out earlier (group H), so the offset comes from image context rather than intensity.
   - *Caveat:* the phantom line is the synthetic scanner's HU-to-density relation, and it may not hold for clinical scanners and reconstructions. The residuals therefore mix model shrinkage with calibration differences.

### What could be improved next {#sec-clin-next}

- **Contrast:** train with contrast-enhanced blood. The LiverLesions phantoms already carry iodine; contrast could also be simulated by raising blood attenuation in the forward model.
- **Anatomy:** add the missing classes (clavicle, humerus, costal cartilage, bronchi), or an explicit "other bone" class, so that unseen bones are not forced into sternum or scapula. Include arms and shoulders in the training field of view.
- **Lung pathology:** add consolidation, effusion and atelectasis, or expiratory states, to the phantoms, because the worst clinical failures are dense lungs.
- **Bone:** realistic bone densities need different phantom material definitions; the TrueCT bone labels are about 0.96–1.0 g/cm³. Without them, no bone-density claim on patients is possible.
- **Intensity robustness:** randomise HU calibration, noise, kernel and slice thickness during training. At inference, cut the input to the thorax, or train on the full field of view.
- **Clinical validation:** what would actually validate density on patients is phantom inserts with known density scanned clinically, dual-energy CT material decomposition, or repeat scans of the same patient. TotalSegmentator agreement cannot do it.
