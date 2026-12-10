# Audit: TrueCT LungLesions and LiverLesions (read-only), 2026-12-10

Scope: `phantoms/{LungLesions,LiverLesions}`, `recons/dcm_recons_{lung_lesion,liver}`, `pairing/`, `reference/TrueCT-Documentation.pdf`
under `/scratch/railabs/yb107/Datasets/TrueCT` (nothing written there). Run from login node plp-drcc-login2 with the project venv.
Scripts `a1.py`..`a8.py` and outputs `a*.out` are in this folder; doc text in `doc.txt` (ghostscript txtwrite, no pdftotext on the cluster).

Machine-readable outputs here:
- `phantom_files.json`: per cohort, id -> file, filename dims, file-size check.
- `material_tables_raw.json`: every xlsx parsed (name, density, MC ID, 13-element composition per organ ID).
- `organ_ids_per_cohort.json`: per cohort, organ ID -> names, MC IDs, density min/max, number of tables.
- `phantom_content_sample.json`: 10 phantoms, every 24th z-slice (in-plane stride 2): label fractions and z-ranges.
- `phantom_survey_5slices.json`: all 200 phantoms, 5 z-slices (5/25/50/75/95 %): label sets, shape, edge occupancy.
- `recon_slice_counts.json`, `scale_check.json`, `class_mapping.json` (organ IDs -> 19 model classes).

## Documentation (OBSERVED, doc.txt)
- 200 "unique computational phantoms": 67 COPD, 67 lung lesions, 66 liver lesions; adult and pediatric, varied weight/age/sex.
- Duke1 scanner: 120 kV, 1000 views/rot, 900x64 detector, 1 mm pixels, 35.05 mm collimation, SID 575 / SDD 1050 mm; TCM; BH-corrected sinograms (4th-order water).
- Chest cases (COPD, lung lesions) non-contrast; liver cases iodinated-contrast enhanced.
- Ground truth = 70 keV monoenergetic HU of the phantom. Requested submission format: 500 mm FOV, 512^2 (0.976 mm), slices 0.5476 mm (chest) / 1.5 mm (liver).
- Doc does NOT state phantom voxel size, the supplied recons' voxel size, kernel, or keV. The supplied recons do not follow the submission format (768^2, see below).
- Evaluation: COPD in whole lungs; lesion cases in a VOI of 2x lesion volume.

## 1. Counts, IDs, filename variants (OBSERVED)
LungLesions: 67 BINs `phantom_<id>_<nx>_<ny>_<nz>_8bit_textured_<k>_lung_lesions_flipped.bin`, k in 1..6 (counts 21/10/9/9/8/10);
one file `phantom_12403_..._textured_1_lung_lesions_flipped_lesion_fixed.bin`. 67 unique 5-digit (COPDGene-style) IDs, one file each.
66 xlsx `challenge_materials_lung_lesion_smeared_<id>.xlsx`, 66 `material_lac/<id>/`, 66 pairing rows (series 067-132):
**12403 has phantom + recon but no xlsx, no material_lac, no pairing row** (dcm_133 presumably its projections, unverified).

LiverLesions: 66 BINs `{female,male}_<pid>_<ny>_<nx>_<nz>_textured_liver_<k>_liver_lesions[_ribs_fixed][_cropped]_flipped.bin`,
k in 1..6; 29 female / 37 male; ids `pt<N>` plus `vf50`, `vm50` (XCAT 50th-percentile reference anatomies, inferred from name).
Variants: 63 `ribs_fixed` (23 of them also `cropped`); 3 without ribs_fixed: pt142, pt269, pt476. 66 unique ids, one BIN each -> no patient appears twice.
69 xlsx: one per id plus `challenge_materials_liver_smeared_highvasc_{pt142,pt269,pt476}.xlsx` (the same 3 non-ribs_fixed cases).
material_lac has 66 dirs; 66 pairing rows (series 134-199, ids with `pt` prefix).
File sizes equal product of filename dims for all 200 BINs.

## 2. Overlap with COPD
- OBSERVED: no LungLesions id equals a COPD id; liver ids have a different scheme. No lung phantom has the same dims as any COPD phantom;
  only 2 pairs within 20 voxels on all axes (lung 18734 vs COPD 19444; lung 22405 vs COPD 22437).
- OBSERVED for those 2 pairs (every 24th slice): label fractions differ well beyond lesion volume (air 0.338 vs 0.366, fat 0.281 vs 0.257;
  air 0.403 vs 0.419, fat 0.227 vs 0.188) and landmarks are at different z (scapula start z=792 vs 528; 576 vs 552).
- OBSERVED: lung-lesion phantoms contain no emphysema label (60) in any of 67 (5-slice survey; 0 in 4 phantoms at 24-slice stride); COPD has 60 in 62/67.
- INFERENCE: LungLesions are different base anatomies (different subjects), not COPD phantoms with lesions inserted. Not tested: a cropped/padded
  copy of a COPD anatomy with a different id (would need registration-level comparison); evidence above makes it unlikely.
- Per-subject material tables are "smeared" (per-organ density jitter, ~±1.5 %), so density values cannot fingerprint subjects.

## 3. Material tables (OBSERVED; header identical in all 3 cohorts:
Name | Z=1,6,7,8,11,12,15,16,17,19,20,26,53 (mass fractions) | Density (g/cm3) | No. elements | Organ ID | MC ID)
- Each organ ID has exactly one composition across all subjects of a cohort; only density varies per subject.
- LungLesions = COPD's 53 IDs (same names, same MC IDs, same compositions, same density ranges) + 61-66 `lung_lesion`
  (MC 10, 1.045-1.075 g/cm3, soft-tissue composition).
- LiverLesions: 74 IDs (+105 in 3 highvasc tables). Shared IDs keep COPD names and (to 4 decimals) compositions, EXCEPT:
  aorta 25 contains iodine (I mass fraction 0.0047; density 1.052-1.078 vs 1.045-1.074 in COPD); muscle/stomach/esophagus/gall_bladder/
  bronchi_wall have trace I 4.2e-5. Other I>0: liver 0.0034, pancreas 0.0034, spleen 0.0031, kidney 0.0046, liver_lesion 0.0010.
  Vessel 68 has no iodine. MC IDs are renumbered (muscle 4->5, lung 5->6, sternum 3->4, bones +1, skin 8->10, aorta 9->11, vessel 9->12).
  New IDs: 2 cartilage, 10 liver, 11 pancreas, 12 stomach, 14 spleen, 15 gall_bladder, 16 kidney, 17 small_intestine, 69 bronchi_wall,
  61-66 lung_lesion (table only), 90-95 liver_lesion (MC 13). No heart, colon, bladder IDs in any cohort.
- highvasc tables: 105-108 = aorta (iodinated); in the standard tables of the same ids 106-108 = lung. Phantoms pt142/pt269/pt476 contain
  105/106/107 -> **the highvasc table is the correct one for them**; `material_lac/pt142/*.in` uses the highvasc densities (body 0.90827), confirming it.
  Using the standard table would turn contrast aorta into lung density.

## 4. Phantom content (OBSERVED from slices; layout verified by neighbour agreement)
- Layout: lung = COPD, C-order [z,y,x]=(c,b,a) (score 0.85-1.0 vs <=0.54); liver = (c,a,b) (filename is ny,nx,nz; 0.85-0.99 vs <=0.58).
- LungLesions: same label set as COPD minus 60; 26 and 106-110 absent (as in COPD); lesion IDs present per phantom (5-slice survey, undercounts):
  61 in 15, 62 in 7, 63 in 11, 64 in 9, 65 in 5, 66 in 3. Lesions are tiny (<0.01 % of sampled voxels). nz 964-1616 (241-404 mm at 0.25 mm),
  vs COPD 996-1540: same thoracic coverage (scapula top to upper abdomen).
- LiverLesions: nz 626-968 (156-242 mm): abdomen from lower pelvis/small bowel to lung bases. Lung (6) present in all 66 but only in the
  upper ~25-35 % of z, as ONE homogeneous label (no 26-38 parenchyma, no fissure, no emphysema). Sternum in 55/66, scapulas 7/66 (tiny),
  liver/kidney/spleen/pancreas/small bowel in all; liver_lesion 90-95 in subsets. z increases superiorly (lungs at high z), as in COPD.
  `cropped` phantoms do not touch the in-plane array edge (edge non-air fraction 0 for all); meaning of `cropped` unresolved.

## 5. Recons (OBSERVED, pydicom)
All three cohorts identical format: `slice_NNN.dcm`, SOP class Secondary Capture, Modality OT, ConversionType WSD, manufacturer MathWorks/MATLAB,
768x768 int16 signed, no PixelSpacing/SliceThickness/ImagePosition/Orientation/Rescale/KVP/Kernel tags, empty patient fields, Content dates
2022-02-08 (COPD), 2022-02-13 (lung), 2022-03-02 (liver). Min exactly -1000 (air clipped).
Slices: COPD 448-640, lung lesion 448-640, liver 320-512 (all multiples of 64).
Scale check (body extent over 3 slices): phantom/recon extent ratio 2.37-2.41 in lung and liver (2.40 in COPD; one liver 2.49) -> 0.6 mm px if phantom is 0.25 mm.
Recon z extent / phantom z extent (0.6 vs 0.25 assumed): COPD 0.77-1.23, lung 0.80-1.24, liver 1.12-1.37 -> liver recons consistent with 0.6 mm slices, not 1.5 mm (INFERENCE).
Liver mid-slice max ~520-650 HU-like (contrast). No keV/kernel information anywhere in recon headers.

## 6. Compatibility with current models (INFERENCE)
- LungLesions: near drop-in. Same scanner, format, 0.6 mm scale, chest FOV, non-contrast, identical ontology. Needs the same per-subject
  CT->phantom registration as COPD (no geometry tags); expect the same perm (0,2,1)/flips since filenames carry the same `flipped` pipeline,
  but verify per subject. Domain differences: no emphysema; lesions (61-66) are a new soft-tissue class our models will label muscle/vessel.
  Good candidate for an external (different-subject) test of COPD-trained density models, with lesion VOIs as a stress test.
- LiverLesions: strong domain shift. Abdominal FOV with only lung bases; iodinated contrast (aorta, liver, spleen, kidney enhanced): HU rises
  without matching mass-density change, so a HU->density model will overestimate density in enhanced organs. 8+ organs have no model class.
  Lung is untextured (no parenchyma bins), so lung_parenchyma / fissure / emphysema ground truth does not exist. Registration still required
  (axis order of the liver BIN differs: (c,a,b)); orientation not verified here. 3 cases need the highvasc table.

## 7. Split procedure (proposal, numbers not fixed)
- Both cohorts: one phantom per id, so subject-level split = id-level split; no patient grouping needed within a cohort. Lung-lesion vs COPD
  ids are disjoint and anatomies appear distinct, so lung lesions can serve as held-out subjects for COPD models.
- LungLesions: stratify on lesion burden (number of distinct lesion IDs / lesion volume, from full-volume count), texture batch k (1-6),
  body size (phantom dims), and dose if extractable from mAs vectors. Decide upfront how to treat 12403 (no material table: exclude from
  density evaluation, or use for label-only tasks).
- LiverLesions: stratify on sex, liver batch k, cropped vs not, lesion burden; keep highvasc trio (pt142/pt269/pt476) spread or noted;
  treat vf50/vm50 (reference anatomies) as one group out of caution.

## Unresolved
- 12403: no density table; recon present; projection pairing unverified.
- Meaning of `cropped`, `ribs_fixed`, `lesion_fixed`, texture/liver batch index k.
- Voxel sizes remain assumed (0.25/0.6 mm); only relative scale 2.4 is measured.
- Lesion counts are from 5 slices only; full counts need a full-volume pass (compute node).
- Orientation/flip of lung and liver recons vs phantoms not registered here.
- Whether 108 (highvasc aorta) occurs in any phantom (not seen in the 5-slice survey).
