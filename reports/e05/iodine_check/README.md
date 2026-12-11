# E05: iodinated contrast in LiverLesions (u5a_wide, VAL, 9 phantoms)

Code `experiments/e05/iodine_check.py` @ 7466436, staged at `$W/code/iodine-7466436`, srun on node004 (2026-12-10).
Self-test passed: xraylib μ/ρ at 70 keV for I is 5.02 and for water 0.193 cm²/g; liver tissue attenuates more per gram than COPD muscle.
Pure voxels in the eval region. Predicted μ = predicted density × μ/ρ of the predicted class, taken from COPD 10313's DukeSim table (this is what an exported phantom would simulate).
Truth μ = true density × μ/ρ of the voxel's own organ ID, from the subject's LiverLesions table. Values are HU at 70 keV, monoenergetic.

| tissue | iodine w | truth HU70 | iodine part | predicted HU70 | error | density part | material part | density bias |
|---|---|---|---|---|---|---|---|---|
| aorta | 0.0047 | 188 | 132 | 55 | −132 | −19 | −114 | −0.017 |
| kidney | 0.0046 | 172 | 126 | 56 | −116 | −23 | −93 | −0.021 |
| liver | 0.0034 | 147 | 95 | 49 | −98 | −7 | −91 | −0.006 |
| pancreas | 0.0034 | 123 | 92 | 45 | −78 | +10 | −88 | +0.009 |
| spleen | 0.0031 | 141 | 86 | 50 | −91 | −7 | −84 | −0.007 |
| liver lesion | 0.0010 | 80 | 29 | 27 | −54 | −25 | −29 | −0.024 |
| muscle (control) | 4e-5 | 46 | 1 | 40 | −5 | −4 | −2 | −0.004 |

Reading:
- **Density works.** The model is blind to iodine: predicted mass density stays within about 0.02 g/cm³ of truth. It does not inflate density to mimic the extra attenuation; matching the iodine would need about +0.09 g/cm³.
- **The material, and so the simulator input, fails by construction.** No COPD material contains iodine, so the predicted phantom simulates unenhanced tissue. The error is about the whole iodine contribution, and it sits in the material part.
- **Liver–lesion contrast collapses:** 67 HU in truth (147 vs 80) against 23 HU predicted (49 vs 27).
- **The enhancement is visible in the input recon:** mean recon HU is liver 78, aorta 102, kidney 106 against muscle 24. Recon HU is not 70 keV HU (muscle recon 24 vs 46 ideal), so only differences are comparable.
