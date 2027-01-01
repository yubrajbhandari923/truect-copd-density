| Cohort | Quantity | M-COPD | M-CHEST | M-ALL |
|---|---|---|---|---|
| CT-RATE | paired emph-control: lung density, pred (g/cm3) | 0.002 [-0.009, 0.015] | 0.001 [-0.013, 0.016] | 0.002 [-0.012, 0.015] |
| CT-RATE | paired emph-control: lung HU | -7.2 [-35.1, 23.4] | -7.2 [-34.5, 24.0] | -7.2 [-34.8, 23.2] |
| CT-RATE | lungs, 30 cases: r(pred density, 1+HU/1000) | 0.801 [0.631, 0.907] | 0.375 [0.071, 0.626] | 0.453 [0.137, 0.715] |
| CT-RATE | lungs, 30 cases: slope(pred density on 1+HU/1000) | 0.430 [0.337, 0.527] | 0.366 [0.080, 0.687] | 0.291 [0.099, 0.500] |
| CT-RATE | paired emph-control: LAA-950 of raw CT (pp) | 1.7 [-2.2, 5.2] | 1.7 [-2.1, 5.2] | 1.7 [-2.1, 5.2] |
| Merlin | emphysema-class fraction of lung bases, all 30 | 0.084 [0.051, 0.124] | 0.407 [0.352, 0.465] | 0.328 [0.269, 0.391] |
| CT-RATE | emphysema-class fraction of lung, control | 0.156 [0.117, 0.197] | 0.221 [0.128, 0.324] | 0.229 [0.148, 0.316] |
| CT-RATE | emphysema-class fraction of lung, emphysema | 0.169 [0.101, 0.234] | 0.227 [0.119, 0.349] | 0.239 [0.131, 0.361] |
| CT-RATE | r(pred emphysema fraction, LAA-950), all 30 | 0.306 [-0.113, 0.598] | -0.277 [-0.513, 0.001] | -0.252 [-0.481, 0.066] |
| Merlin | steatosis: pred liver effect / HU-implied effect (0.00105 g/cm3 per HU) | 0.223 [0.053, 0.514] | 0.190 [0.007, 0.476] | 0.224 [0.061, 0.509] |
| Merlin | steatosis-control: liver pred | -0.005 [-0.010, -0.001] | -0.005 [-0.009, -0.000] | -0.005 [-0.009, -0.001] |
| Merlin | steatosis-control: liver - spleen pred | -0.007 [-0.013, -0.000] | -0.007 [-0.013, -0.002] | -0.009 [-0.014, -0.004] |
| Merlin | steatosis effect on liver pred, adjusted for aorta HU | -0.005 [-0.010, -0.001] | -0.005 [-0.009, -0.000] | -0.005 [-0.009, -0.001] |
| Merlin | steatosis-control: liver HU | -22.7 [-36.2, -10.0] | -22.7 [-36.5, -9.4] | -22.7 [-35.7, -9.7] |
| Merlin | steatosis-control: liver - spleen HU | -27.2 [-37.0, -17.5] | -27.2 [-36.9, -17.6] | -27.2 [-37.2, -17.9] |
| Merlin | steatosis effect on liver HU, adjusted for aorta HU | -23.0 [-35.2, -11.3] | -23.0 [-35.0, -11.4] | -23.0 [-35.0, -10.7] |
| both | lungs: cases outside phantom TRAIN range [0.142, 0.328] | 0.083 | 0.100 | 0.050 |
| both | liver: cases outside phantom TRAIN range [1.050, 1.076] | 0.867 | 0.900 | 0.933 |
| Merlin | TotalSeg liver voxels classed as liver, steatosis | — | 0.000 [0.000, 0.000] | 0.012 [0.005, 0.022] |
| Merlin | TotalSeg liver voxels classed as liver, control | — | 0.000 [0.000, 0.000] | 0.027 [0.012, 0.042] |
| CT-RATE | emphysema-class fraction minus u5a_wide, CT-RATE controls | — | 0.065 [-0.030, 0.164] | 0.072 [-0.015, 0.160] |
| Merlin | emphysema-class fraction minus u5a_wide, Merlin lung bases | — | 0.323 [0.281, 0.365] | 0.244 [0.203, 0.288] |

**CT-RATE lungs by reconstruction kernel** (residual = predicted density − (1 + HU/1000), mean ± SD; emphysema-class fraction; raw LAA−950)

| Model | Kernel | n | residual (g/cm³) | emphysema class | LAA−950 |
|---|---|---|---|---|---|
| M-ALL | Bl56f | 4 | +0.118 ± 0.023 | 0.07 | 0.161 |
| M-ALL | Br40f | 10 | +0.031 ± 0.022 | 0.44 | 0.015 |
| M-ALL | YA | 16 | +0.034 ± 0.036 | 0.14 | 0.049 |
| M-CHEST | Bl56f | 4 | +0.118 ± 0.020 | 0.07 | 0.161 |
| M-CHEST | Br40f | 10 | +0.007 ± 0.036 | 0.46 | 0.015 |
| M-CHEST | YA | 16 | +0.042 ± 0.041 | 0.11 | 0.049 |
| M-COPD | Bl56f | 4 | +0.077 ± 0.020 | 0.27 | 0.161 |
| M-COPD | Br40f | 10 | +0.054 ± 0.015 | 0.23 | 0.015 |
| M-COPD | YA | 16 | +0.056 ± 0.037 | 0.09 | 0.049 |
