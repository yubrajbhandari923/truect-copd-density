| Tissue | Voxels | σ (mm) | r U-Net | r B3 | r CT | SD ratio U-Net | SD ratio B3 | Centred RMSE U-Net (g/cm³) | True SD (g/cm³) |
|---|---|---|---|---|---|---|---|---|---|
| Lung parenchyma | all | 0 | 0.65 | 0.32 | 0.38 | 0.88 | 1.47 | 0.0579 | 0.0735 |
| Lung parenchyma | interior | 0 | 0.45 | 0.09 | 0.15 | 0.49 | 1.16 | 0.0496 | 0.0556 |
| Lung parenchyma | interior | 1.2 | 0.76 | 0.22 | 0.37 | 0.74 | 1.98 | 0.0115 | 0.0176 |
| Spine trabecular | all | 0 | 0.54 | 0.01 | 0.16 | 0.67 | 0.93 | 0.0426 | 0.0500 |
| Spine trabecular | interior | 0 | 0.49 | 0.02 | 0.18 | 0.62 | 0.87 | 0.0407 | 0.0461 |
| Spine trabecular | interior | 1.2 | 0.77 | 0.03 | 0.37 | 0.92 | 1.68 | 0.0142 | 0.0218 |
| Rib trabecular | all | 0 | 0.39 | 0.02 | 0.14 | 0.52 | 0.84 | 0.0390 | 0.0419 |
| Rib trabecular | interior | 0 | 0.42 | 0.02 | 0.17 | 0.52 | 0.69 | 0.0394 | 0.0431 |
| Rib trabecular | interior | 1.2 | 0.68 | 0.03 | 0.29 | 0.81 | 1.23 | 0.0159 | 0.0216 |
| Muscle | all | 0 | 0.76 | 0.41 | 0.30 | 1.61 | 4.37 | 0.0227 | 0.0212 |
| Muscle | interior | 0 | – | – | – | – | – | 0.0096 | 0.0000 |
| Muscle | interior | 1.2 | – | – | – | – | – | 0.0070 | 0.0000 |
| Emphysema | all | 0 | 0.73 | 0.35 | 0.42 | 1.30 | 1.61 | 0.0276 | 0.0310 |
| Emphysema | interior | 0 | – | – | – | – | – | 0.0128 | 0.0000 |
| Emphysema | interior | 1.2 | – | – | – | – | – | 0.0092 | 0.0000 |

Means over 10 COPD validation subjects. Muscle and emphysema have one true density per subject away from boundaries, so their interior r is undefined and any predicted interior SD is texture the model adds.

Maps show subject 10379 (median lung-parenchyma r).
