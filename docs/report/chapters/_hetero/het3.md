| Method | Bias (pp) | MAE (pp) | r [95% CI] | Slope [95% CI] |
|---|---|---|---|---|
| CT LAA−950 | -10.02 | 10.02 | 0.88 [0.33, 1.00] | 0.46 [0.04, 0.57] |
| CT, threshold from training | +0.27 | 0.88 | 1.00 [0.99, 1.00] | 0.97 [0.90, 1.00] |
| Intensity LUT (B3) ρ < ρ* | +3.89 | 3.89 | 1.00 [0.98, 1.00] | 1.05 [1.02, 1.30] |
| 3D U-Net density ρ < ρ* | +0.06 | 0.08 | 1.00 [1.00, 1.00] | 1.00 [0.99, 1.01] |
| 3D U-Net emphysema class | -0.05 | 0.06 | 1.00 [1.00, 1.00] | 1.00 [0.99, 1.00] |
| 3D U-Net density, own lung mask | +0.09 | 0.12 | 1.00 [1.00, 1.00] | 1.00 [0.99, 1.00] |
| Truth density ρ < ρ* (reference) | +0.01 | 0.09 | 1.00 [1.00, 1.00] | 1.00 [0.99, 1.01] |

Truth: share of ground-truth lung voxels labelled emphysema (mean 14.7%, range 0.0–60.7%). Training-only thresholds: ρ* = 0.1730 g/cm³, CT* = -821 HU (both matched to the training emphysema fraction 16.8%). pp = percentage points. U-Net emphysema-class voxel Dice: median 0.96.

Density inside emphysema (interior voxels of the true mask, n = 9; one subject with < 1000 voxels left out): 3D U-Net r 0.97, slope 0.44, bias +0.007 g/cm³; Intensity LUT (B3) r -0.12, slope -0.00, bias -0.045 g/cm³; CT (1+HU/1000) r 0.88, slope 0.91, bias +0.036 g/cm³.
