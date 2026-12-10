# TrueCT COPD — CT to physical density

Research code and records for recovering voxel-wise **mass density (g/cm³)** and tissue material from reconstructed
chest CT. The models are trained on the 67 TrueCT COPD virtual-patient phantoms, whose density and labels are
known exactly.

- **Scientific plan:** `plans/plan-001.yaml`
- **Current status and next actions:** `state/STATUS.md`
- **Experiment journals:** `state/experiments/` (E00 data and geometry, E01 intensity baselines, E02 U-Nets,
  E03 diffusion, E04 held-out test, E05 anatomy and generalisation, real CT)
- **Evidence:** small metrics, tables and figures in `reports/`. Large outputs stay on the cluster workspace
  (`settings.yaml`).
- **Shared code:** `truect/` (data access, evaluation region, metrics). Experiment code lives on
  `experiment/*` branches.
- **Splits:** `configs/` (COPD 46/10/11; LungLesions and LiverLesions 45/10/11). Test subjects stay blinded.

## Report
Quarto site in `docs/report/`, published at https://yubrajbhandari923.github.io/truect-copd-density/
(GitHub Pages; the site is public even though the repository is private). Render from the main checkout, not
from a worktree under `.worktrees/`: Quarto skips inputs in hidden directories. Update with
`cd docs/report && quarto render && quarto publish gh-pages --no-prompt`.

## Data privacy
The repository is public. Real hospital CT (DUHS) series are referred to only by anonymous IDs (`RealCT-Pnn-sNN`);
the mapping to DUHS series names is in `$W/private/realct_id_map.tsv` on the cluster (not in git). Never commit DUHS
series names, patient numbers, or images of real patient CT; anonymise per-case tables before copying them into
`reports/`.
