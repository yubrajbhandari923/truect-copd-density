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

## Start here (handover, 2026-12-15)
- Findings on one page: `docs/report/chapters/findings.qmd`
- Main report (what the wide 3D U-Net recovers, by question): `docs/report/chapters/report.qmd`; supplement with full tables, earlier analyses, reproduction steps and known discrepancies: `docs/report/chapters/supplement.qmd`; slide images: `docs/report/chapters/assets.qmd`
- Phase III (patient-specific physics of phantoms; 7 multi-cohort models, personalisation, clinical transfer, final assessment and recommended E04 protocol): `docs/report/chapters/phantoms.qmd`; code and evidence on branch `experiment/e11-multicohort` (`experiments/e06`–`e11`, `reports/e06`–`e11`).
- Registries: `reports/registry/` (`experiments.tsv`, `results.csv`, `runs.csv`, `figures.tsv`, environment lists).
  `python3 scripts/build_registry.py` recomputes every registered value from the saved evidence.
- **No held-out test result exists** (E04 not started). All COPD numbers are from 10 validation subjects.

## Report
Quarto site in `docs/report/`, published at https://yubrajbhandari923.github.io/truect-copd-density/
(GitHub Pages; the site and the repository are both public). Render from the main checkout, not
from a worktree under `.worktrees/`: Quarto skips inputs in hidden directories. Update with
`cd docs/report && quarto render && quarto publish gh-pages --no-prompt`.

## Data privacy
The repository is public. Real hospital CT (DUHS) series are referred to only by anonymous IDs (`RealCT-Pnn-sNN`);
the mapping to DUHS series names is in `$W/private/realct_id_map.tsv` on the cluster (not in git). Never commit DUHS
series names, patient numbers, or images of real patient CT; anonymise per-case tables before copying them into
`reports/`.
