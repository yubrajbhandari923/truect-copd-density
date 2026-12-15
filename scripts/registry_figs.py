"""Figures for the consolidated report, drawn only from saved evidence (no inference).
Usage (repo root): uv run --no-project --with matplotlib --with numpy python scripts/registry_figs.py
"""
import csv, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R, O = Path("reports"), Path("docs/report/figures/registry")
INK, SUB, GRID, C = "#191919", "#666666", "#e4e4e4", ["#257de0", "#f47230", "#00b894"]
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": SUB, "ytick.color": INK, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
                     "svg.fonttype": "none"})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(O / f"{name}.png", dpi=200); fig.savefig(O / f"{name}.svg"); plt.close(fig)


def ablations():
    V = {f.stem.split("_val_")[0]: json.load(open(f)) for f in (R / "e02/per_subject").glob("u5*.json")}
    runs = [("u5a_wide", "Wider (70.2M)"), ("u5_s11", "150k steps"), ("u5a_wcls03", "Class weight 0.3"), ("u5a_res", "Residual blocks"),
            ("u5a_lr3e4", "Learning rate 3e-4"), ("u5a_dice", "+ Dice loss"), ("u5a_p160", "160³ patches"), ("u5a_small", "Smaller (7.8M)")]
    fig, ax = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for a, (k, t) in zip(ax, [("density_mae", "Density MAE (g/cm³)\n← better"), ("material_macro_dice", "Material Dice\nbetter →"), ("macro_dice", "19-class Dice\nbetter →")]):
        for y, (r, _) in enumerate(runs):
            d = np.array([V[r][s][k] - V["u5a_ref75k"][s][k] for s in sorted(V[r])])
            lo, hi = np.percentile(d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1), [2.5, 97.5])
            a.plot([lo, hi], [y, y], color=C[0], lw=2); a.plot(d.mean(), y, "o", color=C[0], ms=8, mec="white", mew=1.5)
            n = int((d < 0).sum() if k == "density_mae" else (d > 0).sum())
            a.annotate(f"{n}/10", (1.02, y), xycoords=("axes fraction", "data"), va="center", fontsize=8, color=SUB)
        a.axvline(0, color=SUB, lw=1); a.set_xlabel(t); a.grid(axis="y", visible=False); a.locator_params(axis="x", nbins=4)
    ax[0].set_yticks(range(len(runs)), [n for _, n in runs]); ax[0].invert_yaxis()
    fig.suptitle("Change from the 75k-step 3D reference (mean, 95% CI; right: subjects improved)", fontsize=11, x=.02, ha="left")
    save(fig, "e02_3d_ablations")


def curves():
    X = list(csv.DictReader(open(R / "registry/val_curves.csv")))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for c, (r, n) in zip(C, [("u5a_wide", "Wide, 70.2M"), ("u5_s11", "Base, 150k schedule"), ("u5a_ref75k", "Base, 75k schedule")]):
        S = [x for x in X if x["run"] == r]
        for a, k in zip(ax, ("median_density_mae", "median_material_dice")):
            a.plot([int(x["step"]) / 1e3 for x in S], [float(x[k]) for x in S], "-o", color=c, lw=2, ms=4, label=n)
    ax[0].set_ylabel("Density MAE (g/cm³)"); ax[1].set_ylabel("Material Dice"); ax[1].legend(frameon=False, loc="lower right")
    for a in ax:
        a.set_xlabel("Training steps (thousands)")
    save(fig, "e02_3d_curves")


def diffusion():
    P = json.load(open(R / "e03/d1b_eval_80000.json"))["per_subject"].values()
    m = lambda r, k: np.mean([p[r][k] for p in P])
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8))
    for a, k, t in zip(ax, ("density_mae", "hist_w1", "grad_ratio"), ("Density MAE (g/cm³), lower is better", "Histogram distance, lower is better", "Sharpness ratio, 1 = truth")):
        for c, s, n in ((C[1], "s0", "Diffusion, 1 sample"), (C[2], "mean", "Diffusion, mean of 4")):
            a.plot(range(3), [m(f"ddim{q}_{s}", k) for q in (25, 50, 100)], "-o", color=c, lw=2, ms=8, mec="white", label=n)
        a.axhline(m("u5_s11", k), color=C[0], lw=2, label="3D U-Net (u5_s11)")
        a.set_xticks(range(3), ["25", "50", "100"]); a.set_xlabel("DDIM steps"); a.set_title(t, fontsize=10, loc="left"); a.set_ylim(bottom=0)
    ax[2].axhline(1, color=SUB, lw=1, ls=":"); ax[0].legend(frameon=False, loc="lower left", fontsize=8)
    save(fig, "e03_diffusion")


if __name__ == "__main__":
    O.mkdir(parents=True, exist_ok=True)
    ablations(); curves(); diffusion()
