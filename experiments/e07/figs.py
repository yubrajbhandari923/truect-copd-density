"""E07 figures F09-F12 (local): personalisation gain heatmap, subject-level scatter, slopes/variance ratios, decomposition.
  python figs.py <reports/e07> <figdir> <model> [cohort]
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

TIS = ["lungs", "emphysema", "lung_parenchyma", "body", "muscle", "aorta", "spine_trabecular", "liver", "spleen", "kidney"]
NAME = {"lungs": "whole lungs", "emphysema": "emphysema", "lung_parenchyma": "lung parenchyma", "body": "fat", "muscle": "muscle",
        "aorta": "blood (aorta)", "spine_trabecular": "spine trabecular", "liver": "liver", "spleen": "spleen", "kidney": "kidney"}
METH = [("R2", "pred. class + literature"), ("R3", "pred. class + train mean"), ("R4", "isotonic HU map"),
        ("R6", "pred. class + linear HU"), ("R6o", "true class + linear HU (oracle)"), ("R8", "reference-informed (EB + local)"),
        ("R7", "U-Net (direct)")]


def main(rep, fd, model, cohort="copd"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    rep, fd = Path(rep), Path(fd); fd.mkdir(parents=True, exist_ok=True)
    S = pd.read_csv(rep / "personalization.csv")
    S = S[(S.model == model) & (S.region == "interior")]
    P = pd.read_csv(rep / "pred_subject.csv", dtype={"sid": str})
    P = P[(P.model == model) & (P.region == "interior")]
    plt.rcParams.update({"font.size": 8})
    # F09
    cohorts = [c for c in ("copd", "lunglesions", "liverlesions") if c in S.cohort.unique()]
    fig, ax = plt.subplots(1, len(cohorts), figsize=(5.2 * len(cohorts), 4.2), squeeze=False, gridspec_kw=dict(wspace=0.55))
    for a, c in zip(ax[0], cohorts):
        tis = [t for t in TIS if ((S.cohort == c) & (S.tissue == t)).any()]
        M = np.array([[S[(S.cohort == c) & (S.tissue == t) & (S.method == m)].G_train.mean() for m, _ in METH] for t in tis])
        im = a.imshow(np.clip(M, -1, 1), cmap="RdBu", norm=TwoSlopeNorm(0, -1, 1), aspect="auto")
        for i in range(len(tis)):
            for j in range(len(METH)):
                v = M[i, j]
                a.text(j, i, "" if np.isnan(v) else (f"{v:.2f}" if v > -1 else "<−1"), ha="center", va="center", fontsize=6)
        a.set_xticks(range(len(METH)), [m[1] for m in METH], rotation=55, ha="right"); a.set_yticks(range(len(tis)), [NAME[t] for t in tis])
        a.set_title({"copd": "COPD (in-distribution)", "lunglesions": "LungLesions (zero-shot)", "liverlesions": "LiverLesions (zero-shot)"}[c], fontsize=8.5)
    fig.colorbar(im, ax=ax[0].tolist(), shrink=0.7, label="gain vs training mean (1 = perfect, 0 = mean, <0 worse)")
    fig.suptitle(f"F09 · Personalisation gain per tissue (subject means, 3 mm interior, validation; model {model})", fontsize=9)
    fig.savefig(fd / f"f09_gain_{model}.png", dpi=200, bbox_inches="tight"); fig.savefig(fd / f"f09_gain_{model}.pdf", bbox_inches="tight"); plt.close(fig)
    # F10 + F11
    tis = [t for t in ["lungs", "emphysema", "body", "muscle", "aorta", "spine_trabecular"] if ((P.cohort == cohort) & (P.tissue == t)).any()]
    fig, ax = plt.subplots(1, len(tis), figsize=(2.6 * len(tis), 2.8))
    for a, t in zip(ax, tis):
        g = P[(P.cohort == cohort) & (P.tissue == t)]
        lo, hi = min(g.truth.min(), g.R7.min(), g.R8.min()), max(g.truth.max(), g.R7.max(), g.R8.max())
        pad = 0.05 * (hi - lo + 1e-9)
        a.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=.6)
        a.plot(g.truth, g.R7, "o", ms=4, color="#2171b5", label="U-Net")
        a.plot(g.truth, g.R8, "^", ms=4, mfc="none", color="#d94801", label="reference-informed")
        a.axhline(g.R1.iloc[0] if "R1" in g else np.nan, color="grey", lw=.6, ls=":")
        s = S[(S.cohort == cohort) & (S.tissue == t) & (S.method == "R7")]
        a.set_title(f"{NAME[t]}\nU-Net slope {s.slope.iloc[0]:.2f}, var ratio {s.var_ratio.iloc[0]:.2f}" if len(s) else NAME[t], fontsize=7.5)
        a.set_xlabel("true mean density"); a.ticklabel_format(useOffset=False)
    ax[0].set_ylabel("estimated mean density"); ax[0].legend(fontsize=6, frameon=False)
    fig.suptitle(f"F10/F11 · Subject-level recovery ({cohort}, validation, n≈10; dotted: training mean)", fontsize=9)
    fig.tight_layout(); fig.savefig(fd / f"f10_scatter_{model}_{cohort}.png", dpi=200); fig.savefig(fd / f"f10_scatter_{model}_{cohort}.pdf"); plt.close(fig)
    # F12 decomposition
    D = json.load(open(rep / "decomposition_truth.json"))
    fig, a = plt.subplots(figsize=(5.2, 2.6))
    lab = [" + ".join(d["cohorts"]) + f" (n={d['n']}, SD {d['sd_rho']:.3f})" for d in D]
    left = np.zeros(len(D))
    for k, c in (("fractions", "#2171b5"), ("densities", "#d94801"), ("interaction", "#bdbdbd")):
        v = np.array([max(d["var_share"][k], 0) for d in D])
        a.barh(lab, v, left=left, color=c, label={"fractions": "tissue fractions (anatomy)", "densities": "material densities",
                                                  "interaction": "interaction"}[k]); left += v
    a.set_xlim(0, 1); a.set_xlabel("share of between-subject variance of whole-lung mean density (truth)")
    a.legend(fontsize=6.5, frameon=False, loc="lower right"); a.invert_yaxis(); a.spines[["top", "right"]].set_visible(False)
    a.set_title("F12 · Anatomical vs physical sources of lung density differences", fontsize=8.5)
    fig.tight_layout(); fig.savefig(fd / "f12_decomposition.png", dpi=200); fig.savefig(fd / "f12_decomposition.pdf"); plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:])
