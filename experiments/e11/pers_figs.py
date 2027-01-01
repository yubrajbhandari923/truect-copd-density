"""Phase III personalisation figures from pers.py / e07 analyze.py outputs (local).
  python pers_figs.py <rep_dir> <fig_dir>
rep_dir: pers_summary.csv, pers_subject.csv, calibration_loo.csv (reports/e11), personalization.csv (reports/e07).
F08 organ x model interior MAE; F11 organ x model slope and SD ratio; F10 true vs predicted offsets; F09 reference vs
learned gain; F13 local heterogeneity; F20 summary of which tissues benefit.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import COLOR, LABEL, MODELS  # noqa: E402

COH = {"copd": "COPD", "lunglesions": "LungL", "liverlesions": "LiverL"}
ROWS = [("copd", "lungs"), ("copd", "lung_parenchyma"), ("copd", "emphysema"), ("copd", "vessel"), ("copd", "muscle"),
        ("copd", "body"), ("copd", "aorta"), ("copd", "spine_trabecular"),
        ("lunglesions", "lungs"), ("lunglesions", "lung_parenchyma"), ("lunglesions", "lung_lesion"), ("lunglesions", "muscle"),
        ("liverlesions", "liver"), ("liverlesions", "liver_lesion"), ("liverlesions", "spleen"), ("liverlesions", "kidney"),
        ("liverlesions", "aorta"), ("liverlesions", "muscle"), ("liverlesions", "body")]


def save(fig, fd, name):
    for ext in ("png", "pdf"):
        fig.savefig(fd / f"{name}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def heat(ax, M, rows, cols, fmt, cmap, vmin, vmax, title):
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                v = (M[i, j] - vmin) / (vmax - vmin)
                ax.text(j, i, fmt(M[i, j]), ha="center", va="center", fontsize=6.5, color="w" if v < 0.3 or v > 0.8 else "k")
    ax.set_xticks(range(len(cols)), [LABEL[c].replace(" (u5a_wide)", "").replace(" (125k)", "") for c in cols], rotation=35, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(rows)), [f"{COH[c]} · {t}" for c, t in rows], fontsize=7.5)
    ax.set_title(title, fontsize=9)
    return im


def mat(P, rows, models, key, region="interior"):
    Q = P[P.region == region].set_index(["cohort", "tissue", "model"])[key]
    return np.array([[Q.get((c, t, m), np.nan) for m in models] for c, t in rows])


def main(rep, fd):
    rep, fd = Path(rep), Path(fd); fd.mkdir(parents=True, exist_ok=True)
    P = pd.read_csv(rep / "pers_summary.csv")
    S = pd.read_csv(rep / "pers_subject.csv")
    models = [m for m in MODELS if m in set(P.model)]
    rows = [r for r in ROWS if ((P.cohort == r[0]) & (P.tissue == r[1])).any()]

    # F08: interior voxel MAE, boundary voxel MAE
    fig, ax = plt.subplots(1, 3, figsize=(15, 6.5), gridspec_kw=dict(wspace=0.55))
    for a, reg in zip(ax, ("interior", "boundary", "whole")):
        M = mat(P, rows, models, "vox_mae", reg) * 1000
        H = mat(P, rows, ["m_copd"], "vox_mae_R6o", reg) * 1000  # model-independent: linear HU fit on the true class
        M = np.c_[H, M]
        im = heat(a, M, rows, ["hu"] + models, lambda v: f"{v:.0f}", "magma_r", 0, np.nanpercentile(M, 95), f"Voxel MAE, {reg} (mg/cm³)")
        if reg != "interior":
            a.set_yticklabels([])
        fig.colorbar(im, ax=a, fraction=0.04)
    fig.suptitle("F08 · Organ × model density error on the same VAL phantoms (interior = ≥3 mm from the class boundary; raw HU = per-class linear HU→density fit on TRAIN, applied on the true mask)", fontsize=10)
    save(fig, fd, "f08_organ_model_mae")

    # F11: personalisation slope and between-subject SD ratio
    fig, ax = plt.subplots(1, 3, figsize=(15, 6.5), gridspec_kw=dict(wspace=0.55))
    for a, (key, ttl, lo, hi, cm) in zip(ax, (("slope", "Recovery slope (pred offset on true offset)", -0.2, 1.2, "viridis"),
                                             ("sd_ratio", "Between-subject SD ratio pred / truth", 0, 1.5, "viridis"),
                                             ("G_train", "Gain over train-mean reference G", -1, 1, "RdBu"))):
        M = mat(P, rows, models, key)
        im = heat(a, np.clip(M, lo - 1e-9, None) if key == "G_train" else M, rows, models, lambda v: f"{v:.2f}", cm, lo, hi, ttl)
        if key != "slope":
            a.set_yticklabels([])
        fig.colorbar(im, ax=a, fraction=0.04)
    fig.suptitle("F11 · Patient-specific recovery, interior region (1 = perfect; G < 0: worse than assigning the population mean; G clipped at −1)", fontsize=10)
    save(fig, fd, "f11_slope_heatmap")

    # F10: true vs predicted patient offsets (centred subject means), six key tissues, all models
    key = [("copd", "emphysema"), ("copd", "lung_parenchyma"), ("copd", "muscle"), ("lunglesions", "lung_lesion"), ("liverlesions", "liver"), ("liverlesions", "spleen")]
    fig, ax = plt.subplots(2, 3, figsize=(12, 7.6))
    for a, (c, t) in zip(ax.flat, key):
        g = S[(S.cohort == c) & (S.tissue == t) & (S.region == "interior")]
        lim = 0
        for m in models:
            h = g[g.model == m]
            if h.empty:
                continue
            x, y = (h.truth - h.truth.mean()) * 1000, (h.pred - h.pred.mean()) * 1000
            lim = max(lim, 1.6 * np.abs(x).max())
            a.scatter(x, np.clip(y, -lim, lim), s=16, color=COLOR[m], alpha=0.85, label=LABEL[m], edgecolor="none")
        a.plot([-lim, lim], [-lim, lim], color="#777", lw=0.8, ls="--")
        a.set(xlim=(-lim * 1.05, lim * 1.05), ylim=(-lim * 1.05, lim * 1.05), title=f"{COH[c]} · {t} (n={g.sid.nunique()})",
              xlabel="true offset (mg/cm³)", ylabel="predicted offset (mg/cm³)")
        a.axhline(0, color="#ddd", lw=0.5, zorder=0); a.axvline(0, color="#ddd", lw=0.5, zorder=0)
    ax.flat[0].legend(fontsize=6.5, frameon=False)
    fig.suptitle("F10 · Patient-specific offsets (subject mean − cohort mean), interior; dashed = identity (perfect personalisation), flat = shrinkage to the mean; points beyond the axis are clipped to its edge", fontsize=9.5)
    fig.tight_layout(); save(fig, fd, "f10_offsets")

    # F13: local heterogeneity. Textured tissues (true within-subject SD > 2 mg/cm3): correlation and amplitude.
    # Uniform tissues (truth is one value per subject): the spurious texture the model adds (its within-subject SD).
    I = P[P.region == "interior"].groupby(["cohort", "tissue"]).sd_within_truth.first()
    tex = [r for r in rows if r[1] != "lungs" and I.get(r, 0) > 0.002]
    uni = [r for r in rows if I.get(r, 1) < 0.001]
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw=dict(wspace=0.55, width_ratios=[1.15, 1, 1]))
    W = mat(P, tex, models, "within_r")
    hu = P[P.region == "interior"].groupby(["cohort", "tissue"]).within_r_hu.first()
    W = np.c_[np.array([hu.get(r, np.nan) for r in tex]), W]
    im = heat(ax[0], W, tex, ["hu"] + models, lambda v: f"{v:.2f}", "viridis", 0, 1, "Textured tissue: within-subject r\nwith true local density (col. 1 = raw HU)")
    fig.colorbar(im, ax=ax[0], fraction=0.04)
    im = heat(ax[1], mat(P, tex, models, "within_sd_ratio"), tex, models, lambda v: f"{v:.2f}", "viridis", 0, 1.5, "Textured tissue: within-subject\nSD ratio pred / truth")
    ax[1].set_yticklabels([]); fig.colorbar(im, ax=ax[1], fraction=0.04)
    im = heat(ax[2], mat(P, uni, models, "sd_within_pred") * 1000, uni, models, lambda v: f"{v:.1f}", "magma_r", 0, 15, "Uniform tissue (true within SD < 1 mg/cm³):\nspurious model texture, SD (mg/cm³)")
    fig.colorbar(im, ax=ax[2], fraction=0.04)
    fig.suptitle("F13 · Local heterogeneity ε(x), 3 mm interior", fontsize=10)
    save(fig, fd, "f13_local_heterogeneity")



def f01(rep07, consts, fd):
    """F01: cohort sizes and the physical-property coverage of the phantom populations (truth only, TRAIN+VAL)."""
    import json
    from common import CLASSES_EXT
    fd = Path(fd); fd.mkdir(parents=True, exist_ok=True)
    T = pd.read_csv(Path(rep07) / "truth_subject.csv")
    icru = json.load(open(consts))["icru"]
    T = T[T.region == "interior"]
    splits = {c: json.load(open(Path(__file__).resolve().parents[2] / f"configs/splits_{c}.json")) for c in COH}
    tis = ["lungs", "lung_parenchyma", "emphysema", "vessel", "muscle", "body", "aorta", "spine_trabecular", "liver", "spleen", "kidney"]
    ccol = {"copd": "#0072B2", "lunglesions": "#56B4E9", "liverlesions": "#E69F00"}
    fig = plt.figure(figsize=(15, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 3, 1.5], wspace=0.3)
    a = fig.add_subplot(gs[0])
    for i, c in enumerate(COH):
        bot = 0
        for part, al in (("train", 1.0), ("val", 0.6), ("test", 0.25)):
            n = len(splits[c][part])
            a.bar(i, n, bottom=bot, color=ccol[c], alpha=al, edgecolor="w")
            a.text(i, bot + n / 2, f"{part}\n{n}", ha="center", va="center", fontsize=7)
            bot += n
    a.set_xticks(range(3), [COH[c] for c in COH], fontsize=8); a.set_ylabel("phantoms"); a.set_title("Cohorts (test sealed for E04)", fontsize=9)
    a = fig.add_subplot(gs[1])
    for j, t in enumerate(tis):
        k_ = CLASSES_EXT.index(t) if t in CLASSES_EXT else None
        doc = icru[k_] if k_ is not None and np.isfinite(icru[k_]) else np.nan
        ref = doc if np.isfinite(doc) else T[T.tissue == t].truth.mean()
        for k, c in enumerate(COH):
            v = T[(T.cohort == c) & (T.tissue == t)].truth
            if v.empty:
                continue
            x = j + (k - 1) * 0.25 + RNG.uniform(-0.06, 0.06, len(v))
            a.scatter(x, (v - ref) * 1000, s=7, color=ccol[c], label=COH[c] if j == 0 else None, alpha=0.8, edgecolor="none")
        a.text(j, -290, "doc." if np.isfinite(doc) else "pooled", ha="center", fontsize=6, color="#555")
    a.axhline(0, color="k", lw=0.8)
    a.set_yscale("symlog", linthresh=10); a.set_ylim(-320, 320)
    a.set_xticks(range(len(tis)), tis, rotation=30, ha="right", fontsize=8); a.set_ylabel("subject mean − reference (mg/cm³, symlog)")
    a.legend(fontsize=7, frameon=False, ncol=3, loc="upper right")
    a.set_title("Subject means vs reference (documented TrueCT value, or pooled mean if none); interior, TRAIN+VAL", fontsize=9)
    a = fig.add_subplot(gs[2])
    for c in COH:
        g = T[T.cohort == c].groupby("tissue").agg(bsd=("truth", "std"), wsd=("sd_rho", "mean"), n=("sid", "count"))
        g = g[(g.n >= 10) & (g.bsd > 0)]
        a.scatter(g.wsd * 1000, g.bsd * 1000, s=16, color=ccol[c], label=COH[c])
        for t, r in g.iterrows():
            if t in ("emphysema", "lung_parenchyma", "liver", "muscle", "lungs", "vessel", "spleen"):
                a.annotate(t, (r.wsd * 1000, r.bsd * 1000), fontsize=6, xytext=(2, 2), textcoords="offset points")
    lim = [0.05, 300]
    a.plot(lim, lim, color="#999", ls="--", lw=0.8)
    a.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="mean within-subject SD (mg/cm³)", ylabel="between-subject SD of means (mg/cm³)")
    a.set_title("What varies: between vs within subjects", fontsize=9); a.legend(fontsize=7, frameon=False)
    fig.suptitle("F01 · TrueCT cohorts and physical-property coverage (phantom truth, no model)", fontsize=10)
    save(fig, fd, "f01_inventory")


RNG = np.random.default_rng(1)


if __name__ == "__main__":
    if sys.argv[1] == "f01":
        f01(*sys.argv[2:5])
    else:
        main(*sys.argv[1:3])
