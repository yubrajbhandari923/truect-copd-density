"""E11.3 cross-cohort generalisation matrix and E11.4 paired comparisons (local, from subj.py pred npz files).

Per model x VAL subject: density MAE / RMSE / bias over the evaluation region; on 'common support' (the 19 COPD classes,
which every model can output) and on cohort-only classes; mean per-class Dice over classes present (common / all);
per-tissue subject-mean error. Paired differences vs a reference model (M-COPD = u5a_wide) with subject bootstrap.
Regimes: in-distribution (model trained on that cohort), zero-shot (not trained on it), combined.
  python matrix.py <subj_dir> <rep_dir> <fig_dir> <model> [<model> ...]
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import CLASSES_EXT  # noqa: E402

K = len(CLASSES_EXT)
COMMON = list(range(19))
TRAINED = {"m_copd": {"copd"}, "m_lung": {"lunglesions"}, "m_liver": {"liverlesions"}, "m_chest": {"copd", "lunglesions"},
           "m_all": {"copd", "lunglesions", "liverlesions"}, "m_mix46": {"copd", "lunglesions", "liverlesions"},
           "m_all_long": {"copd", "lunglesions", "liverlesions"}}
LABEL = {"m_copd": "M-COPD", "m_lung": "M-LUNG", "m_liver": "M-LIVER", "m_chest": "M-CHEST", "m_all": "M-ALL",
         "m_mix46": "M-MIX46", "m_all_long": "M-ALL-long"}
COH = {"copd": "COPD", "lunglesions": "LungLesions", "liverlesions": "LiverLesions"}
B = 2000
RNG = np.random.default_rng(20261230)


def dice(conf, ks):
    d = []
    for k in ks:
        t, p = conf[k].sum(), conf[:, k].sum()
        if t > 0:
            d.append(2 * conf[k, k] / (t + p))
    return float(np.mean(d)) if d else np.nan


def subject_rows(subj, models):
    rows = []
    for m in models:
        for f in sorted((Path(subj) / "pred" / m).glob("*.npz")):
            coh, sid = f.stem.split("__")
            z = np.load(f)
            n, ae, se = z["n"][:, 0], np.nan_to_num(z["ae_R7"][:, 0]), np.nan_to_num(z["se_R7"][:, 0])
            zt = np.load(Path(subj) / "truth" / f.name)
            bias = (np.nansum(z["s_R7"][:, 0]) - np.nansum(zt["s_rho"][:, 0])) / n.sum()
            cm = np.zeros(K, bool); cm[COMMON] = True
            new = ~cm & (n > 0)
            r = dict(model=m, cohort=coh, sid=sid, regime="in-distribution" if coh in TRAINED[m] else "zero-shot",
                     mae=ae.sum() / n.sum(), bias=bias, rmse=np.sqrt(se.sum() / n.sum()), mae_common=ae[cm].sum() / n[cm].sum(),
                     mae_new=ae[new].sum() / n[new].sum() if new.any() else np.nan,
                     dice_common=dice(z["conf"], [k for k in COMMON if n[k] > 0]),
                     dice_all=dice(z["conf"], [k for k in range(K) if n[k] > 0]),
                     dice_new=dice(z["conf"], list(np.flatnonzero(new))) if new.any() else np.nan,
                     frac_new_voxels=n[new].sum() / n.sum())
            rows.append(r)
    return pd.DataFrame(rows)


def paired(S, ref, metric):
    out = []
    for m in S.model.unique():
        if m == ref:
            continue
        for coh in S.cohort.unique():
            a = S[(S.model == m) & (S.cohort == coh)].set_index("sid")[metric]
            b = S[(S.model == ref) & (S.cohort == coh)].set_index("sid")[metric]
            j = a.index.intersection(b.index)
            if len(j) < 3:
                continue
            d = (a[j] - b[j]).values
            bs = [d[RNG.integers(0, len(d), len(d))].mean() for _ in range(B)]
            out.append(dict(model=m, ref=ref, cohort=coh, metric=metric, n=len(d), mean_diff=d.mean(),
                            lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), n_better=int((d < 0).sum() if "mae" in metric or "rmse" in metric else (d > 0).sum())))
    return pd.DataFrame(out)


def figures(S, P, fd, models):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd.mkdir(parents=True, exist_ok=True)
    cohs = list(COH)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for a, (met, title, cm) in zip(ax, [("mae", "density MAE (g/cm³)", "viridis_r"), ("mae_common", "MAE, 19 shared classes", "viridis_r"),
                                         ("dice_all", "mean class Dice (all present)", "viridis")]):
        M = np.array([[S[(S.model == m) & (S.cohort == c)][met].median() for c in cohs] for m in models])
        im = a.imshow(M, cmap=cm, aspect="auto")
        for i in range(len(models)):
            for j in range(3):
                reg = "ID" if cohs[j] in TRAINED[models[i]] else "ZS"
                a.text(j, i, f"{M[i, j]:.3f}\n{reg}", ha="center", va="center", fontsize=7, color="w" if (M[i, j] - np.nanmin(M)) / (np.nanmax(M) - np.nanmin(M) + 1e-9) < .5 else "k")
        a.set_xticks(range(3), [COH[c] for c in cohs]); a.set_yticks(range(len(models)), [LABEL[m] for m in models]); a.set_title(title, fontsize=8.5)
        fig.colorbar(im, ax=a, fraction=0.05)
    fig.suptitle("F07 · Cross-cohort generalisation (median over validation subjects; ID = trained on the cohort, ZS = zero-shot)", fontsize=9)
    fig.tight_layout(); fig.savefig(fd / "f07_generalisation.png", dpi=200); fig.savefig(fd / "f07_generalisation.pdf"); plt.close(fig)


def main(subj, rep, fd, models):
    rep, fd = Path(rep), Path(fd); rep.mkdir(parents=True, exist_ok=True)
    S = subject_rows(subj, models)
    S.to_csv(rep / "matrix_subject.csv", index=False)
    M = S.groupby(["model", "cohort", "regime"]).agg(n=("sid", "count"), **{f"{k}_median": (k, "median") for k in
                                                     ("mae", "rmse", "bias", "mae_common", "mae_new", "dice_common", "dice_all", "dice_new")}).reset_index()
    M.to_csv(rep / "matrix.csv", index=False)
    P = pd.concat([paired(S, "m_copd", k) for k in ("mae", "mae_common", "dice_common", "dice_all")] +
                  [paired(S, "m_all", k) for k in ("mae", "mae_common")], ignore_index=True)
    P.to_csv(rep / "paired_vs_ref.csv", index=False)
    figures(S, P, fd, [m for m in LABEL if m in models])
    return M, P


if __name__ == "__main__":
    M, P = main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
    pd.set_option("display.width", 220)
    print(M.round(4).to_string()); print(P.round(4).to_string())
