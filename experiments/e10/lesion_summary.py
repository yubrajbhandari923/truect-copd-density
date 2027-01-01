"""F14: lesion contrast recovery vs size, all models (from lesions.py CSVs; VAL lesions, same lesions for every model).

recovery = predicted lesion-ring contrast / true contrast (1 = perfect, 0 = lesion erased). Raw-HU reference (lung only,
where HU/1000 ~ density for water-like tissue): (HU_lesion - HU_ring) / 1000 / true contrast. Liver lesions have true
contrast ~0 (iodine, not density, makes them visible), so their predicted contrast is reported in g/cm3, not as a ratio.
Bins by diameter; 95% CI by bootstrap over subjects (lesions of one subject resampled together).
  python lesion_summary.py <out_dir> <fig_dir> <csv> [<csv> ...]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e11"))
from style import COLOR, LABEL, MODELS  # noqa: E402

BINS = [0, 3, 5, 10, 1e9]
BLAB = ["<3", "3–5", "5–10", ">10"]
RNG = np.random.default_rng(20270101)
B = 2000


def cboot(g, f):
    subs = g.sid.unique()
    parts = {s: g[g.sid == s] for s in subs}
    v = [f(pd.concat([parts[s] for s in RNG.choice(subs, len(subs))])) for _ in range(B)]
    return np.nanpercentile(v, [2.5, 97.5])


def main(out, fd, csvs):
    out, fd = Path(out), Path(fd); fd.mkdir(parents=True, exist_ok=True)
    D = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)
    D["model"] = D.model.str.replace("@125000", "", regex=False)
    D["bin"] = pd.cut(D.diameter_mm, BINS, labels=BLAB, right=False)
    D["rec_hu"] = (D.hu_lesion - D.hu_ring) / 1000 / D.true_contrast
    n = D.groupby("model").size()
    assert n.nunique() == 1, n  # same lesions for every model
    rows = []
    for (m, c, b), g in D.groupby(["model", "cohort", "bin"], observed=True):
        key = "recovery" if c == "lunglesions" else "pred_contrast"
        f = lambda x: x[key].median()
        lo, hi = cboot(g, f)
        r = dict(model=m, cohort=c, bin=b, n=len(g), n_subj=g.sid.nunique(), metric=key, median=f(g), lo=lo, hi=hi,
                 recall=g.lesion_class_recall.mean(), true_contrast=g.true_contrast.median())
        if c == "lunglesions":
            r["median_hu"] = g.rec_hu.median()
        rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(out / "lesion_size_summary.csv", index=False)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    models = [m for m in MODELS if m in set(D.model)]
    x = np.arange(len(BLAB))
    for k, m in enumerate(models):
        off = (k - len(models) / 2) * 0.09
        for a, c, col in ((ax[0], "lunglesions", "median"), (ax[1], "lunglesions", "recall"), (ax[2], "liverlesions", "median")):
            g = R[(R.model == m) & (R.cohort == c)].set_index("bin").reindex(BLAB)
            if col == "median":
                a.errorbar(x + off, g["median"], yerr=[g["median"] - g.lo, g.hi - g["median"]], fmt="o-", ms=4, lw=1, color=COLOR[m], label=LABEL[m], capsize=2)
            else:
                a.plot(x + off, g.recall, "o-", ms=4, lw=1, color=COLOR[m])
    g = R[(R.model == models[0]) & (R.cohort == "lunglesions")].set_index("bin").reindex(BLAB)
    ax[0].plot(x, g.median_hu, "s--", color=COLOR["hu"], label="raw HU (ΔHU/1000)", ms=5)
    ax[0].axhline(1, color="#999", lw=0.6)
    gl = R[(R.model == models[0]) & (R.cohort == "liverlesions")].set_index("bin").reindex(BLAB)
    ax[2].plot(x, gl.true_contrast, "s--", color=COLOR["ref"], label="true contrast", ms=5)
    ax[2].axhline(0, color="#999", lw=0.6)
    nl = R[(R.model == models[0])].set_index(["cohort", "bin"]).n
    for a, t, c in ((ax[0], "Lung lesions: contrast recovery (median, 95% CI)", "lunglesions"),
                    (ax[1], "Lung lesions: lesion-class recall", "lunglesions"),
                    (ax[2], "Liver lesions: predicted contrast (g/cm³)", "liverlesions")):
        a.set_xticks(x, [f"{b}\n(n={nl.get((c, b), 0)})" for b in BLAB], fontsize=8)
        a.set(title=t, xlabel="lesion diameter (mm)")
        a.title.set_fontsize(9)
    ax[0].legend(fontsize=6.5, frameon=False)
    ax[2].legend(fontsize=7, frameon=False)
    fig.suptitle("F14 · Lesion contrast vs size on the same VAL lesions for every model", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fd / f"f14_lesions.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(R.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
