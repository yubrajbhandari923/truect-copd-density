"""E10.4 summary (local): per-subject biomarkers from vit.py JSONs -> long table, arm differences (paired over subjects,
bootstrap CI), F18 figure.
  python vit_summary.py <vit_json_dir> <rep_dir> <fig_dir>
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BIOM = {"mean": "Mean lung HU", "perc15": "Perc15 (HU)", "laa950": "LAA−950 (%)", "laa910": "LAA−910 (%)"}
ARMS = ["original", "reference", "calibrated"]
ACQ = ["ideal70", "noiseless|ramp", "noisy_x1|ramp", "noisy_x0.5|ramp", "noiseless|smooth", "noisy_x1|smooth", "noisy_x0.5|smooth"]


def boot(x, B=2000, seed=0):
    r = np.random.default_rng(seed)
    m = np.array([x[r.integers(0, len(x), len(x))].mean() for _ in range(B)])
    return x.mean(), *np.percentile(m, [2.5, 97.5])


def main(src, rep, fd):
    rep, fd = Path(rep), Path(fd); rep.mkdir(parents=True, exist_ok=True); fd.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(Path(src).glob("*.json")):
        d = json.load(open(f))
        for arm, A in d["arms"].items():
            for acq, b in A.items():
                rows.append(dict(sid=d["sid"], arm=arm, acq=acq, k=d["k_calibrated"], **b))
    L = pd.DataFrame(rows)
    for c in ("laa950", "laa910"):
        L[c] *= 100
    L.to_csv(rep / "vit_subject.csv", index=False)
    D = []
    for acq in ACQ:
        for a, b in (("reference", "original"), ("calibrated", "original")):
            x = L[(L.acq == acq) & (L.arm == a)].set_index("sid"); y = L[(L.acq == acq) & (L.arm == b)].set_index("sid")
            for k in BIOM:
                m, lo, hi = boot((x[k] - y[k]).dropna().to_numpy())
                D.append(dict(acq=acq, contrast=f"{a}-{b}", biomarker=k, n=len(x), mean_diff=m, lo=lo, hi=hi))
        x = L[L.acq == acq]
        for arm in ARMS:
            for k in BIOM:
                v = x[x.arm == arm][k].to_numpy()
                D.append(dict(acq=acq, contrast=f"{arm} (level)", biomarker=k, n=len(v), mean_diff=v.mean(), lo=np.median(v), hi=np.nan))
    D = pd.DataFrame(D); D.to_csv(rep / "vit_effects.csv", index=False)
    # F18: biomarker vs acquisition, one line per subject x arm (mean over subjects bold)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    col = dict(original="#1f77b4", reference="#7f7f7f", calibrated="#d62728")
    xs = np.arange(len(ACQ))
    for i, k in enumerate(("mean", "perc15", "laa950")):
        for arm in ARMS:
            P = L[L.arm == arm].pivot(index="sid", columns="acq", values=k)[ACQ]
            for _, r in P.iterrows():
                ax[i].plot(xs, r.values, color=col[arm], alpha=0.15, lw=0.8)
            ax[i].plot(xs, P.mean().values, color=col[arm], lw=2.2, marker="o", ms=4, label=arm)
        ax[i].set_xticks(xs, [a.replace("|", "\n") for a in ACQ], fontsize=7)
        ax[i].set_title(BIOM[k], fontsize=10); ax[i].grid(alpha=0.25)
    ax[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"F18 · Same anatomy, three lung tissue models, simulated acquisitions (COPD validation, n = {L.sid.nunique()})", fontsize=10)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(fd / f"f18_vit.{e}", dpi=200)
    return L, D


if __name__ == "__main__":
    L, D = main(*sys.argv[1:4])
    pd.set_option("display.width", 200)
    print(D[D.biomarker.isin(["mean", "perc15", "laa950"])].round(2).to_string())
