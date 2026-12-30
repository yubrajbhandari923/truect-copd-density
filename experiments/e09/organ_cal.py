"""E09.1/E09.2 organ-level reference-informed estimation (local; subj.py truth statistics; TRAIN fits, VAL tests).

Per cohort and tissue (class, whole-class mean, true segmentation = oracle; predicted-mask versions use pred npz):
  x_i = subject mean smoothed HU of the tissue, y_i = subject mean true density.
Estimators, all fitted on TRAIN subjects only:
  REF      training-population mean (R1)                                   -> slope 0
  OLS      y ~ x (minimum-MSE linear; already 'shrunk' by regression dilution)
  INV      classical calibration x ~ y inverted ((x - c)/d): unbiased measurement, slope ~1 in expectation
  EB       ybar + lambda (INV - ybar), lambda = tau2 / (tau2 + sigma2), sigma2 from leave-one-out INV errors
  *_N      same after per-scan internal-reference normalisation: x' = (x - h_air) / (h_fat - h_air) using the
           scan's own airway air and body fat (no truth used; cancels a per-scan offset and gain)
Reported on VAL: MAE, slope (estimate on truth), Pearson r, gain vs REF (G_train), lambda, tau, sigma.
  python organ_cal.py <truth_dir> <rep_dir>
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e11"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import CLASSES_EXT  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TISSUES = ["muscle", "body", "aorta", "lung_parenchyma", "emphysema", "spine_trabecular", "ribs_trabecular", "skin",
           "lung_lesion", "liver", "spleen", "kidney", "liver_lesion"]
AIR, FAT = CLASSES_EXT.index("air"), CLASSES_EXT.index("body")
B = 2000
RNG = np.random.default_rng(20261230)


def table(truth):
    rows = []
    for f in sorted(Path(truth).glob("*.npz")):
        coh, sid = f.stem.split("__")
        z = np.load(f)
        h_air, h_fat = z["med_hus"][AIR, 1], z["med_hus"][FAT, 1]  # interior medians of the scan's own references
        if not np.isfinite(h_air):
            h_air = z["med_hus"][AIR, 0]
        for e, reg in ((0, "whole"), (1, "interior")):
            n, hs, rho = z["n"][:, e], z["s_hus"][:, e], z["s_rho"][:, e]
            for t in TISSUES:
                k = CLASSES_EXT.index(t)
                if n[k] > 0:
                    x = hs[k] / n[k]
                    rows.append(dict(cohort=coh, sid=sid, region=reg, tissue=t, x=x, xn=(x - h_air) / (h_fat - h_air),
                                     y=rho[k] / n[k], h_air=h_air, h_fat=h_fat))
    D = pd.DataFrame(rows)
    sp = {c: json.load(open(ROOT / f"configs/splits_{c}.json")) for c in D.cohort.unique()}
    D["split"] = [("train" if s in sp[c]["train"] else "val") for c, s in zip(D.cohort, D.sid)]
    return D


def fit(tr, col):
    x, y = tr[col].values, tr.y.values
    d, c = np.polyfit(y, x, 1)            # classical calibration x = c + d y
    b1, b0 = np.polyfit(x, y, 1)          # OLS y on x
    loo = []
    for i in range(len(x)):
        j = np.arange(len(x)) != i
        di, ci = np.polyfit(y[j], x[j], 1)
        loo.append((x[i] - ci) / di - y[i])
    s2, t2 = float(np.var(loo)), float(np.var(y, ddof=1))
    return dict(c=c, d=d, b0=b0, b1=b1, sigma2=s2, tau2=t2, lam=t2 / (t2 + s2), ybar=float(y.mean()))


def predict(p, x):
    inv = (x - p["c"]) / p["d"]
    return dict(OLS=p["b0"] + p["b1"] * x, INV=inv, EB=p["ybar"] + p["lam"] * (inv - p["ybar"]))


def scores(y, e, ybar):
    sse = ((e - y) ** 2).sum()
    return dict(mae=float(np.abs(e - y).mean()), slope=float(np.polyfit(y, e, 1)[0]) if y.std() > 0 else np.nan,
                r=float(np.corrcoef(y, e)[0, 1]) if e.std() > 0 else np.nan, G_train=float(1 - sse / ((ybar - y) ** 2).sum()))


def main(truth, rep):
    rep = Path(rep); rep.mkdir(parents=True, exist_ok=True)
    D = table(truth)
    D.to_csv(rep / "organ_hu_density.csv", index=False)
    out, params = [], []
    for (coh, reg, t), g in D.groupby(["cohort", "region", "tissue"]):
        tr, va = g[g.split == "train"], g[g.split == "val"]
        if len(tr) < 10 or len(va) < 5:
            continue
        for col, sfx in (("x", ""), ("xn", "_N")):
            if not (np.isfinite(tr[col]).all() and np.isfinite(va[col]).all()):
                continue  # internal normalisation needs airway air in the scan (absent in most LiverLesions scans)
            p = fit(tr, col)
            params.append(dict(cohort=coh, region=reg, tissue=t, norm=sfx or "raw", n_train=len(tr), tau=p["tau2"] ** .5, sigma=p["sigma2"] ** .5,
                               lam=p["lam"], hu_per_gcc=p["d"] if sfx == "" else np.nan))
            e = predict(p, va[col].values)
            y = va.y.values
            for m, v in e.items():
                s = scores(y, v, p["ybar"])
                bs = []
                for _ in range(B):
                    j = RNG.integers(0, len(y), len(y))
                    if y[j].std() > 0:
                        bs.append(scores(y[j], v[j], p["ybar"])["G_train"])
                out.append(dict(cohort=coh, region=reg, tissue=t, method=m + sfx, n_val=len(y), lam=p["lam"], **s,
                                G_lo=np.percentile(bs, 2.5), G_hi=np.percentile(bs, 97.5)))
        out.append(dict(cohort=coh, region=reg, tissue=t, method="REF", n_val=len(va), lam=0, **scores(va.y.values, np.full(len(va), tr.y.mean()), tr.y.mean())))
    O, Pm = pd.DataFrame(out), pd.DataFrame(params)
    O.to_csv(rep / "organ_calibration_val.csv", index=False)
    Pm.to_csv(rep / "organ_calibration_params.csv", index=False)
    return O, Pm


if __name__ == "__main__":
    O, Pm = main(*sys.argv[1:3])
    pd.set_option("display.width", 220)
    print(Pm[Pm.norm == "raw"].pivot_table(index=["cohort", "tissue"], columns="region", values=["tau", "sigma", "lam"]).round(3).to_string())
    print(O[O.method.isin(["REF", "OLS", "EB", "INV"])].pivot_table(index=["cohort", "tissue"], columns=["region", "method"], values="G_train").round(2).to_string())
