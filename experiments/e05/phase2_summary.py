"""Phase II aggregation: per-subject npz/json (phase2.py, external.py) -> small CSV/JSON evidence in <dst>.

usage: python phase2_summary.py <phase2_dir> <external_dir> <dst>
Subject is the unit. CIs: 10,000 bootstrap resamples of subjects (percentile). Population-mean baseline = leave-one-out
mean of the other VAL subjects' organ mean (same cohort, same erosion), applied to every voxel.
"""
import csv, json, sys
from pathlib import Path

import numpy as np

from phase2 import BANDS, ERODE_MM, FIELDS, H_BIN, LAGS, LESION_COLS, NB, COHORTS

CEN = (np.arange(NB) + 0.5) * H_BIN
RNG = np.random.default_rng(0)
B = 10000


def pct(h, q):
    c = np.cumsum(h)
    return float(CEN[np.searchsorted(c, q / 100 * c[-1])]) if c[-1] else np.nan


def w1(h1, h2):
    c1, c2 = np.cumsum(h1) / max(h1.sum(), 1), np.cumsum(h2) / max(h2.sum(), 1)
    return float(np.abs(c1 - c2).sum() * H_BIN)


def fit(t, p):
    t, p = np.asarray(t, float), np.asarray(p, float)
    if len(t) < 3 or t.std() < 1e-9:
        return dict(r=np.nan, slope=np.nan, r2=np.nan, var_ratio=np.nan)
    r = np.corrcoef(t, p)[0, 1] if p.std() > 1e-12 else np.nan
    return dict(r=r, slope=np.polyfit(t, p, 1)[0], r2=1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum(),
                var_ratio=p.var() / t.var())


def boot(t, p, key):
    """Percentile 95% CI of slope / r2 / var_ratio over B subject resamples (vectorised)."""
    t, p = np.asarray(t, float), np.asarray(p, float)
    i = RNG.integers(len(t), size=(B, len(t)))
    T, P = t[i], p[i]
    tc, pc = T - T.mean(1, keepdims=True), P - P.mean(1, keepdims=True)
    vt = (tc ** 2).mean(1)
    ok = vt > 1e-18
    v = {"slope": (tc * pc).mean(1) / np.where(ok, vt, 1), "var_ratio": (pc ** 2).mean(1) / np.where(ok, vt, 1),
         "r2": 1 - ((P - T) ** 2).sum(1) / np.where(ok, (tc ** 2).sum(1), 1)}[key][ok]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) > 100 else (np.nan, np.nan)


def write(rows, path):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


def organs(src):
    sub, pat, dist = [], [], []
    for c in COHORTS:
        files = sorted((src / c).glob("*.npz"))
        D = {f.stem: np.load(f) for f in files}
        orgs = sorted({o for d in D.values() for o in d["organs"]})
        for o in orgs:
            have = [s for s, d in D.items() if f"S|{o}" in d]
            for i, e in enumerate(ERODE_MM):
                S = {s: D[s][f"S|{o}"][i] for s in have if D[s][f"S|{o}"][i, 0, 0] >= 50}
                if len(S) < 3:
                    continue
                tm = {s: S[s][0, 1] / S[s][0, 0] for s in S}
                for s in S:
                    n = S[s][0, 0]
                    loo = np.mean([tm[k] for k in S if k != s])
                    Ht = D[s][f"Ht|{o}"][i]; Hp = D[s][f"Hp|{o}"][i]
                    base = dict(cohort=c, subject=s, organ=o, erode_mm=e, n=int(n), true_mean=tm[s],
                                true_sd=np.sqrt(max(S[s][0, 2] / n - tm[s] ** 2, 0)))
                    for j, fn in enumerate(FIELDS):
                        x = S[s][j]
                        pm = x[3] / n; psd = np.sqrt(max(x[4] / n - pm ** 2, 0))
                        cov = x[5] / n - tm[s] * pm
                        sub.append(dict(base, method=fn, pred_mean=pm, pred_sd=psd, mae=x[6] / n, rmse=np.sqrt(x[7] / n),
                                        bias=pm - tm[s], r_voxel=cov / (base["true_sd"] * psd) if base["true_sd"] > 1e-6 and psd > 1e-6 else np.nan))
                    sub.append(dict(base, method="population", pred_mean=loo, pred_sd=0.0, mae=float((Ht * np.abs(CEN - loo)).sum() / Ht.sum()),
                                    rmse=float(np.sqrt((Ht * (CEN - loo) ** 2).sum() / Ht.sum())), bias=loo - tm[s], r_voxel=np.nan))
                    if e in (0.0, 1.2):
                        dist.append(dict(cohort=c, subject=s, organ=o, erode_mm=e, **{f"true_p{q}": pct(Ht, q) for q in (5, 25, 50, 75, 95)},
                                         **{f"unet_p{q}": pct(Hp, q) for q in (5, 25, 50, 75, 95)}, w1=w1(Ht, Hp)))
                    if e == 0.0 and f"dice|{o}" in D[s]:
                        dd = D[s][f"dice|{o}"]
                        sub[-1]["dice"] = sub[-1 - len(FIELDS)]["dice"] = float(dd[0] / max(dd[1], 1))
                # patient level
                T = np.array([tm[s] for s in S])
                for fn in FIELDS + ["population"]:
                    rs = [r for r in sub[-len(S) * (len(FIELDS) + 1):] if r["method"] == fn]
                    P = np.array([r["pred_mean"] for r in rs])
                    f_ = fit(T, P) if fn != "population" else dict(r=np.nan, slope=0.0, r2=np.nan, var_ratio=0.0)
                    row = dict(cohort=c, organ=o, erode_mm=e, method=fn, n_subjects=len(S), true_between_sd=float(T.std(ddof=1)),
                               true_mean=float(T.mean()), mae_subject_mean=float(np.abs(P - T).mean()),
                               voxel_mae_median=float(np.median([r["mae"] for r in rs])), voxel_rmse_median=float(np.median([r["rmse"] for r in rs])),
                               bias_mean=float(np.mean([r["bias"] for r in rs])),
                               within_sd_ratio=float(np.median([r["pred_sd"] / r["true_sd"] for r in rs if r["true_sd"] > 1e-4])) if any(r["true_sd"] > 1e-4 for r in rs) else np.nan,
                               dice_median=float(np.median([r["dice"] for r in rs])) if "dice" in rs[0] else np.nan, **f_)
                    if fn == "population":
                        row["r2"] = float(1 - ((P - T) ** 2).sum() / ((T - T.mean()) ** 2).sum())
                    elif e in (0.0, 1.2):
                        for k in ("slope", "r2", "var_ratio"):
                            row[f"{k}_lo"], row[f"{k}_hi"] = boot(T, P, k)
                    pat.append(row)
    return sub, pat, dist


def spatial_and_lesions(src):
    bands, acf, les = [], [], []
    for c in COHORTS:
        for f in sorted((src / c).glob("*.npz")):
            d = np.load(f)
            for k in d.files:
                if k.startswith("band|"):
                    o = k.split("|")[1]
                    for bi in range(len(BANDS)):
                        lo, hi = BANDS[bi] * 0.6, (BANDS[bi + 1] * 0.6 if bi + 1 < len(BANDS) else np.inf)
                        for mj, m in enumerate(("unet", "b3", "b0")):
                            r, sdr, cr = d[k][bi, mj]
                            bands.append(dict(cohort=c, subject=f.stem, organ=o, band=bi, sigma_lo_mm=lo, sigma_hi_mm=hi, method=m, r=r, sd_ratio=sdr, crmse=cr))
                    for mj, m in enumerate(("true", "unet", "b0")):
                        for li, L in enumerate(LAGS):
                            acf.append(dict(cohort=c, subject=f.stem, organ=o, field=m, lag_mm=L * 0.6, acf=d[f"acf|{o}"][mj, li]))
                if k.startswith("lesion|"):
                    for j, row in enumerate(d[k]):
                        les.append(dict(cohort=c, subject=f.stem, lesion=k.split("|")[1], component=j, **dict(zip(LESION_COLS, row))))
    return bands, acf, les


def joint(src):
    out = {}
    for c in COHORTS:
        for e in ("0.0", "1.2"):
            J = sum(np.load(f)[f"joint|lungs|{e}"].astype(np.int64) for f in sorted((src / c).glob("*.npz")))
            out[f"{c}|{e}"] = J
    return out


def native(src):
    rows = []
    for f in sorted((src / "native").glob("*.npz")):
        d = np.load(f)
        for w, where in enumerate(("all", "interior")):
            for i, o in enumerate(d["organs"]):
                N, G = d["native"][w, i], d["grid"][w, i]
                if N[0] < 100 or G[0] < 10:
                    continue
                nm = N[1] / N[0]; gm = G[1] / G[0]
                rows.append(dict(subject=f.stem, organ=o, voxels=where, native_n=int(N[0]), native_mean=nm, native_sd=np.sqrt(max(N[2] / N[0] - nm ** 2, 0)),
                                 grid_n=int(G[0]), grid_mean=gm, grid_sd=np.sqrt(max(G[2] / G[0] - gm ** 2, 0)),
                                 floor_mae=N[3] / N[0], floor_bias=N[4] / N[0], floor_rmse=np.sqrt(N[7] / N[0]),
                                 unet_native_mae=N[5] / N[0], unet_native_bias=N[6] / N[0],
                                 native_p5=pct(d["Hn"][w, i], 5), native_p95=pct(d["Hn"][w, i], 95),
                                 grid_p5=pct(d["Hg"][w, i], 5), grid_p95=pct(d["Hg"][w, i], 95), w1_native_grid=w1(d["Hn"][w, i], d["Hg"][w, i])))
        ch = d["check"]
        rows.append(dict(subject=f.stem, organ="_check", voxels="ct_voxels_full", native_n=int(ch[:, 0].sum()), floor_mae=float(np.average(ch[:, 1], weights=ch[:, 0])),
                         native_mean=float(ch[:, 2].min())))
    return rows


def external(src):
    rows = []
    for c in ("ctrate", "merlin"):
        cases = {r["case"]: r for r in csv.DictReader(open(src / c / "cases.csv"))}
        for f in sorted((src / c / "measure").glob("*.json")):
            m = json.load(open(f))
            for g in ("lungs", "liver", "spleen", "muscle", "aorta", "vertebrae"):
                if g in m:
                    r = {k: v for k, v in m[g].items() if k != "pred_class_hist"}
                    if "pred_class_hist" in m[g]:
                        h = np.array(m[g]["pred_class_hist"]); r["pred_majority_class"] = int(h.argmax()); r["pred_majority_frac"] = float(h.max() / h.sum())
                    rows.append(dict(cohort=c, case=m["case"], group=cases[m["case"]]["group"], pair=cases[m["case"]].get("pair", ""),
                                     kernel=cases[m["case"]].get("kernel", ""), organ=g, **r))
    return rows


def main(p2, ext, dst):
    p2, ext, dst = Path(p2), Path(ext), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    sub, pat, dist = organs(p2)
    write(sub, dst / "organ_subject.csv"); write(pat, dst / "organ_patient.csv"); write(dist, dst / "organ_distribution.csv")
    b, a, l = spatial_and_lesions(p2)
    write(b, dst / "spatial_bands.csv"); write(a, dst / "spatial_acf.csv"); write(l, dst / "lesions.csv")
    np.savez_compressed(dst / "joint_lungs.npz", **joint(p2))
    write(native(p2), dst / "native_resampling.csv")
    if (ext / "ctrate" / "cases.csv").exists():
        write(external(ext), dst / "external_measures.csv")
        for c in ("ctrate", "merlin"):
            for f in ("cases.csv", "selection.json"):
                (dst / f"external_{c}_{f}").write_bytes((ext / c / f).read_bytes())
    assert abs(fit([1, 2, 3, 4], [2, 4, 6, 8])["slope"] - 2) < 1e-9
    print("wrote", sorted(x.name for x in dst.iterdir()))


if __name__ == "__main__":
    main(*sys.argv[1:4])
