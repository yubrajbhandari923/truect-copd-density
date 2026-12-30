"""E07.2/E07.3 (and E09 inputs): subject-level personalization metrics from subj.py statistics (local).

Units: VAL subjects (independent phantoms). Tissue = one class or a group (lungs). Region: 'interior' (>= 3 mm from
the class boundary; primary, avoids partial volume) or 'whole' (complete true class mask).
Per tissue x estimator (R0..R7, plus deployable organ means on the predicted mask 'R7pm' and 'R3pm'):
  MAE / bias of the subject mean, Pearson r, Spearman rho, Lin CCC, slope & intercept (estimate on truth),
  out-of-sample R2 = 1 - SSE / sum (truth - TRAIN mean)^2, variance ratio var(est)/var(truth),
  gain G_ref = 1 - SSE / SSE(R0), G_train = 1 - SSE / SSE(R1)  (undefined when the denominator < 1e-12 per subject)
Bootstrap over subjects (paired), B=2000, percentile 95% CI.
E07.2 decomposition (truth, TRAIN+VAL; and model predictions on the predicted mask): for a group G with materials k,
  rho_i = sum_k f_ik rho_ik ;  rho_i - mean = A_i + D_i + I_i - mean(I) with
  A_i = sum (f_ik - fbar_k) rhobar_k (anatomy/fractions), D_i = sum fbar_k (rho_ik - rhobar_k) (material densities),
  I_i = sum (f_ik - fbar_k)(rho_ik - rhobar_k) (interaction).  Var shares: cov(term, rho)/var(rho) (sum to 1).
  python analyze.py <subj_dir> <consts.json> <out_dir> <model> [<model> ...]
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e11"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import CLASSES_EXT  # noqa: E402

K = len(CLASSES_EXT)
ci = CLASSES_EXT.index
GROUPS = {"lungs": ["lung", "lung_parenchyma", "emphysema", "fissure", "vessel"]}
TISSUES = [c for c in CLASSES_EXT if c != "air"] + list(GROUPS)
B = 1000
RNG = np.random.default_rng(20261230)
METHODS = ["R0", "R1", "R2", "R3", "R4", "R5", "R6", "R6o", "R7", "R8c", "R8"]


def idx(t):
    return [ci(c) for c in GROUPS.get(t, [t])]


def truth_table(subj):
    rows = []
    for f in sorted((Path(subj) / "truth").glob("*.npz")):
        coh, sid = f.stem.split("__")
        z = np.load(f)
        for e, reg in ((0, "whole"), (1, "interior")):
            for t in TISSUES:
                ii = idx(t)
                n = np.nansum(z["n"][ii, e])
                if not n:
                    continue
                rows.append(dict(cohort=coh, sid=sid, region=reg, tissue=t, n=n, truth=np.nansum(z["s_rho"][ii, e]) / n,
                                 hu=np.nansum(z["s_hu"][ii, e]) / n, hus=np.nansum(z["s_hus"][ii, e]) / n,
                                 med_hus=z["med_hus"][ii[0], e] if len(ii) == 1 else np.nan,
                                 sd_rho=np.sqrt(max(np.nansum(z["ss_rho"][ii, e]) / n - (np.nansum(z["s_rho"][ii, e]) / n) ** 2, 0))))
    return pd.DataFrame(rows)


def pred_table(subj, model, T):
    rows = []
    for f in sorted((Path(subj) / "pred" / model).glob("*.npz")):
        coh, sid = f.stem.split("__")
        z = np.load(f)
        for e, reg in ((0, "whole"), (1, "interior")):
            for t in TISSUES:
                ii = idx(t)
                tr = T[(T.cohort == coh) & (T.sid == sid) & (T.region == reg) & (T.tissue == t)]
                if tr.empty:
                    continue
                n = tr.n.iloc[0]
                r = dict(model=model, cohort=coh, sid=sid, region=reg, tissue=t, n=n, truth=tr.truth.iloc[0])
                for m in METHODS:
                    s = z[f"s_{m}"][ii, e]
                    s = s[np.isfinite(z["ae_R7"][ii, e])]  # classes of the group present in this subject
                    r[m] = s.sum() / n  # nan if the method is undefined for one of them
                    r[f"vmae_{m}"] = np.nansum(z[f"ae_{m}"][ii, e]) / n if np.isfinite(r[m]) else np.nan
                pn = z["pc_n_in" if e else "pc_n"][ii].sum()
                r["R7pm"] = z["pc_s_pred_in" if e else "pc_s_pred"][ii].sum() / pn if pn else np.nan
                r["truth_pm"] = z["pc_s_rho_in" if e else "pc_s_rho"][ii].sum() / pn if pn else np.nan
                conf = z["conf"]
                r["dice"] = 2 * conf[np.ix_(ii, ii)].sum() / (conf[ii].sum() + conf[:, ii].sum()) if conf[ii].sum() else np.nan
                rows.append(r)
    return pd.DataFrame(rows)


def ccc(x, y):
    mx, my = x.mean(), y.mean()
    return 2 * np.mean((x - mx) * (y - my)) / (x.var() + y.var() + (mx - my) ** 2)


def metrics(t, p, ref_train, ref_lit, light=False):
    t, p = np.asarray(t, float), np.asarray(p, float)
    e = p - t
    sse = (e ** 2).sum()
    out = dict(mae=np.abs(e).mean(), bias=e.mean(), r=np.corrcoef(t, p)[0, 1] if p.std() > 0 and t.std() > 0 else np.nan,
               rho=np.nan if light else (pd.Series(t).corr(pd.Series(p), method="spearman") if p.std() > 0 and t.std() > 0 else np.nan),
               ccc=ccc(t, p), slope=np.polyfit(t, p, 1)[0] if t.std() > 0 else np.nan,
               var_ratio=p.var(ddof=1) / t.var(ddof=1) if t.var() > 0 else np.nan,
               r2_oos=1 - sse / ((t - ref_train) ** 2).sum() if ((t - ref_train) ** 2).sum() > 1e-12 * len(t) else np.nan)
    d_train, d_lit = ((ref_train - t) ** 2).sum(), ((ref_lit - t) ** 2).sum() if np.isfinite(ref_lit) else np.nan
    out["G_train"] = 1 - sse / d_train if d_train > 1e-12 * len(t) else np.nan
    out["G_ref"] = 1 - sse / d_lit if np.isfinite(d_lit) and d_lit > 1e-12 * len(t) else np.nan
    return out


def summarise(P, C, T):
    rows = []
    for (model, coh, reg, tis), g in P.groupby(["model", "cohort", "region", "tissue"]):
        if len(g) < 5:
            continue
        ii = idx(tis)
        trv = T[(T.cohort == coh) & (T.region == reg) & (T.tissue == tis) & T.split.eq("train")]
        ref_train = trv.truth.mean() if len(trv) else np.nan
        lit = np.array(C["icru"], float)[ii]
        ref_lit = float(lit[0]) if len(ii) == 1 else np.nan
        t = g.truth.values
        for m in METHODS + ["R7pm"]:
            p = g[m].values
            if not np.isfinite(p).all() or not np.isfinite(ref_train):
                continue
            r = dict(model=model, cohort=coh, region=reg, tissue=tis, method=m, n=len(g), truth_sd=t.std(ddof=1),
                     truth_mean=t.mean(), ref_train=ref_train, ref_lit=ref_lit, **metrics(t, p, ref_train, ref_lit))
            bs = []
            for _ in range(B):  # light metrics only (no rank correlations) inside the bootstrap
                j = RNG.integers(0, len(t), len(t))
                bs.append(metrics(t[j], p[j], ref_train, ref_lit, light=True))
            for k in ("mae", "G_train", "G_ref", "slope", "var_ratio", "ccc", "r2_oos"):
                v = np.array([b[k] for b in bs], float)
                v = v[np.isfinite(v)]
                r[f"{k}_lo"], r[f"{k}_hi"] = (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) > B / 2 else (np.nan, np.nan)
            rows.append(r)
    return pd.DataFrame(rows)


def decompose(subj, group="lungs", split_ok=("train", "val"), cohorts=("copd", "lunglesions")):
    """Exact decomposition of between-subject variance of the group mean density (truth)."""
    mats = GROUPS[group]
    F, R, ids = [], [], []
    for f in sorted((Path(subj) / "truth").glob("*.npz")):
        coh, sid = f.stem.split("__")
        if coh not in cohorts:
            continue
        z = np.load(f)
        n = np.nan_to_num(z["n"][[ci(m) for m in mats], 0])
        s = np.nan_to_num(z["s_rho"][[ci(m) for m in mats], 0])
        F.append(n / n.sum()); R.append(np.where(n > 0, s / np.maximum(n, 1), np.nan)); ids.append((coh, sid))
    F, R = np.array(F), np.array(R)
    with np.errstate(all="ignore"):
        Rb = np.nanmean(R, 0)
    Rb = np.where(np.isnan(Rb), 0.0, Rb)  # material absent in every subject (emphysema in LungLesions): f = 0
    R = np.where(np.isnan(R), Rb, R)  # material absent in a subject: f = 0, so its density does not matter
    fb = F.mean(0)
    rho = (F * R).sum(1)
    A = ((F - fb) * Rb).sum(1); D = (fb * (R - Rb)).sum(1); I = ((F - fb) * (R - Rb)).sum(1)
    v = rho.var()
    share = {k: float(np.cov(x, rho, bias=True)[0, 1] / v) for k, x in (("fractions", A), ("densities", D), ("interaction", I))}
    cf = {"fractions only (f_i, rho_bar)": (F * Rb).sum(1), "densities only (f_bar, rho_i)": (fb * R).sum(1)}
    r2 = {k: float(1 - ((x - rho) ** 2).sum() / ((rho - rho.mean()) ** 2).sum()) for k, x in cf.items()}
    return dict(group=group, cohorts=list(cohorts), n=len(rho), materials=mats, mean_fraction=dict(zip(mats, fb.tolist())),
                mean_density=dict(zip(mats, Rb.tolist())), var_share=share, r2_counterfactual=r2, sd_rho=float(rho.std(ddof=1)))


def main(subj, consts, out, models):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    C = json.load(open(consts))
    T = truth_table(subj)
    tr = {c: set(json.load(open(Path(__file__).resolve().parents[2] / f"configs/splits_{c}.json"))["train"]) for c in T.cohort.unique()}
    T["split"] = [("train" if s in tr[c] else "val") for c, s in zip(T.cohort, T.sid)]
    T.to_csv(out / "truth_subject.csv", index=False)
    P = pd.concat([pred_table(subj, m, T) for m in models], ignore_index=True)
    P.to_csv(out / "pred_subject.csv", index=False)
    S = summarise(P, C, T)
    S.to_csv(out / "personalization.csv", index=False)
    dec = [decompose(subj, "lungs", cohorts=c) for c in (("copd",), ("lunglesions",), ("copd", "lunglesions"))]
    json.dump(dec, open(out / "decomposition_truth.json", "w"), indent=1)
    return T, P, S, dec


if __name__ == "__main__":
    T, P, S, dec = main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
    print(json.dumps(dec, indent=1)[:1500])
    k = S[(S.region == "interior") & S.method.isin(["R1", "R6o", "R7"])]
    print(k[["model", "cohort", "tissue", "method", "n", "truth_sd", "mae", "G_train", "slope", "var_ratio"]].round(4).to_string())
