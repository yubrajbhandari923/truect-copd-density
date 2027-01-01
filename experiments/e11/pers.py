"""Phase III personalisation synthesis (local, from subj.py truth / pred / within npz; no new inference).

Tissue density of subject i, tissue t, voxel x:   rho_it(x) = rho_t^ref + d_it + e_it(x)
  rho_t^ref : reference value. Two kinds, kept apart: 'doc' = documented TrueCT / ICRU material value (consts.json 'icru');
              'train' = mean of TRAIN-subject truth (population reference, learned from data).
  d_it      : patient offset = subject mean - rho_t^ref.
  e_it(x)   : local heterogeneity = voxel value - subject mean.
Per model x cohort x tissue (VAL subjects; identical subject set for every model, asserted):
  reference  : bias of the population mean of the prediction (mean_i pred_i - mean_i truth_i), and |mean truth - doc|.
  offset     : slope, r, R2 of pred_i on truth_i (centred, so independent of the reference); SD ratio sd(pred_i)/sd(truth_i);
               gain over the documented and the train reference G = 1 - SSE / SSE(ref).
  local      : within-subject SD ratio sd_w(pred)/sd_w(truth), within-subject correlation and slope (pooled over subjects),
               and the same correlation for smoothed raw HU (what the input already carries).
  between/within : between-subject SD of truth means vs mean within-subject SD of truth (what personalisation is about).
Voxel error by region: interior (>= 3 mm from the class boundary), boundary (whole - interior), whole; MAE, RMSE (model)
and MAE of the raw-HU estimators R4 (HU->density LUT) / R6o (per-class linear HU fit on the true mask) for comparison.
Post-hoc calibration (E09-style shrinkage correction), leave-one-subject-out within cohort x tissue:
  fit truth = a + b pred on the other VAL subjects' means, apply to the left-out subject
  'global'  : voxel map a + b p  (rescales local heterogeneity too -> noise amplification measured by voxel RMSE)
  'offset'  : p + (a + b pbar_i - pbar_i)  (moves the subject mean only; local pattern unchanged)
Bootstrap over subjects (B=2000, percentile 95% CI).
  python pers.py <subj_dir> <consts.json> <out_dir> <fig_dir> <model> [<model> ...]
  python pers.py test
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import COLOR, LABEL, PRED_DIR  # noqa: E402

CLASSES_EXT = None  # filled in main (imports truect only when run on real data)
GROUPS = {"lungs": ["lung", "lung_parenchyma", "emphysema", "fissure", "vessel"]}
B = 1000
RNG = np.random.default_rng(20270101)
MIN_N = 5
HU_EST = ("R4", "R6o")


def idx(t):
    return [CLASSES_EXT.index(c) for c in GROUPS.get(t, [t])]


def sums(z, key, ii, e):
    v = z[key][ii, e] if key in z else np.full(len(ii), np.nan)
    return np.nansum(v) if np.isfinite(v).any() else np.nan


def subject_table(subj, models, tissues):
    """One row per model x subject x tissue x region with every sum needed below."""
    rows = []
    for f in sorted((Path(subj) / "within").glob("*.npz")):
        coh, sid = f.stem.split("__")
        w, zt = np.load(f), np.load(Path(subj) / "truth" / f.name)
        zp = {m: np.load(Path(subj) / "pred" / m / f.name) for m in models}
        for t in tissues:
            ii = idx(t)
            for e, reg in ((1, "interior"), (0, "whole")):
                n = sums(w, "n", ii, e)
                if not n or not np.isfinite(n):
                    continue
                base = dict(cohort=coh, sid=sid, tissue=t, region=reg, n=n, s_r=sums(w, "s_r", ii, e), ss_r=sums(w, "ss_r", ii, e),
                            s_h=sums(w, "s_h", ii, e), ss_h=sums(w, "ss_h", ii, e), s_hr=sums(w, "s_hr", ii, e))
                for m in models:
                    z = zp[m]
                    wk = PRED_DIR.get(m, m)
                    r = dict(base, model=m, s_p=sums(w, f"{wk}|s_p", ii, e), ss_p=sums(w, f"{wk}|ss_p", ii, e),
                             s_pr=sums(w, f"{wk}|s_pr", ii, e), ae=sums(z, "ae_R7", ii, e), se=sums(z, "se_R7", ii, e),
                             **{f"ae_{h}": sums(z, f"ae_{h}", ii, e) for h in HU_EST})
                    conf = z["conf"]
                    r["dice"] = 2 * conf[np.ix_(ii, ii)].sum() / (conf[ii].sum() + conf[:, ii].sum()) if conf[ii].sum() else np.nan
                    rows.append(r)
    return pd.DataFrame(rows)


def add_boundary(S):
    """boundary = whole - interior (all sums are additive)."""
    k = ["model", "cohort", "sid", "tissue"]
    a, b = S[S.region == "whole"].set_index(k), S[S.region == "interior"].set_index(k)
    j = a.index.intersection(b.index)
    num = [c for c in S.columns if c not in k + ["region", "dice"]]
    d = a.loc[j, num] - b.loc[j, num]
    d["dice"] = a.loc[j, "dice"]
    d = d[d.n > 0].reset_index(); d["region"] = "boundary"
    return pd.concat([S, d], ignore_index=True)


def derived(S):
    S = S.copy()
    n = S.n
    S["truth"], S["pred"], S["hu"] = S.s_r / n, S.s_p / n, S.s_h / n
    S["vox_mae"], S["vox_rmse"] = S.ae / n, np.sqrt(S.se / n)
    for h in HU_EST:
        S[f"vox_mae_{h}"] = S[f"ae_{h}"] / n
    var = lambda ss, s: np.maximum(ss / n - (s / n) ** 2, 0)
    S["vw_r"], S["vw_p"], S["vw_h"] = var(S.ss_r, S.s_r), var(S.ss_p, S.s_p), var(S.ss_h, S.s_h)
    S["cw_pr"] = S.s_pr / n - S.pred * S.truth
    S["cw_hr"] = S.s_hr / n - S.hu * S.truth
    return S


def group_metrics(g, ref_doc, ref_train):
    """g: DataFrame or dict of numpy arrays (one entry per subject)."""
    v = lambda k: np.asarray(g[k], float)
    t, p, n = v("truth"), v("pred"), v("n")
    e = p - t
    out = dict(n_subj=len(t), truth_mean=t.mean(), pred_mean=p.mean(), ref_doc=ref_doc, ref_train=ref_train,
               pop_bias=p.mean() - t.mean(), doc_minus_truth=ref_doc - t.mean() if np.isfinite(ref_doc) else np.nan,
               mae_subj=np.abs(e).mean(), sd_between_truth=t.std(ddof=1), sd_between_pred=p.std(ddof=1),
               sd_within_truth=np.sqrt(v("vw_r").mean()), sd_within_pred=np.sqrt(v("vw_p").mean()),
               vox_mae=v("ae").sum() / n.sum(), vox_rmse=np.sqrt(v("se").sum() / n.sum()), dice=np.nanmean(v("dice")))
    for h in HU_EST:
        out[f"vox_mae_{h}"] = v(f"ae_{h}").sum() / n.sum()
    tc, pc = t - t.mean(), p - p.mean()
    stt = (tc ** 2).sum()
    out["slope"] = (tc * pc).sum() / stt if stt > 0 else np.nan
    out["r"] = np.corrcoef(t, p)[0, 1] if t.std() > 0 and p.std() > 0 else np.nan
    out["r2_offset"] = 1 - ((pc - tc) ** 2).sum() / stt if stt > 0 else np.nan  # offsets only
    out["sd_ratio"] = out["sd_between_pred"] / out["sd_between_truth"] if out["sd_between_truth"] > 0 else np.nan
    sse = (e ** 2).sum()
    out["G_train"] = 1 - sse / ((t - ref_train) ** 2).sum()
    out["G_doc"] = 1 - sse / ((t - ref_doc) ** 2).sum() if np.isfinite(ref_doc) else np.nan
    # local heterogeneity, pooled within-subject moments
    vr, vp, vh = (np.average(v(c), weights=n) for c in ("vw_r", "vw_p", "vw_h"))
    cpr, chr_ = np.average(v("cw_pr"), weights=n), np.average(v("cw_hr"), weights=n)
    out["within_sd_ratio"] = np.sqrt(vp / vr) if vr > 0 else np.nan
    out["within_r"] = cpr / np.sqrt(vp * vr) if vp > 0 and vr > 0 else np.nan
    out["within_slope"] = cpr / vr if vr > 0 else np.nan
    out["within_r_hu"] = chr_ / np.sqrt(vh * vr) if vh > 0 and vr > 0 else np.nan
    return out


BOOT_KEYS = ("slope", "r", "sd_ratio", "G_train", "G_doc", "mae_subj", "vox_mae", "vox_rmse", "within_r", "within_sd_ratio", "r2_offset")


def summarise(S, T, icru):
    rows = []
    for (m, coh, t, reg), g in S.groupby(["model", "cohort", "tissue", "region"]):
        if len(g) < MIN_N or not np.isfinite(g.pred).all():
            continue
        ii = idx(t)
        ref_doc = float(icru[ii[0]]) if len(ii) == 1 and np.isfinite(icru[ii[0]]) else np.nan
        tr = T[(T.cohort == coh) & (T.tissue == t) & (T.region == ("interior" if reg == "interior" else "whole")) & (T.split == "train")]
        ref_train = tr.truth.mean() if len(tr) else np.nan
        if not np.isfinite(ref_train):
            continue
        r = dict(model=m, cohort=coh, tissue=t, region=reg, **group_metrics(g, ref_doc, ref_train))
        A = {k: g[k].to_numpy(float) for k in ("truth", "pred", "n", "vw_r", "vw_p", "vw_h", "cw_pr", "cw_hr", "ae", "se", "dice", *[f"ae_{h}" for h in HU_EST])}
        with np.errstate(all="ignore"):
            bs = [group_metrics({k: x[j] for k, x in A.items()}, ref_doc, ref_train) for j in (RNG.integers(0, len(g), len(g)) for _ in range(B))]
        for k in BOOT_KEYS:
            v = np.array([b[k] for b in bs], float); v = v[np.isfinite(v)]
            r[f"{k}_lo"], r[f"{k}_hi"] = (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) > B / 2 else (np.nan, np.nan)
        rows.append(r)
    return pd.DataFrame(rows)


def calibrate(S):
    """Leave-one-subject-out linear recalibration of subject means; voxel RMSE from the within-subject sums."""
    rows = []
    for (m, coh, t), g in S[S.region == "interior"].groupby(["model", "cohort", "tissue"]):
        if len(g) < MIN_N or not np.isfinite(g.pred).all() or g.truth.std() == 0 or g.pred.std() == 0:
            continue
        g = g.reset_index(drop=True)
        res = []
        for i in range(len(g)):
            o = g.drop(i)
            b, a = np.polyfit(o.pred, o.truth, 1)
            x = g.iloc[i]
            n, sp, ssp, spr, sr, ssr = x.n, x.s_p, x.ss_p, x.s_pr, x.s_r, x.ss_r
            sse_raw = ssp - 2 * spr + ssr
            sse_glob = n * a * a + b * b * ssp + ssr + 2 * a * b * sp - 2 * a * sr - 2 * b * spr
            c = a + b * x.pred - x.pred
            sse_off = sse_raw + 2 * c * (sp - sr) + n * c * c
            res.append(dict(truth=x.truth, raw=x.pred, cal=a + b * x.pred, b=b, n=n, sse_raw=max(sse_raw, 0), sse_glob=max(sse_glob, 0), sse_off=max(sse_off, 0)))  # clip rounding
        R = pd.DataFrame(res)
        def stats(R):
            tc = R.truth - R.truth.mean()
            sl = lambda p: ((p - p.mean()) * tc).sum() / (tc ** 2).sum()
            return dict(mae_raw=np.abs(R.raw - R.truth).mean(), mae_cal=np.abs(R.cal - R.truth).mean(),
                        slope_raw=sl(R.raw), slope_cal=sl(R.cal),
                        rmse_vox_raw=np.sqrt(R.sse_raw.sum() / R.n.sum()), rmse_vox_global=np.sqrt(R.sse_glob.sum() / R.n.sum()),
                        rmse_vox_offset=np.sqrt(R.sse_off.sum() / R.n.sum()))
        r = dict(model=m, cohort=coh, tissue=t, n_subj=len(R), b_median=R.b.median(), **stats(R))
        bs = [stats(R.iloc[RNG.integers(0, len(R), len(R))]) for _ in range(B)]
        d = np.array([s["mae_cal"] - s["mae_raw"] for s in bs])
        r["d_mae_lo"], r["d_mae_hi"] = np.percentile(d, [2.5, 97.5])
        rows.append(r)
    return pd.DataFrame(rows)


def main(subj, consts, out, fd, models):
    global CLASSES_EXT
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from common import CLASSES_EXT as C  # noqa
    CLASSES_EXT = C
    out, fd = Path(out), Path(fd); out.mkdir(parents=True, exist_ok=True); fd.mkdir(parents=True, exist_ok=True)
    icru = np.array(json.load(open(consts))["icru"], float)
    T = pd.read_csv(Path(__file__).resolve().parents[2] / "reports/e07/truth_subject.csv")
    tissues = [c for c in CLASSES_EXT if c != "air"] + list(GROUPS)
    S = derived(add_boundary(subject_table(subj, models, tissues)))
    # identical evaluation subjects for every model
    ss = S.groupby("model").apply(lambda g: frozenset(zip(g.cohort, g.sid)), include_groups=False)
    assert ss.nunique() == 1, "models evaluated on different subjects"
    keep = ["model", "cohort", "sid", "tissue", "region", "n", "truth", "pred", "hu", "vox_mae", "vox_rmse", "dice",
            *[f"vox_mae_{h}" for h in HU_EST], "vw_r", "vw_p", "vw_h", "cw_pr", "cw_hr"]
    S[keep].to_csv(out / "pers_subject.csv", index=False)
    P = summarise(S, T, icru)
    P.to_csv(out / "pers_summary.csv", index=False)
    Cal = calibrate(S)
    Cal.to_csv(out / "calibration_loo.csv", index=False)
    return S, P, Cal


def _test():
    global CLASSES_EXT
    CLASSES_EXT = ["air", "a"]
    rng = np.random.default_rng(0)
    rows = []
    for i in range(8):  # pred = 0.5 * truth offsets (shrinkage), voxel noise
        mu = 1.0 + 0.02 * rng.standard_normal()
        r = mu + 0.01 * rng.standard_normal(500); p = 1.0 + 0.5 * (mu - 1.0) + 0.5 * (r - mu)
        rows.append(dict(model="x", cohort="c", sid=str(i), tissue="a", region="interior", n=500., s_r=r.sum(), ss_r=(r * r).sum(),
                         s_h=r.sum(), ss_h=(r * r).sum(), s_hr=(r * r).sum(), s_p=p.sum(), ss_p=(p * p).sum(), s_pr=(p * r).sum(),
                         ae=np.abs(p - r).sum(), se=((p - r) ** 2).sum(), ae_R4=0., ae_R6o=0., dice=1.0))
    S = derived(pd.DataFrame(rows))
    m = group_metrics(S, np.nan, 1.0)
    assert abs(m["slope"] - 0.5) < 1e-9 and abs(m["within_slope"] - 0.5) < 1e-9 and abs(m["within_r"] - 1) < 1e-9, m
    assert abs(m["within_r_hu"] - 1) < 1e-9 and abs(m["sd_ratio"] - 0.5) < 1e-9
    C = calibrate(S)
    assert abs(C.slope_cal.iloc[0] - 1) < 0.2 and C.mae_cal.iloc[0] < C.mae_raw.iloc[0], C
    # offset-only calibration leaves the local error; here it removes the mean error exactly -> rmse_offset < rmse_raw
    assert C.rmse_vox_offset.iloc[0] < C.rmse_vox_raw.iloc[0]
    print("pers test ok")


if __name__ == "__main__":
    if sys.argv[1] == "test":
        _test()
    else:
        main(*sys.argv[1:5], sys.argv[5:])
