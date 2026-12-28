"""HU variability summary: populations, patient-level statistics with bootstrap CIs, figures and report tables.

Inputs (copied from the cluster): <in>/materials.csv, <in>/flat/long.csv, <in>/flat/hist10.npz (huvar.py).
Outputs: <rep>/*.csv + derived.json (evidence), <fig>/*.png, <tab>/*.md (Quarto includes).
usage: uv run --no-project --with pandas --with matplotlib --with scipy python huvar_summary.py <in> <rep> <fig> <tab>
       ... huvar_summary.py test
"""
import json, sys
from pathlib import Path

import numpy as np


def pd_concat(x):
    import pandas as pd
    return pd.concat(x, ignore_index=True)

B = 4000
RNG = np.random.default_rng(20261228)
UNIF_SD = 30 / np.sqrt(12)          # SD of a uniform +/-15 HU spread
MIN_N3 = 2000                        # interior voxels required for an organ to count in a case


# ---------------------------------------------------------------- statistics
def boot(x, f, b=B):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan, np.nan, np.nan
    i = RNG.integers(0, len(x), (b, len(x)))
    s = f(x[i], axis=1) if f in (np.mean, np.median, rsd, sd) else np.array([f(x[k]) for k in i])
    return float(f(x)), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def sd(x, axis=None):
    return np.std(x, axis=axis, ddof=1)


def rsd(x, axis=None):
    """Robust SD: 1.4826 x median absolute deviation (insensitive to a few failed segmentations)."""
    med = np.median(x, axis=axis, keepdims=True)
    return 1.4826 * np.median(np.abs(x - med), axis=axis)


def boot_diff(a, b, f=np.median, nb=B):
    a = np.asarray(a, float); a = a[np.isfinite(a)]; b = np.asarray(b, float); b = b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return np.nan, np.nan, np.nan
    ia = RNG.integers(0, len(a), (nb, len(a))); ib = RNG.integers(0, len(b), (nb, len(b)))
    s = f(a[ia], axis=1) - f(b[ib], axis=1)
    return float(f(a) - f(b)), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def boot_sd_ratio(a, b, nb=B):
    a = np.asarray(a, float); a = a[np.isfinite(a)]; b = np.asarray(b, float); b = b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return np.nan, np.nan, np.nan
    ia = RNG.integers(0, len(a), (nb, len(a))); ib = RNG.integers(0, len(b), (nb, len(b)))
    s = sd(a[ia], axis=1) / sd(b[ib], axis=1)
    return float(sd(a) / sd(b)), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def hedges_g(a, b):
    a = np.asarray(a, float); a = a[np.isfinite(a)]; b = np.asarray(b, float); b = b[np.isfinite(b)]
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * sd(a) ** 2 + (nb - 1) * sd(b) ** 2) / (na + nb - 2))
    return float((a.mean() - b.mean()) / sp * (1 - 3 / (4 * (na + nb) - 9)))


def boot_g(a, b, nb=2000):
    a = np.asarray(a, float); a = a[np.isfinite(a)]; b = np.asarray(b, float); b = b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return np.nan, np.nan, np.nan
    s = [hedges_g(a[RNG.integers(0, len(a), len(a))], b[RNG.integers(0, len(b), len(b))]) for _ in range(nb)]
    return hedges_g(a, b), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def fmt(v, c=None, d=0):
    if v is None or not np.isfinite(v):
        return "–"
    s = f"{v:.{d}f}"
    return s if c is None else f"{s} [{c[0]:.{d}f}, {c[1]:.{d}f}]"


# ---------------------------------------------------------------- populations
def phase_ctrate(aorta):
    return np.where(aorta < 80, "nc", np.where(aorta > 150, "contrast", "indet"))


def phase_merlin(aorta, pv):
    nc = (aorta < 80) & ~(pv >= 80)
    art = (aorta >= 200) & ((aorta - pv) >= 80)
    ven = (pv >= 120) & ((aorta - pv) < 80) & ~art
    return np.where(nc, "nc", np.where(art, "arterial", np.where(ven, "venous", "other")))


def build(inp):
    import pandas as pd
    L = pd.read_csv(Path(inp) / "flat/long.csv", low_memory=False)
    L["case"] = L["case"].astype(str)
    clin = L[L.source.isin(["ctrate", "merlin"])]
    key = clin[(clin["mask"] == "ts") & (clin.field == "hu")].pivot_table(index=["source", "case"], columns="organ", values="mean3", aggfunc="first")
    ph = pd.Series("indet", index=key.index)
    ct = key.index.get_level_values(0) == "ctrate"
    ph[ct] = phase_ctrate(key.loc[ct, "aorta"].values)
    ph[~ct] = phase_merlin(key.loc[~ct, "aorta"].values, key.loc[~ct, "portal_vein"].fillna(np.nan).values)
    L = L.merge(ph.rename("phase").reset_index(), on=["source", "case"], how="left")
    return L


def one_per_patient(df, prefer="soft"):
    """CT-RATE: one reconstruction per patient (the preferred kernel class, else the first)."""
    df = df.copy()
    df["_rank"] = (df.kernel_class != prefer).astype(int)
    first = df.sort_values(["patient", "_rank", "case"]).drop_duplicates("patient")[["case"]]
    return df[df.case.isin(first.case)]


def table_pop(M1, spec, col="hu64"):
    """Patient means of uniform organs straight from the material tables (exact for interior voxels; all train+val)."""
    import pandas as pd
    out = []
    for coh, mat, organ in spec:
        g = M1[(M1.cohort == coh) & (M1.name == mat)]
        out.append(pd.DataFrame(dict(case=g.sid.astype(str), organ=organ, mean3=g[col].values, mean0=np.nan, n3=10 ** 6)))
    return pd.concat(out, ignore_index=True)


def populations(L, M1):
    """name -> one row per patient per organ (columns as in long.csv)."""
    q = lambda d: d[(d.n3 >= MIN_N3) | d.organ.isin(["fat"])]          # noqa: E731
    tc = L[L.source.isin(["COPD", "LungLesions", "LiverLesions"])].copy()
    # truth fat = the phantom adipose label ('body'), not the clinical-style window; COPD TS organs other than the chest
    # set are not real organs in the COPD phantom (generic tissue fills them) and are kept out of the organ comparisons
    fl = tc[(tc.organ == "fatlabel") & (tc.field == "gt64")].copy(); fl["organ"] = "fat"; fl["mask"] = "fattruth"
    tc = pd_concat([tc, fl])
    chest_t = tc[(tc.source == "COPD") & (((tc["mask"] == "ts") & tc.organ.isin(["lungs", "aorta", "heart", "muscle", "vertebrae"]))
                                          | (tc["mask"] == "fattruth"))]
    abd_t = tc[(tc.source == "LiverLesions") & (((tc["mask"] == "ph") & (tc.organ != "fat")) | (tc["mask"] == "fattruth"))]
    cr = L[(L.source == "ctrate") & (L["mask"] == "ts") & (L.field == "hu")]
    me = L[(L.source == "merlin") & (L["mask"] == "ts") & (L.field == "hu")]
    crs = one_per_patient(cr[cr.kernel_class == "soft"])
    rc = tc[(tc.source == "COPD") & (tc["mask"] == "ts") & tc.organ.isin(["lungs", "aorta", "heart", "muscle", "vertebrae", "fat"])]
    ra = tc[(tc.source == "LiverLesions") & (tc["mask"] == "ph") & (tc.organ != "fatlabel")]
    P = {
        "TC-chest truth 64 keV": q(chest_t[chest_t.field == "gt64"]),
        "TC-chest recon": q(rc[rc.field == "recon"]),
        "TC-abdomen(+C) truth 64 keV": q(abd_t[abd_t.field == "gt64"]),
        "TC-abdomen(+C) recon": q(ra[ra.field == "recon"]),
        "TC table, iodine removed": table_pop(M1, [("LiverLesions", m, o) for m, o in (("liver", "liver"), ("spleen", "spleen"), ("kidney", "kidney"),
                                                                                         ("aorta", "aorta"), ("muscle", "muscle"), ("body", "fat"))], "hu64_no_iodine"),
        "TC table +C": table_pop(M1, [("LiverLesions", m, o) for m, o in (("liver", "liver"), ("spleen", "spleen"), ("kidney", "kidney"), ("aorta", "aorta"))]),
        "CT-RATE non-contrast, soft kernel": q(crs[crs.phase == "nc"]),
        "Merlin venous": q(me[me.phase == "venous"]),
    }
    return P, cr, me, tc


ORGANS = ["lungs", "aorta", "heart", "muscle", "fat", "vertebrae", "liver", "spleen", "kidney"]
CHEST = ["lungs", "aorta", "heart", "muscle", "fat", "vertebrae"]
ABD = ["liver", "spleen", "kidney", "aorta", "muscle", "fat", "vertebrae"]


def pop_table(P):
    import pandas as pd
    out = []
    for name, d in P.items():
        for o in ORGANS:
            x = d[d.organ == o]
            if len(x) < 3:
                continue
            m = x.mean3.values
            r = dict(population=name, organ=o, n=len(x))
            r["median"], r["median_lo"], r["median_hi"] = boot(m, np.median)
            r["sd_between"], r["sd_between_lo"], r["sd_between_hi"] = boot(m, sd)
            r["sd_robust"], r["sd_robust_lo"], r["sd_robust_hi"] = boot(m, rsd)
            r["p5"], r["p95"] = np.percentile(m, [5, 95])
            r["range"] = m.max() - m.min()
            for s in ("sd", "sd_smooth", "sd_hp"):
                r[f"within_{s}"] = float(np.nanmedian(x[s])) if s in x else np.nan
            r["within_p5_p95"] = float(np.nanmedian(x.p95 - x.p5)) if "p95" in x else np.nan
            r["boundary_shift"] = float(np.nanmedian(x.mean0 - x.mean3))
            out.append(r)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- main
def main(inp, rep, fig, tab):
    import pandas as pd
    for p in (rep, fig, tab):
        Path(p).mkdir(parents=True, exist_ok=True)
    D = {}
    # ---- 1. phantom material tables: does the +/-15 HU claim hold?
    M = pd.read_csv(Path(inp) / "materials.csv")
    M1 = M.drop_duplicates(["cohort", "sid", "name"])
    mt = []
    for (coh, n), g in M1.groupby(["cohort", "name"]):
        if n in ("air",) or len(g) < 10:
            continue
        v = g.hu64.values - np.median(g.hu64.values)
        mt.append(dict(cohort=coh, material=n, n=len(g), hu64_median=float(np.median(g.hu64)), sd=float(sd(g.hu64)),
                       min_dev=float(v.min()), max_dev=float(v.max()), range=float(np.ptp(g.hu64)),
                       density_cv_pct=float(100 * sd(g.density) / g.density.mean())))
    mt = pd.DataFrame(mt); mt.to_csv(Path(rep) / "materials_spread.csv", index=False)
    soft = mt[mt.material.isin(["muscle", "aorta", "body", "liver", "spleen", "kidney", "lung", "skin", "esophagus", "pancreas"])]
    D["materials"] = dict(soft_sd_range=[float(soft.sd.min()), float(soft.sd.max())], soft_range_max=float(soft.range.max()),
                          emph_sd=float(mt[mt.material == "emphysema"].sd.median()), uniform_sd=UNIF_SD)
    piv = M1[M1.cohort == "LiverLesions"].pivot(index="sid", columns="name", values="hu64")
    cc = piv[["muscle", "liver", "spleen", "kidney", "aorta", "body"]].corr().values
    D["materials"]["cross_organ_r_abs_max"] = float(np.abs(cc[np.triu_indices(6, 1)]).max())

    # ---- 2. organ statistics
    L = build(inp)
    P, cr, me, tc = populations(L, M1)
    D["iodine_mass_fraction_sd_across_subjects"] = M1[(M1.cohort == "LiverLesions") & M1.name.isin(["liver", "aorta", "spleen", "kidney"])].groupby("name").w_iodine.std().to_dict()
    PT = pop_table(P); PT.to_csv(Path(rep) / "population_organs.csv", index=False)
    D["n"] = {k: int(v.case.nunique()) for k, v in P.items()}
    D["n"]["CT-RATE volumes measured"] = int(cr.case.nunique()); D["n"]["Merlin studies measured"] = int(me.case.nunique())
    D["phase_counts"] = {"ctrate": cr.drop_duplicates("case").phase.value_counts().to_dict(),
                         "merlin": me.drop_duplicates("case").phase.value_counts().to_dict()}

    # imaging-induced inter-patient spread in TrueCT: SD over subjects of (recon - truth) on the same voxels
    img = []
    for coh, msk in (("COPD", "ts"), ("COPD", "ph"), ("LiverLesions", "ph"), ("LungLesions", "ph")):
        t = tc[(tc.source == coh) & (tc["mask"] == msk)].pivot_table(index=["case", "organ"], columns="field", values="mean3")
        t = t.dropna().reset_index()
        for o, g in t.groupby("organ"):
            if len(g) < 5 or (coh == "COPD" and (msk == "ph") != (o == "fatlabel")):
                continue
            dlt = g.recon - g.gt64
            img.append(dict(cohort=coh, mask=msk, organ=o, n=len(g), recon_minus_truth_median=float(dlt.median()),
                            sd_truth=float(sd(g.gt64)), sd_recon=float(sd(g.recon)), sd_recon_minus_truth=float(sd(dlt)),
                            r_truth_recon=float(np.corrcoef(g.gt64, g.recon)[0, 1])))
    img = pd.DataFrame(img)
    real = {"COPD": {"lungs", "aorta", "muscle", "vertebrae", "fatlabel"}, "LungLesions": {"lungs", "aorta", "muscle", "vertebrae", "fatlabel"},
            "LiverLesions": {"liver", "spleen", "kidney", "aorta", "muscle", "vertebrae", "fatlabel", "lungs"}}
    img = img[[o in real[c] for c, o in zip(img.cohort, img.organ)]].reset_index(drop=True)   # COPD TS liver etc. are not organs in that phantom
    img.to_csv(Path(rep) / "truect_imaging.csv", index=False)

    # ---- 3. domain gap (clinical - TrueCT recon) and spread ratio, matched contrast state
    pairs = [("CT-RATE non-contrast, soft kernel", "TC-chest recon", CHEST), ("Merlin venous", "TC-abdomen(+C) recon", ABD),
             ("CT-RATE non-contrast, soft kernel", "TC-chest truth 64 keV", CHEST), ("Merlin venous", "TC-abdomen(+C) truth 64 keV", ABD),
             ("CT-RATE non-contrast, soft kernel", "TC table, iodine removed", ["liver", "spleen", "kidney"]),
             ("Merlin venous", "TC table +C", ["liver", "spleen", "kidney", "aorta"])]
    gap = []
    for a, b, orgs in pairs:
        for o in orgs:
            xa = P[a][P[a].organ == o].mean3.values; xb = P[b][P[b].organ == o].mean3.values
            if len(xa) < 5 or len(xb) < 5:
                continue
            d_, lo, hi = boot_diff(xa, xb)
            r_, rlo, rhi = boot_sd_ratio(xa, xb)
            w = P[a][P[a].organ == o].sd_smooth.median() / P[b][P[b].organ == o].sd_smooth.median() if "sd_smooth" in P[b] else np.nan
            gap.append(dict(clinical=a, truect=b, organ=o, n_clin=len(xa), n_tc=len(xb), median_diff=d_, lo=lo, hi=hi,
                            sd_ratio=r_, sd_ratio_lo=rlo, sd_ratio_hi=rhi, within_sd_smooth_ratio=float(w),
                            frac_clin_outside_tc_range=float(((xa < xb.min()) | (xa > xb.max())).mean())))
    gap = pd.DataFrame(gap); gap.to_csv(Path(rep) / "domain_gap.csv", index=False)

    # ---- 4. acquisition controls
    ctl = {}
    # 4a kernel: CT-RATE scans with a soft and a sharp reconstruction of the same acquisition (paired)
    k = cr[(cr.phase == "nc") & cr.kernel_class.isin(["soft", "sharp"])].copy()
    k["scan"] = k.case.str.rsplit("_", n=1).str[0]
    kp = []
    for o in ("lungs", "muscle", "aorta", "fat"):
        g = k[k.organ == o].sort_values("case").drop_duplicates(["scan", "kernel_class"]).pivot(index="scan", columns="kernel_class",
                                                                                                values=["mean3", "sd", "sd_smooth", "sd_hp", "p15", "laa950"])
        g = g.dropna(subset=[("mean3", "soft"), ("mean3", "sharp")])
        for m in ("mean3", "sd", "sd_smooth", "sd_hp", "p15", "laa950"):
            if (m, "soft") not in g or g[(m, "soft")].isna().all():
                continue
            dd = (g[(m, "sharp")] - g[(m, "soft")]).dropna().values
            if len(dd) < 5:
                continue
            v, lo, hi = boot(dd, np.median)
            kp.append(dict(organ=o, metric=m, n_pairs=len(dd), sharp_minus_soft=v, lo=lo, hi=hi))
    kp = pd.DataFrame(kp); kp.to_csv(Path(rep) / "control_kernel_paired.csv", index=False)
    # 4b lung inflation: lung mean HU vs lung volume
    infl = []
    lungs = {"TC-chest recon": P["TC-chest recon"], "TC-chest truth 64 keV": P["TC-chest truth 64 keV"],
             "CT-RATE non-contrast, soft kernel": P["CT-RATE non-contrast, soft kernel"]}
    for n, d in lungs.items():
        x = d[d.organ == "lungs"]
        sl, ic = np.polyfit(x.vol_ml / 1000, x.mean3, 1)
        infl.append(dict(population=n, n=len(x), vol_l_median=float(x.vol_ml.median() / 1000), slope_hu_per_l=float(sl),
                         r=float(np.corrcoef(x.vol_ml, x.mean3)[0, 1]), intercept=float(ic)))
    infl = pd.DataFrame(infl)
    xc = P["CT-RATE non-contrast, soft kernel"]; xc = xc[xc.organ == "lungs"]
    xt = P["TC-chest recon"]; xt = xt[xt.organ == "lungs"]
    v0 = xt.vol_ml.median()
    near = xc[(xc.vol_ml > xt.vol_ml.quantile(0.1)) & (xc.vol_ml < xt.vol_ml.quantile(0.9))]
    ctl["lung_gap_volume_matched"] = boot_diff(near.mean3.values, xt.mean3.values)
    ctl["lung_gap_volume_matched_n"] = int(len(near))
    ctl["lung_volume_tc_median_l"] = float(v0 / 1000); ctl["lung_volume_clin_median_l"] = float(xc.vol_ml.median() / 1000)
    infl.to_csv(Path(rep) / "control_inflation.csv", index=False)
    # 4c mask definition on TrueCT COPD: phantom-label mask vs TotalSegmentator mask, recon field
    t = tc[(tc.source == "COPD") & (tc.field == "recon")].pivot_table(index=["case", "organ"], columns="mask", values="mean3").dropna().reset_index()
    ctl["mask_ts_minus_ph"] = {o: list(boot((g.ts - g.ph).values, np.median)) for o, g in t.groupby("organ")}
    # 4d boundary: mean at 0 mm minus 3 mm erosion
    ctl["boundary_shift"] = PT.set_index(["population", "organ"]).boundary_shift.round(1).dropna().unstack().to_dict()
    # 4e resolution: CT-RATE slice spacing strata, lung and muscle within-SD
    rs = []
    for o in ("lungs", "muscle"):
        x = P["CT-RATE non-contrast, soft kernel"]; x = x[x.organ == o]
        for dz, g in x.groupby(x.dz.round(2)):
            if len(g) >= 10:
                rs.append(dict(organ=o, dz=dz, n=len(g), mean3=float(g.mean3.median()), sd=float(g.sd.median()), sd_smooth=float(g.sd_smooth.median())))
    pd.DataFrame(rs).to_csv(Path(rep) / "control_resolution.csv", index=False)
    # 4f scanner: CT-RATE between-patient SD within the largest manufacturer x kernel stratum
    x = cr[(cr.phase == "nc") & (cr.n3 >= MIN_N3)].sort_values("case").drop_duplicates(["patient", "organ"])
    big = x.groupby(["manufacturer", "kernel"]).patient.nunique().idxmax()
    xs = x[(x.manufacturer == big[0]) & (x.kernel == big[1])]
    ctl["single_scanner_stratum"] = dict(manufacturer=big[0], kernel=big[1],
                                         sd_between={o: list(boot(g.mean3.values, sd)) + [int(len(g))] for o, g in xs.groupby("organ") if len(g) >= 10})
    D["controls"] = ctl

    # ---- 5. disease
    dis = {}
    c = P["CT-RATE non-contrast, soft kernel"]; c = c[c.organ == "lungs"]
    other = ["consolidation", "pleural_effusion", "pulmonary_fibrotic_sequela", "lung_opacity", "mosaic_attenuation_pattern",
             "bronchiectasis", "interlobular_septal_thickening", "atelectasis"]
    clean = c[(c.emphysema.astype(float) == 0) & (c[other].astype(float).sum(1) == 0)]
    pos = c[(c.emphysema.astype(float) == 1) & (c[["consolidation", "pleural_effusion", "pulmonary_fibrotic_sequela"]].astype(float).sum(1) == 0)]
    tcl = P["TC-chest recon"]; tcl = tcl[tcl.organ == "lungs"]
    tcg = P["TC-chest truth 64 keV"]; tcg = tcg[tcg.organ == "lungs"]
    TH = 0.05
    both = pd_concat([pos.assign(g=1), clean.assign(g=0)])
    X = np.c_[np.ones(len(both)), both.vol_ml / 1000, both.g]
    for m in ("mean3", "p15"):
        beta = np.linalg.lstsq(X, both[m].values, rcond=None)[0]
        bs = []
        for _ in range(2000):
            k = RNG.integers(0, len(both), len(both))
            bs.append(np.linalg.lstsq(X[k], both[m].values[k], rcond=None)[0][2])
        dis[f"ctrate_{m}_volume_adjusted"] = dict(effect=float(beta[2]), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                                                   slope_per_l=float(beta[1]))
    dis["ctrate_volume_l"] = dict(pos=float(pos.vol_ml.median() / 1000), ctrl=float(clean.vol_ml.median() / 1000),
                                  age_pos=float(pos.age.astype(float).median()), age_ctrl=float(clean.age.astype(float).median()))
    for m in ("mean3", "p15", "laa950", "sd_smooth"):
        dis[f"ctrate_{m}"] = dict(pos=float(pos[m].median()), ctrl=float(clean[m].median()), n_pos=len(pos), n_ctrl=len(clean),
                                  diff=boot_diff(pos[m].values, clean[m].values), g=boot_g(pos[m].values, clean[m].values))
        for nm, d in (("tc_recon", tcl), ("tc_truth", tcg)):
            hi, lo_ = d[d.emph_frac >= TH], d[d.emph_frac < 0.01]
            dis[f"{nm}_{m}"] = dict(pos=float(hi[m].median()), ctrl=float(lo_[m].median()), n_pos=len(hi), n_ctrl=len(lo_),
                                    diff=boot_diff(hi[m].values, lo_[m].values), g=boot_g(hi[m].values, lo_[m].values))
    mv = me[(me.organ.isin(["liver", "spleen"])) & (me.n3 >= MIN_N3)].pivot_table(index=["case", "phase", "hepatic_steatosis", "metastatic_disease"],
                                                                                    columns="organ", values="mean3").dropna().reset_index()
    mv["l_s"] = mv.liver - mv.spleen
    mv = mv[mv.metastatic_disease.astype(float) != 1]
    for phs in ("nc", "venous"):
        g = mv[mv.phase == phs]
        a, b = g[g.hepatic_steatosis.astype(float) == 1], g[g.hepatic_steatosis.astype(float) == 0]
        u = g[g.hepatic_steatosis.astype(float) == -1]
        for m in ("liver", "l_s"):
            dis[f"merlin_{phs}_{m}"] = dict(pos=float(a[m].median()), ctrl=float(b[m].median()), unlabelled=float(u[m].median()),
                                            n_pos=len(a), n_ctrl=len(b), n_unl=len(u), diff=boot_diff(a[m].values, b[m].values),
                                            g=boot_g(a[m].values, b[m].values),
                                            sd_ctrl=float(sd(b[m])) if len(b) > 2 else np.nan,
                                            frac_pos_liver_below_40=float((a.liver < 40).mean()) if m == "liver" else np.nan)
    D["disease"] = dis
    # TrueCT liver truth (non-contrast LungLesions and contrast LiverLesions material tables, n = 55 each)
    lv = M1[(M1.name == "liver") & (M1.cohort == "LiverLesions")]
    D["truect_liver_table"] = dict(no_iodine=[float(lv.hu64_no_iodine.median()), float(lv.hu64_no_iodine.min()), float(lv.hu64_no_iodine.max())],
                                   with_iodine=[float(lv.hu64.median()), float(lv.hu64.min()), float(lv.hu64.max())], n=int(len(lv)))
    crl = P["CT-RATE non-contrast, soft kernel"]; crl = crl[crl.organ == "liver"].mean3
    D["truect_liver_table"].update(ctrate_nc_liver_n=int(len(crl)), ctrate_nc_liver_below_40=float((crl < 40).mean()),
                                   ctrate_nc_liver_below_tc_min=float((crl < lv.hu64_no_iodine.min()).mean()),
                                   ctrate_nc_liver_above_tc_max=float((crl > lv.hu64_no_iodine.max()).mean()))
    g = mv[mv.phase == "venous"]
    for grp in (0, 1):
        x = g[g.hepatic_steatosis.astype(float) == grp].liver
        D["truect_liver_table"][f"merlin_venous_steatosis{grp}_within_tc_plusC_range"] = float(((x >= lv.hu64.min()) & (x <= lv.hu64.max())).mean())
    # emphysema truth vs the -950 threshold: does truth LAA-950 follow extent?
    t = P["TC-chest truth 64 keV"]; t = t[t.organ == "lungs"]
    D["tc_truth_laa950_vs_extent_r"] = float(np.corrcoef(t.laa950, t.emph_frac)[0, 1])
    t2 = P["TC-chest recon"]; t2 = t2[t2.organ == "lungs"]
    D["tc_recon_laa950_vs_extent_r"] = float(np.corrcoef(t2.laa950, t2.emph_frac)[0, 1])
    em = M1[(M1.cohort == "COPD") & (M1.name == "emphysema")].hu64
    D["tc_emphysema_hu64"] = [float(em.median()), float(em.min()), float(em.max()), float((em > -950).mean())]
    json.dump(D, open(Path(rep) / "derived.json", "w"), indent=1, default=float)
    figures(P, PT, M1, gap, img, kp, infl, mv, pos, clean, tcl, tcg, inp, fig, TH)
    tables(PT, gap, img, mt, kp, D, tab)
    print(json.dumps(D, indent=1, default=float)[:6000])


# ---------------------------------------------------------------- figures
COL = {"TC-chest truth 64 keV": "#9ecae1", "TC-chest recon": "#2171b5", "TC-abdomen(+C) truth 64 keV": "#c6dbef",
       "TC-abdomen(+C) recon": "#08519c", "CT-RATE non-contrast, soft kernel": "#e6550d",
       "Merlin venous": "#fd8d3c", "TC table, iodine removed": "#6baed6", "TC table +C": "#4292c6"}
SHORT = {"TC-chest truth 64 keV": "TrueCT chest\ntruth 64 keV", "TC-chest recon": "TrueCT chest\nrecon",
         "TC-abdomen(+C) truth 64 keV": "TrueCT abd +C\ntruth 64 keV", "TC-abdomen(+C) recon": "TrueCT abd +C\nrecon",
         "CT-RATE non-contrast, soft kernel": "CT-RATE\nnon-contrast", "CT-RATE contrast, soft kernel": "CT-RATE\ncontrast",
         "Merlin non-contrast": "Merlin\nnon-contrast", "Merlin venous": "Merlin\nvenous",
         "TC table, iodine removed": "TrueCT truth\n(table, no iodine)", "TC table +C": "TrueCT truth\n(table, +C)"}


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9,
                         "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False})
    return plt


def strip(ax, P, organ, pops, rng=np.random.default_rng(0)):
    for i, p in enumerate(pops):
        x = P[p][P[p].organ == organ].mean3.values
        if len(x) == 0:
            continue
        ax.scatter(i + rng.uniform(-0.25, 0.25, len(x)), x, s=3 if len(x) > 100 else 8, color=COL[p], alpha=0.5 if len(x) > 100 else 0.9, lw=0)
        q = np.percentile(x, [25, 50, 75])
        ax.plot([i - 0.32, i + 0.32], [q[1]] * 2, color="k", lw=1.2)
        ax.plot([i, i], [q[0], q[2]], color="k", lw=0.8)
        ax.text(i, ax.get_ylim()[0] if False else np.nan, "")
    ax.set_xticks(range(len(pops))); ax.set_xticklabels([SHORT[p].replace("\n", " ") for p in pops], fontsize=6, rotation=35, ha="right")


def figures(P, PT, M1, gap, img, kp, infl, mv, pos, clean, tcl, tcg, inp, fig, TH):
    plt = setup()
    # F1 patient-mean HU per organ, TrueCT vs clinical
    chest = ["TC-chest truth 64 keV", "TC-chest recon", "CT-RATE non-contrast, soft kernel"]
    abd = ["TC-abdomen(+C) truth 64 keV", "TC-abdomen(+C) recon", "Merlin venous"]
    NCA = ["TC table, iodine removed", "CT-RATE non-contrast, soft kernel"]
    ABDC = ["TC table +C", "TC-abdomen(+C) recon", "Merlin venous"]
    panels = [("lungs", chest[:3]), ("aorta", chest), ("muscle", chest), ("fat", chest), ("vertebrae", chest),
              ("liver", NCA + ABDC), ("spleen", NCA + ABDC), ("kidney", NCA + ABDC)]
    f, axs = plt.subplots(2, 4, figsize=(11, 6.6))
    for ax, (o, pops) in zip(axs.ravel(), panels):
        strip(ax, P, o, pops)
        t = P[pops[0]][P[pops[0]].organ == o].mean3
        if len(t):
            ax.axhspan(t.median() - 15, t.median() + 15, color="0.85", zorder=0, lw=0)
        allv = np.concatenate([P[p][P[p].organ == o].mean3.values for p in pops])
        lo_, hi_ = np.percentile(allv, [0.2, 99.8]); pad = 0.08 * (hi_ - lo_)
        ax.set_ylim(lo_ - pad, hi_ + pad)
        ax.set_title(o); ax.set_ylabel("patient-mean HU" if ax in axs[:, 0] else "")
    f.suptitle("Patient-mean HU per organ (interior, 3 mm erosion). Grey band: TrueCT truth median ±15 HU", fontsize=9)
    f.tight_layout(); f.savefig(Path(fig) / "hv_patient_means.png"); plt.close(f)

    # F2 between-patient robust SD with CIs: non-contrast and contrast panels, truth / TrueCT recon / clinical
    NCP = {"TrueCT truth 64 keV": {o: "TC-chest truth 64 keV" for o in ("lungs", "aorta", "muscle", "fat", "vertebrae")} |
           {o: "TC table, iodine removed" for o in ("liver", "spleen", "kidney")},
           "TrueCT recon": {o: "TC-chest recon" for o in ("lungs", "aorta", "muscle", "fat", "vertebrae")},
           "Clinical (CT-RATE)": {o: "CT-RATE non-contrast, soft kernel" for o in ("lungs", "aorta", "muscle", "fat", "vertebrae", "liver", "spleen", "kidney")}}
    CP = {"TrueCT truth 64 keV": {o: "TC table +C" for o in ("liver", "spleen", "kidney", "aorta")} |
          {o: "TC-abdomen(+C) truth 64 keV" for o in ("muscle", "fat", "vertebrae")},
          "TrueCT recon": {o: "TC-abdomen(+C) recon" for o in ("liver", "spleen", "kidney", "aorta", "muscle", "fat", "vertebrae")},
          "Clinical (Merlin venous)": {o: "Merlin venous" for o in ("liver", "spleen", "kidney", "aorta", "muscle", "fat", "vertebrae")}}
    SC = ["#9ecae1", "#08519c", "#e6550d"]
    f, axs = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw=dict(width_ratios=[8, 7]), sharey=True)
    T = PT.set_index(["population", "organ"])
    for ax, spec, ttl in ((axs[0], NCP, "Non-contrast"), (axs[1], CP, "Portal-venous contrast")):
        orgs = list(dict.fromkeys(o for m in spec.values() for o in m))
        for j, (lab, m) in enumerate(spec.items()):
            xs, ys, lo, hi = [], [], [], []
            for i, o in enumerate(orgs):
                if o in m and (m[o], o) in T.index:
                    r = T.loc[(m[o], o)]
                    xs.append(i + (j - 1) * 0.22); ys.append(r.sd_robust); lo.append(r.sd_robust_lo); hi.append(r.sd_robust_hi)
            ys, lo, hi = map(np.array, (ys, lo, hi))
            ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt="o", ms=4, color=SC[j], lw=1, label=lab)
        ax.axhline(UNIF_SD, color="k", ls="--", lw=0.8)
        ax.set_xticks(range(len(orgs))); ax.set_xticklabels(orgs); ax.set_yscale("log"); ax.set_title(ttl); ax.set_ylim(1.5, 150)
        ax.legend(fontsize=6.5, loc="upper right")
    axs[0].set_ylabel("between-patient robust SD of mean HU")
    axs[0].text(-0.4, UNIF_SD * 1.08, "uniform ±15 HU (SD 8.7)", fontsize=6.5)
    f.tight_layout(); f.savefig(Path(fig) / "hv_between_sd.png"); plt.close(f)
    pops = list(COL); orgs = ["lungs", "aorta", "muscle", "fat", "vertebrae", "liver", "spleen", "kidney"]; w = 0.8 / len(pops)

    # F3 within-organ heterogeneity: smooth-scale SD and high-pass (noise) SD
    f, axs = plt.subplots(1, 2, figsize=(10, 3.2), sharey=False)
    for ax, s, ttl in ((axs[0], "within_sd_smooth", "within-organ SD after 1 mm Gaussian (tissue + low-frequency noise)"),
                       (axs[1], "within_sd_hp", "high-pass residual SD (mostly noise)")):
        for j, p in enumerate(pops):
            r = PT[PT.population == p].set_index("organ")
            xs = [i - 0.4 + (j + 0.5) * w for i, o in enumerate(orgs) if o in r.index]
            ax.scatter(xs, [r.loc[o, s] for o in orgs if o in r.index], color=COL[p], s=14, label=SHORT[p].replace("\n", " "))
        ax.set_xticks(range(len(orgs))); ax.set_xticklabels(orgs, fontsize=7); ax.set_yscale("log"); ax.set_title(ttl, fontsize=8)
    axs[1].legend(fontsize=6, loc="upper left", bbox_to_anchor=(1, 1))
    f.savefig(Path(fig) / "hv_within_sd.png"); plt.close(f)

    # F4 histograms (median-centred mean of per-patient normalised histograms)
    H = np.load(Path(inp) / "flat/hist10.npz")
    keys = np.array([k.split("|") for k in H["keys"]]); cnt = H["counts"].astype(float); e = H["edges"]; c = (e[:-1] + e[1:]) / 2
    def avg(cases, src, mask, organ, field, centre):
        sel = np.isin(keys[:, 1], list(cases)) & (keys[:, 0] == src) & (keys[:, 2] == mask) & (keys[:, 3] == organ) & (keys[:, 4] == field)
        hs = cnt[sel]
        hs = hs / hs.sum(1, keepdims=True)
        if centre:
            out = np.zeros_like(hs)
            for i, h in enumerate(hs):
                k = int(np.searchsorted(np.cumsum(h), 0.5)); sh = len(c) // 2 - k
                out[i] = np.roll(h, sh)
            return out.mean(0), sel.sum()
        return hs.mean(0), sel.sum()
    spec = {"TC-chest truth 64 keV": ("COPD", "ts", "gt64"), "TC-chest recon": ("COPD", "ts", "recon"),
            "CT-RATE non-contrast, soft kernel": ("ctrate", "ts", "hu"),
            "TC-abdomen(+C) truth 64 keV": ("LiverLesions", "ph", "gt64"), "TC-abdomen(+C) recon": ("LiverLesions", "ph", "recon"),
            "Merlin venous": ("merlin", "ts", "hu")}
    f, axs = plt.subplots(2, 3, figsize=(11, 5.4))
    for ax, (o, pops_, xl, centre) in zip(axs.ravel(), [("lungs", chest[:3], (-1050, -300), False), ("lungs", chest[:3], (-250, 250), True),
                                                        ("muscle", chest, (-150, 150), True), ("aorta", chest, (-150, 150), True),
                                                        ("liver", ["TC-abdomen(+C) truth 64 keV", "TC-abdomen(+C) recon", "Merlin venous", "CT-RATE non-contrast, soft kernel"], (-150, 150), True),
                                                        ("vertebrae", chest, (-300, 300), True)]):
        for p in pops_:
            src, msk, fld = spec[p]
            cases = set(P[p][P[p].organ == o].case.astype(str))
            if not cases:
                continue
            h, n = avg(cases, src, msk, o, fld, centre)
            x = c - c[len(c) // 2] if centre else c
            ax.plot(x, h / 10, color=COL[p], lw=1.2, label=f"{SHORT[p].replace(chr(10), ' ')} (n={n})")
        ax.set_xlim(*xl); ax.set_title(o + (" (centred on patient median)" if centre else " (absolute HU)"), fontsize=8)
        ax.set_xlabel("HU − patient median" if centre else "HU"); ax.legend(fontsize=5.5)
    f.tight_layout(); f.savefig(Path(fig) / "hv_histograms.png"); plt.close(f)

    # F5 disease
    f, axs = plt.subplots(1, 4, figsize=(11, 3.6))
    groups = [("TrueCT truth\nemph<1%", tcg[tcg.emph_frac < 0.01]), (f"TrueCT truth\nemph≥{TH:.0%}", tcg[tcg.emph_frac >= TH]),
              ("TrueCT recon\nemph<1%", tcl[tcl.emph_frac < 0.01]), (f"TrueCT recon\nemph≥{TH:.0%}", tcl[tcl.emph_frac >= TH]),
              ("CT-RATE\ncontrols", clean), ("CT-RATE\nemphysema", pos)]
    cols = ["#9ecae1", "#9ecae1", "#2171b5", "#2171b5", "#e6550d", "#e6550d"]
    for ax, m, yl in ((axs[0], "mean3", "lung mean HU"), (axs[1], "p15", "lung P15 (HU)"), (axs[2], "laa950", "LAA−950 (fraction)")):
        for i, (n, g) in enumerate(groups):
            v = g[m].values
            ax.scatter(i + np.random.default_rng(1).uniform(-0.25, 0.25, len(v)), v, s=4, color=cols[i], alpha=0.6, lw=0)
            if len(v):
                ax.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color="k")
        ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0].replace("\n", " ") for g in groups], fontsize=6, rotation=40, ha="right"); ax.set_ylabel(yl)
    ax = axs[3]
    crl = P["CT-RATE non-contrast, soft kernel"]; crl = crl[crl.organ == "liver"].mean3.values
    for i, v in enumerate([crl, mv[(mv.phase == "venous") & (mv.hepatic_steatosis.astype(float) == 0)].liver.values,
                           mv[(mv.phase == "venous") & (mv.hepatic_steatosis.astype(float) == 1)].liver.values]):
        ax.scatter(i + np.random.default_rng(2).uniform(-0.25, 0.25, len(v)), v, s=3, color="#e6550d" if i == 0 else "#fd8d3c", alpha=0.5, lw=0)
        if len(v):
            ax.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color="k")
    lv = M1[(M1.name == "liver") & (M1.cohort == "LiverLesions")].hu64_no_iodine
    ax.axhspan(lv.min(), lv.max(), color="#9ecae1", alpha=0.5, lw=0); ax.text(1.5, lv.max() + 3, "TrueCT liver truth, iodine removed (n=55)", fontsize=5.5)
    lc = M1[(M1.name == "liver") & (M1.cohort == "LiverLesions")].hu64
    ax.axhspan(lc.min(), lc.max(), color="#4292c6", alpha=0.4, lw=0); ax.text(1.5, lc.min() - 12, "TrueCT liver truth +C (n=55)", fontsize=5.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(["CT-RATE non-contrast (all)", "Merlin venous, no steatosis", "Merlin venous, steatosis"], fontsize=6, rotation=40, ha="right")
    ax.set_ylabel("liver mean HU")
    f.tight_layout(); f.savefig(Path(fig) / "hv_disease.png"); plt.close(f)

    # F6 acquisition controls: inflation and imaging-induced spread in TrueCT
    f, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for p in ("CT-RATE non-contrast, soft kernel", "TC-chest recon", "TC-chest truth 64 keV"):
        x = P[p][P[p].organ == "lungs"]
        axs[0].scatter(x.vol_ml / 1000, x.mean3, s=4 if len(x) > 100 else 10, color=COL[p], alpha=0.6, lw=0, label=SHORT[p].replace("\n", " "))
    axs[0].set_xlabel("lung volume (L, TotalSegmentator)"); axs[0].set_ylabel("lung mean HU (3 mm interior)"); axs[0].legend(fontsize=6)
    r = img[((img.cohort == "COPD") & img.organ.isin(["lungs", "aorta", "muscle", "vertebrae", "fatlabel"])) |
            ((img.cohort == "LiverLesions") & img.organ.isin(["liver", "spleen", "kidney", "aorta", "muscle", "vertebrae", "fatlabel"]))]
    lab = [f"{'chest' if a == 'COPD' else 'abdomen +C'}: {b.replace('fatlabel', 'fat')}" for a, b in zip(r.cohort, r.organ)]
    y = np.arange(len(r))
    axs[1].barh(y - 0.2, r.sd_truth, 0.4, color="#9ecae1", label="truth 64 keV")
    axs[1].barh(y + 0.2, r.sd_recon_minus_truth, 0.4, color="#2171b5", label="recon − truth")
    axs[1].set_yticks(y); axs[1].set_yticklabels(lab, fontsize=7); axs[1].set_xlabel("between-subject SD (HU)"); axs[1].legend(fontsize=6)
    axs[1].set_title("TrueCT: tissue vs imaging-induced spread", fontsize=8)
    f.tight_layout(); f.savefig(Path(fig) / "hv_controls.png"); plt.close(f)


# ---------------------------------------------------------------- tables
def tables(PT, gap, img, mt, kp, D, tab):
    t = mt[mt.material.isin(["muscle", "aorta", "body", "liver", "spleen", "kidney", "lung", "emphysema", "spine_cortical", "skin"])]
    t = t[t.cohort.isin(["COPD", "LiverLesions"]) | ((t.cohort == "LungLesions") & t.material.isin(["liver", "spleen", "kidney"]))]
    L = ["| Cohort | Material | n | Median HU (64 keV) | SD | Min, max (from median) | Density CV % |", "|---|---|---|---|---|---|---|"]
    for r in t.sort_values(["material", "cohort"]).itertuples():
        L.append(f"| {r.cohort} | {r.material} | {r.n} | {r.hu64_median:.0f} | {r.sd:.1f} | {r.min_dev:+.0f}, {r.max_dev:+.0f} | {r.density_cv_pct:.1f} |")
    (Path(tab) / "hv_materials.md").write_text("\n".join(L) + "\n")
    L = ["| Organ | Population | n | Median HU [95% CI] | Between-patient SD [95% CI] | Robust SD [95% CI] | P5–P95 of patient means | Within SD (1 mm smooth) | Noise SD (high-pass) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for o in ORGANS:
        for r in PT[PT.organ == o].itertuples():
            L.append(f"| {o} | {r.population} | {r.n} | {fmt(r.median, (r.median_lo, r.median_hi))} | {fmt(r.sd_between, (r.sd_between_lo, r.sd_between_hi), 1)} | {fmt(r.sd_robust, (r.sd_robust_lo, r.sd_robust_hi), 1)} | "
                     f"{r.p5:.0f} to {r.p95:.0f} | {fmt(r.within_sd_smooth)} | {fmt(r.within_sd_hp)} |")
    (Path(tab) / "hv_populations.md").write_text("\n".join(L) + "\n")
    L = ["| Organ | Clinical | TrueCT | Median difference, HU [95% CI] | SD ratio clinical/TrueCT [95% CI] | Clinical outside TrueCT range |", "|---|---|---|---|---|---|"]
    for r in gap.itertuples():
        L.append(f"| {r.organ} | {r.clinical} (n={r.n_clin}) | {r.truect} (n={r.n_tc}) | {fmt(r.median_diff, (r.lo, r.hi))} | "
                 f"{fmt(r.sd_ratio, (r.sd_ratio_lo, r.sd_ratio_hi), 1)} | {100 * r.frac_clin_outside_tc_range:.0f}% |")
    (Path(tab) / "hv_gap.md").write_text("\n".join(L) + "\n")
    L = ["| Cohort | Organ | n | Recon − truth, median HU | SD truth | SD recon | SD (recon − truth) | r truth–recon |", "|---|---|---|---|---|---|---|---|"]
    for r in img.itertuples():
        L.append(f"| {r.cohort} | {r.organ} | {r.n} | {r.recon_minus_truth_median:+.0f} | {r.sd_truth:.1f} | {r.sd_recon:.1f} | {r.sd_recon_minus_truth:.1f} | {r.r_truth_recon:.2f} |")
    (Path(tab) / "hv_imaging.md").write_text("\n".join(L) + "\n")
    L = ["| Organ | Metric | Pairs | Sharp − soft, median [95% CI] |", "|---|---|---|---|"]
    for r in kp.itertuples():
        d = 3 if r.metric == "laa950" else 1
        L.append(f"| {r.organ} | {r.metric} | {r.n_pairs} | {fmt(r.sharp_minus_soft, (r.lo, r.hi), d)} |")
    (Path(tab) / "hv_kernel.md").write_text("\n".join(L) + "\n")
    dz = D["disease"]
    L = ["| Comparison | Metric | Positive (n) | Control (n) | Difference [95% CI] | Hedges g [95% CI] |", "|---|---|---|---|---|---|"]
    names = {"ctrate": "CT-RATE emphysema vs clean controls", "tc_recon": "TrueCT recon emph ≥5% vs <1%", "tc_truth": "TrueCT truth emph ≥5% vs <1%",
             "merlin_nc": "Merlin non-contrast steatosis vs none", "merlin_venous": "Merlin venous steatosis vs none"}
    for k, v in dz.items():
        if "pos" not in v or "diff" not in v or v["n_ctrl"] < 3:
            continue
        pre = next(p for p in names if k.startswith(p + "_"))
        m = k[len(pre) + 1:]
        d = 3 if m == "laa950" else 0
        L.append(f"| {names[pre]} | {m} | {fmt(v['pos'], None, d)} ({v['n_pos']}) | {fmt(v['ctrl'], None, d)} ({v['n_ctrl']}) | "
                 f"{fmt(v['diff'][0], v['diff'][1:], d)} | {fmt(v['g'][0], v['g'][1:], 1)} |")
    (Path(tab) / "hv_disease.md").write_text("\n".join(L) + "\n")


def selftest():
    x = RNG.normal(0, 10, 400)
    v, lo, hi = boot(x, sd)
    assert 9 < v < 11 and lo < v < hi
    d, lo, hi = boot_diff(x + 5, x)
    assert abs(d - 5) < 1e-9 and lo < 5 < hi + 1e-9
    assert abs(hedges_g(x + 10, x) - 1) < 0.1
    a = np.array([40, 250, 100, 30, 160]); p = np.array([45, 120, np.nan, np.nan, 170])
    assert list(phase_merlin(a, p)) == ["nc", "arterial", "other", "nc", "venous"], phase_merlin(a, p)
    assert list(phase_ctrate(np.array([40, 120, 200]))) == ["nc", "indet", "contrast"]
    print("huvar_summary selftest ok")


if __name__ == "__main__":
    selftest() if sys.argv[1] == "test" else main(*sys.argv[1:5])
