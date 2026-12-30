"""E08.2 clinical confounders and E08.3 cross-organ covariance (local; extends E05 HU variability, no new image work).

Inputs: <huv>/flat/long.csv (E05 huvar.py flatten; per case x organ eroded-3 mm means), reports/e05/huvar/materials.csv
(phantom material tables at 64 keV), <huv>/ctrate_meta.csv (CT-RATE validation metadata subset, public).
Populations as E05 (huvar_summary.populations): CT-RATE non-contrast (one series per patient, soft kernel preferred, here
any kernel, kernel class kept as covariate), Merlin venous, TrueCT phantom truth (64 keV) and recon.

E08.2: per organ, OLS of the patient mean HU on factor groups; total R2, drop-one-group partial R2 (unique share),
residual SD vs raw SD; bootstrap over patients (B=500). CT-RATE groups: scanner model, kernel class, slice spacing,
dose (log CTDIvol), body size (reconstruction diameter), age, sex, lung volume (lungs only). Merlin has no metadata:
groups are contrast timing (aorta and portal-vein HU), voxel size. Residual variance is NOT biological variance.
E08.3: Spearman correlations between organ means, raw and covariate-adjusted (residuals of the E08.2 model without the
lung-volume term), bootstrap CIs; phantom correlations from material tables (all train+val, n=55-56 per cohort) and
from the reconstructed images. Clinical - phantom difference matrix.
  python clinvar.py <huv> <rep> <figdir>
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/e05"))
import huvar_summary as hs  # noqa: E402

B = 500
RNG = np.random.default_rng(20261230)
CR_ORG = ["lungs", "aorta", "heart", "muscle", "fat", "vertebrae", "liver", "spleen", "kidney"]
ME_ORG = ["liver", "spleen", "kidney", "aorta", "muscle", "fat", "vertebrae"]


def design(df, groups):
    """X (with intercept), {group: column indices}."""
    cols, idx = [np.ones(len(df))], {}
    for g, spec in groups.items():
        idx[g] = []
        for c, kind in spec:
            if kind == "cat":
                lv = df[c].astype(str).value_counts()
                lv = lv[lv >= 20].index[1:]  # reference = most common; rare levels pooled with it
                for l in lv:
                    idx[g].append(len(cols)); cols.append((df[c].astype(str) == l).values.astype(float))
            else:
                v = df[c].astype(float).values
                idx[g].append(len(cols)); cols.append((v - np.nanmean(v)) / (np.nanstd(v) or 1))
    return np.column_stack(cols), idx


def r2(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    return 1 - r.var() / y.var(), r


def decompose(df, y, groups):
    ok = np.isfinite(df[y].astype(float).values)
    for spec in groups.values():
        for c, kind in spec:
            if kind != "cat":
                ok &= np.isfinite(df[c].astype(float).values)
    d = df[ok].reset_index(drop=True)
    X, idx = design(d, groups)
    yy = d[y].astype(float).values

    def stats(ii):
        Xi, yi = X[ii], yy[ii]
        R, res = r2(Xi, yi)
        part = {g: R - r2(np.delete(Xi, c, 1), yi)[0] for g, c in idx.items() if c}
        return R, part, res.std(ddof=1), yi.std(ddof=1)
    R, part, rsd, sd = stats(np.arange(len(d)))
    bs = [stats(RNG.integers(0, len(d), len(d))) for _ in range(B)]
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return dict(n=int(len(d)), raw_sd=float(sd), resid_sd=float(rsd), r2=float(R), r2_ci=ci([b[0] for b in bs]),
                partial_r2={g: float(v) for g, v in part.items()},
                partial_r2_ci={g: ci([b[1][g] for b in bs]) for g in part}), d, X, yy


def residualise(d, groups, organs):
    out = {}
    for o in organs:
        r = decompose(d, o, groups)
        dd, X, yy = r[1], r[2], r[3]
        b, *_ = np.linalg.lstsq(X, yy, rcond=None)
        out[o] = pd.Series(yy - X @ b + yy.mean(), index=dd["case"].values)
    return pd.DataFrame(out)


def spearman_boot(W, organs, nb=B):
    W = W[organs]
    rk = lambda A: pd.DataFrame(A).rank().values  # noqa: E731
    def corr(A):
        m = np.isfinite(A).all(1)
        return np.corrcoef(rk(A[m]), rowvar=False) if m.sum() > 5 else np.full((len(organs),) * 2, np.nan)
    A = W.values.astype(float)
    C = corr(A)
    bs = np.stack([corr(A[RNG.integers(0, len(A), len(A))]) for _ in range(nb)])
    return C, np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0), int(np.isfinite(A).all(1).sum()), bs


def main(huv, rep, figdir):
    rep, figdir = Path(rep), Path(figdir)
    rep.mkdir(parents=True, exist_ok=True); figdir.mkdir(parents=True, exist_ok=True)
    L = hs.build(huv)
    M1 = pd.read_csv(ROOT / "reports/e05/huvar/materials.csv")
    M1["cohort"] = M1.cohort.map({"COPD": "COPD", "LungLesions": "LungLesions", "LiverLesions": "LiverLesions"}).fillna(M1.cohort)
    P, cr, me, tc = hs.populations(L, M1)
    meta = pd.read_csv(Path(huv) / "ctrate_meta.csv")
    meta["case"] = meta.VolumeName.str.replace(".nii.gz", "", regex=False)
    meta["age"] = meta.PatientAge.astype(str).str.extract(r"(\d+)").astype(float)
    meta["log_ctdi"] = np.log(meta.CTDIvol.astype(float).clip(lower=0.1))
    # CT-RATE NC: one series per patient (soft preferred), organs wide
    nc = cr[cr.phase == "nc"]
    nc1 = hs.one_per_patient(nc)
    W = nc1.pivot_table(index="case", columns="organ", values="mean3", aggfunc="first")
    lv = nc1[nc1.organ == "lungs"].set_index("case").vol_ml.rename("lung_vol_l") / 1000
    kc = nc1.drop_duplicates("case").set_index("case")[["kernel_class", "dz", "dxy"]]
    D = W.join(lv).join(kc).reset_index().merge(meta[["case", "ManufacturerModelName", "log_ctdi", "ReconstructionDiameter", "age", "PatientSex"]], on="case", how="left")
    G = {"scanner model": [("ManufacturerModelName", "cat")], "kernel class": [("kernel_class", "cat")],
         "slice spacing": [("dz", "num")], "dose (log CTDIvol)": [("log_ctdi", "num")],
         "body size (recon diameter)": [("ReconstructionDiameter", "num")], "age": [("age", "num")], "sex": [("PatientSex", "cat")]}
    res = {"ctrate_nc": {}, "merlin_venous": {}}
    for o in CR_ORG:
        g = dict(G, **({"lung volume": [("lung_vol_l", "num")]} if o == "lungs" else {}))
        res["ctrate_nc"][o] = decompose(D, o, g)[0]
    # Merlin venous
    mv = me[me.phase == "venous"]
    WM = mv.pivot_table(index="case", columns="organ", values="mean3", aggfunc="first")
    vox = mv.drop_duplicates("case").set_index("case")[["dz", "dxy"]]
    DM = WM.join(vox).reset_index()
    GM = {"contrast timing (aorta, portal HU)": [("aorta", "num"), ("portal_vein", "num")], "voxel size": [("dz", "num"), ("dxy", "num")]}
    for o in ME_ORG:
        g = GM if o not in ("aorta",) else {"voxel size": GM["voxel size"]}
        res["merlin_venous"][o] = decompose(DM, o, g)[0]
    json.dump(res, open(rep / "confounders.json", "w"), indent=1)
    rows = [dict(population=p, organ=o, n=r["n"], raw_sd=r["raw_sd"], resid_sd=r["resid_sd"], r2=r["r2"], r2_lo=r["r2_ci"][0], r2_hi=r["r2_ci"][1],
                 **{f"pr2|{g}": v for g, v in r["partial_r2"].items()}) for p, d in res.items() for o, r in d.items()]
    pd.DataFrame(rows).to_csv(rep / "confounders.csv", index=False)

    # E08.3 correlations
    Gadj = {k: v for k, v in G.items()}
    Wadj = residualise(D, Gadj, CR_ORG)
    cor = {}
    cor["CT-RATE NC raw"] = spearman_boot(W.reindex(columns=CR_ORG), CR_ORG)
    cor["CT-RATE NC adjusted"] = spearman_boot(Wadj, CR_ORG)
    cor["Merlin venous raw"] = spearman_boot(WM.reindex(columns=ME_ORG), ME_ORG)
    WMadj = residualise(DM, {"voxel size": GM["voxel size"]}, ME_ORG)
    cor["Merlin venous adj. (voxel)"] = spearman_boot(WMadj, ME_ORG)
    # phantoms: material tables (truth, all train+val) and recon images
    def tab(coh, mats, col):
        g = M1[(M1.cohort == coh) & M1.name.isin(mats.keys())]
        return g.pivot_table(index="sid", columns="name", values=col, aggfunc="first").rename(columns=mats)
    chest_m = {"lung_parenchyma": "lungs", "aorta": "aorta", "muscle": "muscle", "body": "fat", "spine_trabecular": "vertebrae"}
    abd_m = {"liver": "liver", "spleen": "spleen", "kidney": "kidney", "aorta": "aorta", "muscle": "muscle", "body": "fat", "spine_trabecular": "vertebrae"}
    CH = ["lungs", "aorta", "muscle", "fat", "vertebrae"]
    cor["TrueCT COPD truth (tables)"] = spearman_boot(tab("COPD", chest_m, "hu64"), CH)
    cor["TrueCT Liver truth, iodine-free (tables)"] = spearman_boot(tab("LiverLesions", abd_m, "hu64_no_iodine"), ME_ORG)
    tcr = P["TC-chest recon"].pivot_table(index="case", columns="organ", values="mean3", aggfunc="first")
    cor["TrueCT COPD recon"] = spearman_boot(tcr.reindex(columns=CH), CH)
    out = []
    for k, (C, lo, hi, n, _) in cor.items():
        org = CR_ORG if k.startswith("CT-RATE") else ME_ORG if (k.startswith("Merlin") or "Liver" in k) else CH
        for i, a in enumerate(org):
            for j, b in enumerate(org):
                if i < j:
                    out.append(dict(population=k, a=a, b=b, n=n, rho=C[i, j], lo=lo[i, j], hi=hi[i, j]))
    CO = pd.DataFrame(out)
    CO.to_csv(rep / "correlations.csv", index=False)
    # difference clinical(adjusted) - phantom truth, on shared pairs (bootstrap CI from independent resamples)
    diff = []
    for clin, ph in (("CT-RATE NC adjusted", "TrueCT COPD truth (tables)"), ("Merlin venous adj. (voxel)", "TrueCT Liver truth, iodine-free (tables)")):
        oc = CR_ORG if clin.startswith("CT-RATE") else ME_ORG
        op = CH if "COPD" in ph else ME_ORG
        for i, a in enumerate(op):
            for j, b in enumerate(op):
                if i < j and a in oc and b in oc:
                    ic, jc = oc.index(a), oc.index(b)
                    d = cor[clin][4][:, ic, jc] - cor[ph][4][:, i, j]
                    diff.append(dict(clinical=clin, phantom=ph, a=a, b=b, rho_clin=cor[clin][0][ic, jc], rho_ph=cor[ph][0][i, j],
                                     diff=cor[clin][0][ic, jc] - cor[ph][0][i, j], lo=np.nanpercentile(d, 2.5), hi=np.nanpercentile(d, 97.5)))
    pd.DataFrame(diff).to_csv(rep / "correlation_diff.csv", index=False)
    # lung density vs volume
    lungs = dict(ctrate=np.polyfit(D.dropna(subset=["lungs", "lung_vol_l"]).lung_vol_l, D.dropna(subset=["lungs", "lung_vol_l"]).lungs, 1).tolist())
    figs(cor, res, figdir)
    json.dump(dict(lung_slope_hu_per_l=lungs), open(rep / "clinvar_derived.json", "w"), indent=1)
    return res, CO


def figs(cor, res, fd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8})
    keys = ["CT-RATE NC adjusted", "TrueCT COPD truth (tables)", "TrueCT COPD recon", "Merlin venous adj. (voxel)", "TrueCT Liver truth, iodine-free (tables)"]
    fig, ax = plt.subplots(1, len(keys), figsize=(18, 4.2), gridspec_kw=dict(wspace=0.45))
    for a, k in zip(ax, keys):
        C, lo, hi, n, _ = cor[k]
        org = CR_ORG if k.startswith("CT-RATE") else ME_ORG if (k.startswith("Merlin") or "Liver" in k) else ["lungs", "aorta", "muscle", "fat", "vertebrae"]
        sig = (lo > 0) | (hi < 0)
        im = a.imshow(np.where(np.eye(len(org), dtype=bool), np.nan, C), cmap="RdBu_r", vmin=-1, vmax=1)
        for i in range(len(org)):
            for j in range(len(org)):
                if i != j:
                    a.text(j, i, f"{C[i, j]:.2f}".replace("0.", ".").replace("-.", "−."), ha="center", va="center",
                           fontsize=6, color="black" if sig[i, j] else "#999999", fontweight="bold" if sig[i, j] else "normal")
        a.set_xticks(range(len(org)), org, rotation=60, ha="right"); a.set_yticks(range(len(org)), org)
        a.set_title(f"{k}\n(n={n})", fontsize=7.5)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Spearman ρ")
    fig.suptitle("F06 · Between-patient Spearman correlation of organ mean HU (bold: 95% bootstrap CI excludes 0; grey: not)", fontsize=9)
    fig.savefig(fd / "f06_correlations.png", dpi=200, bbox_inches="tight"); fig.savefig(fd / "f06_correlations.pdf", bbox_inches="tight")
    plt.close(fig)
    # confounder shares
    R = res["ctrate_nc"]
    groups = sorted({g for r in R.values() for g in r["partial_r2"]})
    fig, a = plt.subplots(figsize=(7.5, 3.2))
    orgs = list(R)
    bottom = np.zeros(len(orgs))
    cols = plt.get_cmap("tab10").colors
    for gi, g in enumerate(groups):
        v = np.array([max(R[o]["partial_r2"].get(g, 0), 0) for o in orgs])
        a.bar(orgs, v, bottom=bottom, color=cols[gi % 10], label=g, width=0.6); bottom += v
    a.plot(orgs, [R[o]["r2"] for o in orgs], "k_", ms=18, mew=2, label="total R² (joint)")
    a.set_ylabel("variance share (unique, drop-one R²)"); a.legend(fontsize=6.5, frameon=False, bbox_to_anchor=(1, 1))
    a.set_title("CT-RATE non-contrast: patient HU variance explained by measured technical/physiological factors", fontsize=8)
    a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(fd / "f05b_confounders.png", dpi=200); fig.savefig(fd / "f05b_confounders.pdf"); plt.close(fig)


if __name__ == "__main__":
    res, CO = main(*sys.argv[1:4])
    for p, d in res.items():
        for o, r in d.items():
            print(p, o, r["n"], "sd %.1f -> resid %.1f  R2 %.2f" % (r["raw_sd"], r["resid_sd"], r["r2"]),
                  {g: round(v, 3) for g, v in r["partial_r2"].items() if v > 0.01})
