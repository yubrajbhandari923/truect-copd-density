"""F15: clinical transfer of u5a_wide (M-COPD), M-CHEST and M-ALL on the same 60 public external CTs (CT-RATE 15
emphysema / 15 control, matched pairs; Merlin 15 steatosis / 15 control). No clinical density truth exists: these are
sensitivity and plausibility checks, always shown next to the raw HU measurement of the same TotalSegmentator mask.

Inputs: reports/e05/phase2/external_measures.csv (u5a_wide, Phase II) and <clin>/<cohort>/measure_<model>/*.json
(clin.py measure; same masks, same erosion). Phantom range: reports/e07/truth_subject.csv (TRAIN subjects, whole mask).
  python clin_summary.py <clin_dir[,clin_dir...]> <out_dir> <fig_dir>
Outputs: clin_case.csv (per case x model), clin_effects.csv (effects with 95% bootstrap CI), f15_clinical.{png,pdf}.
"""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import COLOR, LABEL  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RNG = np.random.default_rng(20270101)
B = 4000
LIVER, SPLEEN = 20, 24  # CLASSES_EXT indices
MODELS = ["m_copd", "m_chest", "m_all", "m_mix46", "m_all_long"]


def load(clin):
    u = pd.read_csv(REPO / "reports/e05/phase2/external_measures.csv")
    grp = u.drop_duplicates("case").set_index("case")[["group", "pair", "kernel"]]
    rows = []
    for _, r in u.iterrows():
        rows.append(dict(model="m_copd", cohort=r.cohort, case=r.case, organ=r.organ, hu=r.hu_mean, rho=r.rho_mean,
                         laa950=r.laa950, pred_emph=r.pred_emph_class, pred_low=r.pred_low))
    for m in MODELS[1:]:
        for f in sorted(f for c in str(clin).split(",") for f in Path(c).glob(f"*/measure_{m}/*.json")):
            j = json.load(open(f))
            for org in ("lungs", "liver", "spleen", "aorta", "muscle", "vertebrae"):
                if org not in j:
                    continue
                o = j[org]
                h = o.get("pred_class_hist")
                rows.append(dict(model=m, cohort=j["cohort"], case=j["case"], organ=org, hu=o["hu_mean"], rho=o["rho_mean"],
                                 laa950=o.get("laa950"), pred_emph=o.get("pred_emph_class"), pred_low=o.get("pred_low"),
                                 own_class=(h[LIVER if org == "liver" else SPLEEN] / sum(h)) if h else np.nan))
    D = pd.DataFrame(rows).join(grp, on="case")
    return D


def boot(f, *arrs):
    n = len(arrs[0])
    v = np.array([f(*[a[j] for a in arrs]) for j in (RNG.integers(0, n, n) for _ in range(B))])
    return np.percentile(v, [2.5, 97.5])


def diff2(a, b):
    """Unpaired difference of means a - b with independent bootstrap of the two groups."""
    v = [a[RNG.integers(0, len(a), len(a))].mean() - b[RNG.integers(0, len(b), len(b))].mean() for _ in range(B)]
    return a.mean() - b.mean(), *np.percentile(v, [2.5, 97.5])


def hedges(a, b):
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / s * (1 - 3 / (4 * (len(a) + len(b)) - 9))


def effects(D, T):
    MODELS = [m for m in globals()["MODELS"] if (D.model == m).any()]
    E = []
    add = lambda **k: E.append(k)
    for m in MODELS:
        # CT-RATE lungs: matched pairs (emphysema - control) of the same pair id
        L = D[(D.model == m) & (D.cohort == "ctrate") & (D.organ == "lungs")]
        P = L.pivot_table(index="pair", columns="group", values=["rho", "hu", "pred_emph", "laa950"])
        for q, lab in (("rho", "lung density, pred (g/cm3)"), ("hu", "lung HU")):
            d = (P[q]["emphysema"] - P[q]["control"]).values
            add(model=m, cohort="ctrate", quantity=f"paired emph-control: {lab}", est=d.mean(), lo=boot(np.mean, d)[0], hi=boot(np.mean, d)[1], n=len(d))
        x, y = 1 + L.hu.values / 1000, L.rho.values  # individual level: does predicted lung density follow the CT?
        sl = lambda a_, b_: np.polyfit(a_, b_, 1)[0]
        r_ = lambda a_, b_: np.corrcoef(a_, b_)[0, 1]
        add(model=m, cohort="ctrate", quantity="lungs, 30 cases: r(pred density, 1+HU/1000)", est=r_(x, y), lo=boot(r_, x, y)[0], hi=boot(r_, x, y)[1], n=len(x))
        add(model=m, cohort="ctrate", quantity="lungs, 30 cases: slope(pred density on 1+HU/1000)", est=sl(x, y), lo=boot(sl, x, y)[0], hi=boot(sl, x, y)[1], n=len(x))
        d = (P["laa950"]["emphysema"] - P["laa950"]["control"]).values * 100
        add(model=m, cohort="ctrate", quantity="paired emph-control: LAA-950 of raw CT (pp)", est=d.mean(), lo=boot(np.mean, d)[0], hi=boot(np.mean, d)[1], n=len(d))
        LM = D[(D.model == m) & (D.cohort == "merlin") & (D.organ == "lungs")]
        x = LM.pred_emph.values
        add(model=m, cohort="merlin", quantity="emphysema-class fraction of lung bases, all 30", est=x.mean(), lo=boot(np.mean, x)[0], hi=boot(np.mean, x)[1], n=len(x))
        for g in ("control", "emphysema"):
            x = L[L.group == g].pred_emph.values
            add(model=m, cohort="ctrate", quantity=f"emphysema-class fraction of lung, {g}", est=x.mean(), lo=boot(np.mean, x)[0], hi=boot(np.mean, x)[1], n=len(x))
        x = L.laa950.values; y = L.pred_emph.values
        add(model=m, cohort="ctrate", quantity="r(pred emphysema fraction, LAA-950), all 30", est=np.corrcoef(x, y)[0, 1], lo=boot(lambda a, b: np.corrcoef(a, b)[0, 1], x, y)[0], hi=boot(lambda a, b: np.corrcoef(a, b)[0, 1], x, y)[1], n=len(x))
        # Merlin liver: unpaired steatosis - control, liver and liver - spleen, raw and contrast-adjusted (aorta HU)
        M = D[(D.model == m) & (D.cohort == "merlin")].pivot_table(index=["case", "group"], columns="organ", values=["rho", "hu", "own_class"]).reset_index()
        st, ct = M.group == "steatosis", M.group == "control"
        for q, lab, sc in (("rho", "pred", 1.0), ("hu", "HU", 1.0)):
            liv = M[(q, "liver")].values; ls = liv - M[(q, "spleen")].values
            if q == "rho":
                lh = M[("hu", "liver")].values
                def frac(idx):
                    a_, b_ = idx[st.values[idx]], idx[ct.values[idx]]
                    return (liv[a_].mean() - liv[b_].mean()) / ((lh[a_].mean() - lh[b_].mean()) * 0.00105)
                allj = np.arange(len(M))
                bs = [frac(RNG.integers(0, len(M), len(M))) for _ in range(B)]
                add(model=m, cohort="merlin", quantity="steatosis: pred liver effect / HU-implied effect (0.00105 g/cm3 per HU)", est=frac(allj), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), n=len(M))
            for v, nm in ((liv, "liver"), (ls, "liver - spleen")):
                e, lo, hi = diff2(v[st], v[ct])
                add(model=m, cohort="merlin", quantity=f"steatosis-control: {nm} {lab}", est=e, lo=lo, hi=hi, n=int(st.sum() + ct.sum()), g=hedges(v[st], v[ct]))
            # contrast adjustment: OLS liver ~ group + aorta HU (aorta HU indexes iodine enhancement)
            X = np.c_[np.ones(len(M)), st.values.astype(float), M[("hu", "aorta")].values]
            ok = np.isfinite(X).all(1) & np.isfinite(liv)
            f = lambda j: np.linalg.lstsq(X[ok][j], liv[ok][j], rcond=None)[0][1]
            j0 = np.arange(ok.sum())
            bs = [f(RNG.integers(0, ok.sum(), ok.sum())) for _ in range(B)]
            add(model=m, cohort="merlin", quantity=f"steatosis effect on liver {lab}, adjusted for aorta HU", est=f(j0), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), n=int(ok.sum()))
        if m != "m_copd":
            for g, sel in (("steatosis", st), ("control", ct)):
                x = M[("own_class", "liver")].values[sel]
                add(model=m, cohort="merlin", quantity=f"TotalSeg liver voxels classed as liver, {g}", est=np.nanmean(x), lo=boot(np.nanmean, x)[0], hi=boot(np.nanmean, x)[1], n=len(x))
        # phantom-range check: fraction of cases whose organ mean density lies outside the TRAIN phantom range
        for org, tis in (("lungs", "lungs"), ("liver", "liver")):
            tr = T[(T.split == "train") & (T.region == "whole") & (T.tissue == tis)].truth
            if tr.empty:
                continue
            v = D[(D.model == m) & (D.organ == org)].rho.values
            add(model=m, cohort="both", quantity=f"{org}: cases outside phantom TRAIN range [{tr.min():.3f}, {tr.max():.3f}]", est=np.mean((v < tr.min()) | (v > tr.max())), lo=np.nan, hi=np.nan, n=len(v))
    for m in MODELS[1:]:
        for coh, sel in (("ctrate", "control"), ("merlin", None)):
            q = lambda mm: D[(D.model == mm) & (D.cohort == coh) & (D.organ == "lungs") & ((D.group == sel) if sel else True)].set_index("case").pred_emph
            a_, b_ = q(m), q("m_copd")
            d = (a_ - b_.reindex(a_.index)).values
            add(model=m, cohort=coh, quantity=f"emphysema-class fraction minus u5a_wide, {'CT-RATE controls' if sel else 'Merlin lung bases'}", est=d.mean(), lo=boot(np.mean, d)[0], hi=boot(np.mean, d)[1], n=len(d))
    return pd.DataFrame(E)


def figure(D, E, fd):
    models = [m for m in MODELS if (D.model == m).any()]
    fig, ax = plt.subplots(2, len(models), figsize=(4 * len(models), 7.2), squeeze=False)
    # row 1: CT-RATE lung mean pred density vs HU-implied density 1 + HU/1000, per model
    for j, m in enumerate(models):
        a = ax[0, j]
        L = D[(D.model == m) & (D.cohort == "ctrate") & (D.organ == "lungs")]
        for g, mk in (("control", "o"), ("emphysema", "^")):
            s = L[L.group == g]
            a.scatter(1 + s.hu / 1000, s.rho, marker=mk, s=28, facecolor=COLOR[m] if g == "emphysema" else "none", edgecolor=COLOR[m], lw=1.2, label=g)
        lim = [0.10, 0.32]
        a.plot(lim, lim, color="#888", lw=0.8, ls="--", label="identity")
        a.set(xlim=lim, ylim=lim, xlabel="1 + HU/1000 (lungs, raw CT)", ylabel="predicted density (g/cm$^3$)" if j == 0 else "", title=f"CT-RATE lungs: {LABEL[m]}")
        a.legend(fontsize=7, frameon=False, loc="upper left")
    # row 2: Merlin liver - spleen, pred vs HU, per model
    for j, m in enumerate(models):
        a = ax[1, j]
        M = D[(D.model == m) & (D.cohort == "merlin")].pivot_table(index=["case", "group"], columns="organ", values=["rho", "hu"]).reset_index()
        for g, mk in (("control", "o"), ("steatosis", "^")):
            s = M[M.group == g]
            a.scatter(s[("hu", "liver")] - s[("hu", "spleen")], s[("rho", "liver")] - s[("rho", "spleen")], marker=mk, s=28,
                      facecolor=COLOR[m] if g == "steatosis" else "none", edgecolor=COLOR[m], lw=1.2, label=g)
        a.axhline(0, color="#888", lw=0.6); a.axvline(0, color="#888", lw=0.6)
        a.set(xlabel="liver - spleen HU (raw CT)", ylabel="liver - spleen predicted density (g/cm$^3$)" if j == 0 else "", title=f"Merlin liver: {LABEL[m]}")
        a.legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle("Clinical CT (no density truth): model output vs raw HU on the same masks, n = 30 + 30 cases", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fd / f"f15_clinical.{ext}", dpi=200)
    plt.close(fig)


def main(clin, out, fd):
    out, fd = Path(out), Path(fd)
    out.mkdir(parents=True, exist_ok=True); fd.mkdir(parents=True, exist_ok=True)
    D = load(clin)
    D = D[D.model.isin([m for m in MODELS if (D.model == m).any()])]
    n = D.groupby("model").case.nunique()
    assert (n == 60).all(), n  # same 60 cases for every model
    T = pd.read_csv(REPO / "reports/e07/truth_subject.csv")
    E = effects(D, T)
    # CT-RATE lungs by reconstruction kernel: residual of predicted density vs the HU-implied density 1 + HU/1000
    cs = pd.read_csv(REPO / "reports/e05/phase2/external_ctrate_cases.csv").set_index("case")
    L = D[(D.cohort == "ctrate") & (D.organ == "lungs")].copy()
    L["kernel_id"] = [cs.kernel[c].split("'")[1] if "'" in cs.kernel[c] else cs.kernel[c] for c in L.case]
    L["resid"] = L.rho - (1 + L.hu / 1000)
    K = L.groupby(["model", "kernel_id"]).agg(n=("case", "size"), resid_mean=("resid", "mean"), resid_sd=("resid", "std"),
                                               pred_emph=("pred_emph", "mean"), laa950=("laa950", "mean")).reset_index()
    K.to_csv(out / "clin_kernel.csv", index=False)
    print(K.round(3).to_string())
    D.to_csv(out / "clin_case.csv", index=False)
    E.to_csv(out / "clin_effects.csv", index=False)
    figure(D, E, fd)
    print(E.round(4).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:4])
