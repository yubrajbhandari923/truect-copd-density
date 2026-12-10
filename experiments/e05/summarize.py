"""E05 parts 1+2 summary: tables (CSV/JSON) and figures from organ_eval + organ_dist outputs. Runs on the cluster
(CPU, light) because real-CT case names are replaced here by anonymous IDs from $W/private/realct_id_map.tsv.

Usage: python summarize.py <results/e05> <out_dir>
"""
import csv, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from organ_dist import D_EDGES, DICE_ORGANS, H_EDGES, TS_ORGANS  # noqa: E402
from organs import ORGAN_IDX  # noqa: E402
from truect.data import CLASSES, WORK  # noqa: E402

R, OUT = Path(sys.argv[1]), Path(sys.argv[2])
FIG = OUT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
MODELS = ["B3B4", "u3_s11", "u4f_s11", "u5_s11", "u5a_wide"]
LABEL = {"B3B4": "B3/B4 intensity LUT", "u3_s11": "2D U-Net", "u4f_s11": "2.5D U-Net", "u5_s11": "3D U-Net",
         "u5a_wide": "3D U-Net wide", "u5a_ref75k": "3D U-Net 75k"}
ORG = list(ORGAN_IDX)
q = lambda v, p: float(np.percentile(v, p))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)


# ---------------------------------------------------------------- part 1: organ-wise COPD validation
def part1():
    T = json.load(open(R / "organ_eval/organ_metrics.json"))
    sids = sorted(T["u5a_wide"])
    per, summ = [], []
    for m in MODELS:
        for s in sids:
            for o in ORG:
                r = T[m][s][o]
                per.append(dict(model=m, subject=s, organ=o, **{k: v for k, v in r.items() if not isinstance(v, dict)}))
        for o in ORG:
            row = dict(model=m, organ=o)
            for k in ("organ_dice", "material_recall_in_organ", "mae", "bias", "rel_bias", "mae_pure", "mae_boundary",
                      "boundary_fraction", "true_mean", "pred_mean"):
                v = [T[m][s][o][k] for s in sids]
                row.update({f"{k}_median": np.median(v), f"{k}_q25": q(v, 25), f"{k}_q75": q(v, 75),
                            f"{k}_min": min(v), f"{k}_max": max(v)})
            row["bias_n_positive"] = sum(T[m][s][o]["bias"] > 0 for s in sids)
            summ.append(row)
    write_csv(OUT / "organ_per_subject.csv", per)
    write_csv(OUT / "organ_summary.csv", summ)
    S = {(r["model"], r["organ"]): r for r in summ}
    mats = {m: T["u5a_wide"][sids[0]]["_materials"][m]["organs"] for m in T["u5a_wide"][sids[0]]["_materials"]}
    mat_dice = {m: {k: float(np.median([T[m][s]["_materials"][k]["dice"] for s in sids])) for k in mats} for m in MODELS}
    confused = {o: {c: float(np.median([T["u5a_wide"][s][o]["confused_with"].get(c, 0) for s in sids]))
                    for c in {c for s in sids for c in T["u5a_wide"][s][o]["confused_with"]}} for o in ORG}
    # subject-specific density recovery: across 10 subjects, pred mean (pure voxels) vs true mean, per organ
    recov = {}
    for m in MODELS:
        recov[m] = {}
        for o in ORG:
            x = np.array([T[m][s][o]["true_mean_pure"] for s in sids]); y = np.array([T[m][s][o]["pred_mean_pure"] for s in sids])
            if x.std() > 0:
                recov[m][o] = dict(slope=float(np.polyfit(x, y, 1)[0]), r=float(np.corrcoef(x, y)[0, 1]),
                                   true_cv=float(x.std() / x.mean()), true_range=[float(x.min()), float(x.max())])
    # cross-organ explanation: MAE vs boundary fraction (u5a_wide, medians)
    bf = np.array([S["u5a_wide", o]["boundary_fraction_median"] for o in ORG])
    mae = np.array([S["u5a_wide", o]["mae_median"] for o in ORG])
    expl = dict(spearman_mae_vs_boundary_fraction=float(np.corrcoef(np.argsort(np.argsort(bf)), np.argsort(np.argsort(mae)))[0, 1]))
    json.dump(dict(subjects=sids, material_composition_by_class=mats, material_dice_median=mat_dice,
                   u5a_wide_confused_with_median=confused, density_recovery_across_subjects=recov, explanation=expl),
              open(OUT / "organ_extra.json", "w"), indent=1)

    # figure: heatmaps organ x model (Dice, MAE, signed bias)
    fig, ax = plt.subplots(1, 3, figsize=(13, 5.2))
    for a, (k, cm, ttl, fmt) in zip(ax, [("organ_dice", "viridis", "organ Dice", "{:.2f}"),
                                         ("mae", "magma_r", "density MAE (g/cm³)", "{:.3f}"),
                                         ("bias", "RdBu_r", "signed bias pred−true (g/cm³)", "{:+.3f}")]):
        M = np.array([[S[m, o][f"{k}_median"] for m in MODELS] for o in ORG])
        kw = dict(vmin=-np.abs(M).max(), vmax=np.abs(M).max()) if k == "bias" else {}
        a.imshow(M, cmap=cm, aspect="auto", **kw)
        for i in range(len(ORG)):
            for j in range(len(MODELS)):
                a.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=7,
                       color="w" if (k != "bias" and ((M[i, j] < M.mean()) == (k == "organ_dice"))) else "k")
        a.set_xticks(range(len(MODELS)), [LABEL[m] for m in MODELS], rotation=35, ha="right")
        a.set_yticks(range(len(ORG)), ORG if a is ax[0] else [""] * len(ORG)); a.set_title(ttl)
    fig.suptitle("Organ-wise performance, median over 10 COPD validation subjects"); fig.tight_layout()
    fig.savefig(FIG / "organ_heatmap.png", dpi=150); plt.close(fig)

    # figure: subject-level spread for u5a_wide and the 2D model
    fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    for a, k, ttl in zip(ax, ["organ_dice", "mae", "bias"], ["organ Dice", "density MAE (g/cm³)", "signed bias (g/cm³)"]):
        for j, (m, c) in enumerate([("B3B4", "#999999"), ("u3_s11", "#E69F00"), ("u5a_wide", "#0072B2")]):
            for i, o in enumerate(ORG):
                v = [T[m][s][o][k] for s in sids]
                a.scatter(np.full(len(v), i + (j - 1) * 0.25), v, s=9, color=c, alpha=.8, label=LABEL[m] if i == 0 else None)
        if k == "bias":
            a.axhline(0, color="k", lw=.6)
        if k == "mae":
            a.set_yscale("log")
        a.set_ylabel(ttl)
    ax[0].legend(frameon=False, ncol=3, loc="lower left")
    ax[-1].set_xticks(range(len(ORG)), ORG, rotation=35, ha="right")
    fig.suptitle("Per-subject organ metrics (each dot = one validation subject)"); fig.tight_layout()
    fig.savefig(FIG / "organ_subjects.png", dpi=150); plt.close(fig)

    # figure: explanation (MAE vs boundary fraction; pure vs boundary MAE; organ Dice vs material recall)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
    for m, c in [("B3B4", "#999999"), ("u3_s11", "#E69F00"), ("u5a_wide", "#0072B2")]:
        x = [S[m, o]["boundary_fraction_median"] for o in ORG]; y = [S[m, o]["mae_median"] for o in ORG]
        ax[0].scatter(x, y, color=c, label=LABEL[m], s=18)
        if m == "u5a_wide":
            for o, xx, yy in zip(ORG, x, y):
                ax[0].annotate(o, (xx, yy), fontsize=6, xytext=(2, 2), textcoords="offset points")
    ax[0].set(xlabel="fraction of organ voxels that are mixed (boundary)", ylabel="density MAE (g/cm³)", yscale="log")
    ax[0].legend(frameon=False, fontsize=7)
    x = np.arange(len(ORG))
    ax[1].bar(x - .2, [S["u5a_wide", o]["mae_pure_median"] for o in ORG], .4, label="pure voxels", color="#0072B2")
    ax[1].bar(x + .2, [S["u5a_wide", o]["mae_boundary_median"] for o in ORG], .4, label="boundary voxels", color="#D55E00")
    ax[1].set_xticks(x, ORG, rotation=60, ha="right", fontsize=7); ax[1].set_ylabel("MAE (g/cm³), 3D wide"); ax[1].legend(frameon=False)
    for m, c in [("B3B4", "#999999"), ("u5a_wide", "#0072B2")]:
        xx = [S[m, o]["material_recall_in_organ_median"] for o in ORG]; yy = [S[m, o]["organ_dice_median"] for o in ORG]
        ax[2].scatter(xx, yy, color=c, s=18, label=LABEL[m])
        for o, a_, b_ in zip(ORG, xx, yy):
            if m == "B3B4" or b_ < .9:
                ax[2].annotate(o, (a_, b_), fontsize=6, xytext=(2, 2), textcoords="offset points")
    ax[2].plot([0, 1], [0, 1], "k:", lw=.6)
    ax[2].set(xlabel="material correct inside true organ", ylabel="organ Dice"); ax[2].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "organ_explain.png", dpi=150); plt.close(fig)

    # figure: subject-specific density recovery (pure voxels), u5a_wide
    show = ["lungs", "emphysema", "soft_tissue_muscle", "body_fat", "spine", "aorta"]
    fig, ax = plt.subplots(1, len(show), figsize=(15, 2.9))
    for a, o in zip(ax, show):
        for m, c in [("B3B4", "#999999"), ("u5a_wide", "#0072B2")]:
            x = [T[m][s][o]["true_mean_pure"] for s in sids]; y = [T[m][s][o]["pred_mean_pure"] for s in sids]
            a.scatter(x, y, s=12, color=c, label=LABEL[m])
        lo, hi = a.get_xlim(); lo, hi = min(lo, a.get_ylim()[0]), max(hi, a.get_ylim()[1])
        a.plot([lo, hi], [lo, hi], "k:", lw=.6); a.set_title(o, fontsize=8); a.set_xlabel("true mean (g/cm³)", fontsize=7)
    ax[0].set_ylabel("predicted mean"); ax[0].legend(frameon=False, fontsize=6)
    fig.tight_layout(); fig.savefig(FIG / "organ_recovery.png", dpi=150); plt.close(fig)

    # figure: pooled density histograms truth vs prediction per organ (u5a_wide and B3B4), from accumulators
    hist = {m: {} for m in ("B3B4", "u5a_wide")}
    for m in hist:
        for s in sids:
            a = np.load(R / "organ_eval/acc" / f"{m}__{s}.npz")
            for o, idx in ORGAN_IDX.items():
                ht, hp = a["h_true"][idx].sum(0), a["h_pred"][idx].sum(0)
                hist[m][o] = (hist[m].get(o, (0, 0))[0] + ht, hist[m].get(o, (0, 0))[1] + hp)
    edges = np.linspace(0, 3, 301)
    fig, ax = plt.subplots(3, 5, figsize=(16, 8)); ax = ax.ravel()
    for a, o in zip(ax, ORG):
        ht = hist["u5a_wide"][o][0]
        nz = np.flatnonzero(hist["u5a_wide"][o][0] + hist["u5a_wide"][o][1] + hist["B3B4"][o][1] > ht.sum() * 2e-4)
        sl = slice(max(nz.min() - 2, 0), nz.max() + 3)
        c = (edges[:-1] + edges[1:])[sl] / 2
        a.fill_between(c, ht[sl] / ht.sum(), step="mid", color="k", alpha=.25, label="phantom truth")
        a.step(c, hist["u5a_wide"][o][1][sl] / ht.sum(), where="mid", color="#0072B2", label="3D wide")
        a.step(c, hist["B3B4"][o][1][sl] / ht.sum(), where="mid", color="#999999", label="B3 LUT")
        a.set_title(o, fontsize=8); a.set_yticks([])
    ax[0].legend(frameon=False, fontsize=6)
    for a in ax[len(ORG):]:
        a.axis("off")
    fig.supxlabel("density (g/cm³), all voxels of the true organ, 10 validation subjects pooled"); fig.tight_layout()
    fig.savefig(FIG / "organ_hist_val.png", dpi=140); plt.close(fig)
    return T, S


# ---------------------------------------------------------------- part 2: organ distributions, synthetic vs real
def load_hist(d):
    out = {}
    for f in sorted((d / "hist").glob("*.npz")):
        a = np.load(f)
        H = {}
        for k in a.files:
            key, fld = k.rsplit("|", 1)
            H.setdefault(key, {})[fld] = a[k]
        out[f.stem] = H
    return out


def stats(H, edges):
    h = H["h"]
    if H["n"] == 0:
        return None
    c = np.cumsum(h) / h.sum(); mid = (edges[:-1] + edges[1:]) / 2
    mean = float(H["s"] / H["n"]); sd = float(np.sqrt(max(H["ss"] / H["n"] - mean ** 2, 0)))
    return dict(n=int(H["n"]), mean=mean, sd=sd, **{f"p{p}": float(mid[np.searchsorted(c, p / 100)]) for p in (1, 5, 25, 50, 75, 95, 99)})


def pool(Hs, key):
    Hs = [h[key] for h in Hs if key in h]
    return dict(h=sum(h["h"] for h in Hs), n=sum(int(h["n"]) for h in Hs), s=sum(float(h["s"]) for h in Hs),
                ss=sum(float(h["ss"]) for h in Hs)) if Hs else None


def part2():
    anon = dict(l.rstrip("\n").split("\t")[::-1] for l in open(WORK / "private/realct_id_map.tsv") if not l.startswith("anon"))
    copd = load_hist(R / "dist/copd"); real = load_hist(R / "dist/real")
    cc = {f.stem: json.load(open(f)) for f in (R / "dist/copd/cases").glob("*.json")}
    rc = {anon[f.stem]: json.load(open(f)) for f in (R / "dist/real/cases").glob("*.json")}
    real = {anon[k]: v for k, v in real.items()}
    train = [k for k in copd if cc[k]["split"] == "train"]; val = [k for k in copd if cc[k]["split"] == "val"]
    rmodels = ["u5a_wide", "u5_s11", "u3_s11"]
    ts = list(TS_ORGANS)
    rows, percase = [], []
    for o in ts:
        ref = pool([copd[k] for k in train], f"{o}|gt")
        rs = stats(ref, D_EDGES) if ref else None
        tcase = [stats(copd[k][f"{o}|gt"], D_EDGES)["mean"] for k in train if f"{o}|gt" in copd[k]]
        rows.append(dict(organ=o, source="train phantom GT (46)", quantity="density", **(rs or {}),
                         case_mean_p5=q(tcase, 5) if tcase else None, case_mean_p95=q(tcase, 95) if tcase else None))
        for src, cases, key, qty, ed in [("train CT (46)", [copd[k] for k in train], f"{o}|hu", "HU", H_EDGES),
                                         ("real CT (54)", list(real.values()), f"{o}|hu", "HU", H_EDGES)] + \
                [(f"val pred {m} (10)", [copd[k] for k in val], f"{o}|{m}", "density", D_EDGES) for m in ("B3B4", "u3_s11", "u5a_wide")] + \
                [("val phantom GT (10)", [copd[k] for k in val], f"{o}|gt", "density", D_EDGES)] + \
                [(f"real pred {m} (54)", list(real.values()), f"{o}|{m}", "density", D_EDGES) for m in rmodels]:
            p = pool(cases, key)
            if p and p["n"]:
                cm = [stats(c[key], ed)["mean"] for c in cases if key in c and c[key]["n"]]
                rows.append(dict(organ=o, source=src, quantity=qty, **stats(p, ed), case_mean_p5=q(cm, 5), case_mean_p95=q(cm, 95),
                                 n_cases=len(cm),
                                 frac_cases_outside_train_case_range=(float(np.mean([(x < min(tcase)) | (x > max(tcase)) for x in cm]))
                                                                      if qty == "density" and tcase else None)))
    write_csv(OUT / "dist_summary.csv", rows)
    for case, H in real.items():
        r = dict(case=case, laa950=rc[case]["laa950"])
        for o in ts:
            if f"{o}|hu" in H:
                r[f"{o}_hu_mean"] = stats(H[f"{o}|hu"], H_EDGES)["mean"]
                r[f"{o}_rho_mean_u5a_wide"] = stats(H[f"{o}|u5a_wide"], D_EDGES)["mean"]
                r[f"{o}_rho_sd_u5a_wide"] = stats(H[f"{o}|u5a_wide"], D_EDGES)["sd"]
            for m in ("u5a_wide", "u3_s11"):
                r[f"{o}_dice_{m}"] = rc[case]["dice"].get(o, {}).get(f"{m}_vs_ts")
        percase.append(r)
    write_csv(OUT / "realct_organ_per_case.csv", sorted(percase, key=lambda r: r["case"]))
    # Dice table: synthetic (TS vs phantom truth, model vs phantom, model vs TS) and real (model vs TS)
    dice = {}
    for o in ts:
        if o not in DICE_ORGANS:
            continue
        d = {}
        d["synthetic_ts_vs_phantom(56)"] = [cc[k]["dice"][o]["ts_vs_phantom"] for k in cc if o in cc[k]["dice"]]
        for m in ("B3B4", "u3_s11", "u5a_wide"):
            d[f"synthetic_{m}_vs_phantom(10)"] = [cc[k]["dice"][o][f"{m}_vs_phantom"] for k in val]
            d[f"synthetic_{m}_vs_ts(10)"] = [cc[k]["dice"][o][f"{m}_vs_ts"] for k in val]
        for m in ("u3_s11", "u5_s11", "u5a_wide"):
            d[f"real_{m}_vs_ts(54)"] = [rc[k]["dice"][o][f"{m}_vs_ts"] for k in rc if o in rc[k]["dice"]]
        dice[o] = {k: dict(median=float(np.median([x for x in v if x is not None])), q25=q([x for x in v if x is not None], 25),
                           q75=q([x for x in v if x is not None], 75), n=len(v)) for k, v in d.items() if v}
    # what the phantom calls TS organs (definition check) and what the model calls them on real CT
    defn = {o: {c: float(np.median([cc[k]["organs"][o].get("phantom_classes", {}).get(c, 0) for k in train]))
                for c in {c for k in train for c in cc[k]["organs"][o].get("phantom_classes", {})}} for o in ts}
    realcls = {o: {c: float(np.median([rc[k]["organs"][o].get("u5a_wide_classes", {}).get(c, 0) for k in rc]))
                   for c in {c for k in rc for c in rc[k]["organs"][o].get("u5a_wide_classes", {})}} for o in ts}
    json.dump(dict(dice=dice, ts_organ_phantom_classes_train_median=defn, ts_organ_u5a_wide_classes_real_median=realcls),
              open(OUT / "dist_extra.json", "w"), indent=1)

    # figure: distributions per TS organ: train GT, val pred, real pred (u5a_wide)
    show = ["lungs", "trachea", "aorta", "heart", "liver", "autochthon", "esophagus", "spine", "ribs", "sternum", "scapula"]
    mid = (D_EDGES[:-1] + D_EDGES[1:]) / 2
    fig, ax = plt.subplots(3, 4, figsize=(16, 9)); ax = ax.ravel()
    for a, o in zip(ax, show):
        curves = [("train phantom GT", pool([copd[k] for k in train], f"{o}|gt"), "k", "-"),
                  ("VAL pred 3D wide", pool([copd[k] for k in val], f"{o}|u5a_wide"), "#009E73", "--"),
                  ("real pred 3D wide", pool(list(real.values()), f"{o}|u5a_wide"), "#D55E00", "-"),
                  ("real pred 2D", pool(list(real.values()), f"{o}|u3_s11"), "#E69F00", ":")]
        hs = [c for c in curves if c[1] and c[1]["n"]]
        tot = np.sum([c[1]["h"] for c in hs], 0)
        nz = np.flatnonzero(tot > tot.sum() * 5e-4)
        sl = slice(max(nz.min() - 3, 0), nz.max() + 4)
        for name, h, col, ls in hs:
            a.plot(mid[sl], h["h"][sl] / h["h"].sum(), color=col, ls=ls, label=name, lw=1.2)
        a.set_title(f"TotalSeg {o}", fontsize=9); a.set_yticks([])
    ax[0].legend(frameon=False, fontsize=7)
    ax[-1].axis("off")
    fig.supxlabel("density (g/cm³) in eroded TotalSegmentator organ cores"); fig.tight_layout()
    fig.savefig(FIG / "dist_density_ts_organs.png", dpi=140); plt.close(fig)

    # figure: HU distributions train CT vs real CT
    hm = (H_EDGES[:-1] + H_EDGES[1:]) / 2
    fig, ax = plt.subplots(3, 4, figsize=(16, 9)); ax = ax.ravel()
    for a, o in zip(ax, show):
        for name, h, col in [("TrueCT train CT", pool([copd[k] for k in train], f"{o}|hu"), "k"),
                             ("real CT", pool(list(real.values()), f"{o}|hu"), "#D55E00")]:
            if h and h["n"]:
                nz = np.flatnonzero(h["h"] > h["h"].sum() * 5e-4); sl = slice(max(nz.min() - 3, 0), nz.max() + 4)
                a.plot(hm[sl], h["h"][sl] / h["h"].sum(), color=col, label=name, lw=1.2)
        a.set_title(f"TotalSeg {o}", fontsize=9); a.set_yticks([])
    ax[0].legend(frameon=False, fontsize=7); ax[-1].axis("off")
    fig.supxlabel("CT value (HU) in eroded organ cores"); fig.tight_layout()
    fig.savefig(FIG / "dist_hu_ts_organs.png", dpi=140); plt.close(fig)

    # figure: real-CT covariates: contrast (aorta HU) vs predicted aorta/heart density; LAA-950 vs lung density
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for a, o in zip(ax[:2], ("aorta", "heart")):
        x = [r.get(f"{o}_hu_mean") for r in percase]; y = [r.get(f"{o}_rho_mean_u5a_wide") for r in percase]
        ok = [i for i in range(len(x)) if x[i] is not None]
        a.scatter([x[i] for i in ok], [y[i] for i in ok], s=12, color="#D55E00", label="real CT")
        tx = [stats(copd[k][f"{o}|hu"], H_EDGES)["mean"] for k in val if f"{o}|hu" in copd[k]]
        ty = [stats(copd[k][f"{o}|u5a_wide"], D_EDGES)["mean"] for k in val if f"{o}|hu" in copd[k]]
        tg = [stats(copd[k][f"{o}|gt"], D_EDGES)["mean"] for k in val if f"{o}|hu" in copd[k]]
        a.scatter(tx, ty, s=12, color="#009E73", label="TrueCT VAL pred"); a.scatter(tx, tg, s=12, color="k", marker="x", label="TrueCT VAL truth")
        a.set(xlabel=f"mean CT in {o} core (HU)", ylabel="mean predicted density (g/cm³)"); a.legend(frameon=False, fontsize=7)
    x = [r["laa950"] * 100 for r in percase if r.get("lungs_rho_mean_u5a_wide")]
    y = [r["lungs_rho_mean_u5a_wide"] for r in percase if r.get("lungs_rho_mean_u5a_wide")]
    hx = [r["lungs_hu_mean"] for r in percase if r.get("lungs_rho_mean_u5a_wide")]
    sc = ax[2].scatter(hx, y, c=x, s=14, cmap="viridis"); plt.colorbar(sc, ax=ax[2], label="LAA-950 (%)")
    tx = [stats(copd[k]["lungs|hu"], H_EDGES)["mean"] for k in val]; ty = [stats(copd[k]["lungs|u5a_wide"], D_EDGES)["mean"] for k in val]
    tg = [stats(copd[k]["lungs|gt"], D_EDGES)["mean"] for k in val]
    ax[2].scatter(tx, ty, s=12, color="#009E73"); ax[2].scatter(tx, tg, s=12, color="k", marker="x")
    hh = np.linspace(-950, -600, 10); ax[2].plot(hh, 1 + hh / 1000, "k:", lw=.6, label="1+HU/1000")
    ax[2].set(xlabel="mean lung CT (HU)", ylabel="mean predicted lung density"); ax[2].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "realct_covariates.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    part1()
    part2()
    print("summary written to", OUT)
