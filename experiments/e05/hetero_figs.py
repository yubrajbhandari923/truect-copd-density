"""Summaries, figures and report tables for experiments/e05/hetero.py (runs locally on the copied per-subject JSON).

usage: python hetero_figs.py <data dir: train/*.json val/*.json val/*_slice.npz> <fig dir> <md dir> <summary.json>
       python hetero_figs.py test
Subject is the unit: every statistic below is over the 10 COPD VAL subjects (CIs: 10,000 bootstrap resamples of subjects).
"""
import json, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False, "savefig.facecolor": "white",
                     "axes.titlesize": 14, "legend.frameon": False, "svg.fonttype": "none"})
COL = {"unet": "#257de0", "b3": "#6f6f6f", "b0": "#b0b0b0", "const": "#000000", "true": "#000000"}
LAB = {"unet": "3D U-Net", "b3": "Intensity LUT (B3)", "b0": "CT (1+HU/1000)"}
NICE = {"lungs": "Lungs", "lung_parenchyma": "Lung parenchyma", "emphysema": "Emphysema", "soft_tissue_muscle": "Muscle",
        "body_fat": "Fat", "aorta": "Aorta", "spine": "Spine", "spine_trabecular": "Spine trabecular",
        "ribs_trabecular": "Rib trabecular", "ribs": "Ribs", "sternum": "Sternum", "scapulae": "Scapulae", "skin": "Skin",
        "esophagus": "Esophagus", "pulmonary_vessels": "Pulmonary vessels", "airways": "Airways"}
SCATTER = ["lungs", "lung_parenchyma", "emphysema", "soft_tissue_muscle", "body_fat", "spine_trabecular", "aorta", "ribs_trabecular"]
HET = ["lung_parenchyma", "spine_trabecular", "ribs_trabecular"]
CONTROLS = ["soft_tissue_muscle", "emphysema"]
CT_EDGES = np.arange(-1100, -299, 1.0)
RHO_EDGES = np.arange(0, 0.6001, 0.0005)
RNG = np.random.default_rng(20261217)


def boot(f, *xs, n=10000):
    xs = [np.asarray(x) for x in xs]
    idx = RNG.integers(0, len(xs[0]), (n, len(xs[0])))
    with np.errstate(all="ignore"):  # resamples that repeat one subject have zero spread -> NaN, dropped below
        v = np.array([f(*[x[i] for x in xs]) for i in idx])
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def agree(est, true):
    """Subject-level agreement of an estimate with truth: r, OLS slope (est on true), SD ratio, bias, MAE."""
    est, true = np.asarray(est, float), np.asarray(true, float)
    slope = lambda e, t: np.polyfit(t, e, 1)[0] if np.ptp(t) > 0 else np.nan
    r = lambda e, t: np.corrcoef(e, t)[0, 1] if np.std(e) > 0 and np.std(t) > 0 else np.nan
    sdr = lambda e, t: np.std(e, ddof=1) / np.std(t, ddof=1)
    return dict(r=float(r(est, true)), r_ci=boot(r, est, true), slope=float(slope(est, true)), slope_ci=boot(slope, est, true),
                intercept=float(np.polyfit(true, est, 1)[1]), sd_ratio=float(sdr(est, true)), sd_ratio_ci=boot(sdr, est, true),
                bias=float(np.mean(est - true)), mae=float(np.mean(np.abs(est - true))), n=len(true))


def below(h, edges, t):
    """Count of values < t from a histogram whose bin edges include t."""
    k = int(np.argmin(np.abs(edges - t))); assert abs(edges[k] - t) < 1e-9, t
    return int(np.sum(np.asarray(h)[:k]))


def quantile_threshold(h, edges, frac):
    """Smallest bin edge t with fraction(values < t) >= frac (training calibration of a burden threshold)."""
    c = np.cumsum(h) / np.sum(h)
    return float(edges[int(np.searchsorted(c, frac)) + 1])


def save(fig, figdir, name):
    for ext in ("png", "pdf"):
        fig.savefig(Path(figdir) / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def load(d):
    tr = {j["sid"]: j for j in (json.load(open(f)) for f in sorted(Path(d, "train").glob("*.json")))}
    va = {j["sid"]: j for j in (json.load(open(f)) for f in sorted(Path(d, "val").glob("*.json")))}
    return tr, va


# ---------- 1. interpatient variation ----------
def analysis1(tr, va):
    out = {}
    for o in NICE:
        for region in ("all", "interior"):
            sids = [s for s in va if o in va[s]["means"] and va[s]["means"][o]["true"][region] is not None]
            trs = [s for s in tr if o in tr[s]["means"] and tr[s]["means"][o]["true"][region] is not None]
            if len(sids) < 5:
                continue
            pop = float(np.mean([tr[s]["means"][o]["true"][region] for s in trs]))
            t = np.array([va[s]["means"][o]["true"][region] for s in sids])
            e = dict(subjects=sids, true=t.tolist(), pop_mean=pop, n_train=len(trs),
                     const=dict(mae=float(np.mean(np.abs(pop - t))), bias=float(np.mean(pop - t))), true_sd=float(np.std(t, ddof=1)))
            for k in ("unet", "b3", "b0"):
                p = np.array([va[s]["means"][o][k][region] for s in sids])
                e[k] = dict(est=p.tolist(), **agree(p, t))
            out.setdefault(o, {})[region] = e
    return out


def fig1(a1, figdir):
    fig, axs = plt.subplots(2, 4, figsize=(17, 8.6))
    for ax, o in zip(axs.flat, SCATTER):
        reg = "interior" if o == "emphysema" else "all"
        e = a1[o][reg]; t = np.array(e["true"]); p = np.array(e["unet"]["est"])
        lo, hi = min(t.min(), p.min()), max(t.max(), p.max()); pad = 0.12 * (hi - lo); lo, hi = lo - pad, hi + pad
        ax.plot([lo, hi], [lo, hi], color="#bbbbbb", lw=1.2, zorder=0)
        ax.axhline(e["pop_mean"], color=COL["const"], ls="--", lw=1.2, zorder=0)
        u = e["unet"]; xx = np.array([lo, hi])
        ax.plot(xx, u["intercept"] + u["slope"] * xx, color=COL["unet"], lw=1.6)
        ax.scatter(t, p, s=60, color=COL["unet"], edgecolor="white", lw=1.2, zorder=3)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.set_title(NICE[o] + (" (interior)" if reg == "interior" else "")); ax.locator_params(nbins=4)
        ax.text(0.97, 0.04, f"r {u['r']:.2f}\nslope {u['slope']:.2f}\nSD ratio {u['sd_ratio']:.2f}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=11)
    for ax in axs[:, 0]:
        ax.set_ylabel("Predicted mean (g/cm³)")
    for ax in axs[1]:
        ax.set_xlabel("True mean (g/cm³)")
    h = [plt.Line2D([], [], color="#bbbbbb", lw=1.2), plt.Line2D([], [], color=COL["const"], ls="--", lw=1.2),
         plt.Line2D([], [], color=COL["unet"], lw=1.6, marker="o", mec="white")]
    fig.legend(h, ["Identity", "Training-population mean", "3D U-Net subjects + fit"], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, figdir, "het1_interpatient_scatter")


def table1(a1):
    rows = ["| Tissue | True SD between subjects | r | Slope [95% CI] | SD ratio | MAE U-Net | MAE constant | MAE B3 |",
            "|---|---|---|---|---|---|---|---|"]
    for o in [k for k in NICE if k in a1]:
        for region in ("all", "interior"):
            if region not in a1[o] or (region == "interior" and o not in ("lungs", "lung_parenchyma", "emphysema", "spine_trabecular", "soft_tissue_muscle")):
                continue
            e = a1[o][region]; u = e["unet"]
            name = NICE[o] + (" (interior voxels)" if region == "interior" else "")
            rows.append(f"| {name} | {e['true_sd']:.4f} | {u['r']:.2f} | {u['slope']:.2f} [{u['slope_ci'][0]:.2f}, {u['slope_ci'][1]:.2f}] | "
                        f"{u['sd_ratio']:.2f} | {u['mae']:.4f} | {e['const']['mae']:.4f} | {e['b3']['mae']:.4f} |")
    return "\n".join(rows) + "\n\nDensities in g/cm³; n = 10 COPD validation subjects; ground-truth organ masks for every method.\n"


# ---------- 2. spatial heterogeneity ----------
def analysis2(va):
    out = {}
    for o in HET + CONTROLS:
        for k in ("unet", "b3", "b0"):
            for key in ["all_s0"] + [f"interior_s{s}" for s in (0, 1, 2, 4)]:
                v = [va[s]["spatial"][o][k][key] for s in va if o in va[s]["spatial"]]
                if not v:
                    continue
                # truth SD below 1e-4 g/cm3 is float16 storage noise of a constant field: r and SD ratio undefined
                ok = [x["sd_true"] > 1e-4 for x in v]
                r = np.array([x["r"] if k_ else np.nan for x, k_ in zip(v, ok)])
                sr = np.array([x["sd_pred"] / x["sd_true"] if k_ else np.nan for x, k_ in zip(v, ok)])
                out.setdefault(o, {}).setdefault(k, {})[key] = dict(
                    r=r.tolist(), r_mean=float(np.nanmean(r)) if np.isfinite(r).any() else None,
                    crmse=float(np.mean([x["crmse"] for x in v])), sd_true=float(np.mean([x["sd_true"] for x in v])),
                    sd_pred=float(np.mean([x["sd_pred"] for x in v])), sd_ratio=float(np.nanmean(sr)) if np.isfinite(sr).any() else None,
                    n_subjects=len(v))
    return out


def fig2_scales(a2, figdir):
    S = [0, 1, 2, 4]
    fig, axs = plt.subplots(2, 3, figsize=(14, 8), sharex=True)
    for j, o in enumerate(HET):
        for k in ("b0", "b3", "unet"):
            e = a2[o][k]
            r = np.array([e[f"interior_s{s}"]["r"] for s in S])           # [scale, subject]
            axs[0, j].plot(np.array(S) * 0.6, r.mean(1), color=COL[k], lw=2, marker="o", label=LAB[k])
            for col in r.T:
                axs[0, j].plot(np.array(S) * 0.6, col, color=COL[k], lw=0.6, alpha=0.35)
            axs[1, j].plot(np.array(S) * 0.6, [e[f"interior_s{s}"]["sd_ratio"] for s in S], color=COL[k], lw=2, marker="o")
        axs[0, j].set_title(NICE[o]); axs[0, j].set_ylim(-0.05, 1); axs[1, j].axhline(1, color="#bbbbbb", lw=1, zorder=0)
        axs[1, j].set_xlabel("Smoothing σ (mm)")
    axs[0, 0].set_ylabel("Spatial Pearson r\n(interior voxels)"); axs[1, 0].set_ylabel("SD ratio\n(predicted / true)")
    for ax in axs[1]:
        ax.set_ylim(0, None)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, figdir, "het2_spatial_scales")


def centred(sl, key, means):
    """Field minus its own organ mean, inside each displayed GT organ; NaN elsewhere."""
    cls = sl["cls"]; names = list(sl["classes"]); out = np.full(cls.shape, np.nan, np.float32)
    from organs import ORGANS
    org = {**ORGANS, "lung_parenchyma": ["lung_parenchyma"], "spine_trabecular": ["spine_trabecular"], "ribs_trabecular": ["ribs_trabecular"]}
    for o in ("lung_parenchyma", "spine_trabecular", "ribs_trabecular", "soft_tissue_muscle"):
        m = np.isin(cls, [names.index(c) for c in org[o]]) & sl["em"]
        out[m] = sl[key][m] - means[o][key]["all"]
    return out


def fig2_maps(va, data, figdir, sid):
    sl = dict(np.load(Path(data) / "val" / f"{sid}_slice.npz")); means = va[sid]["means"]
    cols = [("ct", "CT"), ("true", "Truth"), ("unet", "3D U-Net"), ("b3", "Intensity LUT (B3)")]
    names = list(sl["classes"]); sp = np.isin(sl["cls"], [names.index("spine_trabecular")])
    yy, xx = np.nonzero(sp); cy, cx = int(yy.mean()), int(xx.mean()); h = 45
    crop = (slice(cy - h, cy + h), slice(cx - h, cx + h))
    by, bx = np.nonzero(sl["em"]); full = (slice(by.min(), by.max() + 1), slice(bx.min(), bx.max() + 1))
    fig, axs = plt.subplots(2, 4, figsize=(16, 8.4), gridspec_kw=dict(wspace=0.03, hspace=0.06))
    cmap = plt.get_cmap("RdBu_r").copy(); cmap.set_bad("#e9e9e9")
    V = 0.1
    for j, (k, title) in enumerate(cols):
        for i, c in enumerate((full, crop)):
            ax = axs[i, j]
            if k == "ct":
                ax.imshow(sl["ct"][c], cmap="gray", vmin=-1000, vmax=400)
            else:
                im = ax.imshow(centred(sl, k, means)[c], cmap=cmap, vmin=-V, vmax=V)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(title)
        if j == 0:
            axs[0, 0].add_patch(plt.Rectangle((cx - h - bx.min(), cy - h - by.min()), 2 * h, 2 * h, fill=False, ec="#f2c14e", lw=1.5))
    axs[0, 0].set_ylabel("Axial slice"); axs[1, 0].set_ylabel("Spine (zoom)")
    cb = fig.colorbar(im, ax=axs[:, 1:].ravel().tolist(), fraction=0.025, pad=0.01)
    cb.set_label("Density − organ mean (g/cm³)")
    fig.text(0.13, 0.04, "Shown: lung parenchyma, muscle, spine and rib trabecular bone (each centred on its own organ mean). "
             "Same colour scale in every panel.", fontsize=11)
    save(fig, figdir, "het2_centred_maps")


def table2(a2):
    rows = ["| Tissue | Voxels | σ (mm) | r U-Net | r B3 | r CT | SD ratio U-Net | SD ratio B3 | Centred RMSE U-Net (g/cm³) | True SD (g/cm³) |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda x: "–" if x is None else f"{x:.2f}"
    for o in HET + CONTROLS:
        for key, vox, s in [("all_s0", "all", 0), ("interior_s0", "interior", 0), ("interior_s2", "interior", 1.2)]:
            if key not in a2[o]["unet"]:
                continue
            u, b, c = a2[o]["unet"][key], a2[o]["b3"][key], a2[o]["b0"][key]
            rows.append(f"| {NICE[o]} | {vox} | {s} | {f(u['r_mean'])} | {f(b['r_mean'])} | {f(c['r_mean'])} | {f(u['sd_ratio'])} | "
                        f"{f(b['sd_ratio'])} | {u['crmse']:.4f} | {u['sd_true']:.4f} |")
    return "\n".join(rows) + ("\n\nMeans over 10 COPD validation subjects. Muscle and emphysema have one true density per subject away "
                              "from boundaries, so their interior r is undefined and any predicted interior SD is texture the model adds.\n")


# ---------- 3. emphysema burden ----------
def analysis3(tr, va, a1):
    th = {}
    lab_frac = sum(j["emph_n"] for j in tr.values()) / sum(j["lung_n"] for j in tr.values())
    pooled = lambda k: np.sum([np.add(j["lung_hist"][k]["emph"], j["lung_hist"][k]["rest"]) for j in tr.values()], 0)
    th["train_label_fraction"] = lab_frac
    th["rho_star"] = quantile_threshold(pooled("true"), RHO_EDGES, lab_frac)   # physical density threshold, truth only
    th["ct_star"] = quantile_threshold(pooled("ct"), CT_EDGES, lab_frac)       # CT threshold calibrated the same way
    sids = sorted(va)
    tot = lambda j, k: np.add(j["lung_hist"][k]["emph"], j["lung_hist"][k]["rest"])
    gt = np.array([va[s]["emph_n"] / va[s]["lung_n"] for s in sids])
    est = {
        "ct_laa950": [below(tot(va[s], "ct"), CT_EDGES, -950) / va[s]["lung_n"] for s in sids],
        "ct_calibrated": [below(tot(va[s], "ct"), CT_EDGES, th["ct_star"]) / va[s]["lung_n"] for s in sids],
        "b3_density": [below(tot(va[s], "b3"), RHO_EDGES, th["rho_star"]) / va[s]["lung_n"] for s in sids],
        "unet_density": [below(tot(va[s], "unet"), RHO_EDGES, th["rho_star"]) / va[s]["lung_n"] for s in sids],
        "unet_class": [va[s]["unet_cls"]["emph_in_gtlung"] / va[s]["lung_n"] for s in sids],
        "unet_density_auto": [below(va[s]["unet_predlung_hist"], RHO_EDGES, th["rho_star"]) / va[s]["unet_cls"]["predlung_n"] for s in sids],
        "true_density": [below(tot(va[s], "true"), RHO_EDGES, th["rho_star"]) / va[s]["lung_n"] for s in sids],
    }
    res = dict(thresholds=th, subjects=sids, truth=gt.tolist(), methods={k: dict(est=v, **agree(v, gt)) for k, v in est.items()})
    res["lung_mean_vs_burden_r"] = float(np.corrcoef(a1["lungs"]["all"]["true"], gt)[0, 1]); assert a1["lungs"]["all"]["subjects"] == sids
    res["unet_class_dice"] = [2 * va[s]["unet_cls"]["tp"] / (va[s]["emph_n"] + va[s]["unet_cls"]["emph_in_gtlung"]) for s in sids]
    # density inside emphysema, separately from extent
    ei = a1["emphysema"]["interior"]
    few = [va[s]["means"]["emphysema"]["true"]["n_interior"] < 1000 for s in ei["subjects"]]   # e.g. 19228: 266 voxels
    keep = ~np.array(few)
    res["density_in_emph"] = dict(gt_mask_interior=ei, gt_mask_all=a1["emphysema"]["all"], few_voxels=few,
                                  without_few={k: agree(np.array(ei[k]["est"])[keep], np.array(ei["true"])[keep]) for k in ("unet", "b3", "b0")},
                                  pred_region=dict(pred=[va[s]["unet_cls"]["dens_pred_in_predemph"] for s in sids],
                                                   true=[va[s]["unet_cls"]["dens_true_in_predemph"] for s in sids]))
    return res


M3 = [("ct_laa950", "CT LAA−950"), ("ct_calibrated", "CT, threshold\nfrom training"), ("b3_density", "Intensity LUT (B3)\nρ < ρ*"),
      ("unet_density", "3D U-Net density\nρ < ρ*"), ("unet_class", "3D U-Net\nemphysema class")]
C3 = {"ct_laa950": "#b0b0b0", "ct_calibrated": "#8c8c8c", "b3_density": "#6f6f6f", "unet_density": "#257de0", "unet_class": "#00a6a6"}


def fig3(a3, figdir):
    gt = 100 * np.array(a3["truth"])
    fig, axs = plt.subplots(1, 5, figsize=(19, 4.6), sharex=True, sharey=True)
    hi = 100 * max(max(max(a3["methods"][k]["est"]) for k, _ in M3), max(a3["truth"])) * 1.08
    for ax, (k, title) in zip(axs, M3):
        m = a3["methods"][k]
        ax.plot([0, hi], [0, hi], color="#bbbbbb", lw=1.2, zorder=0)
        ax.scatter(gt, 100 * np.array(m["est"]), s=60, color=C3[k], edgecolor="white", lw=1.2, zorder=3)
        ax.set_title(title, fontsize=13); ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.set_aspect("equal")
        ax.text(0.96, 0.04, f"bias {100 * m['bias']:+.1f} pp\nMAE {100 * m['mae']:.1f} pp\nr {m['r']:.2f}  slope {m['slope']:.2f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=10.5)
        ax.set_xlabel("True burden (% of lung)")
    axs[0].set_ylabel("Estimated burden (% of lung)")
    fig.tight_layout()
    save(fig, figdir, "het3_emphysema_burden")
    # density inside emphysema (GT interior mask) vs extent: one small figure; raw CT shown because B3 clamps to ~0 here
    e = a3["density_in_emph"]["gt_mask_interior"]; t = np.array(e["true"]); few = np.array(a3["density_in_emph"]["few_voxels"])
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    hi2 = max(t.max(), max(e["unet"]["est"]), max(np.array(e["b0"]["est"])[~few])) * 1.1
    ax.plot([0, hi2], [0, hi2], color="#bbbbbb", lw=1.2, zorder=0)
    ax.axhline(e["pop_mean"], color="#000000", ls="--", lw=1.2)
    s9 = a3["density_in_emph"]["without_few"]
    for k, mk in (("b0", "s"), ("unet", "o")):
        v = np.array(e[k]["est"])
        ax.scatter(t[~few], v[~few], s=60, marker=mk, color=COL[k], edgecolor="white", lw=1.2, zorder=3,
                   label=f"{LAB[k]}: r {s9[k]['r']:.2f}, slope {s9[k]['slope']:.2f}")
        ax.scatter(t[few], np.minimum(v[few], hi2 * 0.98), s=60, marker=mk, facecolor="none", edgecolor=COL[k], lw=1.4, zorder=3)
    ax.set_xlim(0, hi2); ax.set_ylim(0, hi2); ax.set_aspect("equal")
    ax.set_xlabel("True emphysema density (g/cm³)"); ax.set_ylabel("Estimated (g/cm³)")
    ax.set_title("Density inside emphysema\n(interior voxels of the true mask)", fontsize=13)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=10.5)
    ax.text(0.97, 0.03, "open: subject with < 1000\ninterior voxels (stats exclude it)", transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5, color="#555555")
    fig.tight_layout()
    save(fig, figdir, "het3_emphysema_density")


def table3(a3):
    th = a3["thresholds"]
    rows = ["| Method | Bias (pp) | MAE (pp) | r [95% CI] | Slope [95% CI] |", "|---|---|---|---|---|"]
    names = dict(M3); names.update(unet_density_auto="3D U-Net density, own lung mask", true_density="Truth density ρ < ρ* (reference)")
    for k in ["ct_laa950", "ct_calibrated", "b3_density", "unet_density", "unet_class", "unet_density_auto", "true_density"]:
        m = a3["methods"][k]
        rows.append(f"| {names[k].replace(chr(10), ' ')} | {100 * m['bias']:+.2f} | {100 * m['mae']:.2f} | {m['r']:.2f} [{m['r_ci'][0]:.2f}, {m['r_ci'][1]:.2f}] | "
                    f"{m['slope']:.2f} [{m['slope_ci'][0]:.2f}, {m['slope_ci'][1]:.2f}] |")
    return "\n".join(rows) + (f"\n\nTruth: share of ground-truth lung voxels labelled emphysema (mean {100 * np.mean(a3['truth']):.1f}%, "
                              f"range {100 * min(a3['truth']):.1f}–{100 * max(a3['truth']):.1f}%). Training-only thresholds: "
                              f"ρ* = {th['rho_star']:.4f} g/cm³, CT* = {th['ct_star']:.0f} HU (both matched to the training emphysema "
                              f"fraction {100 * th['train_label_fraction']:.1f}%). pp = percentage points. U-Net emphysema-class voxel Dice: "
                              f"median {np.median(a3['unet_class_dice']):.2f}.\n\nDensity inside emphysema (interior voxels of the true mask, "
                              f"n = 9; one subject with < 1000 voxels left out): " + "; ".join(
                                  f"{LAB[k]} r {v['r']:.2f}, slope {v['slope']:.2f}, bias {v['bias']:+.3f} g/cm³"
                                  for k, v in a3["density_in_emph"]["without_few"].items()) + ".\n")


def run(data, figdir, mddir, summary):
    sys.path.insert(0, str(Path(__file__).parent))
    for d in (figdir, mddir):
        Path(d).mkdir(parents=True, exist_ok=True)
    tr, va = load(data)
    assert len(va) == 10 and len(tr) == 46, (len(va), len(tr))
    a1 = analysis1(tr, va); a2 = analysis2(va); a3 = analysis3(tr, va, a1)
    json.dump(dict(interpatient=a1, spatial=a2, emphysema=a3), open(summary, "w"), indent=1)
    fig1(a1, figdir); fig2_scales(a2, figdir)
    # display subject: the VAL subject with the median lung-parenchyma interior r (not the best one)
    r = {s: va[s]["spatial"]["lung_parenchyma"]["unet"]["interior_s0"]["r"] for s in va}
    sid = sorted(r, key=r.get)[len(r) // 2]
    fig2_maps(va, data, figdir, sid); fig3(a3, figdir)
    open(Path(mddir) / "het1.md", "w").write(table1(a1))
    open(Path(mddir) / "het2.md", "w").write(table2(a2) + f"\nMaps show subject {sid} (median lung-parenchyma r).\n")
    open(Path(mddir) / "het3.md", "w").write(table3(a3))
    print("display subject", sid)


def selftest():
    e = np.arange(0, 1.01, 0.1)
    assert below([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], e, 0.3) == 6
    assert abs(quantile_threshold(np.ones(10), e, 0.3) - 0.3) < 1e-9
    a = agree([2, 4, 6, 8], [1, 2, 3, 4])
    assert abs(a["slope"] - 2) < 1e-9 and abs(a["r"] - 1) < 1e-9 and abs(a["sd_ratio"] - 2) < 1e-9 and a["bias"] == 2.5
    print("selftest ok")


if __name__ == "__main__":
    selftest() if sys.argv[1] == "test" else run(*sys.argv[1:])
