"""Public (aggregate, anonymised) clinical figures + tables from clinical.py outputs.

usage: python clinical_figs.py <data_dir> <fig_dir> <md_dir>
data_dir holds: stats/<RealCT-ID>.json and stats/<RealCT-ID>_hist.npz (clinical.py stats), copd_ts_organs.json and
copd_pooled_hist.npz (clinical.py copd), copd_dice.json (per COPD subject Dice: TS vs phantom, U-Net vs TS, U-Net vs phantom).
Every figure: PNG (300 dpi), PDF, SVG; every number: CSV in data_dir/../ (written next to the figures as well).
"""
import csv, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy import stats as sst  # noqa: E402

from cvit_assets import CLIN, ICRU, save_fig, write_csv  # noqa: E402
from pres_figs import CLASSES, MAT, MC_OF_CLASS  # noqa: E402

H_EDGES = np.linspace(-1100, 2000, 621)
D_EDGES = np.linspace(0, 2.5, 501)
GREY, RED, BLUE = "#8c8c8c", "#db2626", "#2659e6"
SYN, SYNP = "#b0b0b0", "#257de0"  # synthetic COPD truth (grey), COPD validation U-Net (blue)
DICE_S = [("lungs", "Lungs"), ("aorta", "Aorta"), ("spine", "Spine"), ("ribs", "Ribs"), ("esophagus", "Esophagus"), ("sternum", "Sternum"),
          ("scapula", "Scapula"), ("trachea", "Trachea")]
# predicted classes counted as 'the structure' (organs.ORGAN_IDX via organ_dist.TS_ORGANS)
CORRECT = {"lungs": ["lung_parenchyma", "emphysema", "lung", "fissure"], "trachea": ["air"], "aorta": ["aorta"], "esophagus": ["esophagus"],
           "spine": ["spine_cortical", "spine_trabecular"], "ribs": ["ribs_cortical", "ribs_trabecular"], "sternum": ["sternum", "sternum_trabecular"],
           "scapula": ["scapulas", "scapulas_trabecular"], "heart": ["muscle"], "autochthon": ["muscle"], "liver": ["muscle"]}  # heart, liver: phantom convention = muscle
MATNAME = {m: l for m, l, _ in MAT}
MATCOL = {m: c for m, _, c in MAT}
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans", "svg.fonttype": "none"})


def load(data):
    data = Path(data)
    cases = {f.stem: json.load(open(f)) for f in sorted((data / "stats").glob("RealCT-*.json"))}
    assert len(cases) == 54 and all(c.startswith("RealCT-") for c in cases), len(cases)
    hists = {c: np.load(data / "stats" / f"{c}_hist.npz") for c in cases}
    copd = json.load(open(data / "copd_ts_organs.json"))
    cdice = json.load(open(data / "copd_dice.json"))
    pooled = np.load(data / "copd_pooled_hist.npz")
    return cases, hists, copd, cdice, pooled


def dice(s):
    return 2 * s["tp"] / max(2 * s["tp"] + s["fn"] + s["fp"], 1)


def box(ax, v, y, col, filled=True, w=0.55):
    bp = ax.boxplot([v], positions=[y], orientation="horizontal", widths=w, showfliers=False, whis=(0, 100), patch_artist=True,
                    medianprops=dict(color="#191919", lw=1.6), whiskerprops=dict(color="#555555"), capprops=dict(color="#555555"),
                    boxprops=dict(edgecolor="#555555"))
    bp["boxes"][0].set_facecolor(matplotlib.colors.to_rgba(col, 0.18) if filled else (1, 1, 1, 0))


def jitter(ax, v, y, col, filled=True, rng=np.random.default_rng(0)):
    ax.scatter(v, y + rng.uniform(-0.15, 0.15, len(v)), s=14, zorder=3, alpha=0.8, facecolor=col if filled else "white", edgecolor=col, lw=1)


# ------------------------------------------------------------------ B: agreement / disagreement summary
def fig_agreement(cases, cdice, out):
    rows = []
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw=dict(width_ratios=[1.1, 1], wspace=0.08))
    ys = np.arange(len(DICE_S))[::-1]
    for y, (k, lab) in zip(ys, DICE_S):
        clin = np.array([dice(c["structures"][k]) for c in cases.values() if k in c["structures"] and "tp" in c["structures"][k]])
        syn = np.array([r["unet_vs_ts"] for r in cdice if r["split"] == "val" and r["structure"] == k and r["unet_vs_ts"] is not None])
        ceil = np.array([r["ts_vs_phantom"] for r in cdice if r["structure"] == k and r["ts_vs_phantom"] is not None])
        box(a1, syn, y + 0.2, SYNP, w=0.32); jitter(a1, syn, y + 0.2, SYNP)
        box(a1, clin, y - 0.2, CLIN, w=0.32); jitter(a1, clin, y - 0.2, CLIN)
        # missed / extra fractions of the TS volume (per scan, then median)
        fn = np.array([c["structures"][k]["fn"] / max(c["structures"][k]["tp"] + c["structures"][k]["fn"], 1) for c in cases.values() if k in c["structures"] and "tp" in c["structures"][k]])
        fp = np.array([c["structures"][k]["fp"] / max(c["structures"][k]["tp"] + c["structures"][k]["fn"], 1) for c in cases.values() if k in c["structures"] and "tp" in c["structures"][k]])
        ag = 1 - np.median(fn)
        a2.barh(y, ag, color=GREY, height=0.6); a2.barh(y, np.median(fn), left=ag, color=RED, height=0.6)
        a2.barh(y, min(np.median(fp), 0.95), left=1.0, color=BLUE, height=0.6, alpha=0.85)
        a2.text(1.0 + min(np.median(fp), 0.95) + 0.02, y, f"+{100 * np.median(fp):.0f}%", va="center", fontsize=10, color="#333333")
        rows.append(dict(structure=lab, n_scans=len(clin), dice_clinical_median=np.median(clin), dice_clinical_q1=np.percentile(clin, 25), dice_clinical_q3=np.percentile(clin, 75),
                         dice_synthetic_val_median=np.median(syn), ts_vs_phantom_median=np.median(ceil), missed_frac_median=np.median(fn), extra_frac_median=np.median(fp)))
    a1.set_yticks(ys); a1.set_yticklabels([l for _, l in DICE_S]); a1.set_xlim(0, 1)
    a1.set_xlabel("Dice: 3D U-Net vs TotalSegmentator"); a1.xaxis.grid(True, color="#eeeeee"); a1.set_axisbelow(True)
    a1.legend(handles=[Patch(facecolor=matplotlib.colors.to_rgba(SYNP, .3), edgecolor=SYNP, label="Synthetic COPD CT (10 validation)"),
                       Patch(facecolor=matplotlib.colors.to_rgba(CLIN, .3), edgecolor=CLIN, label="Clinical CT (54 scans, thorax)")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, frameon=False, fontsize=11)
    a2.set_yticks(ys); a2.set_yticklabels([]); a2.axvline(1, color="#191919", lw=1)
    a2.set_xlabel("Fraction of the TotalSegmentator volume (median scan)"); a2.set_xlim(0, 2.15); a2.set_xticks([0, 0.5, 1, 1.5, 2]); a2.set_xticklabels(["0", "50%", "100%", "+50%", "+100%"])
    a2.legend(handles=[Patch(color=GREY, label="agreement"), Patch(color=RED, label="missed by model"), Patch(color=BLUE, label="extra (false positive)")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, frameon=False, fontsize=11)
    save_fig(fig, out / "clin_agreement", transparent_too=False, vector=True)
    write_csv(out / "clin_agreement.csv", [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    return rows


# ------------------------------------------------------------------ C: what the model predicts instead
def mat_of(cls_name):
    return MC_OF_CLASS[CLASSES.index(cls_name)]


CONF_S = [("lungs", "Lungs"), ("aorta", "Aorta (enhanced)"), ("heart", "Heart (enhanced)"), ("esophagus", "Esophagus"), ("sternum", "Sternum"),
          ("scapula", "Scapula"), ("spine", "Spine")]


def fig_confusion(cases, out):
    cats = ["correct"] + [m for m, _, _ in MAT if m != 10]
    rows, per = [], {}
    for k, lab in CONF_S:
        fr = []
        for cid, c in cases.items():
            s = c["structures"].get(k)
            if not s:
                continue
            h = np.array(s["pred_classes"], float); h /= h.sum()
            v = dict.fromkeys(cats, 0.0)
            for i, x in enumerate(h):
                v["correct" if CLASSES[i] in CORRECT[k] else MC_OF_CLASS[i]] += x
            fr.append(v)
        per[k] = fr
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ys = np.arange(len(CONF_S))[::-1]
    for y, (k, lab) in zip(ys, CONF_S):
        mean = {c: np.mean([f[c] for f in per[k]]) for c in cats}
        left = 0
        for c in cats:
            if mean[c] < 1e-4:
                continue
            col = GREY if c == "correct" else MATCOL[c]
            ax.barh(y, mean[c], left=left, color=col, height=0.62, edgecolor="white", lw=0.8)
            if mean[c] > 0.07:
                ax.text(left + mean[c] / 2, y, f"{100 * mean[c]:.0f}%", ha="center", va="center", fontsize=10,
                        color="white" if c in (9, 6, 7, 4, 1, 3) else "#191919")
            left += mean[c]
        wrong = {c: v for c, v in mean.items() if c != "correct"}
        top = max(wrong, key=wrong.get)
        n_top = sum(1 for f in per[k] if max((c for c in f if c != "correct"), key=f.get) == top)
        corr = np.array([f["correct"] for f in per[k]])
        rows.append(dict(structure=lab, n_scans=len(per[k]), correct_class_mean=mean["correct"], correct_class_median=float(np.median(corr)),
                         most_common_wrong=MATNAME[top], wrong_fraction_mean=wrong[top], scans_with_this_as_top_wrong=n_top,
                         **{f"frac_{MATNAME[c].replace(' ', '_').replace('/', '')}": mean[c] for c in cats if c != "correct"}))
    ax.set_yticks(ys); ax.set_yticklabels([l for _, l in CONF_S]); ax.set_xlim(0, 1)
    ax.set_xlabel("Predicted class inside the TotalSegmentator structure (thorax, mean over 54 scans)")
    used = sorted({c for k in per for f in per[k] for c in f if c != "correct" and np.mean([g[c] for g in per[k]]) > 0.005}, key=cats.index)
    ax.legend(handles=[Patch(color=GREY, label="the structure itself")] + [Patch(color=MATCOL[c], label=MATNAME[c]) for c in used],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=5, frameon=False, fontsize=10.5)
    ax.text(1.0, -0.2, "Heart: the phantom has no heart class; it labels the whole heart (wall and chamber blood) muscle, so muscle counts as 'itself'.", transform=ax.transAxes,
            ha="right", fontsize=9.5, color="#666666")
    save_fig(fig, out / "clin_confusion", transparent_too=False, vector=True)
    write_csv(out / "clin_confusion.csv", [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    return rows


# ------------------------------------------------------------------ D: density plausibility
DENS_S = [("lungs", "Lungs", "lung"), ("autochthon", "Back muscle", "muscle"), ("aorta", "Aorta / blood", "blood"), ("spine", "Vertebrae", "trabecular")]


def fig_density(cases, copd, out):
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.3), gridspec_kw=dict(wspace=0.08))
    rows = []
    srcs = [("COPD phantom truth (46 train)", SYN, False), ("COPD · 3D U-Net (10 val)", SYNP, True), ("Clinical CT · 3D U-Net (54)", CLIN, True)]
    for a, (k, lab, ic) in zip(axs, DENS_S):
        vals = [np.array([r["mean"] for r in copd if r["structure"] == k and r["quantity"] == "gt" and r["split"] == "train"]),
                np.array([r["mean"] for r in copd if r["structure"] == k and r["quantity"] == "u5a_wide" and r["split"] == "val"]),
                np.array([c["structures"][k]["rho_mean"] for c in cases.values() if k in c["structures"] and "rho_mean" in c["structures"][k]])]
        for y, (v, (name, col, filled)) in zip([2, 1, 0], zip(vals, srcs)):
            box(a, v, y, col, filled); jitter(a, v, y, col, filled)
            rows.append(dict(structure=lab, source=name, n=len(v), mean=v.mean(), sd=v.std(ddof=1), median=np.median(v), q1=np.percentile(v, 25),
                             q3=np.percentile(v, 75), min=v.min(), max=v.max(), icru46=ICRU[ic][0]))
        a.axvline(ICRU[ic][0], color="#191919", ls="--", lw=1.3)
        tag = {"lung": "ICRU 46 inflated lung† 0.26", "muscle": "ICRU 46 muscle 1.05", "blood": "ICRU 46 blood 1.06", "trabecular": "ICRU 46 spongiosa 1.18"}[ic]
        a.set_title(f"{lab}\n{tag}", fontsize=12)
        a.set_yticks([2, 1, 0]); a.set_yticklabels([s[0] for s in srcs] if a is axs[0] else [])
        a.set_ylim(-0.6, 2.6); a.xaxis.grid(True, color="#eeeeee"); a.set_axisbelow(True)
        a.set_xlabel("Mean density in organ core (g/cm³)", fontsize=11)
    fig.text(0.5, -0.1, "Clinical values are plausibility only: no physical ground truth exists for patients. Organ = TotalSegmentator, eroded 2 voxels, on synthetic and clinical CT alike;"
             " clinical: thorax slab. Clinical aorta is contrast-enhanced.\n† 0.26 is tabulated with ICRU 44/46; ICRU 46 lung tissue (no air) is 1.05. TrueCT bone labels are ~0.96–0.99 g/cm³ by construction, far below ICRU bone.",
             ha="center", fontsize=9.5, color="#666666")
    save_fig(fig, out / "clin_density_plausibility", transparent_too=False, vector=True)
    write_csv(out / "clin_density_plausibility.csv", [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    return rows


# ------------------------------------------------------------------ E: drivers
def pooled_q(h, edges, qs=(5, 25, 50, 75, 95)):
    c = np.cumsum(h) / h.sum(); mids = (edges[:-1] + edges[1:]) / 2
    return [float(mids[np.searchsorted(c, q / 100)]) for q in qs]


HU_S = [("lungs", "Lungs"), ("autochthon", "Back muscle"), ("esophagus", "Esophagus"), ("aorta", "Aorta"), ("heart", "Heart"), ("sternum", "Sternum"),
        ("scapula", "Scapula"), ("spine", "Vertebrae"), ("ribs", "Ribs")]


def fig_drivers(cases, hists, copd, pooled, out):
    res = {}
    # figure 1: contrast. aorta HU vs (a) aorta Dice, (b) share of aorta predicted as aorta, (c) predicted density
    x = np.array([c["structures"]["aorta"]["hu_median"] for c in cases.values() if "aorta" in c["structures"] and "hu_median" in c["structures"]["aorta"]])
    ids = [cid for cid, c in cases.items() if "aorta" in c["structures"] and "hu_median" in c["structures"]["aorta"]]
    d_ao = np.array([dice(cases[i]["structures"]["aorta"]) for i in ids])
    rho = np.array([cases[i]["structures"]["aorta"]["rho_mean"] for i in ids])
    h_hu = np.array([cases[i]["structures"]["heart"]["hu_median"] for i in ids])
    d_es = np.array([dice(cases[i]["structures"]["esophagus"]) if "esophagus" in cases[i]["structures"] else np.nan for i in ids])
    syn_ao = np.array([r["mean"] for r in copd if r["structure"] == "aorta" and r["quantity"] == "hu"])
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.4), gridspec_kw=dict(wspace=0.28))
    for a, y, ylab, key in ((axs[0], d_ao, "Aorta Dice vs TotalSegmentator", "aorta_dice"), (axs[1], d_es, "Esophagus Dice vs TotalSegmentator", "esophagus_dice"),
                            (axs[2], rho, "Predicted aorta density (g/cm³)", "aorta_density")):
        a.axvspan(syn_ao.min(), syn_ao.max(), color=SYN, alpha=0.35, lw=0)
        ok = ~np.isnan(y)
        a.scatter(x[ok], y[ok], s=26, color=CLIN, edgecolor="white", lw=0.6, zorder=3)
        r = sst.spearmanr(x[ok], y[ok])
        res[f"spearman_aortaHU_vs_{key}"] = (float(r.statistic), float(r.pvalue), int(ok.sum()))
        a.set_xlabel("Aorta HU (median in lumen core)"); a.set_ylabel(ylab, fontsize=11)
        a.text(0.98, 0.04, f"Spearman ρ = {r.statistic:.2f}\nn = {ok.sum()}", transform=a.transAxes, ha="right", va="bottom", fontsize=10.5, color="#333333")
        a.grid(True, color="#eeeeee"); a.set_axisbelow(True)
    axs[2].axhline(ICRU["blood"][0], color="#191919", ls="--", lw=1.2)
    syn_rho = np.array([r["mean"] for r in copd if r["structure"] == "aorta" and r["quantity"] == "gt" and r["split"] == "train"])
    axs[0].text(syn_ao.mean(), 0.02, "synthetic\nCOPD aorta", transform=axs[0].get_xaxis_transform(), ha="center", va="bottom", fontsize=9.5, color="#555555")
    res["aorta_hu_clinical_median"] = float(np.median(x)); res["aorta_hu_synthetic_range"] = [float(syn_ao.min()), float(syn_ao.max())]
    res["heart_hu_clinical_median"] = float(np.median(h_hu))
    save_fig(fig, out / "clin_drivers_contrast", transparent_too=False, vector=True)
    # figure 2: (a) HU distribution shift per organ, (b) lung: HU vs density, physics line from phantoms vs clinical predictions
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(17, 5), gridspec_kw=dict(width_ratios=[1.3, 1, 1], wspace=0.3))
    ys = np.arange(len(HU_S))[::-1]
    qrows = []
    for y, (k, lab) in zip(ys, HU_S):
        hs = pooled[f"{k}|hu|train"] if f"{k}|hu|train" in pooled.files else None
        hc = sum(hists[c][f"{k}|hu"] for c in hists if f"{k}|hu" in hists[c].files)
        for dy, h, col in ((0.17, hs, SYN), (-0.17, hc, CLIN)):
            if h is None:
                continue
            q = pooled_q(h, H_EDGES)
            a1.plot([q[0], q[4]], [y + dy] * 2, color=col, lw=1.4); a1.plot([q[1], q[3]], [y + dy] * 2, color=col, lw=6, solid_capstyle="butt")
            a1.plot([q[2]], [y + dy], "|", color="#191919", ms=11, mew=2)
            qrows.append(dict(structure=lab, source="synthetic COPD (46 train)" if col == SYN else "clinical (54, thorax)", p5=q[0], p25=q[1], p50=q[2], p75=q[3], p95=q[4]))
    a1.set_yticks(ys); a1.set_yticklabels([l for _, l in HU_S]); a1.set_xlabel("HU, organ core (5–25–50–75–95th pct)")
    a1.set_xlim(-1000, 1100); a1.xaxis.grid(True, color="#eeeeee"); a1.set_axisbelow(True)
    a1.legend(handles=[Patch(color=SYN, label="Synthetic COPD CT"), Patch(color=CLIN, label="Clinical CT")], loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False)
    for a, k, lab in ((a2, "lungs", "Lungs"), (a3, "autochthon", "Back muscle")):
        tr = {r["subject"]: r for r in copd if r["structure"] == k and r["split"] == "train"}
        hx = np.array([r["mean"] for r in copd if r["structure"] == k and r["quantity"] == "hu" and r["split"] == "train"])
        sub = [r["subject"] for r in copd if r["structure"] == k and r["quantity"] == "hu" and r["split"] == "train"]
        gy = np.array([next(r["mean"] for r in copd if r["subject"] == s and r["structure"] == k and r["quantity"] == "gt") for s in sub])
        cx = np.array([c["structures"][k]["hu_mean"] for c in cases.values() if k in c["structures"] and "hu_mean" in c["structures"][k]])
        cy = np.array([c["structures"][k]["rho_mean"] for c in cases.values() if k in c["structures"] and "rho_mean" in c["structures"][k]])
        fit = np.polyfit(hx, gy, 1); fc = np.polyfit(cx, cy, 1)
        xx = np.linspace(min(hx.min(), cx.min()), max(hx.max(), cx.max()), 50)
        a.plot(xx, np.polyval(fit, xx), color="#191919", lw=1.2, ls="--", zorder=1)
        a.scatter(hx, gy, s=24, facecolor="white", edgecolor="#777777", lw=1, zorder=2, label="COPD phantom truth (train)")
        a.scatter(cx, cy, s=24, color=CLIN, edgecolor="white", lw=0.6, zorder=3, label="Clinical · 3D U-Net")
        a.axvspan(hx.min(), hx.max(), color=SYN, alpha=0.25, lw=0)
        inside = (cx >= hx.min()) & (cx <= hx.max())
        res[f"{k}_slope_phantom"] = float(fit[0]); res[f"{k}_slope_clinical"] = float(fc[0])
        res[f"{k}_clinical_frac_hu_outside_train_range"] = float(1 - inside.mean())
        res[f"{k}_slope_clinical_inside_range"] = float(np.polyfit(cx[inside], cy[inside], 1)[0]) if inside.sum() > 5 else None
        res[f"{k}_resid_clinical_vs_phantom_line_median"] = float(np.median(cy - np.polyval(fit, cx)))
        a.set_title(lab, fontsize=13)
        a.text(0.98, 0.03, f"slope (g/cm³ per 1000 HU)\nphantom truth {1000 * fit[0]:.2f}\nclinical prediction {1000 * fc[0]:.2f}", transform=a.transAxes,
               ha="right", va="bottom", fontsize=9.5, color="#333333", bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))
        a.set_xlabel("Mean HU, organ core"); a.set_ylabel("Mean density (g/cm³)")
        a.grid(True, color="#eeeeee"); a.set_axisbelow(True)
    a2.legend(loc="upper left", frameon=False, fontsize=10)
    save_fig(fig, out / "clin_drivers_shift", transparent_too=False, vector=True)
    write_csv(out / "clin_hu_quantiles.csv", [{k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()} for r in qrows])
    # per-scan covariate table (anonymised)
    cov = []
    for cid, c in cases.items():
        s = c["structures"]
        cov.append(dict(case=cid, src_voxel_z_mm=round(c["src_voxel_mm"][2], 3), thorax_slices=c["thorax_slices"], frac_body_outside_thorax=round(c["frac_body_outside_thorax"], 3),
                        aorta_hu_median=round(s["aorta"]["hu_median"], 1) if "aorta" in s and "hu_median" in s["aorta"] else "",
                        heart_hu_median=round(s["heart"]["hu_median"], 1) if "heart" in s and "hu_median" in s["heart"] else "",
                        lung_hu_mean=round(s["lungs"]["hu_mean"], 1), laa950=round(c["laa950_thorax"], 4),
                        **{f"dice_{k}": round(dice(s[k]), 4) for k, _ in DICE_S if k in s and "tp" in s[k]},
                        **{f"rho_{k}": round(s[k]["rho_mean"], 4) for k in ("lungs", "autochthon", "aorta", "spine") if k in s and "rho_mean" in s[k]}))
    write_csv(out / "clin_per_scan.csv", cov)
    # extra correlations for the text: does more of the body outside the thorax / thicker source slices go with worse agreement?
    fb = np.array([c["frac_body_outside_thorax"] for c in cases.values()])
    mean_d = np.array([np.mean([dice(c["structures"][k]) for k, _ in DICE_S[:7] if k in c["structures"] and "tp" in c["structures"][k]]) for c in cases.values()])
    zt = np.array([c["src_voxel_mm"][2] for c in cases.values()])
    lhu = np.array([c["structures"]["lungs"]["hu_mean"] for c in cases.values()])
    for name, v in (("frac_body_outside_thorax", fb), ("source_slice_mm", zt), ("lung_hu_mean", lhu)):
        r = sst.spearmanr(v, mean_d); res[f"spearman_{name}_vs_mean7_dice"] = (float(r.statistic), float(r.pvalue), len(v))
    r = sst.spearmanr(lhu, np.array([dice(c["structures"]["lungs"]) for c in cases.values()])); res["spearman_lung_hu_vs_lung_dice"] = (float(r.statistic), float(r.pvalue), 54)
    json.dump(res, open(out / "clin_drivers.json", "w"), indent=1)
    return res


def fp_table(cases, out):
    """Where the extra (false-positive) voxels of each predicted structure lie, by TotalSegmentator label (mean share per scan)."""
    import collections
    group = lambda l: l.split("_")[0] if l.startswith(("rib_", "vertebrae_", "lung_", "scapula_", "clavicula_", "costal", "autochthon", "humerus")) else l
    rows = []
    for k, lab in (("sternum", "Sternum"), ("scapula", "Scapula"), ("ribs", "Ribs"), ("spine", "Spine"), ("aorta", "Aorta"), ("trachea", "Trachea")):
        c, n = collections.Counter(), 0
        for cs in cases.values():
            s = cs["structures"].get(k)
            if s and s.get("fp_ts_labels"):
                tot = sum(s["fp_ts_labels"].values())
                for l, v in s["fp_ts_labels"].items():
                    c[group(l)] += v / tot
                n += 1
        top = c.most_common(4)
        rows.append(dict(predicted_structure=lab, n_scans=n, **{f"top{i + 1}": f"{name} ({100 * v / n:.0f}%)" for i, (name, v) in enumerate(top)}))
    write_csv(out / "clin_false_positive_location.csv", rows)
    return rows


def md_table(rows, cols, path):
    """cols: [(header, key, formatter)]"""
    s = "| " + " | ".join(c[0] for c in cols) + " |\n|" + "---|" * len(cols) + "\n"
    for r in rows:
        s += "| " + " | ".join(f(r[k]) for _, k, f in cols) + " |\n"
    path.write_text(s)


def run(data, fig, md):
    data, fig, md = Path(data), Path(fig), Path(md)
    fig.mkdir(parents=True, exist_ok=True); md.mkdir(parents=True, exist_ok=True)
    cases, hists, copd, cdice, pooled = load(data)
    ag = fig_agreement(cases, cdice, fig)
    cf = fig_confusion(cases, fig)
    dn = fig_density(cases, copd, fig)
    dr = fig_drivers(cases, hists, copd, pooled, fig)
    fpr = fp_table(cases, fig)
    md_table(fpr, [("Predicted structure", "predicted_structure", str)] + [(f"#{i}", f"top{i}", str) for i in (1, 2, 3, 4)], md / "clin_false_positive.md")
    f3 = lambda x: f"{x:.2f}"
    pc = lambda x: f"{100 * x:.0f}%"
    md_table(ag, [("Structure", "structure", str), ("Dice, synthetic val (in-domain)", "dice_synthetic_val_median", f3),
                  ("TS vs phantom labels (definition ceiling)", "ts_vs_phantom_median", f3), ("Dice, clinical (median)", "dice_clinical_median", f3),
                  ("Missed (of TS volume)", "missed_frac_median", pc), ("Extra (of TS volume)", "extra_frac_median", pc)], md / "clin_agreement.md")
    md_table(cf, [("TS structure", "structure", str), ("Scans", "n_scans", str), ("Predicted as itself (mean)", "correct_class_mean", pc),
                  ("Most common wrong prediction", "most_common_wrong", str), ("Its share (mean)", "wrong_fraction_mean", pc),
                  ("Scans where it is the top error", "scans_with_this_as_top_wrong", str)], md / "clin_confusion.md")
    print(json.dumps(dr, indent=1))


if __name__ == "__main__":
    run(*sys.argv[1:4])
