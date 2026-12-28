"""Phase II figures and markdown tables from the small evidence files in reports/e05/phase2 (phase2_summary.py).

usage: python phase2_figs.py <reports/e05/phase2> <figure dir> <markdown dir>
"""
import csv, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "savefig.facecolor": "white",
                     "axes.titlesize": 12.5, "legend.frameon": False})
COL = {"unet": "#257de0", "b3": "#6f6f6f", "b0": "#b0b0b0", "population": "#000000", "label": "#c76b29", "true": "#000000"}
LAB = {"unet": "3D U-Net", "b3": "Intensity map (B3)", "b0": "CT as 1+HU/1000", "population": "Population mean",
       "label": "Class-mean density", "true": "Truth"}
CCOL = {"copd": "#257de0", "lunglesions": "#e08a25", "liverlesions": "#2a9d6f"}
CNAME = {"copd": "COPD", "lunglesions": "LungLesions", "liverlesions": "LiverLesions"}
NICE = {"lungs": "Lungs (whole)", "emphysema": "Emphysema", "lung_parenchyma": "Lung parenchyma", "pulmonary_vessels": "Pulmonary vessels",
        "airways": "Airways", "aorta": "Aorta / blood pool", "esophagus": "Esophagus", "soft_tissue_muscle": "Muscle and viscera",
        "body_fat": "Fat", "skin": "Skin", "spine": "Spine", "spine_trabecular": "Spine, trabecular", "ribs": "Ribs",
        "ribs_trabecular": "Ribs, trabecular", "scapulae": "Scapulae", "sternum": "Sternum", "lung_lesion": "Lung lesions",
        "liver": "Liver", "liver_lesion": "Liver lesions", "spleen": "Spleen", "kidney": "Kidney", "pancreas": "Pancreas",
        "stomach": "Stomach", "gall_bladder": "Gall bladder", "small_intestine": "Small intestine", "cartilage": "Cartilage / discs",
        "bronchi_wall": "Bronchial wall"}
CORE = ["lungs", "emphysema", "lung_parenchyma", "pulmonary_vessels", "aorta", "esophagus", "soft_tissue_muscle", "body_fat",
        "spine_trabecular", "ribs_trabecular", "sternum", "scapulae", "lung_lesion", "liver", "liver_lesion", "spleen", "kidney", "pancreas"]
TEXTURE = ["lung_parenchyma", "spine_trabecular", "ribs_trabecular"]


def read(p):
    out = []
    for r in csv.DictReader(open(p)):
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
        out.append(r)
    return out


def sel(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def one(rows, **kw):
    s = sel(rows, **kw)
    return s[0] if s else None


def save(fig, d, name):
    for ext in ("png", "pdf"):
        fig.savefig(d / f"{name}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


f3 = lambda v: "–" if v is None or v != v else f"{v:.3f}"
f4 = lambda v: "–" if v is None or v != v else f"{v:.4f}"
f2 = lambda v: "–" if v is None or v != v else f"{v:.2f}"


def md(rows, cols, path):
    s = "| " + " | ".join(c[0] for c in cols) + " |\n|" + "|".join("---" if i == 0 else "---:" for i in range(len(cols))) + "|\n"
    for r in rows:
        s += "| " + " | ".join(f(r.get(k)) if callable(f) else str(r.get(k)) for _, k, f in cols) + " |\n"
    path.write_text(s)


# ------------------------------------------------------------------ resampling / native audit
def fig_native(nat, figd, mdd):
    orgs = [o for o in ["lung_parenchyma", "spine_trabecular", "ribs_trabecular", "sternum", "emphysema", "soft_tissue_muscle",
                        "pulmonary_vessels", "skin", "airways"] if sel(nat, organ=o)]
    rows = []
    for o in orgs:
        r = {}
        for w in ("all", "interior"):
            s = sel(nat, organ=o, voxels=w)
            for k in ("native_sd", "grid_sd", "floor_mae", "unet_native_mae", "native_p5", "native_p95", "grid_p5", "grid_p95", "floor_bias"):
                r[f"{w}_{k}"] = float(np.median([x[k] for x in s]))
        r["organ"] = NICE[o]
        r["sd_ratio_interior"] = r["interior_grid_sd"] / r["interior_native_sd"] if r["interior_native_sd"] > 1e-3 else np.nan
        rows.append(r)
    md(rows, [("Tissue", "organ", None), ("SD at 0.25 mm", "interior_native_sd", f3), ("SD at 0.6 mm", "interior_grid_sd", f3),
              ("SD kept", "sd_ratio_interior", f2), ("Floor MAE, interior", "interior_floor_mae", f3), ("U-Net MAE vs 0.25 mm, interior", "interior_unet_native_mae", f3),
              ("Floor MAE, all voxels", "all_floor_mae", f3), ("U-Net MAE vs 0.25 mm, all", "all_unet_native_mae", f3)], mdd / "p2_native.md")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    y = np.arange(len(rows))
    for j, (w, title) in enumerate((("interior", "Interior voxels (> 0.6 mm inside, pure)"), ("all", "All voxels"))):
        fl = [r[f"{w}_floor_mae"] for r in rows]; un = [r[f"{w}_unet_native_mae"] for r in rows]
        ax[j].barh(y + 0.2, fl, 0.38, color="#9a9a9a", label="Perfect 0.6 mm estimate (resampling floor)")
        ax[j].barh(y - 0.2, un, 0.38, color=COL["unet"], label="3D U-Net")
        ax[j].set_yticks(y, [r["organ"] for r in rows] if j == 0 else [""] * len(rows)); ax[j].invert_yaxis()
        ax[j].set_xlabel("MAE against the 0.25 mm phantom (g/cm³)"); ax[j].set_title(title)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=10.5, bbox_to_anchor=(0.5, -0.06))
    save(fig, figd, "p2_native_floor")
    return rows


# ------------------------------------------------------------------ organ overview and erosion
def fig_erosion(pat, figd):
    orgs = ["pulmonary_vessels", "emphysema", "lungs", "soft_tissue_muscle", "body_fat", "aorta", "esophagus", "spine_trabecular", "sternum"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
    for j, c in enumerate(("copd", "lunglesions", "liverlesions")):
        for o in orgs + (["lung_lesion"] if c == "lunglesions" else ["liver", "liver_lesion", "kidney"] if c == "liverlesions" else []):
            s = sorted(sel(pat, cohort=c, organ=o, method="unet"), key=lambda r: r["erode_mm"])
            if len(s) < 2:
                continue
            ax[j].plot([r["erode_mm"] for r in s], [r["voxel_mae_median"] for r in s], marker="o", lw=1.6, ms=4, label=NICE[o])
            ax[j].annotate(NICE[o], (s[-1]["erode_mm"], s[-1]["voxel_mae_median"]), xytext=(4, 0), textcoords="offset points", fontsize=8.5, va="center")
        ax[j].set_yscale("log"); ax[j].set_title(CNAME[c]); ax[j].set_xlabel("Boundary excluded (mm)"); ax[j].set_xlim(-0.2, 4.6)
    ax[0].set_ylabel("U-Net voxel MAE, median subject (g/cm³)")
    save(fig, figd, "p2_erosion")


def table_organs(pat, mdd):
    for c in ("copd", "lunglesions", "liverlesions"):
        rows = []
        for o in NICE:
            u0, u1 = one(pat, cohort=c, organ=o, method="unet", erode_mm=0.0), one(pat, cohort=c, organ=o, method="unet", erode_mm=1.2)
            if u0 is None:
                continue
            g = lambda m, e: (one(pat, cohort=c, organ=o, method=m, erode_mm=e) or {}).get("voxel_mae_median")
            rows.append(dict(organ=NICE[o], dice=u0["dice_median"], mae=u0["voxel_mae_median"], rmse=u0["voxel_rmse_median"], bias=u0["bias_mean"],
                             mae12=u1["voxel_mae_median"] if u1 else np.nan, pop=g("population", 1.2), lab=g("label", 1.2), b3=g("b3", 1.2)))
        md(rows, [("Tissue", "organ", None), ("Dice", "dice", f3), ("MAE", "mae", f4), ("RMSE", "rmse", f4), ("Bias", "bias", f4),
                  ("MAE > 1.2 mm", "mae12", f4), ("Population mean > 1.2 mm", "pop", f4), ("Class-mean density > 1.2 mm", "lab", f4),
                  ("B3 > 1.2 mm", "b3", f4)], mdd / f"p2_organs_{c}.md")


# ------------------------------------------------------------------ inter-patient
def fig_interpatient(pat, sub, figd, mdd):
    E = 1.2
    rows, items = [], []
    for c in ("copd", "lunglesions", "liverlesions"):
        for o in CORE:
            u = one(pat, cohort=c, organ=o, method="unet", erode_mm=E); p = one(pat, cohort=c, organ=o, method="population", erode_mm=E)
            if u is None or u["true_between_sd"] < 1e-3 or u["n_subjects"] < 5:
                continue
            ct = one(pat, cohort=c, organ=o, method="b0", erode_mm=E)
            rows.append(dict(cohort=CNAME[c], organ=NICE[o], n=int(u["n_subjects"]), sd=u["true_between_sd"], r=u["r"], slope=u["slope"],
                             ci=f"{u['slope']:.2f} [{u['slope_lo']:.2f}, {u['slope_hi']:.2f}]", r2=u["r2"], vr=u["var_ratio"],
                             mae_u=u["mae_subject_mean"], mae_p=p["mae_subject_mean"], slope_ct=ct["slope"] if ct else np.nan, r_ct=ct["r"] if ct else np.nan))
            items.append((c, o, u))
    md(rows, [("Cohort", "cohort", None), ("Tissue", "organ", None), ("n", "n", str), ("True SD between subjects", "sd", f4), ("r", "r", f2),
              ("Slope [95% CI]", "ci", None), ("R²", "r2", f2), ("Variance ratio", "vr", f2), ("Subject-mean MAE, U-Net", "mae_u", f4),
              ("Subject-mean MAE, population mean", "mae_p", f4), ("Slope, CT 1+HU/1000", "slope_ct", f2)], mdd / "p2_interpatient.md")
    fig, ax = plt.subplots(1, 2, figsize=(12, 0.34 * len(items) + 1.6), sharey=True, gridspec_kw=dict(width_ratios=[1.4, 1]))
    y = np.arange(len(items))[::-1]
    for yi, (c, o, u) in zip(y, items):
        ax[0].plot([u["slope_lo"], u["slope_hi"]], [yi, yi], color=CCOL[c], lw=2)
        ax[0].plot(u["slope"], yi, "o", color=CCOL[c], mec="white", ms=7)
        ax[1].plot(np.clip(u["var_ratio"], 0, 2), yi, "o", color=CCOL[c], mec="white", ms=7)
    prev = None
    for yi, (c, o, u) in zip(y, items):
        if c != prev:
            for a in ax:
                a.axhline(yi + 0.5, color="#e5e5e5", lw=1, zorder=0)
            ax[1].text(1.98, yi + 0.15, CNAME[c], ha="right", va="bottom", fontsize=10.5, color=CCOL[c], fontweight="bold")
            prev = c
        if u["var_ratio"] > 2:
            ax[1].annotate(f"{u['var_ratio']:.1f}", (2, yi), xytext=(-6, 0), textcoords="offset points", ha="right", va="center", fontsize=9)
    for a, x in ((ax[0], 1), (ax[1], 1)):
        a.axvline(x, color="#bbbbbb", lw=1, zorder=0); a.axvline(0, color="#dddddd", lw=1, zorder=0)
    ax[0].set_yticks(y, [f"{NICE[o]}" for c, o, u in items]); ax[0].set_xlim(-1.3, 1.6)
    ax[0].set_xlabel("Slope of predicted on true subject mean (1 = recovered, 0 = population value)")
    ax[1].set_xlabel("Predicted / true between-subject variance"); ax[1].set_xlim(0, 2)
    ax[0].legend(handles=[plt.Line2D([], [], color=CCOL[c], marker="o", lw=2, label=CNAME[c]) for c in CCOL], loc="lower left", fontsize=10)
    ax[0].set_title("Subject means, voxels > 1.2 mm inside the organ")
    save(fig, figd, "p2_interpatient")
    return rows


# ------------------------------------------------------------------ distributions and spatial scales
def fig_scales(bands, acf, figd, mdd):
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.2), sharex=True)
    xs = ["0–0.6", "0.6–1.2", "1.2–2.4", "2.4–4.8", "> 4.8"]
    rows = []
    for j, o in enumerate(TEXTURE):
        for m in ("unet", "b0", "b3"):
            s = sel(bands, cohort="copd", organ=o, method=m)
            R = np.array([[x["r"] for x in s if x["band"] == b] for b in range(5)]); S = np.array([[x["sd_ratio"] for x in s if x["band"] == b] for b in range(5)])
            ax[0, j].plot(range(5), R.mean(1), marker="o", color=COL[m], lw=2, label=LAB[m])
            ax[1, j].plot(range(5), S.mean(1), marker="o", color=COL[m], lw=2)
            if m == "unet":
                for b in range(5):
                    rows.append(dict(organ=NICE[o], band=xs[b], r=R[b].mean(), rmin=R[b].min(), sdr=S[b].mean()))
        ax[0, j].set_title(NICE[o]); ax[0, j].set_ylim(-0.05, 1); ax[1, j].axhline(1, color="#bbbbbb", lw=1, zorder=0)
        ax[1, j].set_xticks(range(5), xs, rotation=0, fontsize=9.5); ax[1, j].set_xlabel("Spatial band: Gaussian σ range (mm)")
        ax[1, j].set_ylim(0, 2.2)
    ax[0, 0].set_ylabel("r with truth (band-pass, interior)"); ax[1, 0].set_ylabel("SD ratio (predicted / true)")
    ax[0, 0].legend(fontsize=10, loc="upper left")
    save(fig, figd, "p2_scales")
    md(rows, [("Tissue", "organ", None), ("Band σ (mm)", "band", None), ("r, mean", "r", f2), ("r, worst subject", "rmin", f2), ("SD ratio", "sdr", f2)], mdd / "p2_scales.md")
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for j, o in enumerate(TEXTURE):
        for m in ("true", "unet", "b0"):
            s = sel(acf, cohort="copd", organ=o, field=m)
            L = sorted({x["lag_mm"] for x in s})
            ax[j].plot(L, [np.mean([x["acf"] for x in s if x["lag_mm"] == l]) for l in L], marker="o", color=COL[m], lw=2, label=LAB[m])
        ax[j].set_title(NICE[o]); ax[j].set_xlabel("Lag (mm)"); ax[j].axhline(0, color="#dddddd", lw=1)
    ax[0].set_ylabel("Autocorrelation of centred density"); ax[0].legend(fontsize=10)
    save(fig, figd, "p2_acf")


def fig_distributions(dist, figd, mdd):
    rows = []
    for c in ("copd", "lunglesions", "liverlesions"):
        for o in TEXTURE + ["lungs", "emphysema", "liver", "spleen"]:
            s = sel(dist, cohort=c, organ=o, erode_mm=1.2)
            if not s or np.median([x["true_p95"] - x["true_p5"] for x in s]) < 0.01:
                continue                                   # constant-density tissue: no distribution to compare
            m = lambda k: float(np.median([x[k] for x in s]))
            rows.append(dict(cohort=CNAME[c], organ=NICE[o], **{k: m(k) for k in ("true_p5", "true_p50", "true_p95", "unet_p5", "unet_p50", "unet_p95", "w1")},
                             width_ratio=m("unet_p95") - m("unet_p5") if False else (np.median([(x["unet_p95"] - x["unet_p5"]) / max(x["true_p95"] - x["true_p5"], 1e-4) for x in s]))))
    md(rows, [("Cohort", "cohort", None), ("Tissue", "organ", None), ("True P5", "true_p5", f3), ("True P50", "true_p50", f3), ("True P95", "true_p95", f3),
              ("U-Net P5", "unet_p5", f3), ("U-Net P50", "unet_p50", f3), ("U-Net P95", "unet_p95", f3), ("P5–P95 width ratio", "width_ratio", f2),
              ("Wasserstein-1", "w1", f4)], mdd / "p2_distributions.md")


def fig_lung_regression(J, figd):
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    c0 = (np.arange(120) + 0.5) * 0.01
    for j, c in enumerate(("copd", "lunglesions", "liverlesions")):
        for e, ls in (("0.0", ":"), ("1.2", "-")):
            H = J[f"{c}|{e}"].astype(float)
            n = H.sum(1); ok = n > 200
            mean = (H * c0[None]).sum(1) / np.maximum(n, 1)
            ax[j].plot(c0[ok], mean[ok], ls, color=CCOL[c], lw=2, label="all voxels" if e == "0.0" else "> 1.2 mm inside")
        ax[j].plot([0, 1.1], [0, 1.1], color="#bbbbbb", lw=1, zorder=0)
        ax[j].set_xlim(0, 1.1); ax[j].set_ylim(0, 1.1); ax[j].set_title(CNAME[c]); ax[j].set_xlabel("True density (g/cm³)")
    ax[0].set_ylabel("Mean U-Net density given truth"); ax[0].legend(fontsize=10, loc="upper left")
    save(fig, figd, "p2_lung_regression")


# ------------------------------------------------------------------ disease
def fig_disease(sub, les, figd, mdd):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4), gridspec_kw=dict(wspace=0.38))
    # COPD severity: emphysema % vs errors
    fr, mae, bias_e, sl = [], [], [], []
    for s in sorted({r["subject"] for r in sel(sub, cohort="copd")}):
        L = one(sub, cohort="copd", subject=s, organ="lungs", method="unet", erode_mm=0.0); Em = one(sub, cohort="copd", subject=s, organ="emphysema", method="unet", erode_mm=0.0)
        Ei = one(sub, cohort="copd", subject=s, organ="emphysema", method="unet", erode_mm=1.2)
        fr.append(100 * (Em["n"] if Em else 0) / L["n"]); mae.append(L["mae"]); bias_e.append(Ei["bias"] if Ei else np.nan); sl.append(Ei["true_mean"] if Ei else np.nan)
    fr, mae, bias_e, sl = map(np.array, (fr, mae, bias_e, sl))
    ax[0].scatter(fr, mae, s=55, color=CCOL["copd"], edgecolor="white", zorder=3)
    ax[0].set_xlabel("Emphysema, % of lung volume"); ax[0].set_ylabel("Lung voxel MAE (g/cm³)"); ax[0].set_title("COPD: error vs severity")
    ok = np.isfinite(bias_e)
    ax[1].scatter(sl[ok], bias_e[ok], s=55, color=CCOL["copd"], edgecolor="white", zorder=3)
    ax[1].axhline(0, color="#bbbbbb", lw=1)
    ax[1].set_xlabel("True emphysema density (g/cm³)"); ax[1].set_ylabel("U-Net bias, emphysema interior")
    ax[1].set_title("COPD: emphysema density bias")
    # lesion contrast
    L = [r for r in les if r["lesion"] == "lung_lesion"]
    ct = np.array([r["true_all"] - r["true_ring"] for r in L]); cu = np.array([r["unet_all"] - r["unet_ring"] for r in L]); v = np.array([r["vol_mm3"] for r in L])
    sc = ax[2].scatter(v, cu / ct, s=50, color=CCOL["lunglesions"], edgecolor="white", zorder=3, label="Lung lesions (LungLesions)")
    Lv = [r for r in les if r["lesion"] == "liver_lesion"]
    ax[2].axhline(1, color="#bbbbbb", lw=1); ax[2].set_xscale("log"); ax[2].set_ylim(0, 1.2)
    ax[2].set_xlabel("Lesion volume (mm³)"); ax[2].set_ylabel("Predicted / true lesion–lung contrast"); ax[2].set_title("Lung lesions: contrast vs size")
    save(fig, figd, "p2_disease")
    rc = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    small = v < 30
    lvt = np.array([r["true_all"] - r["true_ring"] for r in Lv]); lvu = np.array([r["unet_all"] - r["unet_ring"] for r in Lv]); lvb = np.array([r["b0_all"] - r["b0_ring"] for r in Lv])
    out = dict(copd_r_severity_lungmae=rc(fr, mae), copd_r_density_bias=rc(sl[ok], bias_e[ok]), copd_slope_bias=float(np.polyfit(sl[ok], bias_e[ok], 1)[0]),
               lung_lesions=len(L), lung_large_ratio=float(np.median(cu[~small] / ct[~small])), lung_small_ratio=float(np.median(cu[small] / ct[small])),
               lung_n_small=int(small.sum()), lung_vessel_frac=float(np.median([r["pfrac_vessel"] for r in L if r["vol_mm3"] >= 30])),
               liver_lesions=len(Lv), liver_true_contrast_range=[float(lvt.min()), float(lvt.max())], liver_r_unet_true=rc(lvt, lvu),
               liver_r_unet_ct=rc(lvb, lvu), liver_mean_abs_true=float(np.abs(lvt).mean()), liver_mean_abs_unet=float(np.abs(lvu).mean()),
               liver_mean_unet_minus_true=float((lvu - lvt).mean()))
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.scatter(lvt, lvu, s=50, color=CCOL["liverlesions"], edgecolor="white", zorder=3)
    lim = [-0.07, 0.03]; ax.plot(lim, lim, color="#bbbbbb", lw=1); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("True lesion – liver density (g/cm³)"); ax.set_ylabel("U-Net lesion – liver density (g/cm³)"); ax.set_title("Liver lesions (LiverLesions)")
    save(fig, figd, "p2_liver_lesions")
    return out


# ------------------------------------------------------------------ external
def fig_external(ext, figd, mdd):
    if not ext:
        return None
    G = {"ctrate": ("control", "emphysema"), "merlin": ("control", "steatosis")}
    gc = {"control": "#8a8a8a", "emphysema": "#c0392b", "steatosis": "#c0392b"}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    L = [r for r in ext if r["cohort"] == "ctrate" and r["organ"] == "lungs"]
    for g in G["ctrate"]:
        s = [r for r in L if r["group"] == g]
        ax[0].scatter([100 * r["laa950"] for r in s], [100 * r["pred_low"] for r in s], s=50, color=gc[g], edgecolor="white", label=f"{g} (n={len(s)})", zorder=3)
    hi = max(100 * max(r["laa950"] for r in L), 100 * max(r["pred_low"] for r in L)) * 1.05
    ax[0].plot([0, hi], [0, hi], color="#bbbbbb", lw=1, zorder=0)
    ax[0].set_xlabel("CT: % lung below −950 HU"); ax[0].set_ylabel(f"U-Net: % lung below 0.173 g/cm³"); ax[0].set_title("CT-RATE emphysema"); ax[0].legend(fontsize=10)
    for g in G["ctrate"]:
        s = [r for r in L if r["group"] == g]
        ax[1].scatter([r["hu_mean"] for r in s], [r["rho_mean"] for r in s], s=50, color=gc[g], edgecolor="white", zorder=3)
    xx = np.array([-900, -650]); ax[1].plot(xx, 1 + xx / 1000, color="#bbbbbb", lw=1, label="1 + HU/1000")
    ax[1].set_xlabel("Mean lung HU"); ax[1].set_ylabel("Mean predicted lung density (g/cm³)"); ax[1].set_title("CT-RATE lungs"); ax[1].legend(fontsize=10)
    V = [r for r in ext if r["cohort"] == "merlin" and r["organ"] == "liver"]
    for g in G["merlin"]:
        s = [r for r in V if r["group"] == g]
        ax[2].scatter([r["hu_median"] for r in s], [r["rho_median"] for r in s], s=50, color=gc[g], edgecolor="white", label=f"{g} (n={len(s)})", zorder=3)
    ax[2].set_xlabel("Median liver HU"); ax[2].set_ylabel("Median predicted liver density (g/cm³)"); ax[2].set_title("Merlin liver"); ax[2].legend(fontsize=10)
    save(fig, figd, "p2_external")
    rows = []
    summ = {}
    for c, org, keys in (("ctrate", "lungs", ["laa950", "pred_low", "pred_emph_class", "hu_mean", "rho_mean", "hu_p15", "slope_rho_hu"]),
                         ("ctrate", "muscle", ["hu_median", "rho_median"]), ("ctrate", "aorta", ["hu_median", "rho_median"]),
                         ("ctrate", "liver", ["hu_median", "rho_median"]),
                         ("merlin", "liver", ["hu_median", "rho_median", "slope_rho_hu"]), ("merlin", "spleen", ["hu_median", "rho_median"]),
                         ("merlin", "aorta", ["hu_median", "rho_median"]), ("merlin", "muscle", ["hu_median", "rho_median"])):
        for k in keys:
            vals = {g: [r[k] for r in ext if r["cohort"] == c and r["organ"] == org and r["group"] == g and r.get(k) not in (None, "")] for g in G[c]}
            if not all(vals.values()):
                continue
            a, b = np.array(vals[G[c][0]], float), np.array(vals[G[c][1]], float)
            d = np.median(b) - np.median(a)
            bs = [np.median(np.random.default_rng(i).choice(b, len(b))) - np.median(np.random.default_rng(10 ** 6 + i).choice(a, len(a))) for i in range(4000)]
            rows.append(dict(cohort={"ctrate": "CT-RATE", "merlin": "Merlin"}[c], organ=org, measure=k, ctl=float(np.median(a)), pos=float(np.median(b)),
                             diff=float(d), ci=f"[{np.percentile(bs, 2.5):.4g}, {np.percentile(bs, 97.5):.4g}]", n=f"{len(a)}/{len(b)}"))
            summ[f"{c}|{org}|{k}"] = rows[-1]
    md(rows, [("Cohort", "cohort", None), ("Tissue", "organ", None), ("Measure", "measure", None), ("n control / disease", "n", None),
              ("Control, median", "ctl", lambda v: f"{v:.4g}"), ("Disease, median", "pos", lambda v: f"{v:.4g}"),
              ("Difference", "diff", lambda v: f"{v:+.4g}"), ("95% CI", "ci", None)], mdd / "p2_external.md")
    # pooled relation density vs HU across cases (does density follow attenuation?)
    for c, org in (("ctrate", "lungs"), ("merlin", "liver"), ("merlin", "spleen"), ("ctrate", "muscle")):
        s = [r for r in ext if r["cohort"] == c and r["organ"] == org]
        if len(s) > 4:
            x, y = np.array([r["hu_median"] for r in s]), np.array([r["rho_median"] for r in s])
            summ[f"{c}|{org}|across_case_slope_per_100HU"] = float(np.polyfit(x, y, 1)[0] * 100); summ[f"{c}|{org}|across_case_r"] = float(np.corrcoef(x, y)[0, 1])
    return summ


def main(src, figd, mdd):
    src, figd, mdd = Path(src), Path(figd), Path(mdd)
    figd.mkdir(parents=True, exist_ok=True); mdd.mkdir(parents=True, exist_ok=True)
    pat, sub = read(src / "organ_patient.csv"), read(src / "organ_subject.csv")
    import json
    out = {}
    fig_native(read(src / "native_resampling.csv"), figd, mdd)
    fig_erosion(pat, figd); table_organs(pat, mdd)
    fig_interpatient(pat, sub, figd, mdd)
    fig_scales(read(src / "spatial_bands.csv"), read(src / "spatial_acf.csv"), figd, mdd)
    fig_distributions(read(src / "organ_distribution.csv"), figd, mdd)
    fig_lung_regression(dict(np.load(src / "joint_lungs.npz")), figd)
    out["disease"] = fig_disease(sub, read(src / "lesions.csv"), figd, mdd)
    out["external"] = fig_external(read(src / "external_measures.csv") if (src / "external_measures.csv").exists() else [], figd, mdd)
    json.dump(out, open(src / "phase2_derived.json", "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main(*sys.argv[1:4])
