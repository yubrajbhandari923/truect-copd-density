"""CVIT presentation assets (2026-12-17): standalone images for Google Slides + the ICRU 46 density comparison.

usage:
  python cvit_assets.py public <pres_npz_dir> <acc_dir> <out_dir> <md_dir>
        pres_npz_dir: pres_data.py case outputs ($W/results/e05/pres); acc_dir: <cohort>/u5a_wide__<sid>.npz copied from
        $W/results/e05/cohort_eval_noshell/<cohort>/acc (per-class voxel sums, shell-corrected eval region).
        Also reads reports/e05/realct/realct_organ_per_case.csv and reports/e05/pres/tables.json (anonymised clinical data).
  python cvit_assets.py real_ts <private_case_dir>       (cluster) TotalSegmentator meshes of one clinical case -> mesh_ts.npz
  python cvit_assets.py real <private_case_dir>          (cluster) clinical assets, written into the private dir only
  python cvit_assets.py test

No model is run here. Model = u5a_wide (frozen). Only validation phantoms (COPD) and the zero-shot cohorts are shown.
Density colour scale is identical everywhere: magma, PowerNorm(gamma 0.5) on 0-1.6 g/cm3.
"""
import csv, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import Normalize, PowerNorm  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

from pres_figs import CLASSES, COHORT, CTW, MAT, MAT_CMAP, R3D, R3D_LABEL, ext_of, mat_index, render3d  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DNORM, DCMAP = PowerNorm(0.5, 0, 1.6), "magma"
DTICKS = [0, 0.1, 0.3, 0.6, 1.0, 1.6]
TXT = "#333333"
UP = 4  # slice images are upsampled 4x (0.6 mm voxels -> 0.15 mm pixels) so they stay sharp on a slide

# ------------------------------------------------------------------ ICRU Report 46 (1992), adult values, Table A1.
# Not read in the original (paywalled). Every value below is taken from a secondary source that attributes it to ICRU 46
# explicitly; the source is recorded with the value. No value is substituted from another reference.
ICRU = {  # tissue: (density g/cm3, ICRU 46 entry, verification source, comparable?)
    "muscle": (1.05, "Muscle, skeletal (adult #2)", "FitzGerald et al. 2017, Med Phys, doi:10.1002/mp.12617, Table 1 (all data from ICRU 46)"),
    "adipose": (0.95, "Adipose tissue (adult #2)", "FitzGerald et al. 2017, Table 1"),
    "blood": (1.06, "Blood, whole (adult)", "FitzGerald et al. 2017, Table 1"),
    "lung": (0.26, "Lung, inflated (commonly tabulated with ICRU 44/46; ICRU 46 lung tissue itself = 1.05, deflated)",
             "QRM ICRU-tissue catalogue ('acc. to ICRU 44 and 46'); not confirmed in ICRU 46 itself"),
    "liver": (1.06, "Liver (adult #2)", "FitzGerald et al. 2017, Table 1"),
    "kidney": (1.05, "Kidney (adult #2)", "FitzGerald et al. 2017, Table 1"),
    "cortical": (1.92, "Cortical bone (adult)", "ICRP Publication 110 (2009), Table 4.1: mineral bone 1.92, density from ICRU 1992"),
    "trabecular": (1.18, "Spongiosa (adult; 33% cortical bone + 67% marrow by mass)",
                   "Sinclair, Pafundi & Bolch, DOE NEER final report 2010 (OSTI 978474): 'ICRU Report 46, Table A1 ... spongiosa 1.18'"),
}
TISSUES = [  # key, panel title, phantom classes (pure voxels), clinical column (TotalSegmentator organ, eroded) or None
    ("muscle", "Skeletal muscle", ["muscle"], "autochthon"),
    ("adipose", "Adipose tissue", ["body"], None),
    ("blood", "Blood (aorta)", ["aorta"], "aorta"),
    ("lung", "Lung (parenchyma + emphysema)", ["lung_parenchyma", "emphysema", "lung"], "lungs"),
    ("liver", "Liver", ["liver"], "liver"),
    ("kidney", "Kidney", ["kidney"], None),
    ("cortical", "Cortical bone labels (pure voxels: rib cortex)", ["ribs_cortical", "spine_cortical", "sternum", "scapulas"], None),
    ("trabecular", "Trabecular bone / spongiosa", ["ribs_trabecular", "spine_trabecular", "sternum_trabecular", "scapulas_trabecular"], "spine"),
]
C30 = CLASSES + ["lung_lesion", "liver", "liver_lesion", "pancreas", "stomach", "spleen", "gall_bladder", "kidney",
                 "small_intestine", "bronchi_wall", "cartilage"]  # cohort class order (targets/<sid>/meta.json)
MIN_PURE = 100  # pure voxels a subject needs for a tissue value
CLIN = "#6a4ce2"
SOURCES = [(c, k) for c in COHORT for k in ("truth", "pred")] + [("clinical", "pred")]


def src_label(c, k):
    if c == "clinical":
        return "Clinical CT · 3D U-Net"
    return f"{COHORT[c][0]} · {'phantom truth' if k == 'truth' else '3D U-Net'}"


# ------------------------------------------------------------------ image helpers
def body_crop(mask, pad=6, trim=0):
    r, c = np.nonzero(mask)
    return slice(max(r.min() - pad, 0) + trim, r.max() + pad + 1 - trim), slice(max(c.min() - pad, 0), c.max() + pad + 1)


CO_TRIM = 8  # coronal views: drop the first/last 8 slices of the reconstructed slab (edge artefacts)


def rgba_ct(ct, mask):
    x = plt.get_cmap(CTW["cmap"])(Normalize(CTW["vmin"], CTW["vmax"])(ct)); x[..., 3] = mask; return x


def rgba_mat(cls, names, mask):
    x = MAT_CMAP(mat_index(cls, names, mask) / 10.0); x[..., 3] = mask; return x


def rgba_dens(d, mask):
    x = plt.get_cmap(DCMAP)(DNORM(np.clip(np.nan_to_num(d.astype(np.float32)), 0, 1.6))); x[..., 3] = mask; return x


def save_rgba(x, path, aspect=1.0, nearest=False):
    """Write <path>.png (white background) and <path>_transparent.png at UP x pixel size (physical aspect kept)."""
    zy = UP * aspect
    if nearest:
        r = np.repeat(np.repeat(x, UP, 1), max(int(round(zy)), 1), 0)
    else:
        r = np.clip(ndi.zoom(x, (zy, UP, 1), order=1), 0, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(path.with_name(path.name + "_transparent.png"), r)
    w = r[..., :3] * r[..., 3:] + (1 - r[..., 3:])
    plt.imsave(path.with_name(path.name + ".png"), w)


def save_fig(fig, path, transparent_too=True, vector=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_name(path.name + ".png"), dpi=300, bbox_inches="tight", facecolor="white")
    if transparent_too:
        fig.savefig(path.with_name(path.name + "_transparent.png"), dpi=300, bbox_inches="tight", transparent=True)
    if vector:
        fig.savefig(path.with_name(path.name + ".pdf"), bbox_inches="tight")
        fig.savefig(path.with_name(path.name + ".svg"), bbox_inches="tight")
    plt.close(fig)


def render_mesh(z, ext, path, zoom=1.35):
    fig = plt.figure(figsize=(6, 8))
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    render3d(ax, z, ext, "")
    ax.set_box_aspect(tuple(ext[::-1]), zoom=zoom)
    fig.subplots_adjust(0, 0, 1, 1)
    save_fig(fig, path)
    autocrop(path)


def autocrop(path, margin=20):
    """Crop a render pair to the drawn content (alpha of the transparent version). Cropping does not rescale, so renders
    made with the same extent keep the same mm-per-pixel."""
    t = plt.imread(path.with_name(path.name + "_transparent.png"))
    r, c = np.nonzero(t[..., 3] > 0.02)
    box = slice(max(r.min() - margin, 0), r.max() + margin + 1), slice(max(c.min() - margin, 0), c.max() + margin + 1)
    for suf in ("_transparent.png", ".png"):
        f = path.with_name(path.name + suf)
        plt.imsave(f, plt.imread(f)[box])


def legend_3d(keys, path):
    fig = plt.figure(figsize=(7, 0.6))
    fig.legend(handles=[Patch(facecolor=R3D[k][0], edgecolor="#888888", label=R3D_LABEL[k]) for k in keys], loc="center",
               ncol=len(keys), frameon=False, fontsize=12, labelcolor=TXT)
    save_fig(fig, path)


def legend_materials(path, ids=range(1, 11)):
    fig = plt.figure(figsize=(9, 0.9))
    fig.legend(handles=[Patch(facecolor=c, edgecolor="#888888", label=l) for m, l, c in MAT if m in ids], loc="center", ncol=5,
               frameon=False, fontsize=12, labelcolor=TXT)
    save_fig(fig, path)


def colorbar(path, kind):
    fig = plt.figure(figsize=(5, 0.9))
    cax = fig.add_axes([0.08, 0.5, 0.84, 0.22])
    if kind == "density":
        cb = fig.colorbar(plt.cm.ScalarMappable(DNORM, DCMAP), cax=cax, orientation="horizontal", ticks=DTICKS)
        cb.set_label("Mass density (g/cm³)", color=TXT, fontsize=12)
    else:
        cb = fig.colorbar(plt.cm.ScalarMappable(Normalize(CTW["vmin"], CTW["vmax"]), CTW["cmap"]), cax=cax, orientation="horizontal")
        cb.set_label("CT (HU)", color=TXT, fontsize=12)
    cb.ax.tick_params(labelsize=11, colors=TXT); cb.outline.set_linewidth(0.5)
    save_fig(fig, path)


def density_with_colorbar(d, mask, aspect, path, label="Predicted density", trim=CO_TRIM):
    sl = body_crop(mask, trim=trim)
    img = np.where(mask, d.astype(np.float32), np.nan)[sl]
    h, w = img.shape
    fig = plt.figure(figsize=(5, 5 * h * aspect / w + 0.9))
    H = 5 * h * aspect / w + 0.9
    ax = fig.add_axes([0, 0.9 / H, 1, 1 - 0.9 / H]); ax.axis("off")
    cm = plt.get_cmap(DCMAP).copy(); cm.set_bad((1, 1, 1, 0))
    ax.imshow(img, cmap=cm, norm=DNORM, aspect=aspect, interpolation="bilinear")
    cax = fig.add_axes([0.15, 0.45 / H, 0.7, 0.12 / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(DNORM, DCMAP), cax=cax, orientation="horizontal", ticks=DTICKS)
    cb.ax.tick_params(labelsize=9, colors=TXT, length=2); cb.outline.set_linewidth(0.4)
    cb.set_label(f"{label} (g/cm³)", fontsize=10, color=TXT, labelpad=2)
    save_fig(fig, path)


# ------------------------------------------------------------------ 1, 2, 4: phantom slices and renders
CASES = {"copd_21400": "COPD 21400 (validation; severe emphysema, 61% of lung)",
         "copd_14023": "COPD 14023 (validation; highest density MAE of the 10)",
         "lunglesions_22405": "LungLesions 22405 (zero-shot; slice through the largest lung lesion)",
         "liverlesions_pt89": "LiverLesions pt89 (zero-shot; slice through the largest liver lesion)"}


def slice_assets(npz, name, out, view):
    d = np.load(npz / f"{name}_slices.npz")
    names = [str(x) for x in d["names"]]
    m = ndi.binary_fill_holes(d[f"{view}_mask"])
    sl = body_crop(m, trim=CO_TRIM if view == "co" else 0)
    asp = float(d["sp"][0] / d["sp"][1]) if view == "co" else 1.0
    M = m[sl].astype(float)
    save_rgba(rgba_ct(d[f"{view}_ct"][sl], M), out / f"{name}_{view}_ct", asp)
    save_rgba(rgba_mat(d[f"{view}_cls"][sl], names, M), out / f"{name}_{view}_material_truth", asp, nearest=True)
    save_rgba(rgba_mat(d[f"{view}_pred_cls"][sl], CLASSES, M), out / f"{name}_{view}_material_pred", asp, nearest=True)
    save_rgba(rgba_dens(d[f"{view}_density"][sl], M), out / f"{name}_{view}_density_truth", asp)
    save_rgba(rgba_dens(d[f"{view}_pred_density"][sl], M), out / f"{name}_{view}_density_pred", asp)
    return d, m, asp


def phantom_assets(npz, out):
    npz, out = Path(npz), Path(out)
    # 1. motivation (COPD 21400): vertical CT slice, 3D predicted structures, predicted density with colourbar
    s1 = out / "s1_motivation"
    d = np.load(npz / "copd_21400_slices.npz")
    m = ndi.binary_fill_holes(d["co_mask"]); asp = float(d["sp"][0] / d["sp"][1]); sl = body_crop(m, trim=CO_TRIM)
    save_rgba(rgba_ct(d["co_ct"][sl], m[sl].astype(float)), s1 / "copd21400_ct_coronal", asp)
    density_with_colorbar(d["co_pred_density"], m, asp, s1 / "copd21400_density_pred_coronal")
    save_rgba(rgba_dens(d["co_pred_density"][sl], m[sl].astype(float)), s1 / "copd21400_density_pred_coronal_bare", asp)
    pr = np.load(npz / "copd_21400_mesh_pred.npz")
    render_mesh(pr, ext_of(pr), s1 / "copd21400_structures3d_pred")
    # 2. dataset: phantom truth 3D (same camera and scale for all three) + coronal reconstructed CT
    s2 = out / "s2_dataset"
    trio = [("copd", "copd_21400"), ("lunglesions", "lunglesions_22405"), ("liverlesions", "liverlesions_pt89")]
    gts = {n: np.load(npz / f"{n}_mesh_truth.npz") for _, n in trio}
    ext = ext_of(*gts.values())
    for c, n in trio:
        render_mesh(gts[n], ext, s2 / f"{c}_phantom3d_truth")
        dd = np.load(npz / f"{n}_slices.npz")
        mm = ndi.binary_fill_holes(dd["co_mask"]); sl = body_crop(mm, trim=CO_TRIM)
        save_rgba(rgba_ct(dd["co_ct"][sl], mm[sl].astype(float)), s2 / f"{c}_ct_coronal", float(dd["sp"][0] / dd["sp"][1]))
    legend_3d([k for k in R3D if k not in ("liver_lesion",)], s2 / "legend_3d")
    legend_3d(["lungs", "airways", "blood", "bones"], s1 / "legend_3d")
    # 4. cross-cohort qualitative (axial slice; lesion slice for the lesion cohorts)
    s4 = out / "s4_qualitative"
    for n in CASES:
        slice_assets(npz, n, s4, "ax")
    legend_materials(s4 / "legend_materials")
    colorbar(s4 / "colorbar_density", "density")
    colorbar(s4 / "colorbar_ct", "ct")
    colorbar(s1 / "colorbar_density", "density")


# ------------------------------------------------------------------ 3: ICRU comparison
def icru_values(acc_dir):
    """Subject-level mean density per tissue: pure voxels (purity 255) of the phantom truth classes; prediction averaged
    over the same voxels. Clinical: mean U-Net density inside the 2-voxel-eroded TotalSegmentator organ."""
    rows = []
    for c in COHORT:
        for f in sorted((Path(acc_dir) / c).glob("u5a_wide__*.npz")):
            sid = f.stem.split("__")[1]
            z = np.load(f)
            names = CLASSES if len(z["n"]) == 19 else C30
            for t, _, cls, _ in TISSUES:
                idx = [names.index(x) for x in cls if x in names]
                n = z["n_pure"][idx].sum()
                if n < MIN_PURE:
                    continue
                rows.append(dict(tissue=t, source=c, kind="truth", subject=sid, density=float(z["st_pure"][idx].sum() / n), n_voxels=int(n)))
                rows.append(dict(tissue=t, source=c, kind="pred", subject=sid, density=float(z["sp_pure"][idx].sum() / n), n_voxels=int(n)))
    for r in csv.DictReader(open(ROOT / "reports/e05/realct/realct_organ_per_case.csv")):
        assert r["case"].startswith("RealCT-"), "clinical cases must carry anonymous IDs only"
        for t, _, _, col in TISSUES:
            v = r.get(f"{col}_rho_mean_u5a_wide") if col else None
            if v:
                rows.append(dict(tissue=t, source="clinical", kind="pred", subject=r["case"], density=float(v), n_voxels=""))
    return rows


def icru_summary(rows):
    out = []
    for t, title, _, _ in TISSUES:
        ref, entry, srcref = ICRU[t]
        for c, k in SOURCES:
            v = np.array([r["density"] for r in rows if r["tissue"] == t and r["source"] == c and r["kind"] == k])
            if not len(v):
                continue
            out.append(dict(tissue=title, source=src_label(c, k), n=len(v), mean=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else np.nan,
                            median=np.median(v), q1=np.percentile(v, 25), q3=np.percentile(v, 75), min=v.min(), max=v.max(),
                            icru46=ref, icru46_entry=entry, mean_minus_icru_pct=100 * (v.mean() - ref) / ref, icru_source=srcref))
    return out


def icru_figure(rows, path):
    fig, axs = plt.subplots(2, 4, figsize=(20, 9.5), gridspec_kw=dict(wspace=0.08, hspace=0.42))
    rng = np.random.default_rng(0)
    ys = np.arange(len(SOURCES))[::-1]
    for a, (t, title, _, _) in zip(axs.ravel(), TISSUES):
        ref = ICRU[t][0]
        allv = [ref]
        for y, (c, k) in zip(ys, SOURCES):
            v = np.array([r["density"] for r in rows if r["tissue"] == t and r["source"] == c and r["kind"] == k])
            col = CLIN if c == "clinical" else COHORT[c][1]
            if not len(v):
                a.text(0.02, y, "no such tissue", transform=a.get_yaxis_transform(), va="center", fontsize=10, color="#aaaaaa")
                continue
            allv += list(v)
            bp = a.boxplot([v], positions=[y], orientation="horizontal", widths=0.6, showfliers=False, whis=(0, 100), patch_artist=True,
                           medianprops=dict(color="#191919", lw=1.6), whiskerprops=dict(color="#555555"), capprops=dict(color="#555555"),
                           boxprops=dict(edgecolor="#555555"))
            bp["boxes"][0].set_facecolor((1, 1, 1, 0) if k == "truth" else matplotlib.colors.to_rgba(col, 0.18))
            a.scatter(v, y + rng.uniform(-0.18, 0.18, len(v)), s=16, zorder=3, alpha=0.85,
                      facecolor="white" if k == "truth" else col, edgecolor=col, lw=1.1)
        a.axvline(ref, color="#191919", ls="--", lw=1.4, zorder=1)
        lo, hi = min(allv), max(allv)
        pad = 0.08 * (hi - lo) + 0.01
        a.set_xlim(lo - pad, hi + pad)
        a.set_title(f"{title}\nICRU 46: {ref:.2f} g/cm³" + (" (inflated)†" if t == "lung" else ""), fontsize=13)
        a.set_yticks(ys); a.set_ylim(-0.7, len(SOURCES) - 0.3)
        a.set_yticklabels([src_label(c, k) for c, k in SOURCES] if a in axs[:, 0] else [], fontsize=11)
        a.xaxis.grid(True, color="#eeeeee"); a.set_axisbelow(True); a.tick_params(axis="x", labelsize=10)
        a.spines[["top", "right"]].set_visible(False)
    for a in axs[1]:
        a.set_xlabel("Subject mean density (g/cm³)", fontsize=12)
    fig.text(0.5, 0.005, "Dashed line: ICRU Report 46 adult reference (a population reference, not ground truth). Open markers: phantom ground truth; "
             "filled: 3D U-Net. Phantoms: pure voxels of the label; clinical: eroded TotalSegmentator organ.\n"
             "LiverLesions and clinical aorta are contrast-enhanced. Clinical 'trabecular' = whole vertebra. "
             "† 0.26 is the inflated-lung value tabulated with ICRU 44/46; ICRU 46 lung tissue itself is 1.05 (no air).",
             ha="center", va="bottom", fontsize=10.5, color="#666666")
    save_fig(fig, path, transparent_too=False, vector=True)


def clinical_plots(out):
    """3D-U-Net-only clinical summaries (anonymised, aggregate): Dice vs TotalSegmentator, per-scan organ mean density."""
    th = json.load(open(ROOT / "reports/e05/pres/tables.json"))["realct_thorax"]
    org = [("lungs", "Lungs"), ("aorta", "Aorta"), ("spine", "Spine"), ("ribs", "Ribs"), ("esophagus", "Esophagus"), ("sternum", "Sternum"), ("scapula", "Scapula")]
    rng = np.random.default_rng(2)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    rec = []
    for i, (o, lab) in enumerate(org[::-1]):
        items = [(cid, c["dice"][o]["thorax"]) for cid, c in th.items() if o in c["dice"] and c["dice"][o]["thorax"] is not None]
        v = np.array([x[1] for x in items])
        rec += [dict(structure=lab, case=cid, dice_vs_totalsegmentator=x) for cid, x in items]
        ax.boxplot([v], positions=[i], orientation="horizontal", widths=0.55, showfliers=False, whis=(0, 100), patch_artist=True,
                   boxprops=dict(facecolor=matplotlib.colors.to_rgba(CLIN, 0.15), edgecolor="#555555"), medianprops=dict(color="#191919", lw=1.6),
                   whiskerprops=dict(color="#555555"), capprops=dict(color="#555555"))
        ax.scatter(v, i + rng.uniform(-0.17, 0.17, len(v)), s=14, color=CLIN, alpha=0.7, edgecolor="none", zorder=3)
    ax.set_yticks(range(len(org))); ax.set_yticklabels([l for _, l in org[::-1]], fontsize=12)
    ax.set_xlim(0, 1.0); ax.set_xlabel("Dice: 3D U-Net vs TotalSegmentator (agreement, not accuracy)", fontsize=12)
    ax.xaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
    save_fig(fig, out / "clinical_dice", transparent_too=False, vector=True)
    write_csv(out / "clinical_dice.csv", rec)
    rows = list(csv.DictReader(open(ROOT / "reports/e05/realct/realct_organ_per_case.csv")))
    org = [("lungs", "Lungs", "lung"), ("autochthon", "Back muscle", "muscle"), ("aorta", "Aorta (contrast)", "blood"), ("heart", "Heart", None),
           ("liver", "Liver (partly in FOV)", "liver"), ("esophagus", "Esophagus", None), ("spine", "Vertebrae", None), ("ribs", "Ribs", None)]
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    rec = []
    for i, (o, lab, ic) in enumerate(org[::-1]):
        items = [(r["case"], float(r[f"{o}_rho_mean_u5a_wide"])) for r in rows if r.get(f"{o}_rho_mean_u5a_wide")]
        v = np.array([x[1] for x in items])
        rec += [dict(organ=lab, case=cid, mean_pred_density=x) for cid, x in items]
        ax.boxplot([v], positions=[i], orientation="horizontal", widths=0.55, showfliers=False, whis=(0, 100), patch_artist=True,
                   boxprops=dict(facecolor=matplotlib.colors.to_rgba(CLIN, 0.15), edgecolor="#555555"), medianprops=dict(color="#191919", lw=1.6),
                   whiskerprops=dict(color="#555555"), capprops=dict(color="#555555"))
        ax.scatter(v, i + rng.uniform(-0.17, 0.17, len(v)), s=14, color=CLIN, alpha=0.7, edgecolor="none", zorder=3)
        if ic:
            ax.plot([ICRU[ic][0]] * 2, [i - 0.38, i + 0.38], color="#191919", ls="--", lw=1.3, zorder=4)
    ax.set_yticks(range(len(org))); ax.set_yticklabels([l for _, l, _ in org[::-1]], fontsize=12)
    ax.set_xlabel("Mean predicted density per scan (g/cm³)", fontsize=12)
    ax.xaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
    ax.text(0.99, 0.01, "dashed: ICRU 46 reference\n(lung: inflated 0.26)", transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5, color="#666666")
    save_fig(fig, out / "clinical_density", transparent_too=False, vector=True)
    write_csv(out / "clinical_density.csv", rec)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def fmt(x, nd=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def public(npz, acc, out, md):
    out, md = Path(out), Path(md)
    phantom_assets(npz, out)
    rows = icru_values(acc)
    s3 = out / "s3_icru"
    write_csv(s3 / "icru_subject_values.csv", [{**r, "density": round(r["density"], 5)} for r in rows])
    summ = icru_summary(rows)
    write_csv(s3 / "icru_summary.csv", [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in summ])
    write_csv(s3 / "icru46_reference.csv", [dict(tissue=t, density=v[0], icru46_entry=v[1], verified_via=v[2]) for t, v in ICRU.items()])
    icru_figure(rows, s3 / "icru_comparison")
    md.mkdir(parents=True, exist_ok=True)
    s = "| Tissue | Source | n | Mean | SD | Median | ICRU 46 | Mean − ICRU |\n|---|---|---|---|---|---|---|---|\n"
    for r in summ:
        s += f"| {r['tissue']} | {r['source']} | {r['n']} | {fmt(r['mean'])} | {fmt(r['sd'])} | {fmt(r['median'])} | {r['icru46']:.2f} | {r['mean_minus_icru_pct']:+.1f}% |\n"
    (md / "icru.md").write_text(s)
    clinical_plots(out / "s5_clinical")


# ------------------------------------------------------------------ 5: clinical (cluster only, private)
TS_GROUPS = {"lungs": lambda n: n.startswith("lung_"), "airways": lambda n: n == "trachea",
             "blood": lambda n: n in ("aorta", "pulmonary_vein", "pulmonary_artery", "superior_vena_cava", "inferior_vena_cava", "brachiocephalic_trunk")
             or n.startswith(("brachiocephalic_vein", "subclavian_artery", "common_carotid_artery")),
             "bones": lambda n: n.startswith(("vertebrae_", "rib_", "scapula_", "clavicula_", "humerus_")) or n == "sternum"}


def real_ts(case_dir):
    import nibabel as nib
    from nibabel.processing import resample_from_to, resample_to_output
    from organ_dist import DUHS, REAL_TS, to_train, ts_names
    from pres_data import meshes
    from truect.data import WORK
    d = Path(case_dir)
    assert "private" in d.parts, "clinical outputs must stay under $W/private"
    series = dict(l.rstrip("\n").split("\t")[:2] for l in open(WORK / "private/realct_id_map.tsv") if not l.startswith("anon"))[d.name]
    ct06 = resample_to_output(nib.as_closest_canonical(nib.load(DUHS / "images" / f"{series}.nii.gz")), voxel_sizes=0.6, order=1, cval=-1024)
    ctT = to_train(ct06)
    lab = np.asarray(to_train(resample_from_to(nib.load(REAL_TS / series / "total.nii.gz"), ct06, order=0)).dataobj).astype(np.int16)
    body = np.asarray(to_train(resample_from_to(nib.load(REAL_TS / series / "body.nii.gz"), ct06, order=0)).dataobj) > 0
    nm = ts_names()
    vols = {g: np.isin(lab, [i for i, n in nm.items() if f(n)]) & body for g, f in TS_GROUPS.items()}
    sp = tuple(float(s) for s in nib.affines.voxel_sizes(ctT.affine))
    np.savez_compressed(d / "mesh_ts.npz", sp=np.array(sp), **meshes(vols, sp))
    print("mesh_ts", d.name, {g: int(v.sum()) for g, v in vols.items()}, flush=True)


def real(case_dir):
    d = Path(case_dir)
    assert "private" in d.parts, "clinical outputs must stay under $W/private"
    out = d / "cvit_assets"
    z = np.load(d / "slices.npz")
    asp = float(z["sp"][0] / z["sp"][1])
    ct = z["co_ct"]
    lab, _ = ndi.label(ct > -500)
    body = ndi.binary_fill_holes(lab == (np.bincount(lab.ravel())[1:].argmax() + 1))
    sl = body_crop(body, trim=CO_TRIM); M = body[sl].astype(float)
    save_rgba(rgba_ct(ct[sl], M), out / "ct_coronal", asp)
    save_rgba(rgba_mat(z["co_pred_cls"][sl], CLASSES, M), out / "material_pred_coronal", asp, nearest=True)
    save_rgba(rgba_dens(z["co_pred_density"][sl], M), out / "density_pred_coronal_bare", asp)
    density_with_colorbar(z["co_pred_density"], body, asp, out / "density_pred_coronal")
    ts, pr = np.load(d / "mesh_ts.npz"), np.load(d / "mesh_pred.npz")
    ext = ext_of(ts, pr)
    render_mesh(ts, ext, out / "totalseg3d")
    render_mesh(pr, ext, out / "structures3d_pred")
    legend_3d(["lungs", "airways", "blood", "bones"], out / "legend_3d")
    print("real assets", out, sorted(p.name for p in out.iterdir()), flush=True)


def selftest():
    m = np.zeros((20, 30), bool); m[5:10, 8:20] = True
    assert body_crop(m, pad=2) == (slice(3, 12), slice(6, 22))
    x = rgba_dens(np.full((4, 4), 0.4, np.float16), np.ones((4, 4)))
    assert x.shape == (4, 4, 4) and abs(DNORM(0.4) - 0.5) < 1e-9
    rows = [dict(tissue="muscle", source="copd", kind="truth", subject=str(i), density=1.0 + i / 100, n_voxels=1) for i in range(3)]
    s = icru_summary(rows)
    assert len(s) == 1 and abs(s[0]["mean"] - 1.01) < 1e-12 and abs(s[0]["mean_minus_icru_pct"] - 100 * (1.01 - 1.05) / 1.05) < 1e-9
    assert set(t for t, *_ in TISSUES) == set(ICRU)
    print("selftest ok")


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"public": lambda: public(*sys.argv[2:6]), "real_ts": lambda: real_ts(sys.argv[2]), "real": lambda: real(sys.argv[2]),
     "test": selftest}[cmd]()
