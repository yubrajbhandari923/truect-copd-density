"""CVIT presentation figures (white background, large labels, one material palette, g/cm3 throughout).

usage: python pres_figs.py <data_dir> <npz_dir> <out_dir> <md_dir>   all public figures + markdown tables
       python pres_figs.py real <private_case_dir>                     real-CT panels, written next to the private data
       python pres_figs.py test
Inputs (data_dir = reports/e05/pres): tables.json (pres_data.py tables), organ_<cohort>.json (subject x organ metrics,
shell-corrected, u5a_wide + B3B4), u5a_wide_val_75000.json (E02); plus reports/e01/validation.json and
reports/e05/realct/{realct_organ_per_case.csv, dist_summary.csv}. npz_dir: pres_data.py case outputs.
Every figure is written as PNG (300 dpi) and, except the 3D renders, SVG.
"""
import csv, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ['air', 'aorta', 'body', 'emphysema', 'esophagus', 'fissure', 'lung', 'lung_parenchyma', 'muscle',
           'ribs_cortical', 'ribs_trabecular', 'scapulas', 'scapulas_trabecular', 'skin', 'spine_cortical',
           'spine_trabecular', 'sternum', 'sternum_trabecular', 'vessel']  # truect/data.py
MC_OF_CLASS = [1, 9, 2, 5, 4, 4, 5, 5, 4, 6, 6, 6, 6, 8, 7, 7, 3, 3, 9]
MAT = [  # (MC id, label, colour); index 10 = tissue outside the COPD material catalogue
    (1, "Air", "#3b3b3b"), (5, "Lung", "#9ecae1"), (2, "Fat", "#f2c14e"), (4, "Soft tissue", "#d1495b"),
    (9, "Blood", "#7b0828"), (8, "Skin", "#f4a6c1"), (6, "Rib / scapula bone", "#257de0"), (7, "Spine bone", "#6a4ce2"),
    (3, "Sternum bone", "#00a6a6"), (10, "Not in COPD catalogue", "#bdbdbd")]
MAT_CMAP = ListedColormap(["#ffffff"] + [dict((m, c) for m, _, c in MAT)[k] for k in range(1, 11)])  # 0 = outside region
METHOD = {"hu": ("Fixed HU thresholds", "#b0b0b0"), "learned": ("Learned intensity LUT", "#6f6f6f"), "unet": ("3D U-Net", "#257de0")}
COHORT = {"copd": ("COPD", "#257de0"), "lunglesions": ("LungLesions", "#00b894"), "liverlesions": ("LiverLesions", "#f47230")}
ORG7 = [("lungs", "Lungs"), ("soft_tissue_muscle", "Muscle / soft tissue"), ("body_fat", "Fat"), ("aorta", "Aorta"),
        ("spine", "Spine"), ("airways", "Airways"), ("pulmonary_vessels", "Pulmonary vessels")]
DENS = dict(cmap="gray", vmin=0, vmax=1.5)
CTW = dict(cmap="gray", vmin=-1000, vmax=400)
R3D = {"lungs": ("#9ecae1", .12), "airways": ("#3b3b3b", 1), "blood": ("#c0392b", 1), "bones": ("#d9c9a3", 1),
       "lung_lesion": ("#00b894", 1), "liver_lesion": ("#00b894", 1), "liver": ("#8c564b", .35)}
BONE_ALPHA = 0.18
R3D_LABEL = {"lungs": "Lungs", "airways": "Airways", "blood": "Aorta + vessels", "bones": "Bone", "lung_lesion": "Lesion",
             "liver_lesion": "Lesion", "liver": "Liver (truth only)"}

plt.rcParams.update({"font.size": 14, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
                     "legend.fontsize": 13, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "svg.fonttype": "none",
                     "font.family": "DejaVu Sans"})


def save(fig, out, name, svg=True):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    if svg:
        fig.savefig(out / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def mat_index(cls, names, mask):
    """class index -> material colour index (1..9 MC, 10 = outside catalogue, 0 = outside evaluation region)."""
    lut = np.array([MC_OF_CLASS[CLASSES.index(n)] if n in CLASSES else 10 for n in names] + [0] * (256 - len(names)))
    m = lut[cls]
    if mask is not None:
        m = np.where(mask, m, 0)
    return m


def bbox(m, pad=8):
    ys, xs = np.nonzero(m)
    return slice(max(ys.min() - pad, 0), ys.max() + pad + 1), slice(max(xs.min() - pad, 0), xs.max() + pad + 1)


def mat_legend(fig, ids, y=0.0, ncol=5):
    h = [Patch(facecolor=c, edgecolor="#888888", label=l) for m, l, c in MAT if m in ids]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False)


# ------------------------------------------------------------------ 1 + 4: qualitative slices
def qualitative(npz, out, name, title):
    d = np.load(npz, allow_pickle=False)
    names = [str(x) for x in d["names"]]
    rows = []
    for v, aspect in (("ax", 1.0), ("co", float(d["sp"][0] / d["sp"][1]))):
        mask = d[f"{v}_mask"]
        sl = bbox(mask)
        gt = mat_index(d[f"{v}_cls"], names, mask)[sl]
        pm = mat_index(d[f"{v}_pred_cls"], CLASSES, mask)[sl]
        td = np.where(mask, d[f"{v}_density"].astype(np.float32), np.nan)[sl]
        pdn = np.where(mask, d[f"{v}_pred_density"].astype(np.float32), np.nan)[sl]
        rows.append((d[f"{v}_ct"][sl], gt, pm, td, pdn, pdn - td, aspect))
    fig, ax = plt.subplots(2, 6, figsize=(24, 9.4), gridspec_kw=dict(wspace=0.04, hspace=0.08))
    heads = ["Input CT", "Material: truth", "Material: 3D U-Net", "Density: truth", "Density: 3D U-Net", "Density error"]
    ims = {}
    for r, (ct, gt, pm, td, pdn, err, asp) in enumerate(rows):
        ims["ct"] = ax[r, 0].imshow(ct, **CTW, aspect=asp, interpolation="nearest")
        ax[r, 1].imshow(gt, cmap=MAT_CMAP, vmin=0, vmax=10, aspect=asp, interpolation="nearest")
        ax[r, 2].imshow(pm, cmap=MAT_CMAP, vmin=0, vmax=10, aspect=asp, interpolation="nearest")
        ims["d"] = ax[r, 3].imshow(td, **DENS, aspect=asp, interpolation="nearest")
        ax[r, 4].imshow(pdn, **DENS, aspect=asp, interpolation="nearest")
        cm = plt.get_cmap("RdBu_r").copy(); cm.set_bad("white"); [ax[r, k].images[0].cmap.set_bad("white") for k in (3, 4)]
        ims["e"] = ax[r, 5].imshow(err, cmap=cm, vmin=-0.2, vmax=0.2, aspect=asp, interpolation="nearest")
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]
    for k, h in enumerate(heads):
        ax[0, k].set_title(h)
    ax[0, 0].set_ylabel("Axial"); ax[1, 0].set_ylabel("Coronal")
    for key, col, lab in (("ct", [0], "CT (HU)"), ("d", [3, 4], "Density (g/cm³)"), ("e", [5], "Predicted − true (g/cm³)")):
        cb = fig.colorbar(ims[key], ax=ax[:, col].ravel().tolist(), orientation="horizontal", fraction=0.035, pad=0.02, shrink=0.8 if len(col) > 1 else 1)
        cb.set_label(lab)
    used = set(np.unique(np.concatenate([r[1].ravel() for r in rows] + [r[2].ravel() for r in rows]))) - {0}
    mat_legend(fig, used, y=0.06, ncol=6)
    fig.suptitle(title, y=0.97, fontsize=18)
    save(fig, out, name)


# ------------------------------------------------------------------ 2: baselines
def strip(ax, groups, colors, ylabel, fmt, lower_better):
    rng = np.random.default_rng(0)
    for i, (vals, col) in enumerate(zip(groups, colors)):
        x = i + rng.uniform(-0.12, 0.12, len(vals))
        ax.scatter(x, vals, s=60, color=col, edgecolor="white", linewidth=1.2, zorder=3)
        med = np.median(vals)
        ax.plot([i - 0.3, i + 0.3], [med, med], color="#191919", lw=2.5, zorder=4)
        ax.annotate(fmt.format(med), (i + 0.33, med), va="center", fontsize=14, color="#191919")
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color="#e6e6e6"); ax.set_axisbelow(True)


def baselines(data, out):
    e01 = json.load(open(ROOT / "reports/e01/validation.json"))["per_subject"]
    tab = json.load(open(data / "tables.json"))["hu_threshold"]
    un = json.load(open(data / "u5a_wide_val_75000.json"))
    sids = sorted(tab)
    rows = {"hu": ([tab[s]["material_macro_dice"] for s in sids], [e01[s]["B0"]["density_mae"] for s in sids]),
            "learned": ([e01[s]["B4_s1.0"]["material_macro_dice"] for s in sids], [e01[s]["B1_s1.0"]["density_mae"] for s in sids]),
            "unet": ([un[s]["material_macro_dice"] for s in sids], [un[s]["density_mae"] for s in sids])}
    # consistency: our 1 + HU/1000 matches E01 B0 (which also clamps at air density 0.0012; differs < 1e-4)
    for s in sids:
        assert abs(tab[s]["density_mae"] - e01[s]["B0"]["density_mae"]) < 1e-4, s
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw=dict(wspace=0.35))
    keys = list(METHOD)
    strip(ax[0], [rows[k][0] for k in keys], [METHOD[k][1] for k in keys], "Material Dice (macro, 9 materials)", "{:.2f}", False)
    strip(ax[1], [rows[k][1] for k in keys], [METHOD[k][1] for k in keys], "Density MAE (g/cm³)", "{:.3f}", True)
    for a in ax:
        a.set_xticks(range(3)); a.set_xticklabels(["Fixed HU\nthresholds", "Learned\nintensity LUT", "3D\nU-Net"])
        a.set_xlim(-0.5, 2.9)
    ax[0].set_ylim(0, 1.02); ax[1].set_ylim(0, None)
    ax[0].set_title("Material classification"); ax[1].set_title("Density recovery")
    fig.text(0.5, -0.04, "COPD validation phantoms (n = 10, dots = subjects, bar = median). HU baseline density = 1 + HU/1000.",
             ha="center", fontsize=12, color="#666666")
    save(fig, out, "fig2_baselines")
    return {k: dict(dice=np.median(v[0]), dice_min=min(v[0]), dice_max=max(v[0]), mae=np.median(v[1]), mae_min=min(v[1]), mae_max=max(v[1]))
            for k, v in rows.items()}


# ------------------------------------------------------------------ 3: organ-wise
def organ_rows(data, cohort, model):
    d = json.load(open(data / f"organ_{cohort}.json"))[model]
    return {o: {s: d[s][o] for s in d if o in d[s]} for o in {o for s in d for o in d[s] if not o.startswith("_")}}


def organs(data, out):
    un, bl = organ_rows(data, "copd", "u5a_wide"), organ_rows(data, "copd", "B3B4")
    fig, ax = plt.subplots(1, 2, figsize=(14, 6.4), sharey=True, gridspec_kw=dict(wspace=0.08))
    rng = np.random.default_rng(1)
    table = []
    for i, (o, lab) in enumerate(ORG7[::-1]):
        for k, (key, xl) in enumerate((("organ_dice", "Dice"), ("mae", "Density MAE (g/cm³)"))):
            v = np.array([x[key] for x in un[o].values()])
            b = np.median([x[key] for x in bl[o].values()])
            ax[k].scatter(v, i + rng.uniform(-0.15, 0.15, len(v)), s=40, color=METHOD["unet"][1], edgecolor="white", lw=1, zorder=3)
            ax[k].scatter([np.median(v)], [i], marker="|", s=500, color="#191919", lw=2.5, zorder=4)
            ax[k].scatter([b], [i], marker="D", s=60, color=METHOD["learned"][1], zorder=2)
        table.append((lab, np.median([x["organ_dice"] for x in un[o].values()]), np.median([x["organ_dice"] for x in bl[o].values()]),
                      np.median([x["mae"] for x in un[o].values()]), np.median([x["mae"] for x in bl[o].values()]),
                      np.median([x["true_mean"] for x in un[o].values()])))
    ax[0].set_yticks(range(len(ORG7))); ax[0].set_yticklabels([l for _, l in ORG7[::-1]])
    ax[0].set_xlim(-0.03, 1.03); ax[0].set_xlabel("Dice"); ax[1].set_xlabel("Density MAE (g/cm³)"); ax[1].set_xlim(0, None)
    for a in ax:
        a.xaxis.grid(True, color="#e6e6e6"); a.set_axisbelow(True)
    h = [plt.Line2D([], [], marker="o", ls="", color=METHOD["unet"][1], ms=8, label="3D U-Net, per subject"),
         plt.Line2D([], [], marker="|", ls="", color="#191919", ms=16, mew=2.5, label="3D U-Net median"),
         plt.Line2D([], [], marker="D", ls="", color=METHOD["learned"][1], ms=8, label="Learned intensity LUT, median")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False)
    fig.text(0.5, -0.03, "COPD validation phantoms (n = 10). Fat = phantom 'body' tissue; airway scoring excludes body-surface voxels.",
             ha="center", fontsize=12, color="#666666")
    save(fig, out, "fig3_organs")
    return table[::-1]


# ------------------------------------------------------------------ 4: cohorts
def cohorts(data, out):
    tab = json.load(open(data / "tables.json"))["cohort_overall"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw=dict(wspace=0.35))
    keys = list(COHORT)
    strip(ax[0], [[v["material_macro_dice"] for v in tab[c]["u5a_wide"].values()] for c in keys], [COHORT[c][1] for c in keys],
          "Material Dice (macro)", "{:.2f}", False)
    strip(ax[1], [[v["density_mae"] for v in tab[c]["u5a_wide"].values()] for c in keys], [COHORT[c][1] for c in keys],
          "Density MAE (g/cm³)", "{:.3f}", True)
    for a in ax:
        a.set_xticks(range(3)); a.set_xticklabels([f"{COHORT[c][0]}\n(n = {len(tab[c]['u5a_wide'])})" for c in keys]); a.set_xlim(-0.5, 2.9)
    ax[0].set_ylim(0, 1.02); ax[1].set_ylim(0, None)
    ax[0].set_title("Material classification"); ax[1].set_title("Density recovery")
    fig.text(0.5, -0.06, "Same COPD-trained 3D U-Net, no fine-tuning; validation phantoms. Dice over tissues in the COPD material catalogue;\n"
             "MAE over the whole evaluation region (including liver, kidney, lesions, ...).", ha="center", fontsize=12, color="#666666")
    save(fig, out, "fig4_cohorts")
    # shared structures per cohort
    org = [o for o in ORG7 if o[0] != "airways"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 6), sharey=True, gridspec_kw=dict(wspace=0.08))
    for j, c in enumerate(keys):
        rr = organ_rows(data, c, "u5a_wide")
        for i, (o, lab) in enumerate(org[::-1]):
            if o not in rr:
                continue
            for k, key in enumerate(("organ_dice", "mae")):
                v = [x[key] for x in rr[o].values()]
                y = i + (j - 1) * 0.25
                ax[k].plot([np.percentile(v, 25), np.percentile(v, 75)], [y, y], color=COHORT[c][1], lw=3, alpha=0.5)
                ax[k].scatter([np.median(v)], [y], s=70, color=COHORT[c][1], edgecolor="white", zorder=3)
    ax[0].set_yticks(range(len(org))); ax[0].set_yticklabels([l for _, l in org[::-1]])
    ax[0].set_xlim(-0.03, 1.03); ax[0].set_xlabel("Dice"); ax[1].set_xlabel("Density MAE (g/cm³)"); ax[1].set_xlim(0, None)
    for a in ax:
        a.xaxis.grid(True, color="#e6e6e6"); a.set_axisbelow(True)
    h = [plt.Line2D([], [], marker="o", ls="-", lw=3, color=COHORT[c][1], ms=9, label=COHORT[c][0]) for c in keys]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False)
    fig.text(0.5, -0.03, "Dot = median over subjects, bar = interquartile range. LiverLesions 'aorta' is iodinated blood (scored as aorta).",
             ha="center", fontsize=12, color="#666666")
    save(fig, out, "fig4_cohorts_structures")
    return {c: dict(n=len(tab[c]["u5a_wide"]), dice=np.median([v["material_macro_dice"] for v in tab[c]["u5a_wide"].values()]),
                    mae=np.median([v["density_mae"] for v in tab[c]["u5a_wide"].values()]),
                    mae_lut=np.median([v["density_mae"] for v in tab[c]["B3B4"].values()]),
                    dice_lut=np.median([v["material_macro_dice"] for v in tab[c]["B3B4"].values()]),
                    catalogue=np.median([v["catalogue_fraction"] for v in tab[c]["u5a_wide"].values()])) for c in keys}


# ------------------------------------------------------------------ 3D renders
def _shade(tri, rgb):
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    light = np.array([-0.6, -0.7, -0.4]); light /= np.linalg.norm(light)
    k = 0.4 + 0.6 * np.abs(n @ light)
    return np.clip(np.array(matplotlib.colors.to_rgb(rgb))[None] * k[:, None], 0, 1)


def _drop_specks(v, f, min_faces=60):
    """Remove small disconnected surface pieces (same rule for truth and prediction)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if not len(f):
        return f
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]]])
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v), len(v)))
    _, lab = connected_components(g, directed=False)
    size = np.bincount(lab[f[:, 0]], minlength=lab.max() + 1)
    return f[size[lab[f[:, 0]]] >= min_faces]


def render3d(ax, z, ext, title):
    """All groups in ONE collection so matplotlib depth-sorts faces across structures; lungs/bone/liver translucent."""
    tris, cols = [], []
    for k, (col, a) in R3D.items():
        if k + "_v" not in z.files:
            continue
        v, f = z[k + "_v"], _drop_specks(z[k + "_v"], z[k + "_f"])
        p = np.stack([v[:, 2], v[:, 1], -v[:, 0]], 1)
        tris.append(p[f])
        rgb = _shade(v[f], col)
        cols.append(np.concatenate([rgb, np.full((len(f), 1), BONE_ALPHA if k == "bones" else a)], 1))
    ax.add_collection3d(Poly3DCollection(np.concatenate(tris), facecolors=np.concatenate(cols), edgecolor="none"))
    (z1, y1, x1) = ext
    ax.set_xlim(0, x1); ax.set_ylim(0, y1); ax.set_zlim(-z1, 0); ax.set_box_aspect((x1, y1, z1), zoom=1.35)
    ax.view_init(elev=8, azim=90); ax.set_axis_off(); ax.set_title(title, fontsize=17)


def ext_of(*zs):
    mx = np.zeros(3)
    for z in zs:
        for k in z.files:
            if k.endswith("_v") and len(z[k]):
                mx = np.maximum(mx, z[k].max(0))
    return mx


def renders(npz, out, name, title):
    gt, pr = np.load(npz / f"{name}_mesh_truth.npz"), np.load(npz / f"{name}_mesh_pred.npz")
    ext = ext_of(gt, pr)
    fig = plt.figure(figsize=(13, 7.5))
    render3d(fig.add_subplot(1, 2, 1, projection="3d"), gt, ext, "Phantom truth")
    render3d(fig.add_subplot(1, 2, 2, projection="3d"), pr, ext, "3D U-Net from CT")
    keys = [k for k in R3D if k + "_v" in gt.files or k + "_v" in pr.files]
    h = [Patch(facecolor=R3D[k][0], label=R3D_LABEL[k]) for k in dict.fromkeys(keys)]
    fig.legend(handles=h, loc="lower center", ncol=len(h), frameon=False, bbox_to_anchor=(0.5, 0.02))
    fig.suptitle(title, fontsize=18, y=0.97)
    fig.subplots_adjust(wspace=0, left=0, right=1, top=0.92, bottom=0.08)
    save(fig, out, f"render_{name}", svg=False)


# ------------------------------------------------------------------ 5: real CT
RC_ORG = [("lungs", "Lungs"), ("aorta", "Aorta"), ("spine", "Spine"), ("ribs", "Ribs"), ("esophagus", "Esophagus"),
          ("sternum", "Sternum"), ("scapula", "Scapula")]


def realct(data, out):
    th = json.load(open(data / "tables.json"))["realct_thorax"]
    fig, ax = plt.subplots(figsize=(9, 6))
    rng = np.random.default_rng(2)
    rows = []
    for i, (o, lab) in enumerate(RC_ORG[::-1]):
        v = np.array([c["dice"][o]["thorax"] for c in th.values() if o in c["dice"] and c["dice"][o]["thorax"] is not None])
        ax.scatter(v, i + rng.uniform(-0.18, 0.18, len(v)), s=22, color=METHOD["unet"][1], alpha=0.55, edgecolor="none", zorder=3)
        ax.boxplot([v], positions=[i], orientation="horizontal", widths=0.5, showfliers=False, whis=(5, 95),
                   medianprops=dict(color="#191919", lw=2.5), boxprops=dict(color="#191919"), whiskerprops=dict(color="#191919"), capprops=dict(color="#191919"))
        rows.append((lab, len(v), np.median(v), np.percentile(v, 25), np.percentile(v, 75)))
    ax.set_yticks(range(len(RC_ORG))); ax.set_yticklabels([l for _, l in RC_ORG[::-1]])
    ax.set_xlim(0, 1.02); ax.set_xlabel("Dice vs TotalSegmentator (agreement, not accuracy)")
    ax.xaxis.grid(True, color="#e6e6e6"); ax.set_axisbelow(True)
    ax.set_title(f"Clinical chest CT: agreement with TotalSegmentator (n = {len(th)} scans)")
    fig.text(0.5, -0.05, "Thorax slices only (slices containing TotalSegmentator lung). Box = IQR, whiskers = 5th–95th percentile.",
             ha="center", fontsize=12, color="#666666")
    save(fig, out, "fig5_realct_dice")
    # density distributions: synthetic training truth vs predictions on clinical CT (voxel percentiles per organ)
    ds = list(csv.DictReader(open(ROOT / "reports/e05/realct/dist_summary.csv")))
    org = [("lungs", "Lungs"), ("autochthon", "Back muscle"), ("heart", "Heart"), ("aorta", "Aorta"), ("liver", "Liver"),
           ("esophagus", "Esophagus"), ("spine", "Spine"), ("ribs", "Ribs")]
    src = [("train phantom GT (46)", "Synthetic training truth (46 phantoms)", "#b0b0b0"), ("real pred u5a_wide (54)", "3D U-Net on clinical CT (54 scans)", METHOD["unet"][1])]
    have = {(r["organ"], r["source"]): r for r in ds}
    org = [o for o in org if all((o[0], s) in have for s, _, _ in src)]
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw=dict(width_ratios=[1, 6], wspace=0.25))
    stats_rows = []
    for a, subset in ((axs[0], org[:1]), (axs[1], org[1:])):
        for i, (o, lab) in enumerate(subset):
            for j, (s, _, col) in enumerate(src):
                r = have[(o, s)]
                st = dict(med=float(r["p50"]), q1=float(r["p25"]), q3=float(r["p75"]), whislo=float(r["p5"]), whishi=float(r["p95"]), label="")
                bp = a.bxp([st], positions=[i + (j - 0.5) * 0.36], widths=0.3, showfliers=False, patch_artist=True)
                for b in bp["boxes"]:
                    b.set_facecolor(col); b.set_edgecolor("#191919")
                for k in ("medians", "whiskers", "caps"):
                    for l in bp[k]:
                        l.set_color("#191919"); l.set_linewidth(2 if k == "medians" else 1.2)
                stats_rows.append((lab, s, float(r["p50"]), float(r["p25"]), float(r["p75"]), float(r["mean"])))
        a.set_xticks(range(len(subset))); a.set_xticklabels([l for _, l in subset], rotation=0)
        a.yaxis.grid(True, color="#e6e6e6"); a.set_axisbelow(True); a.set_xlim(-0.6, len(subset) - 0.4)
    axs[0].set_ylabel("Density (g/cm³)")
    h = [Patch(facecolor=c, edgecolor="#191919", label=l) for _, l, c in src]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=False)
    fig.text(0.5, -0.04, "Voxel density within TotalSegmentator organs (eroded). Box = IQR, whiskers = 5th–95th percentile. "
             "Clinical scans are contrast-enhanced; no density truth exists for them.", ha="center", fontsize=12, color="#666666")
    save(fig, out, "fig5_realct_density")
    return rows, stats_rows


# ------------------------------------------------------------------ 6: individualised density
SC_ORG = [("lungs", "Lungs"), ("emphysema", "Emphysema"), ("soft_tissue_muscle", "Muscle / soft tissue"), ("body_fat", "Fat"),
          ("spine", "Spine"), ("aorta", "Aorta")]


def individual(data, out):
    const = json.load(open(data / "tables.json"))["train_organ_mean"]["mean"]
    fig, axs = plt.subplots(2, 3, figsize=(16, 10.5), gridspec_kw=dict(wspace=0.32, hspace=0.38))
    rows = []
    for a, (o, lab) in zip(axs.ravel(), SC_ORG):
        allx, ally = [], []
        for c in COHORT:
            if c == "liverlesions" and o == "aorta":
                continue  # iodinated blood: not the same tissue
            rr = organ_rows(data, c, "u5a_wide").get(o, {})
            x = np.array([v["true_mean"] for v in rr.values()]); y = np.array([v["pred_mean"] for v in rr.values()])
            if not len(x):
                continue
            a.scatter(x, y, s=70, color=COHORT[c][1], edgecolor="white", lw=1.2, zorder=3, label=COHORT[c][0])
            if c == "copd":
                rows.append((lab, len(x), np.mean(np.abs(y - x)), np.mean(np.abs(const[o] - x)), np.corrcoef(x, y)[0, 1] if len(x) > 2 else np.nan,
                             x.min(), x.max()))
            allx += list(x); ally += list(y)
        lo, hi = min(allx + ally + [const[o]]), max(allx + ally + [const[o]])
        pad = 0.08 * (hi - lo) + 1e-3
        lo, hi = lo - pad, hi + pad
        a.plot([lo, hi], [lo, hi], color="#191919", lw=1.2, zorder=1)
        a.axhline(const[o], color="#999999", lw=1.6, ls="--", zorder=1)
        a.set_xlim(lo, hi); a.set_ylim(lo, hi); a.set_aspect("equal")
        a.set_title(lab); a.set_xlabel("True mean density (g/cm³)"); a.set_ylabel("Predicted (g/cm³)")
        a.grid(True, color="#eeeeee"); a.set_axisbelow(True)
        r = [x for x in rows if x[0] == lab]
        if r:
            a.text(0.97, 0.03, f"COPD subject-mean MAE\nU-Net {r[0][2]:.3f}  constant {r[0][3]:.3f}", transform=a.transAxes, va="bottom", ha="right", fontsize=11.5,
                   color="#333333", bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))
    h = [plt.Line2D([], [], marker="o", ls="", color=COHORT[c][1], ms=9, label=COHORT[c][0]) for c in COHORT] + \
        [plt.Line2D([], [], color="#191919", lw=1.2, label="Identity"), plt.Line2D([], [], color="#999999", lw=1.6, ls="--", label="Constant: COPD-train tissue mean")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=5, frameon=False)
    fig.text(0.5, 0.03, "One dot per validation subject (mean over the tissue's true voxels). Axes differ per panel.",
             ha="center", fontsize=12, color="#666666")
    save(fig, out, "fig6_individual_density")
    return rows


# ------------------------------------------------------------------ tables (markdown includes)
def md_table(path, head, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    s = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    for r in rows:
        s += "| " + " | ".join(r) + " |\n"
    path.write_text(s)


def run(data, npz, out, md):
    data, npz, out, md = map(Path, (data, npz, out, md))
    for sid, t in (("19228", "COPD validation subject with little emphysema (lowest density MAE)"),
                   ("21400", "COPD validation subject with severe emphysema (61% of lung)"),
                   ("14023", "COPD validation subject with the highest density MAE")):
        qualitative(npz / f"copd_{sid}_slices.npz", out, f"fig1_qualitative_copd_{sid}", t)
    qualitative(npz / "lunglesions_22405_slices.npz", out, "fig4_qualitative_lunglesions_22405", "LungLesions phantom (zero-shot): slice through the largest lesion")
    qualitative(npz / "liverlesions_pt89_slices.npz", out, "fig4_qualitative_liverlesions_pt89", "LiverLesions phantom (zero-shot): slice through the largest liver lesion")
    for name, t in (("copd_21400", "COPD (severe emphysema)"), ("copd_19228", "COPD (mild)"), ("lunglesions_22405", "LungLesions"),
                    ("liverlesions_pt89", "LiverLesions")):
        renders(npz, out, name, t)
    b = baselines(data, out)
    md_table(md / "baselines.md", ["Method", "Material Dice, median (range)", "Density MAE g/cm³, median (range)"],
             [(METHOD[k][0], f"{v['dice']:.3f} ({v['dice_min']:.3f}–{v['dice_max']:.3f})", f"{v['mae']:.4f} ({v['mae_min']:.4f}–{v['mae_max']:.4f})") for k, v in b.items()])
    t = organs(data, out)
    md_table(md / "organs.md", ["Structure", "Dice U-Net", "Dice LUT", "MAE U-Net", "MAE LUT", "True mean density"],
             [(r[0], f"{r[1]:.3f}", f"{r[2]:.3f}", f"{r[3]:.3f}", f"{r[4]:.3f}", f"{r[5]:.3f}") for r in t])
    c = cohorts(data, out)
    md_table(md / "cohorts.md", ["Cohort", "n", "Material Dice", "Density MAE U-Net", "Density MAE LUT", "Voxels in COPD catalogue"],
             [(COHORT[k][0], str(v["n"]), f"{v['dice']:.3f}", f"{v['mae']:.4f}", f"{v['mae_lut']:.4f}", f"{100 * v['catalogue']:.0f}%") for k, v in c.items()])
    rd, rs = realct(data, out)
    md_table(md / "realct_dice.md", ["Structure", "Scans", "Dice median", "IQR"], [(r[0], str(r[1]), f"{r[2]:.3f}", f"{r[3]:.3f}–{r[4]:.3f}") for r in rd[::-1]])
    md_table(md / "realct_density.md", ["Organ", "Source", "Median g/cm³", "IQR"], [(r[0], {"train phantom GT (46)": "Synthetic training truth (46)", "real pred u5a_wide (54)": "3D U-Net on clinical CT (54)"}[r[1]], f"{r[2]:.3f}", f"{r[3]:.3f}–{r[4]:.3f}") for r in rs])
    ind = individual(data, out)
    md_table(md / "individual.md", ["Tissue", "COPD subjects", "Subject-mean MAE U-Net", "Subject-mean MAE constant", "r (true vs pred)", "True range"],
             [(r[0], str(r[1]), f"{r[2]:.4f}", f"{r[3]:.4f}", f"{r[4]:.2f}", f"{r[5]:.3f}–{r[6]:.3f}") for r in ind])


def real_panels(case_dir):
    d = Path(case_dir)
    z = np.load(d / "slices.npz")
    fig, ax = plt.subplots(2, 3, figsize=(15, 10), gridspec_kw=dict(wspace=0.04, hspace=0.08))
    for r, (v, asp) in enumerate((("ax", 1.0), ("co", float(z["sp"][0] / z["sp"][1])))):
        ct = z[f"{v}_ct"]
        from scipy import ndimage as ndi
        lab, _ = ndi.label(ct > -500); body = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
        body = ndi.binary_fill_holes(body)
        sl = bbox(body)
        ax[r, 0].imshow(ct[sl], **CTW, aspect=asp)
        ax[r, 1].imshow(np.where(body, mat_index(z[f"{v}_pred_cls"], CLASSES, None), 0)[sl], cmap=MAT_CMAP, vmin=0, vmax=10, aspect=asp, interpolation="nearest")
        im = ax[r, 2].imshow(np.where(body, z[f"{v}_pred_density"], np.nan)[sl], **DENS, aspect=asp)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]
    for k, h in enumerate(["Clinical CT", "Material: 3D U-Net", "Density: 3D U-Net"]):
        ax[0, k].set_title(h)
    fig.colorbar(im, ax=ax[:, 2], orientation="horizontal", fraction=0.035, pad=0.02).set_label("Density (g/cm³)")
    mat_legend(fig, set(range(1, 10)), y=0.07, ncol=5)
    save(fig, d, "real_slices")
    if "z_pred_lung" in z.files and abs(int(z["z_pred_lung"]) - int(z["z"])) > 20:  # slice with most predicted lung, if elsewhere
        ct = z["fz_ct"]
        from scipy import ndimage as ndi
        lab, _ = ndi.label(ct > -500); body = ndi.binary_fill_holes(lab == (np.bincount(lab.ravel())[1:].argmax() + 1)); sl = bbox(body)
        fig, ax = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw=dict(wspace=0.04))
        ax[0].imshow(ct[sl], **CTW); ax[1].imshow(np.where(body, mat_index(z["fz_pred_cls"], CLASSES, None), 0)[sl], cmap=MAT_CMAP, vmin=0, vmax=10, interpolation="nearest")
        ax[2].imshow(np.where(body, z["fz_pred_density"], np.nan)[sl], **DENS)
        for a, h in zip(ax, ["Clinical CT", "Material: 3D U-Net", "Density: 3D U-Net"]):
            a.set_title(h); a.set_xticks([]); a.set_yticks([]); [q.set_visible(False) for q in a.spines.values()]
        mat_legend(fig, set(range(1, 10)), y=0.02, ncol=5)
        save(fig, d, "real_failure_slice")
    pr = np.load(d / "mesh_pred.npz")
    fig = plt.figure(figsize=(8, 8))
    render3d(fig.add_subplot(1, 1, 1, projection="3d"), pr, ext_of(pr), "3D U-Net phantom from clinical CT")
    h = [Patch(facecolor=R3D[k][0], label=R3D_LABEL[k]) for k in R3D if k + "_v" in pr.files]
    fig.legend(handles=h, loc="lower center", ncol=len(h), frameon=False)
    save(fig, d, "real_render", svg=False)


def selftest():
    names = CLASSES + ["liver"]
    m = mat_index(np.array([[0, 8, 19, 1]]), names, np.array([[True, True, True, False]]))
    assert m.tolist() == [[1, 4, 10, 0]], m
    assert bbox(np.pad(np.ones((3, 3), bool), 20), pad=2) == (slice(18, 25), slice(18, 25))
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1] == "test":
        selftest()
    elif sys.argv[1] == "real":
        real_panels(sys.argv[2])
    else:
        run(*sys.argv[1:5])
