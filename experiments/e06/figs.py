"""E06.3 figure F03 + table: literature tissue properties vs TrueCT phantom materials vs clinical CT (local).

Density panel: literature rows (reference = open circle, measured = filled; reports/e06/tissue_properties.csv) and the
TrueCT phantom densities of the matching material (all TRAIN/VAL subjects, every organ ID; box = IQR, whiskers = range).
HU panel: ideal 64 keV HU of literature compositions with density (atten.hu), TrueCT material HU64 (iodine-free), and the
CT-RATE non-contrast patient-mean HU (median, P5-P95; reconstructed polychromatic HU, NOT the same quantity).
  python figs.py <reports/e06> <huv flat dir> <figdir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from atten import hu  # noqa: E402

PAIRS = [  # label, literature tissue, phantom material name(s), clinical organ (huvar TS group) or None
    ("Adipose", "adipose_tissue", ["body"], "fat"), ("Muscle", "skeletal_muscle", ["muscle"], "muscle"),
    ("Blood", "blood_whole", ["aorta"], "aorta"), ("Liver", "liver", ["liver"], "liver"), ("Spleen", "spleen", ["spleen"], "spleen"),
    ("Kidney", "kidney", ["kidney"], "kidney"), ("Skin", "skin", ["skin"], None), ("Cartilage", "cartilage", ["cartilage"], None),
    ("Lung (inflated)", "lung_parenchyma", ["lung_parenchyma"], "lungs"),
    ("Vertebral spongiosa", "vertebral_spongiosa", ["spine_trabecular"], "vertebrae"),
    ("Cortical bone", "cortical_bone", ["spine_cortical", "ribs_cortical"], None)]
EL = ["H", "C", "N", "O", "Na", "Mg", "P", "S", "Cl", "K", "Ca", "Fe", "I"]
Z = ["1", "6", "7", "8", "11", "12", "15", "16", "17", "19", "20", "26", "53"]


def main(r6, flat, fd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r6, fd = Path(r6), Path(fd); fd.mkdir(parents=True, exist_ok=True)
    T = pd.read_csv(r6 / "tissue_properties.csv")
    M = pd.read_csv(r6 / "phantom_materials.csv")
    L = pd.read_csv(Path(flat) / "long.csv", low_memory=False)
    cr = L[(L.source == "ctrate") & (L["mask"] == "ts") & (L.field == "hu")]
    ao = cr[cr.organ == "aorta"].set_index("case").mean3
    nc = set(ao[ao < 80].index)
    cr = cr[cr.case.isin(nc) & (cr.kernel_class == "soft")].drop_duplicates(["patient", "organ"])
    rows = []
    fig, AX = plt.subplots(2, 2, figsize=(11, 6.4), gridspec_kw=dict(height_ratios=[8, 3]))
    for i0, (lab, tis, mats, org) in enumerate(PAIRS):
        ax = AX[0] if i0 < 8 else AX[1]
        i = i0 if i0 < 8 else i0 - 8
        t = T[T.tissue == tis]
        ph = M[M.name.isin(mats)]
        hu_ph = ph.hu_xrl_64 - 0  # iodine handled below
        if (ph.w_53 > 0).any():  # remove iodine: renormalised iodine-free composition, same density
            w = ph[[f"w_{z}" for z in Z]].values.copy(); w[:, -1] = 0
            hu_ph = pd.Series([hu(r, dict(zip(Z, ww)), 64)[0] for r, ww in zip(ph.density, w)])
        for a, vals in ((ax[0], ph.density), (ax[1], hu_ph)):
            q = np.percentile(vals, [0, 25, 50, 75, 100])
            a.plot([q[0], q[4]], [i, i], color="#2171b5", lw=1); a.plot([q[1], q[3]], [i, i], color="#2171b5", lw=6, alpha=.6, solid_capstyle="butt")
            a.plot(q[2], i, "|", color="#08306b", ms=10, mew=2)
        lit_h = []
        for r in t.itertuples():
            if np.isfinite(r.mass_density_g_cm3):
                ax[0].plot(r.mass_density_g_cm3, i + 0.25, "o", ms=4.5, mfc="#d94801" if r.status == "measured" else "white",
                           mec="#d94801", mew=1)
                w = {z: getattr(r, f"w_{e}") for z, e in zip(Z, EL)}
                w = {z: (0 if pd.isna(v) else v) for z, v in w.items()}
                if sum(w.values()) > 0.98:
                    h = hu(r.mass_density_g_cm3, w, 64)[0]; lit_h.append(h)
                    ax[1].plot(h, i + 0.25, "o", ms=4.5, mfc="white", mec="#d94801", mew=1)
        if org is not None:
            c = cr[cr.organ == org].mean3.dropna()
            if len(c):
                p = np.percentile(c, [5, 50, 95])
                ax[1].plot([p[0], p[2]], [i - 0.25] * 2, color="#6a4ce2", lw=1.5); ax[1].plot(p[1], i - 0.25, "D", color="#6a4ce2", ms=4)
        rows.append(dict(tissue=lab, lit_rho_min=t.mass_density_g_cm3.min(), lit_rho_max=t.mass_density_g_cm3.max(),
                         lit_n_rows=len(t), lit_measured=int((t.status == "measured").sum()),
                         ph_rho_median=ph.density.median(), ph_rho_p5=ph.density.quantile(.05), ph_rho_p95=ph.density.quantile(.95),
                         ph_hu64_median=float(np.median(hu_ph)), lit_hu64_min=min(lit_h) if lit_h else np.nan,
                         lit_hu64_max=max(lit_h) if lit_h else np.nan,
                         clin_hu_median=float(cr[cr.organ == org].mean3.median()) if org else np.nan,
                         clin_hu_p5=float(cr[cr.organ == org].mean3.quantile(.05)) if org else np.nan,
                         clin_hu_p95=float(cr[cr.organ == org].mean3.quantile(.95)) if org else np.nan))
    for r, labs in ((0, [p[0] for p in PAIRS[:8]]), (1, [p[0] for p in PAIRS[8:]])):
        for a in AX[r]:
            a.set_yticks(range(len(labs)), labs); a.invert_yaxis(); a.grid(axis="x", alpha=.3, lw=.5)
            a.spines[["top", "right"]].set_visible(False)
        AX[r][1].set_yticklabels([])
    AX[1][0].set_xlabel("mass density (g/cm³)"); AX[1][1].set_xlabel("HU")
    AX[0][0].set_title("Density", fontsize=8.5); AX[0][1].set_title("HU (64 keV ideal; clinical = reconstructed)", fontsize=8.5)
    ax = AX[1]
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color="#2171b5", lw=6, alpha=.6, label="TrueCT phantoms (64 keV, iodine-free)"),
                          Line2D([], [], marker="o", ls="", mfc="white", mec="#d94801", label="literature reference (ideal 64 keV)"),
                          Line2D([], [], marker="o", ls="", mfc="#d94801", mec="#d94801", label="literature measured (density)"),
                          Line2D([], [], marker="D", color="#6a4ce2", label="CT-RATE NC patients, recon HU (P5–P95)")],
                 fontsize=7, frameon=False, loc="lower center", ncol=4)
    fig.suptitle("F03 · Tissue properties: literature vs TrueCT phantom material-table entries (each organ ID, unweighted) vs clinical CT", fontsize=9)
    fig.tight_layout(rect=[0, 0.04, 1, 1]); fig.savefig(fd / "f03_tissue_properties.png", dpi=200); fig.savefig(fd / "f03_tissue_properties.pdf"); plt.close(fig)
    pd.DataFrame(rows).to_csv(r6 / "tissue_vs_phantom.csv", index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(main(*sys.argv[1:4]).round(3).to_string())
