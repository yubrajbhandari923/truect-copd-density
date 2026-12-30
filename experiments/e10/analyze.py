"""E10.1-E10.3 analysis and figures F16, F17 (local, from lungsens.py CSV).

F16  response of LAA-950 and Perc15 to assigned parenchyma / emphysema density (alpha = 1), and heterogeneity alpha;
     2D heatmap of the median LAA-950 over (rho_par, rho_emp); severity-ranking stability (Spearman with D_anatomy).
F17  D_anatomy vs B_ideal (LAA-950 of the original ideal map) vs B_recon; decomposition
     B_recon - D = (B_recon - B_ideal) [imaging] + (B_ideal - D) [biomarker definition + tissue assumptions];
     and the clinical-calibrated lungs (E10.3) against CT-RATE clean controls.
  python analyze.py <lungsens.csv> <rep_dir> <fig_dir> [huv flat dir]
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(20261230)


def boot_ci(x, f=np.median, b=2000):
    x = np.asarray(x)
    v = [f(x[RNG.integers(0, len(x), len(x))]) for _ in range(b)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def main(csv, rep, fd, flat=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rep, fd = Path(rep), Path(fd); rep.mkdir(parents=True, exist_ok=True); fd.mkdir(parents=True, exist_ok=True)
    D = pd.read_csv(csv, dtype={"sid": str})
    orig, rec, cal, grid = (D[D.config == k].set_index("sid") for k in ("original", "recon", "clinical_calibrated", "grid"))
    grid = grid.reset_index()
    out = {}
    # E10.2 decomposition
    dec = pd.DataFrame(dict(D_anat=orig.d_anat_grid, D_native=orig.d_anat_native, B_ideal=orig.laa950, B_recon=rec.laa950,
                            P15_ideal=orig.perc15, P15_recon=rec.perc15, mean_ideal=orig["mean"], mean_recon=rec["mean"]))
    dec["imaging"] = dec.B_recon - dec.B_ideal
    dec["definition_tissue"] = dec.B_ideal - dec.D_anat
    dec.to_csv(rep / "biomarker_decomposition.csv")
    out["decomposition"] = {k: dict(median=float(dec[k].median()), ci=boot_ci(dec[k])) for k in ("imaging", "definition_tissue")}
    out["spearman_D_vs"] = {k: float(dec.D_anat.corr(dec[k], method="spearman")) for k in ("B_ideal", "B_recon", "P15_ideal", "P15_recon")}
    out["n"] = int(len(dec))
    # E10.1 sensitivity
    g1 = grid[grid.alpha == 1.0]
    med = g1.groupby(["rho_par", "rho_emp"])[["laa950", "perc15", "mean"]].median().reset_index()
    rank = g1.groupby(["rho_par", "rho_emp", "alpha"]).apply(
        lambda g: g.set_index("sid").laa950.corr(dec.D_anat, method="spearman"), include_groups=False).rename("rank_rho").reset_index()
    med = med.merge(rank, on=["rho_par", "rho_emp"])
    med.to_csv(rep / "sensitivity_grid_median.csv", index=False)
    ga = grid.groupby(["alpha", "rho_par", "rho_emp"])[["laa950", "perc15", "sd"]].median().reset_index()
    ga.to_csv(rep / "sensitivity_alpha.csv", index=False)
    po, eo = float(orig.rho_par_orig.median()), float(orig.rho_emp_orig.median())
    out["original_median_density"] = dict(parenchyma=po, emphysema=eo)
    # same anatomy, biomarker spread across plausible tissue assignments (alpha=1, rho_par 0.15-0.30, rho_emp 0.03-0.08)
    pl = g1[g1.rho_par.between(0.15, 0.30) & g1.rho_emp.between(0.03, 0.08)]
    sp = pl.groupby("sid").agg(laa_min=("laa950", "min"), laa_max=("laa950", "max"), p15_min=("perc15", "min"), p15_max=("perc15", "max"))
    out["plausible_range_per_subject"] = dict(laa950_range_median=float((sp.laa_max - sp.laa_min).median()),
                                              perc15_range_median=float((sp.p15_max - sp.p15_min).median()))
    # E10.3
    cc = dict(n=int(len(cal)), rho_par_median=float(cal.rho_par.median()), rho_par_orig_median=float(cal.rho_par_orig.median()),
              mean_hu=float(cal["mean"].median()), laa950=float(cal.laa950.median()), perc15=float(cal.perc15.median()),
              laa950_orig=float(orig.laa950.median()), perc15_orig=float(orig.perc15.median()),
              spearman_D=float(cal.laa950.corr(dec.D_anat, method="spearman")))
    out["clinical_calibrated"] = cc
    json.dump(out, open(rep / "e10_derived.json", "w"), indent=1)

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    # F16
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.3))
    cm = plt.get_cmap("viridis")
    re_show = [0.02, 0.04, 0.06, 0.08, 0.10]
    for j, re in enumerate(re_show):
        m = med[np.isclose(med.rho_emp, re)]
        ax[0].plot(m.rho_par, 100 * m.laa950, color=cm(j / 4), label=f"ρ emph {re:.2f}")
        ax[1].plot(m.rho_par, m.perc15, color=cm(j / 4))
    for a in ax[:2]:
        a.axvline(po, color="k", ls=":", lw=1); a.set_xlabel("assigned parenchyma density (g/cm³)")
    ax[0].set_ylabel("median LAA−950 (%)"); ax[1].set_ylabel("median Perc15 (HU)"); ax[0].legend(fontsize=6, frameon=False)
    H = med.pivot(index="rho_emp", columns="rho_par", values="laa950") * 100
    im = ax[2].imshow(H.values, origin="lower", aspect="auto", cmap="magma",
                      extent=[H.columns.min(), H.columns.max(), H.index.min(), H.index.max()])
    ax[2].plot(po, eo, "c*", ms=10); ax[2].set_xlabel("parenchyma density"); ax[2].set_ylabel("emphysema density")
    fig.colorbar(im, ax=ax[2], label="median LAA−950 (%)")
    rp_near = ga.rho_par.unique()[np.argmin(np.abs(ga.rho_par.unique() - po))]
    for re, c in zip([0.04, 0.05, 0.06], plt.get_cmap("viridis")([0.1, 0.5, 0.85])):
        m = ga[np.isclose(ga.rho_par, rp_near) & np.isclose(ga.rho_emp, re)].sort_values("alpha")
        ax[3].plot(m.alpha, 100 * m.laa950, "o-", color=c, label=f"ρ emph {re:.2f}")
    ax[3].set_xlabel(f"within-tissue heterogeneity (×original; ρ par {rp_near:.3f})"); ax[3].set_ylabel("median LAA−950 (%)")
    ax[3].legend(fontsize=6, frameon=False)
    fig.suptitle(f"F16 · Same anatomy, different tissue properties: ideal 64 keV lung biomarkers (COPD phantoms, n={out['n']}; ★/dotted = original)", fontsize=9)
    fig.tight_layout(); fig.savefig(fd / "f16_lung_sensitivity.png", dpi=200); fig.savefig(fd / "f16_lung_sensitivity.pdf"); plt.close(fig)
    # F17
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
    x = 100 * dec.D_anat
    ax[0].plot(x, 100 * dec.B_ideal, "o", ms=4, color="#9ecae1", label="ideal 64 keV (original)")
    ax[0].plot(x, 100 * dec.B_recon, "o", ms=4, color="#2171b5", label="official recon")
    ax[0].plot(x, 100 * cal.reindex(dec.index).laa950, "^", ms=4, color="#d94801", label="ideal, clinical-calibrated lung")
    lim = [0, max(x.max(), 100 * dec[["B_ideal", "B_recon"]].max().max()) * 1.05]
    ax[0].plot(lim, lim, "k--", lw=.7); ax[0].set_xlabel("anatomical emphysema extent D (%)"); ax[0].set_ylabel("LAA−950 (%)")
    ax[0].legend(fontsize=6.5, frameon=False)
    ax[1].plot(x, 100 * dec.imaging, "o", ms=4, color="#2171b5", label="imaging: B_recon − B_ideal")
    ax[1].plot(x, 100 * dec.definition_tissue, "o", ms=4, color="#d94801", label="definition + tissue: B_ideal − D")
    ax[1].axhline(0, color="k", lw=.6); ax[1].set_xlabel("D (%)"); ax[1].set_ylabel("percentage points"); ax[1].legend(fontsize=6.5, frameon=False)
    ax[2].plot(x, dec.P15_ideal, "o", ms=4, color="#9ecae1", label="ideal (original)")
    ax[2].plot(x, dec.P15_recon, "o", ms=4, color="#2171b5", label="recon")
    ax[2].plot(x, cal.reindex(dec.index).perc15, "^", ms=4, color="#d94801", label="ideal, clinical-calibrated")
    if flat is not None:
        L = pd.read_csv(Path(flat) / "long.csv", low_memory=False)
        cl = L[(L.source == "ctrate") & (L.organ == "lungs") & (L["mask"] == "ts") & (L.field == "hu") & (L.kernel_class == "soft")]
        q = cl.p15.quantile([.1, .5, .9]).values
        ax[2].axhspan(q[0], q[2], color="#6a4ce2", alpha=.12, label="CT-RATE soft-kernel P10–P90")
        out["ctrate_p15"] = q.tolist()
    ax[2].set_xlabel("D (%)"); ax[2].set_ylabel("Perc15 (HU)"); ax[2].legend(fontsize=6.5, frameon=False)
    fig.suptitle("F17 · Anatomical emphysema extent vs ideal and reconstructed density biomarkers (COPD phantoms)", fontsize=9)
    fig.tight_layout(); fig.savefig(fd / "f17_extent_vs_biomarkers.png", dpi=200); fig.savefig(fd / "f17_extent_vs_biomarkers.pdf"); plt.close(fig)
    json.dump(out, open(rep / "e10_derived.json", "w"), indent=1)
    return out


if __name__ == "__main__":
    print(json.dumps(main(*sys.argv[1:5]), indent=1))
