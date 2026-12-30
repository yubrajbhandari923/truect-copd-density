"""E06.2/E06.3 sensitivity of monoenergetic HU to density and composition (local; reads reports/e06/phantom_materials.csv).

Reference compositions: the TrueCT material tables (median over TRAIN/VAL phantoms, iodine removed and renormalised).
Mixture components (assumed, stated here; elemental mass fractions from stoichiometry):
  water H2O (1.000 g/cm3); lipid = triolein C57H104O6 (0.915); protein = typical amino-acid composition
  H 6.6 / C 53.2 / N 16.4 / O 22.9 / S 0.9 % (1.35; partial specific volume ~0.74 mL/g);
  mineral = hydroxyapatite Ca10(PO4)6(OH)2 (3.16); air (0.0012); iodine (element; mass only, volume neglected).
Mixing: mass fractions add; volumes add (density = 1 / sum(w_i / rho_i)). Experiments:
  A  density x (1 + d), composition fixed                        (pure density effect; exact: dHU = (1000+HU) d)
  B  composition: mass fraction f of the tissue replaced by component X, density held fixed  (pure composition)
  C  joint, volume-additive: lean tissue + lipid (liver, muscle), marrow + mineral (trabecular bone),
     lung tissue + air (inflation), blood + iodine.
Ranges are sensitivity ranges, not estimates of human variability (those are in reports/e06/tissue_properties.csv).
  python sens.py <reports/e06> <figdir>
"""
import csv, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from atten import ENERGIES, ELEMS, hu  # noqa: E402

COMP = {
    "water": ({"1": 0.111894, "8": 0.888106}, 1.0),
    "lipid": ({"1": 0.1184, "6": 0.7732, "8": 0.1084}, 0.915),
    "protein": ({"1": 0.066, "6": 0.532, "7": 0.164, "8": 0.229, "16": 0.009}, 1.35),
    "mineral": ({"1": 0.002, "8": 0.414, "15": 0.185, "20": 0.399}, 3.16),
    "air": ({"6": 0.000124, "7": 0.755268, "8": 0.231781, "17": 0.012817}, 0.001205),  # TrueCT 'air' row (Ar listed as Cl)
}
TISSUES = {"muscle": "muscle", "liver": "liver", "spleen": "spleen", "kidney": "kidney", "blood (aorta)": "aorta",
           "adipose (body)": "body", "lung tissue": "lung", "trabecular (spine)": "spine_trabecular",
           "cortical (spine)": "spine_cortical"}


def mix(parts):
    """parts: [(w dict, rho, mass fraction)] -> (w, rho) with additive volumes."""
    w = {}
    for wi, _, f in parts:
        for z, v in wi.items():
            w[z] = w.get(z, 0) + f * v
    return w, 1 / sum(f / r for _, r, f in parts)


def references(rep):
    rows = list(csv.DictReader(open(Path(rep) / "phantom_materials.csv")))
    ref = {}
    for key, name in TISSUES.items():
        r = [x for x in rows if x["name"] == name]
        if not r:
            continue
        W = np.array([[float(x[f"w_{z}"]) for z in ELEMS] for x in r])
        W[:, ELEMS.index("53")] = 0
        w = np.median(W, 0); w /= w.sum()
        ref[key] = (dict(zip(ELEMS, w)), float(np.median([float(x["density"]) for x in r])), len(r))
    return ref


def run(rep, figdir):
    ref = references(rep)
    out = dict(energies=ENERGIES, reference={k: dict(density=v[1], n_rows=v[2], hu={E: float(hu(v[1], v[0], E)[0]) for E in ENERGIES})
                                             for k, v in ref.items()})
    # A: +1% density (per tissue, per energy)
    out["A_hu_per_pct_density"] = {k: {E: float(hu(r * 1.01, w, E)[0] - hu(r, w, E)[0]) for E in ENERGIES} for k, (w, r, _) in ref.items()}
    # B: replace 1% of the mass by component X at fixed density
    out["B_hu_per_pct_component_fixed_density"] = {
        k: {x: {E: float(hu(r, mix([(w, r, 0.99), (COMP[x][0], 1, 0.01)])[0], E)[0] - hu(r, w, E)[0]) for E in ENERGIES}
            for x in ("water", "lipid", "protein", "mineral")} for k, (w, r, _) in ref.items()}
    out["B_iodine_hu_per_mg_per_ml"] = {E: float(hu(1.0, {"1": 0.111894 * (1 - 1e-3), "8": 0.888106 * (1 - 1e-3), "53": 1e-3}, E)[0]
                                                  - hu(1.0, COMP["water"][0], E)[0]) for E in ENERGIES}
    # C: joint, volume-additive
    curves = {}
    f = np.linspace(0, 0.30, 31)
    for k in ("liver", "muscle"):
        w, r, _ = ref[k]
        curves[f"{k}+lipid"] = dict(x=f.tolist(), xlabel="lipid mass fraction",
                                    rho=[mix([(w, r, 1 - a), (*COMP["lipid"], a)])[1] for a in f],
                                    hu={E: [float(hu(*mix([(w, r, 1 - a), (*COMP["lipid"], a)])[::-1], E)[0]) for a in f] for E in ENERGIES})
    w, r, _ = ref["trabecular (spine)"]
    marrow = mix([(COMP["water"][0], 1, 0.4), (*COMP["lipid"], 0.4), (*COMP["protein"], 0.2)])  # assumed mixed marrow
    fm = np.linspace(0, 0.4, 41)
    curves["marrow+mineral"] = dict(x=fm.tolist(), xlabel="hydroxyapatite mass fraction",
                                    rho=[mix([(*marrow, 1 - a), (*COMP["mineral"], a)])[1] for a in fm],
                                    hu={E: [float(hu(*mix([(*marrow, 1 - a), (*COMP["mineral"], a)])[::-1], E)[0]) for a in fm] for E in ENERGIES})
    wl, rl, _ = ref["lung tissue"]
    rt = 1.05  # lung tissue without air (ICRU 46 deflated lung, secondary source; see reports/e06/tissue_properties.csv)
    phi = np.linspace(0.6, 0.98, 39)  # air volume fraction
    curves["lung tissue+air"] = dict(x=phi.tolist(), xlabel="air volume fraction",
                                     rho=[(1 - p) * rt + p * 0.001205 for p in phi],
                                     hu={E: [float(hu((1 - p) * rt + p * 0.001205, wl, E)[0]) for p in phi] for E in ENERGIES})
    wb, rb, _ = ref["blood (aorta)"]
    wi = np.linspace(0, 0.006, 31)
    curves["blood+iodine"] = dict(x=wi.tolist(), xlabel="iodine mass fraction",
                                  rho=[rb] * len(wi),
                                  hu={E: [float(hu(rb, mix([(wb, rb, 1 - a), ({"53": 1.0}, 4.93, a)])[0], E)[0]) for a in wi] for E in ENERGIES})
    out["C_curves"] = curves
    # summary at 64 keV: HU change for steps that matter clinically
    s = {}
    for k in ("liver", "muscle"):
        c = curves[f"{k}+lipid"]; i = c["x"].index(min(c["x"], key=lambda v: abs(v - 0.10)))
        s[f"{k}: +10% lipid (mass)"] = dict(d_rho=c["rho"][i] - c["rho"][0], d_hu64=c["hu"][64][i] - c["hu"][64][0])
    c = curves["lung tissue+air"]
    s["lung: air fraction 0.85 -> 0.90"] = dict(d_rho=float(np.interp(0.9, c["x"], c["rho"]) - np.interp(0.85, c["x"], c["rho"])),
                                                d_hu64=float(np.interp(0.9, c["x"], c["hu"][64]) - np.interp(0.85, c["x"], c["hu"][64])))
    c = curves["marrow+mineral"]
    s["trabecular: +5% mineral (mass)"] = dict(d_rho=float(np.interp(0.15, c["x"], c["rho"]) - np.interp(0.10, c["x"], c["rho"])),
                                               d_hu64=float(np.interp(0.15, c["x"], c["hu"][64]) - np.interp(0.10, c["x"], c["hu"][64])))
    s["blood: +1 mg/mL iodine"] = dict(d_rho=0.0, d_hu64=out["B_iodine_hu_per_mg_per_ml"][64])
    out["summary_64keV"] = s
    Path(rep).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Path(rep) / "sensitivity.json", "w"), indent=1)
    figs(out, Path(figdir))
    return out


def figs(o, fd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    col = {40: "#08306b", 64: "#2171b5", 80: "#6baed6", 120: "#c6dbef"}
    fig, ax = plt.subplots(1, 4, figsize=(11, 2.9))
    for a, key in zip(ax, ["liver+lipid", "marrow+mineral", "lung tissue+air", "blood+iodine"]):
        c = o["C_curves"][key]
        for E, cc in col.items():
            a.plot(c["x"], c["hu"][E], color=cc, lw=1.6, label=f"{E} keV")
        a.set_title(key); a.set_xlabel(c["xlabel"]); a.grid(alpha=.25, lw=.5)
    ax[0].set_ylabel("monoenergetic HU"); ax[0].legend(frameon=False, fontsize=7)
    fig.suptitle("F04 · Joint (volume-additive) composition changes: ideal HU vs energy (sensitivity, not human ranges)", fontsize=9)
    fig.tight_layout(); fig.savefig(fd / "f04_sensitivity_curves.png", dpi=200); fig.savefig(fd / "f04_sensitivity_curves.pdf")
    plt.close(fig)


if __name__ == "__main__":
    o = run(sys.argv[1], sys.argv[2])
    print(json.dumps(o["summary_64keV"], indent=1))
    print(json.dumps({k: v[64] for k, v in o["A_hu_per_pct_density"].items()}, indent=1))
