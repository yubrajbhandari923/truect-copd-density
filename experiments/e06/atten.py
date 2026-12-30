"""E06.2 theoretical attenuation: mu(E) = rho * sum_j w_j (mu/rho)_j(E); HU_E = 1000 (mu/mu_water - 1).

Elemental (mu/rho)_j(E): xraylib 4.3.0 CS_Total (incl. coherent), elements H C N O Na Mg P S Cl K Ca Fe I
(element_mass_atten_xraylib.json, 5-150 keV in 0.5 keV steps; log-log interpolation). Water checked against NIST XCOM.

  python atten.py phantoms <out>   (cluster) every TRAIN/VAL phantom material of the 3 cohorts: composition, density,
                                   HU at ENERGIES from xraylib, and the DukeSim LAC table value at the same energy
                                   (validation). -> <out>/phantom_materials.csv
  python atten.py test
"""
import csv, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ENERGIES = [40, 50, 60, 64, 70, 80, 100, 120]
ELEMS = ["1", "6", "7", "8", "11", "12", "15", "16", "17", "19", "20", "26", "53"]
ELEM_JSON = Path("/home/yb107/ctsynth_truect/data/element_mass_atten_xraylib.json")
if not ELEM_JSON.exists():  # local copy of the same file (reports/e06)
    ELEM_JSON = HERE.parents[1] / "reports/e06/element_mass_atten_xraylib.json"
# NIST XCOM / Hubbell & Seltzer (NISTIR 5632) water, total with coherent, cm^2/g
NIST_WATER = {40: 0.2683, 50: 0.2269, 60: 0.2059, 80: 0.1837, 100: 0.1707}
TC = Path("/scratch/railabs/yb107/Datasets/TrueCT/phantoms")
COHORT_DIR = dict(copd="COPD", lunglesions="LungLesions", liverlesions="LiverLesions")

_D = None


def data(path=None):
    global _D
    if _D is None:
        _D = json.load(open(path or ELEM_JSON))
    return _D


def mu_rho(w, E):
    """Mass attenuation (cm^2/g) of a mixture with mass fractions w {Z-string: fraction} at energies E (keV)."""
    d = data()
    lE, lx = np.log(np.atleast_1d(E).astype(float)), np.log(d["energies_keV"])
    out = 0.0
    for z, f in w.items():
        if f:
            out = out + f * np.exp(np.interp(lE, lx, np.log(d["elements"][z])))
    return out


def mu_water(E):
    return mu_rho({"1": 0.111894, "8": 0.888106}, E)


def hu(rho, w, E):
    """Mass fractions are renormalised to sum 1: this reproduces the DukeSim LAC tables to < 0.005 HU for every TrueCT
    material (some tables list skin/lung fractions summing to 0.96-0.99; DukeSim evidently normalises)."""
    s = sum(w.values())
    return 1000 * (rho * mu_rho({z: f / s for z, f in w.items()}, E) / mu_water(E) - 1)


def phantoms(out):
    import openpyxl
    sys.path.insert(0, str(HERE.parents[1]))
    rows = []
    for cohort, cd in COHORT_DIR.items():
        sp = json.load(open(HERE.parents[1] / "configs" / f"splits_{cohort}.json"))
        for part in ("train", "val"):
            for sid in sp[part]:
                lac_d = TC / cd / "material_lac" / sid
                xl = sorted((TC / cd / "material_tables").glob(f"*_{sid}.xlsx"))
                if not lac_d.exists() or not xl:
                    print("missing", cohort, sid); continue
                xl = [x for x in xl if "highvasc" in x.name] or xl  # liver cohort: highvasc table when present
                lac = np.fromfile(lac_d / "lin_att_120kV_121materials.bin", np.float32).reshape(121, 120).astype(float)
                r = list(openpyxl.load_workbook(xl[0], read_only=True).worksheets[0].iter_rows(values_only=True))
                h = [str(x) for x in r[0]]
                for x in r[1:]:
                    if not x or x[h.index("Organ ID")] is None:
                        continue
                    oid, rho = int(x[h.index("Organ ID")]), float(x[h.index("Density")])
                    w = {z: float(x[h.index(z)] or 0) for z in ELEMS}
                    row = dict(cohort=cohort, sid=sid, split=part, organ_id=oid, name=x[0], mc=int(x[h.index("MC ID")]),
                               density=rho, wsum=sum(w.values()), **{f"w_{z}": v for z, v in w.items()})
                    for E in ENERGIES:
                        row[f"hu_xrl_{E}"] = float(hu(rho, w, E)[0])  # normalised fractions
                        row[f"hu_lac_{E}"] = float(1000 * (lac[oid, E - 1] / mu_water(E)[0] - 1)) if oid < 121 else np.nan
                    rows.append(row)
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(Path(out) / "phantom_materials.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print(len(rows), "rows")


def _test():
    for E, v in NIST_WATER.items():
        assert abs(mu_water(E)[0] / v - 1) < 0.005, (E, mu_water(E), v)
    assert abs(hu(1.0, {"1": 0.111894, "8": 0.888106}, 64)[0]) < 1e-9
    # density scaling is exact: +1% density -> HU shifts by 10 * (1 + HU/1000)
    w = {"1": 0.102, "6": 0.143, "7": 0.034, "8": 0.71, "11": 0.001, "15": 0.002, "16": 0.003, "17": 0.001, "19": 0.004}
    h0, h1 = hu(1.05, w, 64)[0], hu(1.05 * 1.01, w, 64)[0]
    assert abs((h1 - h0) - 10 * (1 + h0 / 1000)) < 1e-6
    print("atten test ok; water mu/rho 64 keV", float(mu_water(64)[0]), "muscle-like HU64", round(h0, 1))


if __name__ == "__main__":
    if sys.argv[1] == "test":
        if len(sys.argv) > 2:
            data(sys.argv[2])
        _test()
    elif sys.argv[1] == "phantoms":
        phantoms(sys.argv[2])
