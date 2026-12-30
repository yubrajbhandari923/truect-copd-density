"""E10.1-E10.3: lung biomarkers under assigned tissue properties (ideal 64 keV HU on the CT grid; COPD TRAIN/VAL).

Input: lungfrac.py output. Per CT voxel, normal parenchyma and emphysema get new densities
  d' = rho_target * (1 + alpha * (d / m - 1)),  d = the voxel's own (box-averaged) material density, m = subject mean,
so rho_target moves the tissue mean and alpha scales its within-tissue heterogeneity (alpha=1, rho_target=m: original).
mu = f_par d'_par (mu/rho)_par + f_emp d'_emp (mu/rho)_emp + mu_other; HU = 1000 (mu / mu_water(64 keV) - 1).
Geometry, vessels, airways, fissures and chest wall are untouched (isolated sensitivity, not an inflation model).
Lung mask: f_lung > 0.5 (box-majority lungs group). Biomarkers: mean, median, LAA-950, LAA-910, Perc15, SD,
emphysema extent D_anatomy = sum f_emp / sum f_lung (CT grid) and native (0.25 mm) fraction.
E10.2: B_recon from the official recon on the same voxels. E10.3 'clinical-calibrated': rho_par scaled per subject so
the ideal mean lung HU equals the CT-RATE clean-control line at the subject's lung volume (HU = A + B * V[L]) minus the
TrueCT recon-truth lung offset (recon is what clinical HU are comparable to); emphysema and heterogeneity unchanged.
  python lungsens.py <lungfrac_dir> <out.csv> <workers> <A> <B> <offset>
"""
import json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from truect.data import WORK  # noqa: E402

MUW = 0.20002496946311427  # water mu/rho 64 keV (xraylib; experiments/e06/atten.py), cm^2/g x 1 g/cm3
RHO_P = np.round(np.arange(0.10, 0.3501, 0.025), 3)
RHO_E = np.round(np.arange(0.02, 0.1001, 0.01), 3)
ALPHA = (0.0, 0.5, 1.0, 2.0)


def biomarkers(h):
    return dict(mean=float(h.mean()), median=float(np.median(h)), sd=float(h.std()), laa950=float((h < -950).mean()),
                laa910=float((h < -910).mean()), perc15=float(np.percentile(h, 15)))


def load(f):
    z = np.load(f)
    m = z["f_lung"] > 0.5
    g = {k: z[k][m].astype(np.float64) for k in ("f_par", "s_par", "f_emp", "s_emp", "mu_oth", "f_lung")}
    g["dp"] = np.where(g["f_par"] > 1e-6, g["s_par"] / np.maximum(g["f_par"], 1e-6), 0)
    g["de"] = np.where(g["f_emp"] > 1e-6, g["s_emp"] / np.maximum(g["f_emp"], 1e-6), 0)
    g["mp"], g["me"] = g["s_par"].sum() / g["f_par"].sum(), g["s_emp"].sum() / max(g["f_emp"].sum(), 1e-9)
    return z, m, g


def hu(g, z, rp, re, a):
    dp = np.maximum(rp * (1 + a * (g["dp"] / g["mp"] - 1)), 0.0012)
    de = np.maximum(re * (1 + a * (g["de"] / max(g["me"], 1e-9) - 1)), 0.0012)
    mu = g["f_par"] * dp * float(z["mur_par"]) + g["f_emp"] * de * float(z["mur_emp"]) + g["mu_oth"]
    return 1000 * (mu / MUW - 1)


def one(args):
    f, A, B, off = args
    sid = f.stem
    z, m, g = load(f)
    r0, r1, c0, c1 = z["box"]
    ct = np.load(WORK / "results/e00/targets" / sid / "ct.npy", mmap_mode="r")
    rec = np.stack([np.asarray(ct[k, r0:r1, c0:c1]) for k in z["zs"]])[m].astype(np.float64)
    vox_ml = 0.6 ** 3 * 2 / 1000  # every 2nd slice
    vol_l = float(g["f_lung"].size * vox_ml / 1000)  # mask voxels (f_lung > 0.5)
    base = dict(sid=sid, vol_l=vol_l, rho_par_orig=g["mp"], rho_emp_orig=g["me"],
                d_anat_grid=float(g["f_emp"].sum() / g["f_lung"].sum()),
                d_anat_native=float(z["nat_n_emp"] / max(z["nat_n_lung"], 1)))
    rows = [dict(base, config="recon", rho_par=np.nan, rho_emp=np.nan, alpha=np.nan, **biomarkers(rec)),
            dict(base, config="original", rho_par=g["mp"], rho_emp=g["me"], alpha=1.0, **biomarkers(hu(g, z, g["mp"], g["me"], 1.0)))]
    for rp in RHO_P:
        for re in RHO_E:
            for a in ALPHA:
                rows.append(dict(base, config="grid", rho_par=rp, rho_emp=re, alpha=a, **biomarkers(hu(g, z, rp, re, a))))
    target = A + B * vol_l - off  # ideal mean HU that would reconstruct like a clean clinical lung of this volume
    lo, hi = 0.02, g["mp"] * 1.5
    for _ in range(40):  # mean HU increases with rho_par
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if hu(g, z, mid, g["me"], 1.0).mean() < target else (lo, mid)
    rp = (lo + hi) / 2
    rows.append(dict(base, config="clinical_calibrated", rho_par=rp, rho_emp=g["me"], alpha=1.0, target_mean=target,
                     **biomarkers(hu(g, z, rp, g["me"], 1.0))))
    return rows


if __name__ == "__main__":
    import csv
    src, out, nw, A, B, off = sys.argv[1], sys.argv[2], int(sys.argv[3]), *map(float, sys.argv[4:7])
    fs = sorted(Path(src).glob("*.npz"))
    rows = []
    with Pool(nw) as p:
        for r in p.imap_unordered(one, [(f, A, B, off) for f in fs]):
            rows += r; print(r[0]["sid"], len(r), flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(len(rows), "rows ->", out)
