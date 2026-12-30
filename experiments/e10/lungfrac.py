"""E10.1/E10.2: lung material fractions on the CT grid for COPD TRAIN/VAL phantoms (cluster, CPU).

For every 2nd valid CT slice, exact box averages of the 0.25 mm phantom (same transform and box weights as the E00
targets, read from targets/<sid>/meta.json): per CT voxel
  f_par, s_par   volume fraction and fraction-weighted density of normal parenchyma (names lung_parenchyma, lung)
  f_emp, s_emp   the same for emphysema
  mu_oth         64 keV attenuation (cm^-1) of everything else in the box (vessels, fissures, airways, chest wall)
  lungs          1 where the box-majority class is in the lungs group (lung, lung_parenchyma, emphysema, vessel,
                 fissure; as E05 huvar PH_GROUPS), 0 elsewhere (stored only inside the lung bounding box)
Parenchyma/emphysema attenuation per unit density (mu/rho at 64 keV) is constant per subject (one lung composition).
Native (0.25 mm) statistics: emphysema volume fraction of the lungs (D_anatomy), parenchyma/emphysema density
distributions (organ-ID level). Output <out>/<sid>.npz. Usage: python lungfrac.py <out> <workers> [val_full]
"""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from truect.data import WORK, split  # noqa: E402

SRC = Path("/scratch/railabs/yb107/Datasets/TrueCT/phantoms/COPD")
VR, VP, KEV = 0.6, 0.25, 64
STEP = 2  # every 2nd slice for the sensitivity study; 1 for E10.4 (full volumes, VAL only)
PAR, EMP = ("lung_parenchyma", "lung"), ("emphysema",)
LUNGS = ("lung", "lung_parenchyma", "emphysema", "vessel", "fissure")


def box_weights(n_recon, n_ph, A, sign, s):  # copy of experiments/e00/build_targets.box_weights (branch e00)
    e = (A + sign * s * VR * np.arange(n_recon + 1)) / VP
    lo, hi = np.minimum(e[:-1], e[1:]), np.maximum(e[:-1], e[1:])
    rows, cols, vals = [], [], []
    for i in range(n_recon):
        for j in range(max(0, int(np.floor(lo[i]))), min(n_ph, int(np.ceil(hi[i])))):
            w = min(hi[i], j + 1) - max(lo[i], j)
            if w > 0:
                rows.append(i), cols.append(j), vals.append(w / (hi[i] - lo[i]))
    return sparse.csr_matrix((vals, (rows, cols)), shape=(n_recon, n_ph), dtype=np.float32)


def tables(sid):
    import openpyxl
    r = list(openpyxl.load_workbook(SRC / f"material_tables/challenge_materials_copd_smeared_{sid}.xlsx", read_only=True).worksheets[0].iter_rows(values_only=True))
    h = [str(x) for x in r[0]]
    tab = {int(x[h.index("Organ ID")]): (str(x[0]), float(x[h.index("Density")])) for x in r[1:] if x and x[h.index("Organ ID")] is not None}
    lac = np.fromfile(SRC / f"material_lac/{sid}/lin_att_120kV_121materials.bin", np.float32).reshape(121, 120)[:, KEV - 1].astype(np.float64)
    return tab, lac


def one(args):
    out, sid = args
    f = Path(out) / f"{sid}.npz"
    if f.exists():
        return sid, "cached"
    meta = json.load(open(WORK / "results/e00/targets" / sid / "meta.json"))
    perm, flips, A, s = meta["perm"], meta["flips"], meta["A_mm"], meta["scale"]
    pshape, rshape = meta["phantom_shape_zyx"], meta["recon_shape"]
    pf = next(SRC.glob(f"phantom_{sid}_*.bin"))
    vol = np.memmap(pf, dtype=np.uint8, mode="r").reshape(pshape)
    tab, lac = tables(sid)
    L = lambda d: np.array([d.get(i, 0.0) for i in range(256)], np.float64)  # noqa: E731
    name = {k: v[0] for k, v in tab.items()}
    rho = L({k: v[1] for k, v in tab.items()})
    ispar = L({k: 1.0 for k, n in name.items() if n in PAR}); isemp = L({k: 1.0 for k, n in name.items() if n in EMP})
    islung = L({k: 1.0 for k, n in name.items() if n in LUNGS})
    mu = np.pad(lac, (0, 256 - lac.size))
    mur = {g: float(np.median([mu[k] / rho[k] for k, n in name.items() if n in grp])) for g, grp in (("par", PAR), ("emp", EMP))}
    Wm = [box_weights(rshape[m], pshape[perm[m]], A[m], -1 if flips[m] else 1, s[m]) for m in range(3)]
    inv = [perm.index(a) for a in range(3)]
    Wz, Wy, Wx = Wm[inv[0]], Wm[inv[1]], Wm[inv[2]]
    to_recon = (lambda a: a) if inv[1] == 1 else (lambda a: a.T)
    a, b = meta["valid_slices"]
    zs = list(range(a, b + 1, STEP))
    # lung bounding box in recon rows/cols from the CT-grid class targets
    cls = np.load(WORK / "results/e00/targets" / sid / "cls.npy", mmap_mode="r")
    lung_idx = [i for i, n in enumerate(meta["classes"]) if n in LUNGS]
    m2 = np.zeros(rshape[1:], bool)
    for z in zs[::8]:
        m2 |= np.isin(np.asarray(cls[z]), lung_idx)
    rr, cc = np.flatnonzero(m2.any(1)), np.flatnonzero(m2.any(0))
    r0, r1, c0, c1 = max(rr[0] - 8, 0), min(rr[-1] + 9, rshape[1]), max(cc[0] - 8, 0), min(cc[-1] + 9, rshape[2])
    F = {k: np.zeros((len(zs), r1 - r0, c1 - c0), np.float32) for k in ("f_par", "s_par", "f_emp", "s_emp", "mu_oth", "f_lung")}
    nat = dict(n_lung=0.0, n_par=0.0, n_emp=0.0, h_par=np.zeros(600), h_emp=np.zeros(600))  # native counts, density hist (0..0.6, 1e-3)
    for j, z in enumerate(zs):
        row = Wz.getrow(z)
        slab = np.asarray(vol[row.indices.min():row.indices.max() + 1])
        wz = np.zeros(slab.shape[0], np.float32); wz[row.indices - row.indices.min()] = row.data
        proj = lambda img: to_recon(np.asarray(Wy @ (Wx @ img.T).T))[r0:r1, c0:c1]  # noqa: E731
        zavg = lambda lut: np.tensordot(wz, lut[slab].astype(np.float32), axes=1)  # noqa: E731
        F["f_par"][j], F["s_par"][j] = proj(zavg(ispar)), proj(zavg(ispar * rho))
        F["f_emp"][j], F["s_emp"][j] = proj(zavg(isemp)), proj(zavg(isemp * rho))
        F["mu_oth"][j] = proj(zavg(mu * (1 - ispar - isemp)))
        F["f_lung"][j] = proj(zavg(islung))
        c = np.bincount(slab[slab.shape[0] // 2].ravel(), minlength=256).astype(float)  # native: centre phantom slice
        nat["n_lung"] += (c * islung).sum(); nat["n_par"] += (c * ispar).sum(); nat["n_emp"] += (c * isemp).sum()
        for g, msk in (("par", ispar), ("emp", isemp)):
            ids = np.flatnonzero(msk * c)
            nat[f"h_{g}"] += np.bincount(np.clip((rho[ids] * 1000).astype(int), 0, 599), c[ids], minlength=600)
    np.savez_compressed(str(f)[:-4] + ".tmp.npz", **F, zs=np.array(zs), box=np.array([r0, r1, c0, c1]),
                        mur_par=mur["par"], mur_emp=mur["emp"], **{f"nat_{k}": v for k, v in nat.items()})
    os.replace(str(f)[:-4] + ".tmp.npz", f)
    return sid, len(zs)


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    sids = sorted(split()["train"] + split()["val"])
    if len(sys.argv) > 3 and sys.argv[3] == "val_full":
        STEP, sids = 1, sorted(split()["val"])
    with Pool(int(sys.argv[2])) as p:
        for r in p.imap_unordered(one, [(out, s) for s in sids]):
            print(*r, flush=True)
