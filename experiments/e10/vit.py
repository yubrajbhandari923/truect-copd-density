"""E10.4 paired virtual imaging study (GPU): does the assigned lung tissue model change imaging biomarkers and their
dependence on dose and reconstruction? COPD VAL phantoms only. Simulator: drishya E01 variant 3 (experiments/realct/simct:
2-basis material model from the TrueCT 10313 attenuation tables, LEAP helical projection, 120 kVp spectrum with water
beam-hardening correction, detector blur, scatter-like kernel, Poisson noise; LEAP FBP calibrated on the TrueCT water
cylinder). Each phantom uses its OWN projection trajectory and mAs vector (pairing file), so the simulated volume lies
on the official recon grid (= the target grid).

Arms (identical anatomy and class map; mass density differs):
  original     phantom truth density on the CT grid
  reference    every voxel set to its class's TRAIN-mean density (fixed reference assignment; no texture)
  calibrated   normal-parenchyma density scaled by the E10.3 clinical-calibration factor k (rho - (1-k) s_par, from
               lungfrac full-slice fractions); vessels, airways, emphysema unchanged
Acquisitions: noiseless; noisy at the subject's mAs (1x) and at 0.5x. Reconstruction: LEAP ramp FBP, and the same with a
3D Gaussian post-filter (sigma 1 voxel) as a smoother 'kernel'. These are simulator settings, not vendor kernels.
Biomarkers on the truth lung mask (box-majority lungs group, FOV r <= 215 mm): mean, Perc15, LAA-950, LAA-910, noise SD.
  python vit.py <out_dir> <rank> <world> [n_subjects]
"""
import json, sys, time, zlib
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "realct" / "simct"))
sys.path.insert(0, str(HERE.parents[1]))
import leap_recon as R  # noqa: E402
from physics import V3, Spectral, intensities, noisy, to_g  # noqa: E402
from simct import CLASSES, materials, project  # noqa: E402
from truect.data import WORK, load, split  # noqa: E402

TRUECT = Path("/scratch/railabs/yb107/Datasets/TrueCT")
LUNGS = [CLASSES.index(c) for c in ("lung", "lung_parenchyma", "emphysema", "vessel", "fissure")]
PAD_Z, PAD_XY = 64, 128


def geometry(sid):
    """(angles, table z, mAs) of the subject's own helical scan (DICOM-CT-PD headers + mAs vector)."""
    import pydicom
    from concurrent.futures import ProcessPoolExecutor
    from simct import _hdr
    idx = dict(l.strip().split(",") for l in (TRUECT / "pairing/copd_index_map.txt").read_text().replace("\r", "").splitlines() if l.strip())
    sdir = TRUECT / f"projections/dcmproj_copd/dcm_{int(idx[sid]):03d}"
    with ProcessPoolExecutor(16) as ex:
        h = sorted(ex.map(_hdr, sorted(map(str, sdir.glob("proj_*.dcm"))), chunksize=64))
    ang, z = np.unwrap(np.array([r[1] for r in h])), np.array([r[2] for r in h])
    mas = np.fromfile(next(sdir.glob("mAs_vector_*.bin")), "<f4").astype(np.float64)
    assert len(mas) == len(ang), (sid, len(mas), len(ang))
    return ang, z, mas


def simulate(rho, cls, coef, ang, zz, mas, mas_scales, seed):
    """Returns {'noiseless': HU, 'noisy_x<s>': HU} on the input grid."""
    Z = rho.shape[0]
    vols = []
    for k in range(2):
        lut = np.array([coef[i][k] for i in range(len(CLASSES))], np.float32)
        v = (rho * lut[np.minimum(cls, len(CLASSES) - 1)]).astype(np.float32)
        v[cls == 255] = 0
        vols.append(np.pad(v[::-1], ((PAD_Z, PAD_Z), (PAD_XY, PAD_XY), (PAD_XY, PAD_XY))))
    A1, A2 = project(vols[0], ang, zz), project(vols[1], ang, zz)
    del vols
    sp_ = Spectral(BASIS, V3["al"], (float(A1.min()), float(A1.max())), (float(A2.min()), float(A2.max())))
    p = sp_(A1, A2, raw=True); del A1, A2
    ib, kk = intensities(p, V3["sb"], V3["ss"]); del p
    # as simct.run: volume padded for projection, FBP straight onto the unpadded recon grid (DICOM slice order)
    out = {"noiseless": R.to_hu(R.fbp(to_g(ib + V3["a"] * kk, sp_.poly), ang, zz, Z))}
    for s in mas_scales:
        g = noisy(ib, kk, V3["a"], V3["n0"], mas * s, np.random.default_rng(seed + int(100 * s)), sp_.poly)
        out[f"noisy_x{s:g}"] = R.to_hu(R.fbp(g, ang, zz, Z))
    return out


def biomarkers(h, m):
    v = h[m]
    hp = (h - ndi.gaussian_filter(h, 2.0))[m]
    return dict(mean=float(v.mean()), perc15=float(np.percentile(v, 15)), laa950=float((v < -950).mean()),
                laa910=float((v < -910).mean()), noise_hp_sd=float(hp.std()))


def main(out, rank, world, nsub):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    global BASIS
    BASIS, coef, mr, info = materials()
    C = json.load(open(HERE.parents[1] / "reports/e07/consts.json"))
    tmean = np.array(C["cohorts"]["copd"]["train_mean"], float)[:len(CLASSES)]
    cal = {}
    import csv
    for r in csv.DictReader(open(HERE.parents[1] / "reports/e10/lungsens.csv")):
        if r["config"] == "clinical_calibrated":
            cal[r["sid"]] = float(r["rho_par"]) / float(r["rho_par_orig"])
    sids = sorted(split()["val"])[:nsub][rank::world]
    for sid in sids:
        f = out / f"{sid}.json"
        if f.exists():
            continue
        t0 = time.time()
        t, meta = load(sid, ("density", "cls", "valid", "organ_pt"))
        rho = np.asarray(t["density"], np.float32); cls = np.asarray(t["cls"])
        a, b = meta["valid_slices"]
        lf = np.load(WORK / "results/e10/lungfrac_full" / f"{sid}.npz")
        r0, r1, c0, c1 = lf["box"]
        assert list(lf["zs"]) == list(range(a, b + 1)), "full-slice lung fractions expected"
        s_par = np.zeros_like(rho); s_par[a:b + 1, r0:r1, c0:c1] = lf["s_par"]
        arms = {"original": rho,
                "reference": np.where(cls < len(CLASSES), tmean[np.minimum(cls, len(CLASSES) - 1)], 0).astype(np.float32),
                "calibrated": (rho - (1 - cal[sid]) * s_par).astype(np.float32)}
        ang, zz, mas = geometry(sid)
        lung = np.isin(cls, LUNGS) & (np.asarray(t["valid"]) == 1)
        lung[:a] = lung[b + 1:] = False
        lung &= R.fov_mask()[None]
        res = dict(sid=sid, k_calibrated=cal[sid], n_lung=int(lung.sum()), mas_median=float(np.median(mas)), arms={})
        for arm, r in arms.items():
            sims = simulate(r, cls, coef, ang, zz, mas, (1.0, 0.5), zlib.crc32(f"{sid}{arm}".encode()) % 2**31)
            res["arms"][arm] = {}
            ideal = 1000 * (r * np.array([mr[i][69] for i in range(len(CLASSES))], np.float32)[np.minimum(cls, len(CLASSES) - 1)] / R.MU_WATER - 1)
            res["arms"][arm]["ideal70"] = biomarkers(ideal, lung)
            for acq, h in sims.items():
                res["arms"][arm][f"{acq}|ramp"] = biomarkers(h, lung)
                res["arms"][arm][f"{acq}|smooth"] = biomarkers(ndi.gaussian_filter(h, 1.0), lung)
            print(sid, arm, json.dumps({k: round(v["laa950"] * 100, 2) for k, v in res["arms"][arm].items()}), flush=True)
        res["sec"] = time.time() - t0
        json.dump(res, open(f, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 10)
