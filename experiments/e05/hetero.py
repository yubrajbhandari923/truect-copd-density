"""Patient-specific physics (2026-12-17): per-subject organ means, spatial intra-organ heterogeneity, emphysema burden inputs.

No training, no test subjects. COPD TRAIN (population means, threshold calibration) and VAL (evaluation) only.
Methods compared on identical ground-truth masks: truth, 3D U-Net (u5a_wide, saved VAL predictions), B0 = max(1+HU/1000,
0.0012) (raw CT), B3 = E01 frozen isotonic density map of the sigma-1 smoothed CT (learned intensity baseline).

usage (PYTHONPATH=$D:$D/experiments/e05; $W/.venv python):
  python hetero.py run <out> <train|val> [workers]   one JSON per subject in <out>/<split>/<sid>.json (+ VAL display slice npz)
  python hetero.py test                              self-test of the spatial metrics and the masked smoothing
Interior voxel = purity 1 (one class in the whole CT voxel) and all 6 neighbours of the same organ (3D erosion by 1).
"""
import json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from truect.data import CLASSES, ROOT, WORK, eval_mask, load, split
from organs import ORGANS

MODEL = "u5a_wide"
PRED = WORK / "results/e05/organ_eval/pred" / MODEL
ORG1 = {**ORGANS, "lung_parenchyma": ["lung_parenchyma"], "spine_trabecular": ["spine_trabecular"],
        "ribs_trabecular": ["ribs_trabecular"]}
# constant-truth controls: muscle and emphysema have one density per subject away from boundaries (checked on 10313)
ORG2 = ["lung_parenchyma", "spine_trabecular", "ribs_trabecular", "soft_tissue_muscle", "emphysema"]
SIGMAS = [0, 1, 2, 4]                       # voxels (0.6 mm)
LUNG = ORGANS["lungs"]
CT_EDGES = np.arange(-1100, -299, 1.0)      # HU, lung burden histograms (values outside go to the end bins)
RHO_EDGES = np.arange(0, 0.6001, 0.0005)    # g/cm^3


def b3_map():
    fc = json.load(open(ROOT / "reports/e01/frozen_comparators.json"))
    g = fc["grid"]; lut = np.asarray(fc["B3"]["density_lut"])
    bw = g["bin_width"]; centers = g["lo"] + bw * (np.arange(len(lut)) + 0.5)
    assert fc["B3"]["sigma"] == 1.0 and len(centers) == (g["hi"] - g["lo"] + 1) // bw
    return lambda ct: np.interp(ndi.gaussian_filter(np.clip(ct, g["lo"], g["hi"]).astype(np.float32), 1.0, mode="nearest"),
                                centers, lut).astype(np.float32)


def spatial(g, p):
    """Mean-centred agreement of two fields sampled on the same voxels."""
    g = g.astype(np.float64); p = p.astype(np.float64)
    gc, pc = g - g.mean(), p - p.mean()
    sg, sp = gc.std(), pc.std()
    r = float((gc * pc).mean() / (sg * sp)) if sg > 1e-6 and sp > 1e-6 else float("nan")
    return dict(r=r, crmse=float(np.sqrt(((pc - gc) ** 2).mean())), sd_true=float(sg), sd_pred=float(sp), n=int(g.size))


def msmooth(f, m, s):
    """Gaussian smoothing restricted to mask m (normalised convolution): no values from outside m leak in."""
    if s == 0:
        return f
    w = ndi.gaussian_filter(m.astype(np.float32), s)
    return ndi.gaussian_filter(np.where(m, f, 0).astype(np.float32), s) / np.maximum(w, 1e-6)


def hist(x, edges):
    return np.bincount(np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2), minlength=len(edges) - 1)


def bbox(m, pad):
    sl = ndi.find_objects(m.astype(np.uint8))[0]
    return tuple(slice(max(s.start - pad, 0), min(s.stop + pad, n)) for s, n in zip(sl, m.shape))


def subject(args):
    sid, part, out = args
    t, meta = load(sid)
    a, b = meta["valid_slices"]
    zs = slice(a, b + 1)
    em = np.stack([eval_mask(t, i) for i in range(a, b + 1)])
    box = (zs,) + bbox(em, 8)[1:]                     # in-plane crop to the evaluation region (+8 voxel margin)
    em = em[:, box[1], box[2]]
    cls = np.asarray(t["cls"][box]); pure = np.asarray(t["purity"][box]) == 255
    ct = np.asarray(t["ct"][box]).astype(np.float32); gt = np.asarray(t["density"][box]).astype(np.float32)
    f = {"true": gt}
    if part == "val":
        f["unet"] = np.load(PRED / f"{sid}_density.npy", mmap_mode="r")[box].astype(np.float32)
        f["b0"] = np.maximum(1 + ct / 1000, 0.0012)
        f["b3"] = b3_map()(ct)
        pcls = np.load(PRED / f"{sid}_cls.npy", mmap_mode="r")[box]
    res = dict(sid=sid, split=part, means={}, spatial={})
    inner = {}
    for o, cl in ORG1.items():
        m = np.isin(cls, [CLASSES.index(c) for c in cl]) & em
        if not m.any():
            continue
        inner[o] = ndi.binary_erosion(m) & pure & em     # 6-connected erosion, z included
        res["means"][o] = {k: dict(all=float(v[m].mean(dtype=np.float64)), n_all=int(m.sum()),
                                   interior=float(v[inner[o]].mean(dtype=np.float64)) if inner[o].any() else None,
                                   n_interior=int(inner[o].sum())) for k, v in f.items()}
    lung = np.isin(cls, [CLASSES.index(c) for c in LUNG]) & em
    emph = (cls == CLASSES.index("emphysema")) & lung
    H = dict(ct=(ct, CT_EDGES), true=(gt, RHO_EDGES))
    if part == "val":
        H.update(unet=(f["unet"], RHO_EDGES), b3=(f["b3"], RHO_EDGES))
    # histograms inside the GT lung mask; split by GT emphysema label only so that truth/diagnostics can be read off
    res["lung_hist"] = {k: dict(emph=hist(v[emph], e).tolist(), rest=hist(v[lung & ~emph], e).tolist()) for k, (v, e) in H.items()}
    res["lung_n"], res["emph_n"] = int(lung.sum()), int(emph.sum())
    if part == "val":
        pe = pcls == CLASSES.index("emphysema")
        plung = np.isin(pcls, [CLASSES.index(c) for c in LUNG]) & em          # fully automatic: the model's own lung mask
        res["unet_cls"] = dict(emph_in_gtlung=int((pe & lung).sum()), emph_in_predlung=int((pe & plung).sum()),
                               predlung_n=int(plung.sum()), tp=int((pe & emph).sum()),
                               dens_pred_in_predemph=float(f["unet"][pe & lung].mean()) if (pe & lung).any() else None,
                               dens_true_in_predemph=float(gt[pe & lung].mean()) if (pe & lung).any() else None)
        res["unet_predlung_hist"] = hist(f["unet"][plung], RHO_EDGES).tolist()
        for o in ORG2:
            if o not in inner or inner[o].sum() < 1000:
                continue
            m_all = np.isin(cls, [CLASSES.index(c) for c in ORG1[o]]) & em
            r = res["spatial"][o] = {}
            for k in ("unet", "b3", "b0"):
                r[k] = {"all_s0": spatial(gt[m_all], f[k][m_all])}
            bb = bbox(inner[o], 3 * max(SIGMAS) + 1)
            mi = inner[o][bb]
            for s in SIGMAS:
                g_s = msmooth(gt[bb], mi, s)[mi]
                for k in ("unet", "b3", "b0"):
                    r[k][f"interior_s{s}"] = spatial(g_s, msmooth(f[k][bb], mi, s)[mi])
            print(sid, o, {k: round(r[k]["interior_s0"]["r"], 3) for k in r}, flush=True)
        # display slice: largest GT lung-parenchyma area
        z = int((cls == CLASSES.index("lung_parenchyma")).sum((1, 2)).argmax())
        io = np.zeros(cls.shape[1:], np.uint8)
        for j, o in enumerate(ORG2):
            if o in inner:
                io |= inner[o][z].astype(np.uint8) << j
        np.savez_compressed(Path(out) / part / f"{sid}_slice.npz", z=z + a, ct=ct[z], true=gt[z], unet=f["unet"][z], b3=f["b3"][z],
                            cls=cls[z], em=em[z], interior_bits=io, org2=np.array(ORG2), classes=np.array(CLASSES),
                            sp=np.array([0.6 * float(meta["scale"][0]), 0.6, 0.6]))
    json.dump(res, open(Path(out) / part / f"{sid}.json", "w"))
    print("done", sid, flush=True)
    return sid


def run(out, part, workers=5):
    assert part in ("train", "val")
    (Path(out) / part).mkdir(parents=True, exist_ok=True)
    todo = [s for s in split()[part] if not (Path(out) / part / f"{s}.json").exists()]
    with Pool(int(workers)) as p:
        for s in p.imap_unordered(subject, [(s, part, out) for s in todo]):
            pass


def selftest():
    rng = np.random.default_rng(0)
    g = rng.normal(size=10000)
    s = spatial(g, 2 * g + 5)
    assert abs(s["r"] - 1) < 1e-9 and abs(s["sd_pred"] / s["sd_true"] - 2) < 1e-9 and abs(s["crmse"] - s["sd_true"]) < 1e-9
    assert np.isnan(spatial(np.ones(10), g[:10])["r"])
    m = np.zeros((20, 20, 20), bool); m[5:15, 5:15, 5:15] = True
    f = np.where(m, 1.0, 100.0).astype(np.float32)
    assert np.allclose(msmooth(f, m, 2)[m], 1, atol=1e-4)      # nothing leaks in from outside the mask
    assert hist(np.array([-5, 0.1, 0.25, 9]), np.array([0, 0.2, 0.4])).tolist() == [2, 2]
    print("selftest ok")


if __name__ == "__main__":
    {"run": run, "test": selftest}[sys.argv[1]](*sys.argv[2:])
