"""E11.3 inference: every model on every VAL subject of every cohort (GPU). Same inference as E02/E05: Gaussian sliding
window (train3d.predict_volume), LiverLesions resampled to 0.6 mm slices and back (cohort_eval.predict_resampled).
Output results/e11/pred/<model>/<cohort>/<sid>_{density,cls}.npy (cls = index into common.CLASSES_EXT).
m_copd = the existing u5a_wide (E02 job 205979; 19 classes = first 19 of CLASSES_EXT): its E05 predictions are linked.
  python predict.py <model[@step]>[,<model>...] <rank> <world>
"""
import json, os, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e02"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e05"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import train as t2d  # noqa: E402
import train3d as t3d  # noqa: E402
from common import CLASSES_EXT, COHORTS, load, subjects  # noqa: E402
from truect.data import WORK  # noqa: E402

PRED = WORK / "results/e11/pred"
E05 = WORK / "results/e05/cohort_eval_noshell"


def predict_resampled(fn, ct, meta):  # = cohort_eval.predict_resampled (imported there with heavy deps)
    from scipy.ndimage import map_coordinates
    s = float(meta.get("scale", [1, 1, 1])[0])
    a, b = meta["valid_slices"]
    if abs(s - 1) < 0.1:
        return fn(ct, (a, b))
    lo, hi = max(a - 4, 0), min(b + 5, ct.shape[0])
    sub = np.asarray(ct[lo:hi], np.float32)
    nf = int(round(len(sub) * s))
    zf = (np.arange(nf) + 0.5) / s - 0.5
    fine = np.stack([map_coordinates(sub, [np.full(sub.shape[1:], z), *np.mgrid[:sub.shape[1], :sub.shape[2]]], order=1, mode="nearest") for z in zf])
    pdf, pcf = fn(fine, (0, nf - 1))
    zc = (np.arange(len(sub)) + 0.5) * s - 0.5
    pd, pc = np.zeros(ct.shape, np.float16), np.zeros(ct.shape, np.uint8)
    i0 = np.clip(np.floor(zc).astype(int), 0, nf - 1); i1 = np.clip(i0 + 1, 0, nf - 1); w = np.clip(zc - i0, 0, 1)[:, None, None]
    pd[lo:hi] = (pdf[i0].astype(np.float32) * (1 - w) + pdf[i1].astype(np.float32) * w).astype(np.float16)
    pc[lo:hi] = pcf[np.clip(np.rint(zc).astype(int), 0, nf - 1)]
    return pd, pc


def link_copd():
    for c in COHORTS:
        d = PRED / "m_copd" / c
        d.mkdir(parents=True, exist_ok=True)
        for s in subjects(c, "val"):
            for k in ("density", "cls"):
                dst, src = d / f"{s}_{k}.npy", E05 / c / "pred/u5a_wide" / f"{s}_{k}.npy"
                if not dst.exists():
                    os.symlink(src, dst)


def load_model(name, dev):
    m, _, step = name.partition("@")
    ck = WORK / "checkpoints/e11" / m / (f"step_{step}.pt" if step else "last.pt")
    s = torch.load(ck, map_location="cpu", weights_only=False)
    assert s["classes"] == CLASSES_EXT and s["step"] == (int(step) if step else s["cfg"]["iters"]), (name, s["step"])
    t3d.C = len(CLASSES_EXT)
    net = t3d.build(s["cfg"]).to(dev).eval()
    net.load_state_dict(s["model"])
    return net, s["cfg"]


def main(models, rank, world):
    dev = torch.device("cuda")
    norm = json.load(open(t2d.NORM_PATH))
    if rank == 0:
        link_copd()
    for name in models:
        if name == "m_copd":
            continue
        jobs = [(c, s) for c in COHORTS for s in subjects(c, "val")][rank::world]
        net, cfg = None, None
        for c, sid in jobs:
            d = PRED / name / c
            if (d / f"{sid}_cls.npy").exists():
                continue
            if net is None:
                net, cfg = load_model(name, dev)
            d.mkdir(parents=True, exist_ok=True)
            t, meta = load(c, sid, ("ct",))
            t0 = time.time()
            pd, pc = predict_resampled(lambda ct, zr: t3d.predict_volume(net, ct, cfg, norm, zr), t["ct"], meta)
            np.save(d / f"{sid}_density.npy", pd.astype(np.float16)); np.save(d / f"{sid}_cls.npy", pc)
            print(f"pred {name} {c} {sid} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1].split(","), int(sys.argv[2]), int(sys.argv[3]))
