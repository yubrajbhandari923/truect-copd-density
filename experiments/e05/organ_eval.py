"""E05 part 1: organ-wise evaluation of existing models on the 10 COPD VALIDATION subjects (test untouched).

Usage: python organ_eval.py predict <out> <rank> <world>   (GPU; saves predictions, resumable)
       python organ_eval.py metrics <out>                   (CPU pool; per subject x model organ tables)
Models: E01 frozen B3 (isotonic LUT on sigma-1 CT) + B4 (per-bin material LUT), E02 u3_s11 (2D), u4f_s11 (2.5D,
fov loss), u5_s11 (3D, 150k), u5a_wide (3D wide, 75k; current best). Region: truect.data.eval_mask, as in E01/E02.
"""
import json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e02"))
from organs import accumulate, organ_table  # noqa: E402
from truect.data import ROOT, eval_mask, load, split  # noqa: E402

NETS = ["u3_s11", "u4f_s11", "u5_s11", "u5a_wide"]
MODELS = ["B3B4"] + NETS
FROZEN = ROOT / "reports/e01/frozen_comparators.json"


def baseline(t):
    from scipy.ndimage import gaussian_filter
    fz = json.load(open(FROZEN))
    g = fz["grid"]; lo, hi, w = g["lo"], g["hi"], g["bin_width"]
    centers = lo + w * (np.arange((hi - lo + 1) // w) + 0.5)
    assert fz["B3"]["sigma"] == fz["B4"]["sigma"] == 1.0
    x = gaussian_filter(np.clip(np.asarray(t["ct"], np.float32), lo, hi), 1.0, mode="nearest")
    pd = np.interp(x, centers, np.array(fz["B3"]["density_lut"])).astype(np.float16)
    pc = np.array(fz["B4"]["class_lut"], np.uint8)[np.clip(((x - lo) // w).astype(np.int64), 0, len(centers) - 1)]
    return pd, pc


def predict(out, rank, world):
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "realct"))
    from infer import load_models
    import train as t2d, train3d as t3d
    dev = torch.device("cuda")
    norm = json.load(open(t2d.NORM_PATH))
    jobs = [(m, s) for m in MODELS for s in split()["val"]][rank::world]
    cache = {}
    for m, sid in jobs:
        d = out / "pred" / m
        if (d / f"{sid}_cls.npy").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        t, meta = load(sid)
        t0 = time.time()
        if m == "B3B4":
            pd, pc = baseline(t)
            step = None
        else:
            if m not in cache:
                cache.clear(); cache.update(load_models(dev, [m]))
            net, cfg, is3d, step = cache[m]
            pd, pc = (t3d if is3d else t2d).predict_volume(net, t["ct"], cfg, norm, meta["valid_slices"])
        np.save(d / f"{sid}_density.npy", pd.astype(np.float16))
        np.save(d / f"{sid}_cls.npy", pc)  # written last: marks completion
        print(f"pred {m} {sid} step={step} {time.time() - t0:.0f}s", flush=True)


def metrics_one(args):
    out, m, sid = args
    t, meta = load(sid)
    pd = np.load(out / "pred" / m / f"{sid}_density.npy", mmap_mode="r")
    pc = np.load(out / "pred" / m / f"{sid}_cls.npy", mmap_mode="r")
    acc = {}
    for i in range(t["valid"].shape[0]):
        msk = eval_mask(t, i)
        if not msk.any():
            continue
        cls = np.asarray(t["cls"][i])[msk].astype(np.int64)
        accumulate(acc, cls, np.asarray(t["density"][i], np.float64)[msk], np.asarray(pd[i], np.float64)[msk],
                   np.asarray(t["purity"][i])[msk] == 255, np.asarray(pc[i])[msk].astype(np.int64))
    np.savez_compressed(out / "acc" / f"{m}__{sid}.npz", **acc)
    return m, sid, organ_table(acc)


def metrics(out):
    (out / "acc").mkdir(exist_ok=True)
    jobs = [(out, m, s) for m in MODELS for s in split()["val"]]
    with Pool(min(len(jobs), int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))) as p:
        res = p.map(metrics_one, jobs)
    table = {}
    for m, sid, r in res:
        table.setdefault(m, {})[sid] = r
    json.dump(table, open(out / "organ_metrics.json", "w"), indent=1)
    print("wrote", out / "organ_metrics.json")


if __name__ == "__main__":
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "predict":
        predict(out, int(sys.argv[3]), int(sys.argv[4]))
    else:
        metrics(out)
