"""E05 part 3: zero-shot evaluation of the COPD-trained models on other TrueCT cohorts (VAL split only).

Usage: python cohort_eval.py predict <cohort> <out> <rank> <world>   (GPU)
       python cohort_eval.py metrics <cohort> <out>                  (CPU)
<cohort> = lunglesions | liverlesions. Targets: $W/results/e05/cohorts/<cohort>/targets/<sid>/ (built on branch
experiment/e05-cohorts with the E00 recipe); meta.json "classes" = the 19 model classes first, then cohort-only
classes (liver, lesions, ...). Same evaluation region as COPD (truect.data.eval_mask). No retraining, no tuning.
Also records CT HU histograms per truth class in pure voxels (acquisition/reconstruction shift check vs COPD).
"""
import json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e02"))
from organ_eval import MODELS, baseline  # noqa: E402
from organs import C, accumulate, organ_table  # noqa: E402
from truect.data import CLASSES, ROOT, WORK, eval_mask, split  # noqa: E402
from truect.data import load as load_copd  # noqa: E402

ARR = ("ct", "density", "cls", "purity", "organ_pt", "valid")
H_EDGES = np.linspace(-1100, 2000, 621)


def subjects(cohort):
    if cohort == "copd":  # reference: same metrics/HU on COPD VAL (predictions symlinked from organ_eval)
        return split()["val"]
    return json.load(open(ROOT / f"configs/splits_{cohort}.json"))["val"]  # TEST of new cohorts stays untouched


def load(cohort, sid):
    if cohort == "copd":
        t, meta = load_copd(sid)
        return t, dict(meta, classes=CLASSES)
    assert sid in subjects(cohort), sid
    d = WORK / "results/e05/cohorts" / cohort / "targets" / sid
    meta = json.load(open(d / "meta.json"))
    assert meta["classes"][:C] == CLASSES, (sid, "extended class list must start with the 19 model classes")
    return {n: np.load(d / f"{n}.npy", mmap_mode="r") for n in ARR}, meta


def predict(cohort, out, rank, world):
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "realct"))
    from infer import load_models
    import train as t2d, train3d as t3d
    dev = torch.device("cuda")
    norm = json.load(open(t2d.NORM_PATH))
    cache = {}
    for m, sid in [(m, s) for m in MODELS for s in subjects(cohort)][rank::world]:
        d = out / "pred" / m
        if (d / f"{sid}_cls.npy").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        t, meta = load(cohort, sid)
        t0 = time.time()
        if m == "B3B4":
            pd, pc = baseline(t)
        else:
            if m not in cache:
                cache.clear(); cache.update(load_models(dev, [m]))
            net, cfg, is3d, _ = cache[m]
            pd, pc = (t3d if is3d else t2d).predict_volume(net, t["ct"], cfg, norm, meta["valid_slices"])
        np.save(d / f"{sid}_density.npy", pd.astype(np.float16)); np.save(d / f"{sid}_cls.npy", pc)
        print(f"pred {cohort} {m} {sid} {time.time() - t0:.0f}s", flush=True)


def metrics_one(args):
    cohort, out, m, sid = args
    t, meta = load(cohort, sid)
    names = meta["classes"]; Ct = len(names)
    pd = np.load(out / "pred" / m / f"{sid}_density.npy", mmap_mode="r")
    pc = np.load(out / "pred" / m / f"{sid}_cls.npy", mmap_mode="r")
    acc, hct = {}, np.zeros((Ct, len(H_EDGES) - 1), np.int64)
    for i in range(t["valid"].shape[0]):
        msk = eval_mask(t, i)
        if not msk.any():
            continue
        cls = np.asarray(t["cls"][i])[msk].astype(np.int64)
        assert (cls < Ct).all(), (sid, "unknown class inside the evaluation region")
        pure = np.asarray(t["purity"][i])[msk] == 255
        accumulate(acc, cls, np.asarray(t["density"][i], np.float64)[msk], np.asarray(pd[i], np.float64)[msk], pure,
                   np.asarray(pc[i])[msk].astype(np.int64), n_true=Ct)
        if m == MODELS[0]:
            ct = np.clip(np.asarray(t["ct"][i], np.float64)[msk][pure], H_EDGES[0], H_EDGES[-1] - 1e-6)
            b = np.searchsorted(H_EDGES, ct, side="right") - 1
            hct += np.bincount(cls[pure] * (len(H_EDGES) - 1) + b, minlength=hct.size).reshape(hct.shape)
    extra = {names[k]: [k] for k in range(C, Ct) if acc["n"][k] > 0}
    np.savez_compressed(out / "acc" / f"{m}__{sid}.npz", **acc, **({"h_ct": hct} if m == MODELS[0] else {}))
    return m, sid, organ_table(acc, extra=extra, names=names)


def metrics(cohort, out):
    (out / "acc").mkdir(exist_ok=True)
    jobs = [(cohort, out, m, s) for m in MODELS for s in subjects(cohort)]
    with Pool(min(len(jobs), int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))) as p:
        res = p.map(metrics_one, jobs)
    table = {}
    for m, sid, r in res:
        table.setdefault(m, {})[sid] = r
    json.dump(table, open(out / "organ_metrics.json", "w"), indent=1)
    print("wrote", out / "organ_metrics.json")


if __name__ == "__main__":
    mode, cohort, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]) / sys.argv[2]
    out.mkdir(parents=True, exist_ok=True)
    predict(cohort, out, int(sys.argv[4]), int(sys.argv[5])) if mode == "predict" else metrics(cohort, out)
