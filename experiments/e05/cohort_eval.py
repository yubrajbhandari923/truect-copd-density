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
# pt93: fit converged to flips (0,1,1), slice scale 0.78 (all other liver cases 1.99-2.01 with flips (1,0,0)), r 0.906
EXCLUDED = {"pt93": "registration failed (wrong orientation/scale), job 212818"}
# SHELL=exclude (E05 correction): eval_mask is meant to exclude outside air but tests the organ at the voxel centre,
# while truth cls is the box majority. Body-surface voxels centred in skin but mostly outside air are therefore class
# 'air' and were scored as airway (reports/e05/airway_check). 'exclude' drops voxels whose class is air but whose centre
# organ is not an airway organ (no airway ID: outside air dominates). Truth stays the box majority (= training target;
# scoring against the centre class instead lowered thin-structure Dice, smoke test 2026-12-10). Default 'include' =
# as first reported.
SHELL = os.environ.get("SHELL_VOXELS", "include")
AIR = CLASSES.index("air")
CLASS_DENS = WORK / "results/e05/class_density_copd_train.json"
D2_EDGES = np.linspace(0.9, 1.2, 151)  # pure-voxel true vs predicted density histogram (soft-tissue range)


def subjects(cohort):
    if cohort == "copd":  # reference: same metrics/HU on COPD VAL (predictions symlinked from organ_eval)
        return split()["val"]
    # TEST of new cohorts stays untouched; EXCLUDED = registration failures (decided from the alignment fit only)
    return [s for s in json.load(open(ROOT / f"configs/splits_{cohort}.json"))["val"] if s not in EXCLUDED]


def load(cohort, sid):
    if cohort == "copd":
        t, meta = load_copd(sid)
        return t, dict(meta, classes=CLASSES)
    assert sid in subjects(cohort), sid
    d = WORK / "results/e05/cohorts" / cohort / "targets" / sid
    meta = json.load(open(d / "meta.json"))
    assert meta["classes"][:C] == CLASSES, (sid, "extended class list must start with the 19 model classes")
    return {n: np.load(d / f"{n}.npy", mmap_mode="r") for n in ARR}, meta


def predict_resampled(fn, ct, meta):
    """Models were trained on ~0.6 mm slices. If the fitted slice-axis scale says otherwise (liver recons: s_z ~2,
    i.e. ~1.2 mm slices), resample the CT to 0.6 mm along z (linear), predict, and bring predictions back to the
    target grid (density: linear, class: nearest). In-plane scales are ~1 in every cohort and are left alone."""
    from scipy.ndimage import map_coordinates
    s = float(meta.get("scale", [1, 1, 1])[0])
    a, b = meta["valid_slices"]
    if abs(s - 1) < 0.1:
        return fn(ct, (a, b))
    lo, hi = max(a - 4, 0), min(b + 5, ct.shape[0])
    sub = np.asarray(ct[lo:hi], np.float32)
    nf = int(round(len(sub) * s))
    zf = (np.arange(nf) + 0.5) / s - 0.5   # fine-slice centres in coarse index units
    fine = np.stack([map_coordinates(sub, [np.full(sub.shape[1:], z), *np.mgrid[:sub.shape[1], :sub.shape[2]]], order=1, mode="nearest") for z in zf])
    pdf, pcf = fn(fine, (0, nf - 1))
    zc = (np.arange(len(sub)) + 0.5) * s - 0.5  # coarse-slice centres in fine index units
    pd, pc = np.zeros(ct.shape, np.float16), np.zeros(ct.shape, np.uint8)
    i0 = np.clip(np.floor(zc).astype(int), 0, nf - 1); i1 = np.clip(i0 + 1, 0, nf - 1); w = np.clip(zc - i0, 0, 1)[:, None, None]
    pd[lo:hi] = (pdf[i0].astype(np.float32) * (1 - w) + pdf[i1].astype(np.float32) * w).astype(np.float16)
    pc[lo:hi] = pcf[np.clip(np.rint(zc).astype(int), 0, nf - 1)]
    print(f"  z-resampled: s_z={s:.3f}, {len(sub)} -> {nf} slices", flush=True)
    return pd, pc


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
            pd, pc = predict_resampled(lambda ct, zr: baseline(dict(ct=ct)), t["ct"], meta)
        else:
            if m not in cache:
                cache.clear(); cache.update(load_models(dev, [m]))
            net, cfg, is3d, _ = cache[m]
            pd, pc = predict_resampled(lambda ct, zr: (t3d if is3d else t2d).predict_volume(net, ct, cfg, norm, zr),
                                       t["ct"], meta)
        np.save(d / f"{sid}_density.npy", pd.astype(np.float16)); np.save(d / f"{sid}_cls.npy", pc)
        print(f"pred {cohort} {m} {sid} {time.time() - t0:.0f}s", flush=True)


def truth_lut(t, lo, hi):
    """organ ID -> class, from pure voxels (purity 255: the whole box is one class, so it is the organ's class)."""
    cnt = np.zeros(256 * 256, np.int64)
    for i in range(lo, hi + 1, 2):
        ev = eval_mask(t, i) & (np.asarray(t["purity"][i]) == 255)
        cnt += np.bincount(np.asarray(t["organ_pt"][i])[ev].astype(np.int64) * 256 + np.asarray(t["cls"][i])[ev], minlength=cnt.size)
    cnt = cnt.reshape(256, 256)
    lut = np.where(cnt.sum(1) > 0, cnt.argmax(1), -1)
    return lut


def class_density():
    """Mean phantom density per class over all eval voxels of the COPD TRAIN subjects (every 4th slice): the density a
    voxel would get if density followed the predicted class label alone. All voxels, not pure ones: thin classes
    (fissure, cortical spine/scapula/sternum) have no pure voxel at 0.6 mm."""
    if CLASS_DENS.exists():
        return np.array(json.load(open(CLASS_DENS))["mean"])
    s, n = np.zeros(C), np.zeros(C)
    for sid in split()["train"]:
        t, _ = load_copd(sid)
        for i in range(0, t["valid"].shape[0], 4):
            ev = eval_mask(t, i)
            c = np.asarray(t["cls"][i])[ev].astype(np.int64)
            s += np.bincount(c, np.asarray(t["density"][i], np.float64)[ev], minlength=C); n += np.bincount(c, minlength=C)
    assert (n > 0).all(), dict(zip(CLASSES, n))
    mean = s / n
    json.dump(dict(classes=CLASSES, mean=mean.tolist(), n=n.tolist(), subjects="COPD TRAIN, all eval voxels, every 4th slice"),
              open(CLASS_DENS, "w"), indent=1)
    return mean


def metrics_one(args):
    cohort, out, m, sid = args
    t, meta = load(cohort, sid)
    names = meta["classes"]; Ct = len(names)
    pd = np.load(out / "pred" / m / f"{sid}_density.npy", mmap_mode="r")
    pc = np.load(out / "pred" / m / f"{sid}_cls.npy", mmap_mode="r")
    acc, hct = {}, np.zeros((Ct, len(H_EDGES) - 1), np.int64)
    a, b = meta.get("valid_slices", [0, t["valid"].shape[0] - 1])
    air_ids = np.nonzero(truth_lut(t, a, b) == AIR)[0] if SHELL == "exclude" else None
    dl = class_density()
    nb = len(D2_EDGES) - 1
    lab = dict(ae_label=np.zeros(Ct), e_label=np.zeros(Ct), n_shell=0, h2=np.zeros((Ct, nb, nb), np.int64))
    for i in range(t["valid"].shape[0]):
        msk = eval_mask(t, i)
        if not msk.any():
            continue
        if air_ids is not None:
            shell = (np.asarray(t["cls"][i]) == AIR) & ~np.isin(np.asarray(t["organ_pt"][i]), air_ids)
            lab["n_shell"] += int((shell & msk).sum())
            msk &= ~shell
        cls = np.asarray(t["cls"][i])[msk].astype(np.int64)
        assert (cls < Ct).all(), (sid, "unknown class inside the evaluation region")
        pure = np.asarray(t["purity"][i])[msk] == 255
        td, pdv, pcv = np.asarray(t["density"][i], np.float64)[msk], np.asarray(pd[i], np.float64)[msk], np.asarray(pc[i])[msk].astype(np.int64)
        accumulate(acc, cls, td, pdv, pure, pcv, n_true=Ct)
        el = dl[pcv] - td  # label-implied density error
        lab["ae_label"] += np.bincount(cls, np.abs(el), minlength=Ct); lab["e_label"] += np.bincount(cls, el, minlength=Ct)
        ib = [np.clip(np.searchsorted(D2_EDGES, x[pure], side="right") - 1, -1, nb) for x in (td, pdv)]
        ok = (ib[0] >= 0) & (ib[0] < nb) & (ib[1] >= 0) & (ib[1] < nb)
        lab["h2"] += np.bincount((cls[pure][ok] * nb + ib[0][ok]) * nb + ib[1][ok], minlength=lab["h2"].size).reshape(lab["h2"].shape)
        if m == MODELS[0]:
            ct = np.clip(np.asarray(t["ct"][i], np.float64)[msk][pure], H_EDGES[0], H_EDGES[-1] - 1e-6)
            b = np.searchsorted(H_EDGES, ct, side="right") - 1
            hct += np.bincount(cls[pure] * (len(H_EDGES) - 1) + b, minlength=hct.size).reshape(hct.shape)
    extra = {names[k]: [k] for k in range(C, Ct) if acc["n"][k] > 0}
    np.savez_compressed(out / "acc" / f"{m}__{sid}.npz", **acc, **({"h_ct": hct} if m == MODELS[0] else {}),
                        ae_label=lab["ae_label"], e_label=lab["e_label"], h2=lab["h2"], n_shell=lab["n_shell"])
    print(f"{m} {sid}: shell={SHELL} n_shell={lab['n_shell']} airway IDs={air_ids.tolist() if air_ids is not None else None}", flush=True)
    return m, sid, organ_table(acc, extra=extra, names=names)


def metrics(cohort, out):
    (out / "acc").mkdir(exist_ok=True)
    class_density()  # build once before the pool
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
