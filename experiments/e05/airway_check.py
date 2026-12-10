"""E05 correction check: how much of the reported 'airways' error is the body-surface shell and the phantom end caps?

Found from the 3D failure renders (failure3d.py): truth class 'air' inside the evaluation region also covers voxels on
the skin surface. Reason: cls = box-majority class, but eval_mask keeps voxels by the organ ID at the voxel CENTRE
(organ_pt != 0). A surface voxel whose centre is in skin but whose box is mostly outside air is therefore class 'air'.
Also, at the first/last valid slices (phantom end caps) the model predicts air where truth is skin.

Variants (same predictions, same density errors; only the airway voxel set changes):
  A  as reported in E05 parts 1/3: truth = cls == air, eval_mask
  B  truth = centre organ is an airway: organ_pt in {IDs whose pure voxels are class 'air'}, eval_mask
  C  B and excluding ZCAP slices at each end of the valid slab (pred is also restricted)
Usage: python airway_check.py <cohort> <out_json>    cohort = copd | lunglesions   (VAL subjects only)
"""
import json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cohort_eval import load, subjects
from organ_eval import MODELS
from truect.data import CLASSES, WORK, eval_mask

AIR = CLASSES.index("air")
ZCAP = 5
R = WORK / "results/e05/cohort_eval"


def airway_ids(t, a, b):
    """organ_pt IDs whose pure voxels are class 'air' (internal airways; outside air ID 0 is not in eval_mask)."""
    ids = set()
    for i in range(a, b + 1, 4):
        op, c, pu = np.asarray(t["organ_pt"][i]), np.asarray(t["cls"][i]), np.asarray(t["purity"][i])
        ids |= set(np.unique(op[(pu == 255) & (c == AIR)]).tolist())
    return sorted(ids - {0, 255})


def case(args):
    cohort, sid = args
    t, meta = load(cohort, sid)
    a, b = meta["valid_slices"]
    ids = airway_ids(t, a, b)
    P = {m: (np.load(R / cohort / "pred" / m / f"{sid}_density.npy", mmap_mode="r"),
             np.load(R / cohort / "pred" / m / f"{sid}_cls.npy", mmap_mode="r")) for m in MODELS}
    acc = {m: {v: np.zeros(6) for v in "ABC"} for m in MODELS}  # tp, n_true, n_pred, sum|e|, sum e, n_shell_true
    for i in range(a, b + 1):
        ev = eval_mask(t, i)
        c, op = np.asarray(t["cls"][i]), np.asarray(t["organ_pt"][i])
        gd = np.asarray(t["density"][i], np.float32)
        tA = ev & (c == AIR)
        tB = ev & np.isin(op, ids)
        cap = i < a + ZCAP or i > b - ZCAP
        for m, (pdv, pcv) in P.items():
            pc = np.asarray(pcv[i]) == AIR
            pd = np.asarray(pdv[i], np.float32)
            for v, tm in (("A", tA), ("B", tB), ("C", tB if not cap else None)):
                if tm is None:
                    continue
                pm = pc & ev
                e = pd[tm] - gd[tm]
                acc[m][v] += [(tm & pm).sum(), tm.sum(), pm.sum(), np.abs(e).sum(), e.sum(), (tA & ~tB).sum()]
    print(sid, "airway IDs", ids, flush=True)
    return sid, ids, {m: {v: x.tolist() for v, x in d.items()} for m, d in acc.items()}


def summarise(rows):
    out = {}
    for m in MODELS:
        out[m] = {}
        for v in "ABC":
            tot = np.sum([r[2][m][v] for r in rows], 0)
            per = [r[2][m][v] for r in rows]
            out[m][v] = dict(dice_pooled=2 * tot[0] / (tot[1] + tot[2]), mae=tot[3] / tot[1], bias=tot[4] / tot[1],
                             dice_subject_mean=float(np.mean([2 * p[0] / (p[1] + p[2]) for p in per])),
                             n_true=int(tot[1]), n_pred=int(tot[2]))
        tA = np.sum([r[2][m]["A"] for r in rows], 0)
        out[m]["shell_fraction_of_A_truth"] = float(tA[5] / tA[1])
    return out


if __name__ == "__main__":
    if sys.argv[1] == "test":
        t = dict(organ_pt=np.array([[[0, 70, 4], [70, 70, 4]]], np.uint8), cls=np.array([[[AIR, AIR, AIR], [AIR, AIR, 8]]], np.uint8),
                 purity=np.array([[[255, 255, 100], [255, 255, 255]]], np.uint8))
        assert airway_ids(t, 0, 0) == [70], airway_ids(t, 0, 0)  # ID 4 voxel is air only by majority (impure): excluded
        print("ok"); sys.exit()
    cohort, out = sys.argv[1], Path(sys.argv[2])
    with Pool(10) as p:
        rows = p.map(case, [(cohort, s) for s in subjects(cohort)])
    res = dict(cohort=cohort, z_cap_slices=ZCAP, airway_ids={r[0]: r[1] for r in rows}, models=summarise(rows),
               per_subject={r[0]: r[2] for r in rows})
    json.dump(res, open(out, "w"), indent=1)
    for m, d in res["models"].items():
        print(m, {v: {k: round(x, 4) if isinstance(x, float) else x for k, x in d[v].items()} for v in "ABC"},
              "shell", round(d["shell_fraction_of_A_truth"], 3))
