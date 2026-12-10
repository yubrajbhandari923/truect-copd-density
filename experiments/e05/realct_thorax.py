"""E05 quick fix 3: real-CT anatomical agreement restricted to the thorax (slices containing TotalSegmentator lung).

Training phantoms are thorax-only. Several DUHS series extend into the abdomen, where the models label contrast-
enhanced kidneys as scapula etc. (3D renders, reports/e05/failure3d). Restricting to slices that contain lung gives
agreement inside the training anatomy. 'all' = the original whole-body region (must equal organ_dist's saved Dice).
Usage: python realct_thorax.py <out_json> [n_proc]     (TotalSegmentator env; DUHS read-only)
"""
import json, sys
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np

from organ_dist import DICE_ORGANS, DUHS, REAL_PRED, REAL_TS, TS_ORGANS, dice, organ_masks, to_train, ts_names
from organs import ORGAN_IDX
from truect.data import WORK


def case(series):
    from nibabel.processing import resample_from_to, resample_to_output
    ct06 = resample_to_output(nib.as_closest_canonical(nib.load(DUHS / "images" / f"{series}.nii.gz")), voxel_sizes=0.6, order=1, cval=-1024)
    seg = {k: to_train(resample_from_to(nib.load(REAL_TS / series / f"{k}.nii.gz"), ct06, order=0)) for k in ("total", "body")}
    lab = np.asarray(seg["total"].dataobj).astype(np.int16)
    body = np.asarray(seg["body"].dataobj) > 0
    ts = {k: m & body for k, m in organ_masks(lab, ts_names()).items() if k in DICE_ORGANS}
    zs = np.nonzero(ts["lungs"].any((1, 2)))[0]  # axis 0 = I (training orientation I,P,L)
    thorax = np.zeros_like(body)
    if len(zs):
        thorax[zs.min():zs.max() + 1] = True
    res = dict(n_slices=int(body.shape[0]), lung_slices=[int(zs.min()), int(zs.max())] if len(zs) else None,
               frac_body_outside_thorax=float((body & ~thorax).sum() / body.sum()), dice={})
    for m, d in REAL_PRED.items():
        pc = np.asarray(nib.load(d / f"{series}__{m}__class.nii.gz").dataobj)
        assert pc.shape == body.shape, (series, m)
        for k, ref in ts.items():
            if not ref.any():
                continue
            pm = np.isin(pc, ORGAN_IDX[TS_ORGANS[k][1]]) & body
            res["dice"].setdefault(k, {})[m] = dict(all=dice(pm, ref), thorax=dice(pm & thorax, ref & thorax))
    print(series, round(res["frac_body_outside_thorax"], 3), flush=True)
    return series, res


if __name__ == "__main__":
    out = Path(sys.argv[1])
    cases = sorted(p.stem for p in (WORK / "results/e05/dist/real/cases").glob("*.json"))
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 8) as p:
        rows = dict(p.map(case, cases))
    # regression check: whole-body Dice must reproduce organ_dist's saved values
    for s, r in rows.items():
        old = json.load(open(WORK / "results/e05/dist/real/cases" / f"{s}.json"))["dice"]
        for k, v in r["dice"].items():
            for m, x in v.items():
                o = old[k][f"{m}_vs_ts"]
                assert o is None or abs(o - x["all"]) < 1e-9, (s, k, m, o, x["all"])
    json.dump(rows, open(out, "w"), indent=1)
    print("ok, regression check passed;", len(rows), "cases")
