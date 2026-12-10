"""E05 sanity checks of CT-grid targets for a non-COPD cohort: TRUECT_COHORT=<c> python cohort_check.py <sid> [...]

Writes OUT/checks/<sid>.json (alignment r/scale/orientation, labels present, voxel counts per class in the eval
region, CT HU median in pure voxels per class, valid fraction, unknown-class voxels in the eval region) and
OUT/classes.json (the extended class list that cls indexes).
"""
import json
import sys

import numpy as np

from common import CLASSES_EXT, COHORT, OUT
from truect.data import eval_mask


def check(sid):
    al = json.load(open(OUT / f"alignment/{sid}.json"))
    meta = json.load(open(OUT / f"targets/{sid}/meta.json"))
    assert meta["classes"] == CLASSES_EXT, sid
    t = {n: np.load(OUT / f"targets/{sid}/{n}.npy", mmap_mode="r") for n in ("ct", "cls", "purity", "organ_pt", "valid")}
    C = len(CLASSES_EXT)
    n_eval, n_pure = np.zeros(C + 1, np.int64), np.zeros(C + 1, np.int64)  # last bin = 255 (unknown)
    hu = {c: [] for c in range(C)}
    pt_ids = np.zeros(256, np.int64)
    for i in range(t["ct"].shape[0]):
        m = eval_mask(t, i)
        pt_ids += np.bincount(np.asarray(t["organ_pt"][i]).ravel(), minlength=256)
        if not m.any():
            continue
        cl = np.asarray(t["cls"][i])[m]
        cl = np.where(cl == 255, C, cl)
        n_eval += np.bincount(cl, minlength=C + 1)
        pure = np.asarray(t["purity"][i])[m] == 255
        ct = np.asarray(t["ct"][i])[m]
        n_pure += np.bincount(cl[pure], minlength=C + 1)
        for c in np.unique(cl[pure]):
            if c < C:
                hu[c].append(ct[pure & (cl == c)][::7])  # every 7th pure voxel: enough for a median
    f = al["fine"]["full"]
    res = dict(
        id=sid, cohort=COHORT, alignment_r=f["r"], scale=f["scale"], perm=al["orientation"]["perm"],
        flips=al["orientation"]["flips"], runner_up_margin_r3mm=al["runner_up"]["margin"],
        recon_axes_increasing=al["anatomy"]["recon_axes_increasing"], valid_fraction=meta["valid_fraction"],
        eval_fraction=float(n_eval.sum() / np.prod(t["ct"].shape)),
        organ_ids_present_pointsampled=[int(k) for k in np.flatnonzero(pt_ids) if k != 255],
        classes_present_eval=[CLASSES_EXT[c] for c in range(C) if n_eval[c]],
        unknown_cls_voxels_in_eval=int(n_eval[C]),
        eval_voxels_per_class={CLASSES_EXT[c]: int(n_eval[c]) for c in range(C) if n_eval[c]},
        pure_voxels_per_class={CLASSES_EXT[c]: int(n_pure[c]) for c in range(C) if n_pure[c]},
        ct_hu_median_pure={CLASSES_EXT[c]: float(np.median(np.concatenate(v))) for c, v in hu.items() if v},
        ct_vs_mu70=meta["ct_vs_mu70"], xlsx=meta.get("xlsx"),
        xlsx_vs_conv_table_max_abs_density_diff=meta.get("xlsx_vs_conv_table_max_abs_density_diff"))
    (OUT / "checks").mkdir(exist_ok=True)
    json.dump(res, open(OUT / f"checks/{sid}.json", "w"), indent=1)
    print(sid, "checked", res["alignment_r"], res["valid_fraction"], res["unknown_cls_voxels_in_eval"], flush=True)


if __name__ == "__main__":
    assert COHORT != "copd"
    json.dump(dict(cohort=COHORT, classes=CLASSES_EXT,
                   note="cls index into this list; 0..18 identical to truect.data.CLASSES; 255 = unknown/outside"),
              open(OUT / "classes.json", "w"), indent=1)
    for sid in sys.argv[1:]:
        check(sid)
