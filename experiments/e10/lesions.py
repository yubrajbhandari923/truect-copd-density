"""E10.5 lesion recovery per model (cluster, CPU): every connected ground-truth lesion (lung_lesion, liver_lesion) in VAL.

Per lesion: volume (mm^3), equivalent diameter, true and predicted mean density in the lesion and in a host ring
(1.2-3.6 mm outside the lesion, same host classes: no other lesion, no air), contrast = lesion - ring, contrast
recovery = predicted / true contrast, lesion-class recall (fraction of lesion voxels predicted as a lesion class), mean
recon HU in lesion and ring, and the lesion's iodine mass fraction class (LiverLesions lesions contain iodine 0.001).
  python lesions.py <out_csv> <workers> <model> [<model> ...]
"""
import csv, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e11"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import CLASSES_EXT, load, subjects  # noqa: E402
from truect.data import WORK  # noqa: E402

LES = {"lunglesions": CLASSES_EXT.index("lung_lesion"), "liverlesions": CLASSES_EXT.index("liver_lesion")}
LESION_IDS = [CLASSES_EXT.index("lung_lesion"), CLASSES_EXT.index("liver_lesion")]
PRED = WORK / "results/e11/pred"


def one(args):
    model, cohort, sid = args
    t, meta = load(cohort, sid, ("ct", "density", "cls", "valid"))
    a, b = meta["valid_slices"]
    z = slice(a, b + 1)
    cls = np.asarray(t["cls"][z]); rho = np.asarray(t["density"][z], np.float32); ct = np.asarray(t["ct"][z], np.float32)
    pd = np.load(PRED / model / cohort / f"{sid}_density.npy", mmap_mode="r")[z].astype(np.float32)
    pc = np.load(PRED / model / cohort / f"{sid}_cls.npy", mmap_mode="r")[z]
    sp = np.array([0.6 * float(meta.get("scale", [1])[0]), 0.6, 0.6])
    lab, n = ndi.label(cls == LES[cohort])
    rows = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        pad = tuple(slice(max(s.start - 8, 0), s.stop + 8) for s in sl)
        m = lab[pad] == i
        if m.sum() < 3:
            continue
        d = ndi.distance_transform_edt(~m, sampling=sp)
        c = cls[pad]
        ring = (d > 1.2) & (d <= 3.6) & ~np.isin(c, LESION_IDS + [0, 255])
        if ring.sum() < 10:
            continue
        vol = m.sum() * sp.prod()
        tl, tr = rho[pad][m].mean(), rho[pad][ring].mean()
        pl, pr = pd[pad][m].mean(), pd[pad][ring].mean()
        rows.append(dict(model=model, cohort=cohort, sid=sid, lesion=i, n_vox=int(m.sum()), volume_mm3=float(vol),
                         diameter_mm=float((6 * vol / np.pi) ** (1 / 3)), true_lesion=float(tl), true_ring=float(tr),
                         pred_lesion=float(pl), pred_ring=float(pr), true_contrast=float(tl - tr), pred_contrast=float(pl - pr),
                         recovery=float((pl - pr) / (tl - tr)) if abs(tl - tr) > 1e-4 else np.nan,
                         lesion_class_recall=float(np.isin(pc[pad][m], LESION_IDS).mean()),
                         host_class=CLASSES_EXT[int(np.bincount(c[ring]).argmax())],
                         hu_lesion=float(ct[pad][m].mean()), hu_ring=float(ct[pad][ring].mean())))
    return rows


if __name__ == "__main__":
    out, nw, models = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    jobs = [(m, c, s) for m in models for c in LES for s in subjects(c, "val") if (PRED / m / c / f"{s}_cls.npy").exists()]
    rows = []
    with Pool(nw) as p:
        for r in p.imap_unordered(one, jobs):
            rows += r
    keys = list(rows[0])
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(len(rows), "lesions ->", out)
