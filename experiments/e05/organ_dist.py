"""E05 part 2: organ-wise density distributions with ONE organ definition (TotalSegmentator) on synthetic and real CT.

Usage: python organ_dist.py copd <out> <ts_copd_dir> <rank> <world>   COPD TRAIN+VAL subjects (never TEST)
       python organ_dist.py real <out> <rank> <world>                 54 DUHS real-CT series (saved E02 predictions)

Why TotalSegmentator on the synthetic CT too: the phantom has no heart/liver label and its class definitions differ
from TotalSegmentator's, so comparing phantom-class densities with TS-organ densities on real CT would mix a
definition change into the domain shift. Applying TS to both domains gives identical organ definitions:
  COPD:  GT density (phantom) | predicted density (VAL only, E05 part-1 predictions) | CT HU, inside TS organ masks
  real:  predicted density (each model) | CT HU, inside TS organ masks
Masks are eroded by 2 voxels (1.2 mm) to keep organ cores (less partial volume, less TS boundary disagreement).
Dice is also recorded between TS organs, phantom truth groups and predicted class groups (anatomical agreement).
Histograms (exact sums kept for mean/sd) are written per case; summarize.py builds tables and figures.
"""
import json, sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion, find_objects

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "realct"))
from organs import ORGAN_IDX  # noqa: E402
from truect.data import CLASSES, WORK, eval_mask, load, split  # noqa: E402

DUHS = Path("/scratch/railabs/yb107/Datasets/DUHS_CT_CHEST_thin")
REAL_TS = WORK / "results/realct/totalseg"
REAL_PRED = {"u5a_wide": WORK / "results/realct/inference_u5a_wide/pred", **{m: WORK / "results/realct/inference/pred"
             for m in ("u5_s11", "u5a_ref75k", "u4f_s11", "u3_s11")}}
COPD_PRED = ["B3B4", "u3_s11", "u4f_s11", "u5_s11", "u5a_wide"]
NIFTI = Path("/scratch/railabs/yb107/Datasets/TrueCT/derived/copd_nifti")
TRAIN_AX = ("I", "P", "L")
D_EDGES = np.linspace(0, 2.5, 501)       # g/cm3, 0.005 bins
H_EDGES = np.linspace(-1100, 2000, 621)  # HU, 5 HU bins
ERODE = 2
# organs whose TS definition matches a phantom organ group closely enough for Dice ('muscle' also covers heart, liver
# and all other soft tissue, so autochthon-vs-muscle Dice would only measure the definition difference)
DICE_ORGANS = ("lungs", "trachea", "aorta", "esophagus", "spine", "ribs", "sternum", "scapula")

# TS organ -> phantom organ group it should correspond to (None: no phantom label; e.g. heart and liver are 'muscle')
TS_ORGANS = {
    "lungs": (lambda n: n.startswith("lung_"), "lungs"),
    "trachea": (lambda n: n == "trachea", "airways"),
    "aorta": (lambda n: n == "aorta", "aorta"),
    "esophagus": (lambda n: n == "esophagus", "esophagus"),
    "heart": (lambda n: n == "heart", None),
    "liver": (lambda n: n == "liver", None),
    "autochthon": (lambda n: n.startswith("autochthon_"), "soft_tissue_muscle"),
    "spine": (lambda n: n.startswith("vertebrae_"), "spine"),
    "ribs": (lambda n: n.startswith("rib_"), "ribs"),
    "sternum": (lambda n: n == "sternum", "sternum"),
    "scapula": (lambda n: n.startswith("scapula_"), "scapulae"),
}


def ts_names():
    return {int(k): v for k, v in json.load(open(REAL_TS / "class_map_total.json")).items()}


def to_train(img):
    return img.as_reoriented(nib.orientations.ornt_transform(nib.io_orientation(img.affine),
                                                             nib.orientations.axcodes2ornt(TRAIN_AX)))


def erode(m, k=ERODE):
    out = np.zeros_like(m)
    for sl in find_objects(m.astype(np.uint8)) or []:
        pad = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in sl)
        out[pad] = binary_erosion(m[pad], iterations=k)
    return out


def hist(x, edges):
    x = np.asarray(x, np.float64)
    return dict(h=np.histogram(np.clip(x, edges[0], edges[-1] - 1e-9), edges)[0], n=len(x), s=x.sum(), ss=(x * x).sum())


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else None


def organ_masks(lab, names):
    return {k: np.isin(lab, [i for i, n in names.items() if f(n)]) for k, (f, _) in TS_ORGANS.items()}


def copd_case(sid, ts_dir, out):
    t, meta = load(sid)
    ct_img = to_train(nib.as_closest_canonical(nib.load(NIFTI / sid / "ct.nii.gz")))
    ct = np.asarray(ct_img.dataobj)
    assert ct.shape == t["ct"].shape and np.array_equal(ct[::37], np.asarray(t["ct"][::37])), f"{sid}: orientation"
    lab = to_train(nib.as_closest_canonical(nib.load(ts_dir / sid / "total.nii.gz")))
    lab = np.asarray(lab.dataobj).astype(np.int16)
    assert lab.shape == ct.shape
    ev = eval_mask(t)  # excludes outside-body air, so phantom 'air' = internal airways only
    region = ev
    rho = np.asarray(t["density"], np.float32)
    cls = np.asarray(t["cls"])
    is_val = sid in split()["val"]
    preds = {}
    if is_val:
        for m in COPD_PRED:
            d = WORK / "results/e05/organ_eval/pred" / m
            preds[m] = (np.load(d / f"{sid}_density.npy", mmap_mode="r"), np.load(d / f"{sid}_cls.npy", mmap_mode="r"))
    res = dict(case=sid, split="val" if is_val else "train", organs={}, dice={})
    H = {}
    for k, m in organ_masks(lab, ts_names()).items():
        grp = TS_ORGANS[k][1]
        mr = m & region
        res["organs"][k] = dict(n=int(mr.sum()))
        if k in DICE_ORGANS:
            truth = np.isin(cls, ORGAN_IDX[grp]) & region
            res["dice"][k] = {"ts_vs_phantom": dice(mr, truth)}
            for p, (pd, pc) in preds.items():
                pg = np.isin(np.asarray(pc), ORGAN_IDX[grp]) & region
                res["dice"][k][f"{p}_vs_phantom"] = dice(pg, truth)
                res["dice"][k][f"{p}_vs_ts"] = dice(pg, mr)
        core = erode(m) & ev  # inside the phantom and the evaluation region
        if not core.any():
            continue
        res["organs"][k]["n_core"] = int(core.sum())
        # what the phantom calls the voxels of this TS organ (definition check, e.g. TS heart -> muscle/aorta/vessel)
        cc = np.bincount(cls[core], minlength=len(CLASSES))
        res["organs"][k]["phantom_classes"] = {CLASSES[i]: float(cc[i] / cc.sum()) for i in np.argsort(cc)[::-1][:4] if cc[i]}
        H[f"{k}|gt"] = hist(rho[core], D_EDGES)
        H[f"{k}|hu"] = hist(ct[core], H_EDGES)
        for p, (pd, _) in preds.items():
            H[f"{k}|{p}"] = hist(np.asarray(pd, np.float32)[core], D_EDGES)
    # phantom-class-defined organ groups (no TS), GT density on the evaluation region: the training-set reference
    for grp, idx in ORGAN_IDX.items():
        g = np.isin(cls, idx) & ev
        if g.any():
            H[f"phantom:{grp}|gt"] = hist(rho[g], D_EDGES)
            H[f"phantom:{grp}|hu"] = hist(ct[g], H_EDGES)
    save(out, sid, res, H)


def real_case(series, out):
    from nibabel.processing import resample_from_to, resample_to_output
    ct06 = resample_to_output(nib.as_closest_canonical(nib.load(DUHS / "images" / f"{series}.nii.gz")), voxel_sizes=0.6, order=1, cval=-1024)
    seg = {k: to_train(resample_from_to(nib.load(REAL_TS / series / f"{k}.nii.gz"), ct06, order=0)) for k in ("total", "body")}
    ct = np.asarray(to_train(ct06).dataobj, np.float32)
    lab = np.asarray(seg["total"].dataobj).astype(np.int16)
    body = np.asarray(seg["body"].dataobj) > 0
    preds = {}
    for m, d in REAL_PRED.items():
        pd = np.asarray(nib.load(d / f"{series}__{m}__density.nii.gz").dataobj, np.float32)
        pc = np.asarray(nib.load(d / f"{series}__{m}__class.nii.gz").dataobj)
        assert pd.shape == ct.shape, (series, m, pd.shape, ct.shape)
        preds[m] = (pd, pc)
    res = dict(case=series, organs={}, dice={})
    H = {}
    for k, m in organ_masks(lab, ts_names()).items():
        m &= body
        grp = TS_ORGANS[k][1]
        res["organs"][k] = dict(n=int(m.sum()))
        if k in DICE_ORGANS and m.any():
            res["dice"][k] = {f"{p}_vs_ts": dice(np.isin(pc, ORGAN_IDX[grp]) & body, m) for p, (_, pc) in preds.items()}
        core = erode(m)
        if not core.any():
            continue
        res["organs"][k]["n_core"] = int(core.sum())
        res["organs"][k]["hu_median"] = float(np.median(ct[core]))
        H[f"{k}|hu"] = hist(ct[core], H_EDGES)
        for p, (pd, pc) in preds.items():
            H[f"{k}|{p}"] = hist(pd[core], D_EDGES)
            if p == "u5a_wide":
                cc = np.bincount(pc[core], minlength=len(CLASSES))
                res["organs"][k]["u5a_wide_classes"] = {CLASSES[i]: float(cc[i] / cc.sum()) for i in np.argsort(cc)[::-1][:4] if cc[i]}
    lung = organ_masks(lab, ts_names())["lungs"] & body
    res["laa950"] = float((ct[lung] < -950).mean()) if lung.any() else None
    save(out, series, res, H)


def save(out, case, res, H):
    np.savez_compressed(out / "hist" / f"{case}.npz", **{f"{k}|{f}": v[f] for k, v in H.items() for f in v})
    json.dump(res, open(out / "cases" / f"{case}.json", "w"), indent=1)
    print("done", case, json.dumps({k: v for k, v in res["dice"].items() if k in ("aorta", "lungs")}), flush=True)


if __name__ == "__main__":
    mode, out = sys.argv[1], Path(sys.argv[2])
    out = out / mode
    for s in ("hist", "cases"):
        (out / s).mkdir(parents=True, exist_ok=True)
    if mode == "copd":
        ts_dir, rank, world = Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
        cases = sorted(split()["train"] + split()["val"])
    else:
        rank, world = int(sys.argv[3]), int(sys.argv[4])
        cases = sorted(p.name[:-7] for p in (DUHS / "images").glob("*.nii.gz"))
    for c in cases[rank::world]:
        if (out / "cases" / f"{c}.json").exists():
            continue
        (copd_case(c, ts_dir, out) if mode == "copd" else real_case(c, out))
