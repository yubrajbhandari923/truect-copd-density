"""CVIT presentation (2026-12-10): small data extracts for experiments/e05/pres_figs.py. No new models, no forward simulation.

usage (TotalSegmentator env: needs skimage + nibabel; PYTHONPATH=$D:$D/experiments/e05):
  python pres_data.py tables <out>                  HU-threshold baseline (COPD VAL), COPD-TRAIN organ means,
                                                    cross-cohort per-subject overall metrics, real-CT thorax Dice (anonymised)
  python pres_data.py case <cohort> <sid> <out>     slices + 3D meshes (truth vs u5a_wide) of one phantom subject
  python pres_data.py real <rank> <out_private>     slices + meshes of a real DUHS case -> $W/private only (never git)
  python pres_data.py test                          self-test of the threshold baseline and the mesh/downsample helpers
"""
import json, sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from truect.data import CLASSES, MC_OF_CLASS, WORK, eval_mask, split
from truect.data import load as load_copd
from truect.metrics import subject_metrics

MODEL = "u5a_wide"
# Fixed textbook HU windows (no training): <-950 air, -950..-200 lung, -200..-30 fat, -30..150 soft tissue, >150 bone.
# Bone goes to the rib/scapula class (one bone label; spine/sternum bone, blood and skin cannot be produced by a window).
HU_EDGES = [-950, -200, -30, 150]
HU_CLASSES = [CLASSES.index(c) for c in ("air", "lung_parenchyma", "body", "muscle", "ribs_trabecular")]
GROUPS = {"lungs": ["lung", "lung_parenchyma", "emphysema", "fissure"], "airways": ["air"], "blood": ["aorta", "vessel"],
          "bones": ["ribs_cortical", "ribs_trabecular", "scapulas", "scapulas_trabecular", "spine_cortical", "spine_trabecular",
                    "sternum", "sternum_trabecular"]}
TRUTH_ONLY = {"lung_lesion": ["lung_lesion"], "liver_lesion": ["liver_lesion"], "liver": ["liver"]}


def hu_threshold_cls(ct):
    return np.asarray(HU_CLASSES, np.uint8)[np.digitize(ct, HU_EDGES)]


class _Lazy:  # per-slice wrapper so subject_metrics never holds a float volume
    def __init__(self, a, f):
        self.a, self.f, self.shape = a, f, a.shape

    def __getitem__(self, i):
        return self.f(np.asarray(self.a[i]))


def organ_mean(t, names, lo, hi, step=2):
    from organs import ORGANS
    s, n = {}, {}
    for i in range(lo, hi + 1, step):
        m = eval_mask(t, i)
        c = np.asarray(t["cls"][i])[m]; d = np.asarray(t["density"][i])[m].astype(np.float64)
        for o, cl in ORGANS.items():
            k = np.isin(c, [names.index(x) for x in cl if x in names])
            s[o] = s.get(o, 0) + d[k].sum(); n[o] = n.get(o, 0) + k.sum()
    return {o: s[o] / n[o] for o in s if n[o]}


def tables(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    res = {"hu_threshold": {}, "train_organ_mean": {}, "cohort_overall": {}, "realct_thorax": {}}
    for sid in split()["val"]:
        t, meta = load_copd(sid)
        res["hu_threshold"][sid] = subject_metrics(t, _Lazy(t["ct"], lambda c: 1 + c.astype(np.float32) / 1000), _Lazy(t["ct"], hu_threshold_cls))
        print("hu", sid, res["hu_threshold"][sid]["material_macro_dice"], flush=True)
    per = {}
    for sid in split()["train"]:
        t, meta = load_copd(sid)
        per[sid] = organ_mean(t, CLASSES, *meta["valid_slices"], step=4)
    res["train_organ_mean"] = {"per_subject": per, "mean": {o: float(np.mean([p[o] for p in per.values() if o in p])) for o in per[next(iter(per))]}}
    mc19 = np.array(MC_OF_CLASS)
    for cohort, d in [("copd", "copd"), ("lunglesions", "lunglesions"), ("liverlesions", "liverlesions")]:
        res["cohort_overall"][cohort] = {}
        for f in sorted((WORK / "results/e05/cohort_eval_noshell" / d / "acc").glob(f"*__*.npz")):
            m, sid = f.stem.split("__")
            if m not in (MODEL, "B3B4"):
                continue
            z = np.load(f)
            names = CLASSES if cohort == "copd" else json.load(open(WORK / "results/e05/cohorts" / cohort / "targets" / sid / "meta.json"))["classes"]
            conf = z["conf"]                         # [truth class, predicted class (19)] voxel counts, eval region, shell excluded
            shared = np.array([n in CLASSES for n in names])
            tm = np.array([mc19[CLASSES.index(n)] if n in CLASSES else 0 for n in names])
            # material Dice on voxels whose true material is in the COPD catalogue (cohort-only organs left out entirely)
            tpm, ntm, npm = np.zeros(10), np.zeros(10), np.zeros(10)
            for r in np.nonzero(shared)[0]:
                for p in range(conf.shape[1]):
                    ntm[tm[r]] += conf[r, p]; npm[mc19[p]] += conf[r, p]
                    if mc19[p] == tm[r]:
                        tpm[tm[r]] += conf[r, p]
            pres = ntm > 0; pres[0] = False
            dm = 2 * tpm / np.maximum(ntm + npm, 1)
            res["cohort_overall"][cohort].setdefault(m, {})[sid] = dict(
                density_mae=float(z["ae"].sum() / z["n"].sum()), material_macro_dice=float(dm[pres].mean()),
                catalogue_fraction=float(z["n"][shared].sum() / z["n"].sum()), n_materials=int(pres.sum()))
        print(cohort, "overall done", flush=True)
    anon = dict(l.rstrip("\n").split("\t")[::-1] for l in open(WORK / "private/realct_id_map.tsv") if not l.startswith("anon"))
    for series, v in json.load(open(WORK / "results/e05/realct_thorax.json")).items():
        res["realct_thorax"][anon[series]] = dict(frac_body_outside_thorax=v["frac_body_outside_thorax"],
                                                   dice={o: d[MODEL] for o, d in v["dice"].items() if MODEL in d})
    json.dump(res, open(out / "tables.json", "w"), indent=1)
    assert not any("Patient_" in k for k in res["realct_thorax"]), "DUHS names must not leave the cluster"


def down(m, f=2, any_=True):
    """Downsample a binary volume by f (block any for thin structures, block majority otherwise)."""
    z, y, x = (s // f * f for s in m.shape)
    b = m[:z, :y, :x].reshape(z // f, f, y // f, f, x // f, f)
    return b.any((1, 3, 5)) if any_ else b.mean((1, 3, 5)) >= 0.5


def meshes(vols, sp, f=2):
    from failure3d import mesh
    out = {}
    for k, v in vols.items():
        d = down(v, f, any_=(k != "lungs"))
        if d.sum() < 20:
            continue
        if k == "airways":  # keep the tree: the air component with the longest cranio-caudal extent (not gut gas)
            lab, n = ndi.label(d)
            if n:
                ext = [s[0].stop - s[0].start for s in ndi.find_objects(lab)]
                d = lab == (int(np.argmax(ext)) + 1)
        vv, ff = mesh(d, tuple(np.array(sp) * f))
        out[k + "_v"], out[k + "_f"] = vv.astype(np.float32), ff.astype(np.int32)
    return out


def group_vols(cls, names, inner, groups):
    return {g: np.isin(cls, [names.index(c) for c in cl if c in names]) & (inner if g == "airways" else True) for g, cl in groups.items()}


def pick_slices(t, meta, names):
    a, b = meta["valid_slices"]
    cls = np.asarray(t["cls"][a:b + 1])
    target = next((n for n in ("lung_lesion", "liver_lesion") if n in names and (cls == names.index(n)).any()), None)
    key = [names.index(target)] if target else [names.index(c) for c in GROUPS["lungs"]]
    area = np.isin(cls, key).sum((1, 2))
    z = a + int(area.argmax())
    cy = int(np.isin(cls[z - a], key).sum(1).argmax()) if target else cls.shape[1] // 2
    return z, cy, target


def case(cohort, sid, out):
    from cohort_eval import load
    t, meta = load(cohort, sid)
    names = meta["classes"]
    pr = WORK / "results/e05" / ("organ_eval" if cohort == "copd" else f"cohort_eval/{cohort}") / "pred" / MODEL
    pd, pc = np.load(pr / f"{sid}_density.npy", mmap_mode="r"), np.load(pr / f"{sid}_cls.npy", mmap_mode="r")
    z, cy, target = pick_slices(t, meta, names)
    a, b = meta["valid_slices"]
    em = np.stack([eval_mask(t, i) for i in range(a, b + 1)])
    sl = dict(z=z, cy=cy, target=target or "", names=np.array(names), classes19=np.array(CLASSES))
    for k, arr in (("ct", t["ct"]), ("cls", t["cls"]), ("density", t["density"]), ("pred_cls", pc), ("pred_density", pd)):
        sl["ax_" + k] = np.asarray(arr[z]); sl["co_" + k] = np.asarray(arr[a:b + 1, cy])
    sl["ax_mask"], sl["co_mask"] = em[z - a], em[:, cy]
    sp = (0.6 * float(meta.get("scale", [1])[0]), 0.6, 0.6)
    cls = np.asarray(t["cls"][a:b + 1]); pcl = np.asarray(pc[a:b + 1])
    inner = ndi.binary_erosion(em, iterations=6)  # airways: away from the body surface (both truth and prediction)
    gt = group_vols(cls, names, inner, {**GROUPS, **{k: v for k, v in TRUTH_ONLY.items() if v[0] in names}})
    pv = group_vols(pcl, CLASSES, inner, GROUPS)
    for k in gt:
        gt[k] &= em
    for k in pv:
        pv[k] &= em
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{cohort}_{sid}_slices.npz", sp=np.array(sp), **sl)
    np.savez_compressed(out / f"{cohort}_{sid}_mesh_truth.npz", sp=np.array(sp), **meshes(gt, sp))
    np.savez_compressed(out / f"{cohort}_{sid}_mesh_pred.npz", sp=np.array(sp), **meshes(pv, sp))
    print("case", cohort, sid, "z", z, "target", target, flush=True)


def real(rank, out):
    import nibabel as nib
    from nibabel.processing import resample_to_output
    from failure3d import real_cases
    from organ_dist import DUHS, REAL_PRED, to_train
    anon = dict(l.rstrip("\n").split("\t")[::-1] for l in open(WORK / "private/realct_id_map.tsv") if not l.startswith("anon"))
    why, series = real_cases()[int(rank)]
    aid = anon[series]
    ctT = to_train(resample_to_output(nib.as_closest_canonical(nib.load(DUHS / "images" / f"{series}.nii.gz")), voxel_sizes=0.6, order=1, cval=-1024))
    ct = np.asarray(ctT.dataobj, np.float32)
    pdn = np.asarray(nib.load(REAL_PRED[MODEL] / f"{series}__{MODEL}__density.nii.gz").dataobj, np.float32)
    pcl = np.asarray(nib.load(REAL_PRED[MODEL] / f"{series}__{MODEL}__class.nii.gz").dataobj).astype(np.uint8)
    lung = np.isin(pcl, [CLASSES.index(c) for c in GROUPS["lungs"]])
    # slice choice from the CT alone (lung-range HU), not from the prediction
    z = int(((ct > -950) & (ct < -400)).sum((1, 2)).argmax())
    z_pred = int(lung.sum((1, 2)).argmax())
    inner = ndi.binary_erosion(ct > -300, iterations=1) | lung  # rough body interior for the airway group
    inner = ndi.binary_erosion(ndi.binary_fill_holes(inner), iterations=6)
    out = Path(out) / aid; out.mkdir(parents=True, exist_ok=True)
    sp = tuple(float(s) for s in nib.affines.voxel_sizes(ctT.affine))
    cy = ct.shape[1] // 2
    np.savez_compressed(out / "slices.npz", z=z, z_pred_lung=z_pred, fz_ct=ct[z_pred], fz_pred_cls=pcl[z_pred], fz_pred_density=pdn[z_pred], cy=cy, sp=np.array(sp), why=why, ax_ct=ct[z], ax_pred_cls=pcl[z], ax_pred_density=pdn[z],
                        co_ct=ct[:, cy], co_pred_cls=pcl[:, cy], co_pred_density=pdn[:, cy], classes19=np.array(CLASSES))
    np.savez_compressed(out / "mesh_pred.npz", sp=np.array(sp), **meshes(group_vols(pcl, CLASSES, inner, GROUPS), sp))
    print("real", aid, why, flush=True)


def selftest():
    ct = np.array([-1000, -951, -949, -500, -199, -31, -29, 149, 151, 900])
    got = [CLASSES[c] for c in hu_threshold_cls(ct)]
    assert got == ["air", "air", "lung_parenchyma", "lung_parenchyma", "body", "body", "muscle", "muscle", "ribs_trabecular", "ribs_trabecular"], got
    m = np.zeros((8, 8, 8), bool); m[2:6, 2:6, 2:6] = True
    assert down(m).sum() == 8 and down(m, any_=False).sum() == 8
    m2 = np.zeros((8, 8, 8), bool); m2[3, 3, 3] = True
    assert down(m2).sum() == 1 and down(m2, any_=False).sum() == 0
    print("selftest ok")


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"tables": lambda: tables(sys.argv[2]), "case": lambda: case(*sys.argv[2:5]), "real": lambda: real(*sys.argv[2:4]),
     "test": selftest}[cmd]()
