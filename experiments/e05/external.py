"""Phase II external clinical CT (2026-12-27): disease-labelled public CT already on the cluster (no download).

  CT-RATE (valid split, non-contrast chest CT, report-derived abnormality labels): emphysema positive vs matched negative.
  Merlin (abdominal CT, report-derived zero-shot labels): hepatic steatosis positive vs negative.
Labels come from reports (text classification), not from measurement: they define groups, not truth.
TotalSegmentator v2 'total' masks were precomputed by ld258 (read only). CT-RATE has no body mask: one is thresholded here.

usage (PYTHONPATH=$D:$D/experiments/e05:<realct snapshot>/experiments/realct:<...>/experiments/e02; $W/.venv python):
  python external.py select <out>            matched case lists -> <out>/<cohort>/cases.csv (public IDs only)
  python external.py prep <out>              symlinks images/ts + CT-RATE body masks
  python external.py infer <out> <rank> <world>   u5a_wide via experiments/realct/infer.run_case (GPU)
  python external.py measure <out> [workers] per-case organ statistics -> <out>/<cohort>/measure/<case>.json
  python external.py test
"""
import csv, json, os, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

PUB = Path("/scratch/railabs/SHARED/data/ct_images/public")
LD = Path("/scratch/railabs/ld258/dataset_derivatives")
CTR_LAB = LD / "CT_RATE/reports_labels/multi_abnormality_labels_fixed/valid_predicted_labels_fixed.csv"
CTR_META = LD / "CT_RATE/reports_labels/metadata/validation_metadata.csv"
CTR_NOCHEST = LD / "CT_RATE/reports_labels/multi_abnormality_labels_fixed/no_chest_valid.txt"
MER_LAB = PUB / "merlinabdominalctdataset/zero_shot_findings_disease_cls.csv"
CLASS_MAP = Path("/scratch/railabs/yb107/research-output/truect-copd-density/results/realct/totalseg/class_map_total.json")
N_PAIRS = 15
SEED = 20261227
RHO_STAR = 0.1730          # g/cm3, emphysema density threshold from COPD TRAIN (hetero.py, report #sec-physics)


def ctrate_path(v):        # valid_12_a_1.nii.gz -> valid_fixed/valid_12/valid_12_a/valid_12_a_1.nii.gz
    p = v.split("_")
    return f"valid_{p[1]}/valid_{p[1]}_{p[2]}/{v}"


def rows(path):
    return list(csv.DictReader(open(path)))


def age(s):
    try:
        return int(str(s).rstrip("Yy"))
    except ValueError:
        return None


def select_ctrate(rng):
    lab = {r["VolumeName"]: r for r in rows(CTR_LAB)}
    meta = {r["VolumeName"]: r for r in rows(CTR_META)}
    nochest = set(open(CTR_NOCHEST).read().split()) if CTR_NOCHEST.exists() else set()
    exclude_any = ["Consolidation", "Pleural effusion", "Pulmonary fibrotic sequela"]
    clean = ["Lung opacity", "Mosaic attenuation pattern", "Bronchiectasis", "Interlobular septal thickening", "Atelectasis"]
    per_pat = {}
    for v, r in lab.items():
        m = meta.get(v)
        if v in nochest or m is None or any(r[k] == "1" for k in exclude_any):
            continue
        try:
            dz = float(m["ZSpacing"])
        except ValueError:
            continue
        if dz > 1.5 or age(m["PatientAge"]) is None:
            continue
        pid = "_".join(v.split("_")[:2])
        per_pat.setdefault(pid, []).append((v, r, m))
    cands = {1: [], 0: []}
    for pid, vs in sorted(per_pat.items()):
        v, r, m = sorted(vs, key=lambda x: x[0])[0]         # first reconstruction of the patient's first scan
        e = int(r["Emphysema"])
        if e == 0 and any(r[k] == "1" for k in clean):
            continue                                          # controls: no other parenchymal finding
        cands[e].append(dict(case=v.replace(".nii.gz", ""), group="emphysema" if e else "control", pid=pid,
                             manufacturer=m["Manufacturer"], kernel=m["ConvolutionKernel"], sex=m["PatientSex"],
                             age=age(m["PatientAge"]), dz=float(m["ZSpacing"]), dxy=m["XYSpacing"]))
    pos = [cands[1][i] for i in rng.permutation(len(cands[1]))]
    neg = list(cands[0]); out = []
    for p in pos:
        ok = [n for n in neg if n["manufacturer"] == p["manufacturer"] and n["kernel"] == p["kernel"] and n["sex"] == p["sex"]
              and abs(n["age"] - p["age"]) <= 5]
        if not ok:
            continue
        n = ok[int(rng.integers(len(ok)))]
        neg.remove(n)
        k = len(out) // 2
        out += [dict(p, pair=k), dict(n, pair=k)]
        if len(out) == 2 * N_PAIRS:
            break
    return out, dict(n_pos=len(cands[1]), n_neg=len(cands[0]))


def select_merlin(rng):
    lab = rows(MER_LAB)
    excl = ["hepatomegaly", "ascites", "metastatic_disease", "anasarca", "surgically_absent_gallbladder"]
    c = {g: [r["study id"] for r in lab if r["hepatic_steatosis"] == g and not any(r[k] == "1" for k in excl)] for g in ("1", "0")}
    pick = lambda xs: [xs[i] for i in rng.choice(len(xs), N_PAIRS, replace=False)]
    out = [dict(case=s, group="steatosis") for s in pick(c["1"])] + [dict(case=s, group="control") for s in pick(c["0"])]
    return out, dict(n_pos=len(c["1"]), n_neg=len(c["0"]))


def select(out):
    rng = np.random.default_rng(SEED)
    for name, fn in (("ctrate", select_ctrate), ("merlin", select_merlin)):
        cases, info = fn(rng)
        d = Path(out) / name
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "cases.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cases[0]))
            w.writeheader(); w.writerows(cases)
        json.dump(dict(info, seed=SEED, n_selected=len(cases)), open(d / "selection.json", "w"), indent=1)
        print(name, info, len(cases))


def src(cohort, case):
    if cohort == "ctrate":
        return PUB / "CT_RATE/valid_fixed" / ctrate_path(case + ".nii.gz"), LD / "CT_RATE/segmentation/valid_mask" / ctrate_path(case + ".nii.gz"), None
    return PUB / "merlinabdominalctdataset/merlin_data" / f"{case}.nii.gz", LD / f"merlin/segmentation/total/{case}.nii.gz", LD / f"merlin/segmentation/body/{case}.nii.gz"


def body_from_ct(a):
    """Body mask for CT-RATE: > -500 HU, largest 3D component, holes filled slice by slice."""
    from scipy import ndimage as ndi
    m = a > -500
    lab, n = ndi.label(m)
    if n == 0:
        return m
    m = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    for z in range(m.shape[2]):
        m[:, :, z] = ndi.binary_fill_holes(m[:, :, z])
    return m


def prep(out):
    import nibabel as nib
    for cohort in ("ctrate", "merlin"):
        d = Path(out) / cohort
        (d / "images").mkdir(exist_ok=True)
        if not (d / "ts" / "class_map_total.json").exists():
            (d / "ts").mkdir(exist_ok=True)
            os.symlink(CLASS_MAP, d / "ts" / "class_map_total.json")
        for r in rows(d / "cases.csv"):
            c = r["case"]; img, tot, body = src(cohort, c)
            t = d / "ts" / c
            t.mkdir(exist_ok=True)
            for dst, s in ((d / "images" / f"{c}.nii.gz", img), (t / "total.nii.gz", tot)):
                if not dst.exists():
                    os.symlink(s, dst)
            if body is not None:
                if not (t / "body.nii.gz").exists():
                    os.symlink(body, t / "body.nii.gz")
            elif not (t / "body.nii.gz").exists():
                i = nib.load(img)
                nib.save(nib.Nifti1Image(body_from_ct(np.asarray(i.dataobj)).astype(np.uint8), i.affine), t / "body.nii.gz")
            print("prep", cohort, c, flush=True)


def infer(out, rank, world):
    import torch
    import infer as ri                  # experiments/realct/infer.py (snapshot on sys.path)
    import train as t2d
    dev = torch.device("cuda")
    norm = json.load(open(t2d.NORM_PATH))
    models = ri.load_models(dev, ["u5a_wide"])
    jobs = [(c, r["case"]) for c in ("ctrate", "merlin") for r in rows(Path(out) / c / "cases.csv")][int(rank)::int(world)]
    for cohort, case in jobs:
        d = Path(out) / cohort
        f = d / "metrics" / f"{case}.json"
        if f.exists():
            continue
        for s in ("pred", "overlays", "metrics"):
            (d / s).mkdir(exist_ok=True)
        r = ri.run_case(case, d, d / "ts", d, models, norm, dev)
        json.dump(r, open(f, "w"), indent=1)


GROUPS = {"lungs": lambda n: n.startswith("lung_"), "liver": lambda n: n == "liver", "spleen": lambda n: n == "spleen",
          "muscle": lambda n: n.startswith("autochthon_"), "aorta": lambda n: n == "aorta",
          "vertebrae": lambda n: n.startswith("vertebrae_")}


def organ_stats(ct, pd, m):
    q = lambda x, p: float(np.percentile(x, p))
    h, d = ct[m], pd[m]
    return dict(n=int(m.sum()), hu_mean=float(h.mean()), hu_median=q(h, 50), hu_p15=q(h, 15), rho_mean=float(d.mean()),
                rho_median=q(d, 50), rho_p5=q(d, 5), rho_p95=q(d, 95), rho_sd=float(d.std()), hu_sd=float(h.std()),
                slope_rho_hu=float(np.polyfit(h[::5], d[::5], 1)[0]) if m.sum() > 100 else None)


def measure_one(args):
    import nibabel as nib
    from nibabel.processing import resample_from_to, resample_to_output
    from scipy import ndimage as ndi
    out, cohort, case = args
    d = Path(out) / cohort
    f = d / "measure" / f"{case}.json"
    if f.exists():
        return case
    TA = ("I", "P", "L")
    tt = lambda im: im.as_reoriented(nib.orientations.ornt_transform(nib.io_orientation(im.affine), nib.orientations.axcodes2ornt(TA)))
    img = nib.load(d / "images" / f"{case}.nii.gz")
    ct06 = resample_to_output(nib.as_closest_canonical(img), voxel_sizes=0.6, order=1, cval=-1024)
    lab = np.asarray(tt(resample_from_to(nib.load(d / "ts" / case / "total.nii.gz"), ct06, order=0)).dataobj).astype(np.int16)
    body = np.asarray(tt(resample_from_to(nib.load(d / "ts" / case / "body.nii.gz"), ct06, order=0)).dataobj) > 0
    ct = np.asarray(tt(ct06).dataobj, np.float32)
    pd = np.asarray(nib.load(d / "pred" / f"{case}__u5a_wide__density.nii.gz").dataobj, np.float32)
    pc = np.asarray(nib.load(d / "pred" / f"{case}__u5a_wide__class.nii.gz").dataobj)
    assert pd.shape == ct.shape == lab.shape, (pd.shape, ct.shape, lab.shape)
    names = {int(k): v for k, v in json.load(open(CLASS_MAP)).items()}
    res = dict(case=case, cohort=cohort, shape=list(ct.shape), body_fraction=float(body.mean()))
    for g, fn in GROUPS.items():
        m = np.isin(lab, [k for k, v in names.items() if fn(v)]) & body
        m = ndi.binary_erosion(m, iterations=2)            # 1.2 mm away from the TS boundary
        if m.sum() < 200:
            continue
        r = res[g] = organ_stats(ct, pd, m)
        if g == "lungs":
            h, dd = ct[m], pd[m]
            r.update(laa950=float((h < -950).mean()), laa910=float((h < -910).mean()), pred_low=float((dd < RHO_STAR).mean()),
                     pred_emph_class=float((pc[m] == 3).mean()))      # CLASSES[3] == 'emphysema'
        if g in ("liver", "spleen"):
            r["pred_class_hist"] = np.bincount(pc[m].astype(np.int64), minlength=19).tolist()
    json.dump(res, open(f, "w"), indent=1)
    print("measure", cohort, case, {g: round(res[g]["hu_median"]) for g in GROUPS if g in res}, flush=True)
    return case


def measure(out, workers=8):
    jobs = []
    for c in ("ctrate", "merlin"):
        (Path(out) / c / "measure").mkdir(exist_ok=True)
        jobs += [(out, c, r["case"]) for r in rows(Path(out) / c / "cases.csv")
                 if (Path(out) / c / "pred" / f"{r['case']}__u5a_wide__density.nii.gz").exists()]
    with Pool(int(workers)) as p:
        for _ in p.imap_unordered(measure_one, jobs):
            pass


def selftest():
    assert ctrate_path("valid_12_a_1.nii.gz") == "valid_12/valid_12_a/valid_12_a_1.nii.gz"
    a = np.full((20, 20, 3), -1000.0); a[5:15, 5:15] = 40; a[8:11, 8:11] = -900      # body with an internal air pocket
    m = body_from_ct(a)
    assert m[9, 9, 1] and not m[0, 0, 1] and m.sum() == 300
    ct = np.linspace(-1000, 0, 1000).reshape(10, 10, 10).astype(np.float32); pd = 1 + ct / 1000
    s = organ_stats(ct, pd, np.ones_like(ct, bool))
    assert abs(s["slope_rho_hu"] - 0.001) < 1e-6 and s["n"] == 1000
    print("external selftest ok")


if __name__ == "__main__":
    {"select": select, "prep": prep, "infer": infer, "measure": measure, "test": selftest}[sys.argv[1]](*sys.argv[2:])
