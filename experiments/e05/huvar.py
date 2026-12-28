"""HU variability: TrueCT phantoms vs clinical CT (owner request 2026-12-28). No model, no training, no test subjects.

Question: does TrueCT's stated inter-patient variability ("average densities varied in the range of +/-15 HU", Abadi 2025,
doi 10.1002/mp.17619) represent clinical populations, organ by organ?  Three TrueCT fields are compared with clinical CT:
  gt64   ideal 64 keV HU of the phantom on the 0.6 mm CT grid:  1000 * (rho * (mu/rho)_ID(64 keV) / mu_w(64 keV) - 1)
         rho = exact box average of the 0.25 mm phantom; (mu/rho)_ID from the subject's own DukeSim LAC table (iodine included).
         Exact where the CT voxel holds one material (all interior voxels after erosion), approximate at material borders.
  recon  challenge-supplied TrueCT reconstruction (120 kVp, kernel unknown), HU as stored.
  clinical CT: CT-RATE validation (chest) and Merlin (abdomen), HU as stored, TotalSegmentator v2 masks from ld258 (read only).
Masks are eroded in mm (Euclidean distance transform with the voxel spacing). Main erosion 3 mm; 0 mm kept for boundary effect.

usage (cpu.sbatch; $W/.venv python):
  python huvar.py materials <out>                  per-subject material table at 64 keV -> <out>/materials.csv (train+val only)
  python huvar.py truect <out> <workers>           TrueCT organ statistics -> <out>/truect/<cohort>_<sid>.npz
  python huvar.py select <out>                     clinical case lists -> <out>/clinical_cases.csv (public IDs only)
  python huvar.py clinical <out> <workers>         clinical organ statistics -> <out>/clinical/<dataset>_<case>.npz
  python huvar.py test
"""
import csv, json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TC = Path("/scratch/railabs/yb107/Datasets/TrueCT/phantoms")
NIFTI = Path("/scratch/railabs/yb107/Datasets/TrueCT/derived/copd_nifti")
W = Path("/scratch/railabs/yb107/research-output/truect-copd-density")
TS_COPD = W / "results/e05/totalseg_copd"
COH_T = {"lunglesions": W / "results/e05/cohorts/lunglesions/targets", "liverlesions": W / "results/e05/cohorts/liverlesions/targets"}
PUB = Path("/scratch/railabs/SHARED/data/ct_images/public")
LD = Path("/scratch/railabs/ld258/dataset_derivatives")
CTR_LAB = LD / "CT_RATE/reports_labels/multi_abnormality_labels_fixed/valid_predicted_labels_fixed.csv"
CTR_META = LD / "CT_RATE/reports_labels/metadata/validation_metadata.csv"
CTR_NOCHEST = LD / "CT_RATE/reports_labels/multi_abnormality_labels_fixed/no_chest_valid.txt"
MER_LAB = PUB / "merlinabdominalctdataset/zero_shot_findings_disease_cls.csv"
CLASS_MAP = W / "results/realct/totalseg/class_map_total.json"
SPLITS = {"COPD": "splits_copd.json", "LungLesions": "splits_lunglesions.json", "LiverLesions": "splits_liverlesions.json"}
KEV = 64
EROS = (0.0, 3.0)                 # mm; statistics in full at 3 mm, means also at 0 mm
SIG = 1.0                         # mm; Gaussian split of HU into smooth part and high-pass residual (noise proxy)
BINS = np.arange(-1100, 1502, 2)  # 2 HU histogram bins
PCT = (1, 5, 10, 15, 25, 50, 75, 85, 90, 95, 99)
SEED = 20261228
MERLIN_RANDOM = 1200              # unlabelled ('not mentioned') Merlin studies added for the population sample

# organ groups: TotalSegmentator names (clinical and TrueCT COPD) and phantom organ names (TrueCT, all cohorts)
TS_GROUPS = {"lungs": lambda n: n.startswith("lung_"), "liver": lambda n: n == "liver", "spleen": lambda n: n == "spleen",
             "kidney": lambda n: n in ("kidney_left", "kidney_right"), "aorta": lambda n: n == "aorta",
             "muscle": lambda n: n.startswith("autochthon_"), "vertebrae": lambda n: n.startswith("vertebrae_") and n[10] in "TL",
             "heart": lambda n: n == "heart", "portal_vein": lambda n: n == "portal_vein_and_splenic_vein"}
PH_GROUPS = {"lungs": {"lung", "lung_parenchyma", "emphysema", "vessel", "fissure"}, "liver": {"liver"}, "spleen": {"spleen"},
             "kidney": {"kidney"}, "aorta": {"aorta"}, "muscle": {"muscle"}, "vertebrae": {"spine_trabecular"}, "fat": {"body"}}


# ---------------------------------------------------------------- phantom materials
def water_mu(kev=KEV):
    d = json.load(open(HERE.parent / "realct/simct/water_xraylib.json"))
    return float(np.interp(kev, d["energies_keV"], d["water_cm2_g"]))


def lac_rows(d):
    """organ ID -> (name, MC material, density g/cm3, mu(64 keV) cm^-1) from a DukeSim material_lac dir."""
    lac = np.fromfile(d / "lin_att_120kV_121materials.bin", np.float32).reshape(121, 120).astype(np.float64)  # row = ID, col = keV-1
    out = {}
    for line in next(d.glob("conversion_table_*.in")).read_text().splitlines():
        if line.startswith("#[Monte"):
            break
        f = line.split()
        if len(f) == 4 and f[0].isdigit():
            out[int(f[0])] = (f[1], int(f[2]), float(f[3]), lac[int(f[0]), KEV - 1])
    return out


def nontest(cohort):
    s = json.load(open(HERE.parents[1] / "configs" / SPLITS[cohort]))
    return sorted(s["train"] + s["val"]), set(s["val"])


def lac_dir(cohort, sid):
    return TC / cohort / "material_lac" / sid


ELEM = Path("/home/yb107/ctsynth_truect/data/element_mass_atten_xraylib.json")   # xraylib 4.3.0 CS_Total per element


def iodine_fractions(cohort, sid):
    """organ ID -> iodine mass fraction (column '53' of the subject's material xlsx; 0 if none)."""
    import openpyxl
    f = next((TC / cohort / "material_tables").glob(f"*_{sid}.xlsx"), None)
    if f is None:
        return {}
    r = list(openpyxl.load_workbook(f, read_only=True).worksheets[0].iter_rows(values_only=True))
    h = [str(x) for x in r[0]]
    if "53" not in h:
        return {}
    i53, iid = h.index("53"), h.index("Organ ID")
    return {int(x[iid]): float(x[i53] or 0) for x in r[1:] if x and x[iid] is not None}


def materials(out):
    mw, rows_ = water_mu(), []
    e = json.load(open(ELEM))
    mu_i = float(np.interp(KEV, e["energies_keV"], e["elements"]["53"]))
    for cohort in SPLITS:
        ids, val = nontest(cohort)
        for sid in ids:
            d = lac_dir(cohort, sid)
            if not d.exists():
                print("no LAC", cohort, sid); continue
            wi = iodine_fractions(cohort, sid)
            for oid, (n, mc, rho, mu) in lac_rows(d).items():
                w = wi.get(oid, 0.0)
                rows_.append(dict(cohort=cohort, sid=sid, split="val" if sid in val else "train", organ_id=oid, name=n, mc=mc,
                                  density=rho, mu64=mu, mu_rho64=mu / rho, hu64=1000 * (mu / mw - 1), w_iodine=w,
                                  hu64_no_iodine=1000 * ((mu - rho * w * mu_i) / mw - 1)))
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(Path(out) / "materials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_[0])); w.writeheader(); w.writerows(rows_)
    print("materials", len(rows_), "rows, water mu64", mw, "iodine mu/rho64", mu_i)


# ---------------------------------------------------------------- shared statistics
def erode_mm(m, sp, mm):
    if mm <= 0:
        return m
    from scipy import ndimage as ndi
    return ndi.distance_transform_edt(m, sampling=sp) > mm


def crop(m, pad):
    ix = np.nonzero(m.any(axis=(1, 2)))[0], np.nonzero(m.any(axis=(0, 2)))[0], np.nonzero(m.any(axis=(0, 1)))[0]
    return tuple(slice(max(int(i[0]) - p, 0), int(i[-1]) + p + 1) for i, p in zip(ix, pad))


def organ_stats(fields, m0, sp, prefix, res):
    """fields: name -> HU array; m0: boolean organ mask (uneroded). Adds <prefix>|<field>|... keys to res."""
    from scipy import ndimage as ndi
    if m0.sum() == 0:
        return
    pad = [int(np.ceil((max(EROS) + 4 * SIG) / s)) + 1 for s in sp]
    bb = crop(m0, pad)
    m0 = m0[bb]
    res[f"{prefix}|vol_ml"] = float(m0.sum() * np.prod(sp) / 1000)
    for e in EROS:
        m = erode_mm(m0, sp, e)
        n = int(m.sum())
        res[f"{prefix}|n|{e}"] = n
        if n < 50:
            continue
        for fn, a in fields.items():
            a = a[bb].astype(np.float32)
            v = a[m]
            res[f"{prefix}|{fn}|mean|{e}"] = float(v.mean())
            if e != max(EROS):
                continue
            res[f"{prefix}|{fn}|sd"] = float(v.std())
            res[f"{prefix}|{fn}|pct"] = np.percentile(v, PCT).astype(np.float32)
            res[f"{prefix}|{fn}|hist"] = np.histogram(np.clip(v, BINS[0], BINS[-1] - 1), BINS)[0].astype(np.int32)
            g = ndi.gaussian_filter(a, [SIG / s for s in sp])
            res[f"{prefix}|{fn}|sd_smooth"] = float(g[m].std())
            res[f"{prefix}|{fn}|sd_hp"] = float((a - g)[m].std())
            if prefix.endswith("lungs"):
                res[f"{prefix}|{fn}|laa950"] = float((v < -950).mean())
                res[f"{prefix}|{fn}|laa910"] = float((v < -910).mean())


def fat_stats(fields, body, organs, sp, prefix, res, zax=2, step=2):
    """Clinical-style fat estimate, identical in every domain: body voxels > 3 mm (in-plane) from any segmented organ and
    from the body surface, HU in [-250, -20] of the reference field, every <step>-th axial slice (speed); report the median
    (the window truncates the tails) and percentiles of each field on those voxels."""
    from scipy import ndimage as ndi
    spi = [s for i, s in enumerate(sp) if i != zax]
    mv = lambda a: np.moveaxis(a, zax, 0)[::step]          # noqa: E731
    ref = mv(next(iter(fields.values())))
    org, bod = mv(organs), mv(body)
    m = np.zeros(ref.shape, bool)
    for i in range(len(ref)):
        if bod[i].any():
            m[i] = (ndi.distance_transform_edt(~org[i], sampling=spi) > 3.0) & (ndi.distance_transform_edt(bod[i], sampling=spi) > 3.0)
    m &= (ref >= -250) & (ref <= -20)
    res[f"{prefix}|n|3.0"] = int(m.sum())
    if m.sum() < 1000:
        return
    for fn, a in fields.items():
        v = mv(a)[m].astype(np.float32)
        res[f"{prefix}|{fn}|mean|3.0"] = float(np.median(v))
        res[f"{prefix}|{fn}|pct"] = np.percentile(v, PCT).astype(np.float32)


def body_from_ct(a, zax=2, thr=-500):
    """> thr HU, largest 3D component, holes filled slice by slice along zax (3D filling leaves the lungs out: they reach
    outside air through the trachea)."""
    from scipy import ndimage as ndi
    m = a > thr
    lab, n = ndi.label(m)
    if n == 0:
        return m
    m = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    m = np.moveaxis(m, zax, 0)
    for i in range(m.shape[0]):
        m[i] = ndi.binary_fill_holes(m[i])
    return np.moveaxis(m, 0, zax)


def sup_axis(aff):
    return int(np.argmax(np.abs(aff[2, :3])))


def ts_names():
    return {int(k): v for k, v in json.load(open(CLASS_MAP)).items()}


def ts_masks(lab):
    names = ts_names()
    lut = np.zeros(max(names) + 1, np.int8)
    for i, fn in enumerate(TS_GROUPS.values(), 1):
        lut[[k for k, v in names.items() if fn(v)]] = i
    grp = lut[np.clip(lab, 0, len(lut) - 1)]
    return {g: grp == i for i, g in enumerate(TS_GROUPS, 1)}


# ---------------------------------------------------------------- TrueCT
def truect_jobs():
    j = [("COPD", s) for s in nontest("COPD")[0]]
    for c, d in COH_T.items():
        j += [({"lunglesions": "LungLesions", "liverlesions": "LiverLesions"}[c], s) for s in sorted(p.name for p in d.iterdir())]
    return j


def truect_one(args):
    import nibabel as nib
    out, cohort, sid = args
    f = Path(out) / "truect" / f"{cohort}_{sid}.npz"
    if f.exists():
        return sid
    rows_ = lac_rows(lac_dir(cohort, sid))
    mw = water_mu()
    murho = np.zeros(256); names = {}
    for oid, (n, mc, rho, mu) in rows_.items():
        murho[oid] = mu / rho; names[oid] = n
    if cohort == "COPD":
        img = nib.load(NIFTI / sid / "ct.nii.gz")
        sp = tuple(float(z) for z in img.header.get_zooms()[:3])
        ct = np.asarray(img.dataobj, np.int16)
        oid = np.asarray(nib.load(NIFTI / sid / "labels_ctgrid.nii.gz").dataobj, np.uint8)
        rho = np.asarray(nib.load(NIFTI / sid / "density_ctgrid.nii.gz").dataobj, np.float32)
        ts = np.asarray(nib.load(TS_COPD / sid / "total.nii.gz").dataobj, np.int16)
        assert ts.shape == ct.shape == oid.shape
        valid = np.ones(ct.shape, bool)
        zax = sup_axis(img.affine)
    else:
        d = COH_T[cohort.lower()] / sid
        meta = json.load(open(d / "meta.json"))
        sp = tuple(0.6 * float(s) for s in meta["scale"])          # recon axis order; z of LiverLesions is 1.2 mm
        ct, oid, rho = (np.load(d / f"{k}.npy") for k in ("ct", "organ_pt", "density"))
        valid = np.zeros(ct.shape, bool); a, b = meta["valid_slices"]; valid[a:b + 1] = True
        ts, zax = None, 0                                          # recon arrays are (z, y, x)
    inside = (oid != 255) & valid
    gt = np.where(inside, 1000 * (rho * murho[oid] / mw - 1), -1000).astype(np.float32)
    fields = dict(gt64=gt, recon=ct)
    res = dict(cohort=cohort, sid=sid, spacing=np.array(sp))
    for g, ns in PH_GROUPS.items():
        if g == "fat":
            continue
        m = np.isin(oid, [k for k, v in names.items() if v in ns]) & inside
        organ_stats(fields, m, sp, f"ph|{g}", res)
    body = inside & (oid != 0) & (oid != 70)
    if ts is not None:
        tm = ts_masks(ts)
        for g, m in tm.items():
            organ_stats(fields, m & inside, sp, f"ts|{g}", res)
        fat_stats(dict(recon=ct, gt64=gt), body_from_ct(ct, zax) & inside, ts > 0, sp, "ts|fat", res, zax)
    organs_ph = np.isin(oid, [k for k, v in names.items() if v not in ("body", "air", "skin")]) & inside
    fat_stats(dict(recon=ct, gt64=gt), body, organs_ph, sp, "ph|fat", res, zax)
    # phantom-truth fat: label 'body' (adipose-like background tissue), eroded 3 mm
    organ_stats(dict(gt64=gt, recon=ct), (oid == 1) & inside, sp, "ph|fatlabel", res)
    lung = np.isin(oid, [k for k, v in names.items() if v in PH_GROUPS["lungs"]]) & inside
    res["emph_frac"] = float((np.isin(oid, [k for k, v in names.items() if v == "emphysema"]) & lung).sum() / max(lung.sum(), 1))
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **res)
    print("truect", cohort, sid, {k: round(v, 1) for k, v in res.items() if k.endswith("|mean|3.0") and k.startswith("ph|")}, flush=True)
    return sid


def truect(out, workers=12):
    with Pool(int(workers)) as p:
        for _ in p.imap_unordered(truect_one, [(out, c, s) for c, s in truect_jobs()]):
            pass


# ---------------------------------------------------------------- clinical
SOFT = {("Philips", "A"), ("Philips", "B"), ("Philips", "C"), ("PNMS", "SA"), ("PNMS", "SB")}
SHARP = {("Philips", k) for k in ("YA", "YB", "L", "D", "E", "UB")} | {("PNMS", "LungB")}


def kernel_class(manu, kern):
    k = kern.strip("[]").split(",")[0].strip(" '\"")
    if (manu, k) in SOFT:
        return "soft"
    if (manu, k) in SHARP:
        return "sharp"
    if manu.upper().startswith("SIEMENS") and len(k) >= 4 and k[:2] in ("Br", "Bl", "Bf", "Bv", "Qr", "Hr", "Ir"):
        num = int("".join(ch for ch in k[2:] if ch.isdigit()) or 0)
        return "soft" if num <= 44 else "sharp"
    return "unknown"                                        # e.g. PNMS EA: not documented


def rows(path):
    return list(csv.DictReader(open(path)))


def ctrate_path(v):
    p = v.split("_")
    return f"valid_{p[1]}/valid_{p[1]}_{p[2]}/{v}"


def select(out):
    """CT-RATE: every validation patient, first scan, every recon with z <= 1.5 mm (soft and sharp kept, so the kernel
    effect is paired within scan). Merlin: all steatosis-positive and -negative studies plus a random 'not mentioned' set."""
    lab = {r["VolumeName"]: r for r in rows(CTR_LAB)}
    nochest = set(open(CTR_NOCHEST).read().split()) if CTR_NOCHEST.exists() else set()
    per_scan = {}
    for m in rows(CTR_META):
        v = m["VolumeName"]
        if v in nochest or v not in lab:
            continue
        try:
            dz = float(m["ZSpacing"])
        except ValueError:
            continue
        if dz > 1.51:
            continue
        p = v.split("_")
        per_scan.setdefault(p[1], {}).setdefault(p[2], []).append((v, m))
    out_rows = []
    find = ["Emphysema", "Consolidation", "Pleural effusion", "Pulmonary fibrotic sequela", "Lung opacity",
            "Mosaic attenuation pattern", "Bronchiectasis", "Interlobular septal thickening", "Atelectasis"]
    for pid, scans in sorted(per_scan.items(), key=lambda kv: int(kv[0])):
        s = sorted(scans)[0]
        for v, m in sorted(scans[s]):
            r = lab[v]
            out_rows.append(dict(dataset="ctrate", case=v.replace(".nii.gz", ""), patient=f"valid_{pid}", kernel_class=kernel_class(m["Manufacturer"], m["ConvolutionKernel"]),
                                 manufacturer=m["Manufacturer"], kernel=m["ConvolutionKernel"].replace(",", ";"), dz=m["ZSpacing"], sex=m["PatientSex"],
                                 age=m["PatientAge"].rstrip("Yy"), **{k.lower().replace(" ", "_"): r[k] for k in find}))
    rng = np.random.default_rng(SEED)
    mer = rows(MER_LAB)
    pos = [r for r in mer if r["hepatic_steatosis"] == "1"]
    neg = [r for r in mer if r["hepatic_steatosis"] == "0"]
    unk = [r for r in mer if r["hepatic_steatosis"] == "-1"]
    unk = [unk[i] for i in rng.choice(len(unk), MERLIN_RANDOM, replace=False)]
    mk = ["hepatic_steatosis", "hepatomegaly", "splenomegaly", "ascites", "metastatic_disease", "cardiomegaly"]
    for r in pos + neg + unk:
        out_rows.append(dict(dataset="merlin", case=r["study id"], patient=r["study id"], **{k: r[k] for k in mk}))
    keys = list(dict.fromkeys(k for r in out_rows for k in r))
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(Path(out) / "clinical_cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval=""); w.writeheader(); w.writerows(out_rows)
    print("select ctrate", sum(r["dataset"] == "ctrate" for r in out_rows), "merlin", len(pos), len(neg), len(unk))


def clin_src(ds, case):
    if ds == "ctrate":
        return PUB / "CT_RATE/valid_fixed" / ctrate_path(case + ".nii.gz"), LD / "CT_RATE/segmentation/valid_mask" / ctrate_path(case + ".nii.gz")
    return PUB / "merlinabdominalctdataset/merlin_data" / f"{case}.nii.gz", LD / f"merlin/segmentation/total/{case}.nii.gz"


def clinical_one(args):
    import nibabel as nib
    out, ds, case = args
    f = Path(out) / "clinical" / f"{ds}_{case}.npz"
    if f.exists():
        return case
    try:
        ip, mp = clin_src(ds, case)
        img, msk = nib.load(ip), nib.load(mp)
        if img.shape[:3] != msk.shape[:3] or not np.allclose(img.affine, msk.affine, atol=1e-2):
            print("SKIP grid mismatch", ds, case, img.shape, msk.shape, flush=True); return case
        sp = tuple(float(z) for z in img.header.get_zooms()[:3])
        ct = np.asarray(img.dataobj, np.float32)
        lab = np.asarray(msk.dataobj).astype(np.int16)
        res = dict(dataset=ds, case=case, spacing=np.array(sp), hu_min=float(ct.min()))
        for g, m in ts_masks(lab).items():                # TS organs lie inside the body; no body mask needed
            organ_stats(dict(hu=ct), m, sp, f"ts|{g}", res)
        zax = sup_axis(img.affine)
        fat_stats(dict(hu=ct), body_from_ct(ct, zax), lab > 0, sp, "ts|fat", res, zax)
    except Exception as e:                                 # unreadable/corrupt file: record and continue
        print("FAIL", ds, case, repr(e), flush=True); return case
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **res)
    print("clin", ds, case, {k.split("|")[1]: round(v) for k, v in res.items() if k.endswith("|hu|mean|3.0")}, flush=True)
    return case


def clinical(out, workers=48, rank=0, world=1):
    jobs = [(out, r["dataset"], r["case"]) for r in rows(Path(out) / "clinical_cases.csv")][int(rank)::int(world)]
    with Pool(int(workers), maxtasksperchild=20) as p:
        for _ in p.imap_unordered(clinical_one, jobs, chunksize=2):
            pass


# ---------------------------------------------------------------- flatten (numpy only; stats and figures run locally)
def flatten(out):
    """All per-case npz -> <out>/flat/long.csv (one row per case x mask x organ x field) + hist10.npz (10 HU bins, counts)."""
    meta = {(r["dataset"], r["case"]): r for r in rows(Path(out) / "clinical_cases.csv")}
    recs, hk, hv = [], [], []
    files = sorted((Path(out) / "truect").glob("*.npz")) + sorted((Path(out) / "clinical").glob("*.npz"))
    for f in files:
        z = dict(np.load(f))
        if "cohort" in z:
            src, case, base = str(z["cohort"]), str(z["sid"]), dict(emph_frac=float(z["emph_frac"]))
        else:
            src, case = str(z["dataset"]), str(z["case"])
            base = {k: v for k, v in meta[(src, case)].items() if k not in ("dataset", "case")}
        sp = z["spacing"]
        base.update(dz=float(sp.max()), dxy=float(sp.min()))
        groups = {}
        for k in z:
            p = k.split("|")
            if len(p) >= 3:
                groups.setdefault((p[0], p[1]), set()).add(p[2])
        for (mask, organ), fields in groups.items():
            for fld in fields - {"vol_ml", "n"}:
                r = dict(source=src, case=case, mask=mask, organ=organ, field=fld, **base)
                r["vol_ml"] = float(z.get(f"{mask}|{organ}|vol_ml", np.nan))
                r["n3"] = int(z.get(f"{mask}|{organ}|n|3.0", 0))
                for e in EROS:
                    r[f"mean{e:g}"] = float(z.get(f"{mask}|{organ}|{fld}|mean|{e}", np.nan))
                for s in ("sd", "sd_smooth", "sd_hp", "laa950", "laa910"):
                    r[s] = float(z.get(f"{mask}|{organ}|{fld}|{s}", np.nan))
                pc = z.get(f"{mask}|{organ}|{fld}|pct")
                for q, v in zip(PCT, pc if pc is not None else [np.nan] * len(PCT)):
                    r[f"p{q}"] = float(v)
                recs.append(r)
                h = z.get(f"{mask}|{organ}|{fld}|hist")
                if h is not None:
                    hk.append(f"{src}|{case}|{mask}|{organ}|{fld}"); hv.append(h.reshape(-1, 5).sum(1).astype(np.int32))
    keys = list(dict.fromkeys(k for r in recs for k in r))
    d = Path(out) / "flat"; d.mkdir(exist_ok=True)
    with open(d / "long.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval=""); w.writeheader(); w.writerows(recs)
    np.savez_compressed(d / "hist10.npz", keys=np.array(hk), counts=np.stack(hv), edges=BINS[::5])
    print("flatten", len(files), "files", len(recs), "rows", len(hk), "histograms")


# ---------------------------------------------------------------- self-test
def selftest():
    mw = water_mu()
    assert 0.19 < mw < 0.21, mw                              # NIST water ~0.199 cm2/g at 64 keV
    r = lac_rows(lac_dir("COPD", "10313"))
    mus = [v for v in r.values() if v[0] == "muscle"][0]
    hu = 1000 * (mus[3] / mw - 1)
    assert 20 < hu < 90, hu                                  # muscle 1.04 g/cm3 -> ~ +50 HU
    air = [v for v in r.values() if v[0] == "air"][0]
    assert 1000 * (air[3] / mw - 1) < -995
    sp = (0.6, 0.6, 1.2)
    a = np.zeros((40, 40, 20), np.float32); m = np.zeros(a.shape, bool); m[5:35, 5:35, 3:17] = True
    rng = np.random.default_rng(0); a += rng.normal(0, 10, a.shape).astype(np.float32) + 40
    res = {}
    organ_stats(dict(x=a), m, sp, "t|liver", res)
    assert abs(res["t|liver|x|mean|3.0"] - 40) < 1 and 9 < res["t|liver|x|sd"] < 11 and res["t|liver|x|sd_smooth"] < 5
    assert res["t|liver|n|3.0"] < res["t|liver|n|0.0"] == m.sum() and res["t|liver|x|hist"].sum() == res["t|liver|n|3.0"]
    e = erode_mm(m, sp, 3.0)                                # 3 mm = 5 voxels in-plane (>3 mm strictly), 2 voxels in z
    assert e[:, 20, 10].sum() == 30 - 2 * 5 and e[20, 20, :].sum() == 14 - 2 * 2, (e[:, 20, 10].sum(), e[20, 20, :].sum())
    assert kernel_class("Philips", "B") == "soft" and kernel_class("Siemens Healthineers", "['Br60f', '3']") == "sharp"
    assert kernel_class("SIEMENS", "['Br36d', '3']") == "soft" and kernel_class("PNMS", "EA") == "unknown"
    b = np.full((30, 30, 10), -1000.0); b[3:27, 3:27] = 40; b[8:22, 8:22, :] = -850   # lung reaches the volume edge along z, as through the trachea
    from scipy import ndimage as ndi
    assert not ndi.binary_fill_holes(b > -500)[10, 10, 5] and body_from_ct(b)[10, 10, 5] and not body_from_ct(b)[0, 0, 5]
    f = np.full((40, 40, 8), -1000.0); bm = np.zeros(f.shape, bool); bm[2:38, 2:38] = True; f[bm] = -100
    om = np.zeros(f.shape, bool); om[15:25, 15:25] = True; f[om] = 50
    r2 = {}; fat_stats(dict(hu=f), bm, om, (1.0, 1.0, 2.0), "t|fat", r2)
    assert r2["t|fat|hu|mean|3.0"] == -100 and 4 * (900 - 256) <= r2["t|fat|n|3.0"] < 4 * 900, r2["t|fat|n|3.0"]   # Euclidean: rounded corners
    names = ts_names(); lab = np.array([[[5, 10, 0, 86, 116]]])
    tm = ts_masks(lab)
    assert tm["liver"][0, 0, 0] and tm["lungs"][0, 0, 1] and tm["muscle"][0, 0, 3] and not any(v[0, 0, 4] for v in tm.values())
    print("huvar selftest ok; water mu64", round(mw, 4), "muscle HU64", round(hu, 1))


if __name__ == "__main__":
    {"materials": materials, "truect": truect, "select": select, "clinical": clinical, "flatten": flatten, "test": selftest}[sys.argv[1]](*sys.argv[2:])
