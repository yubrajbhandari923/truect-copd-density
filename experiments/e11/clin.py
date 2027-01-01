"""E11 clinical transfer (F15): the multi-cohort models on the Phase II external cases (CT-RATE emphysema +/-,
Merlin steatosis +/-; 30 + 30 public cases, selected and prepared by experiments/e05/external.py; read only here).

  python clin.py infer <ext_dir> <out_dir> <rank> <world> <model,model,...>   GPU; realct/infer.run_case per model
  python clin.py measure <ext_dir> <out_dir> <model> [workers]               CPU; external.py organ statistics
Outputs (cluster only; images never leave it): <out>/<cohort>/pred/<case>__<model>__{density,class}.nii.gz,
<out>/<cohort>/measure_<model>/<case>.json.
"""
import json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE.parents[0] / "realct", HERE.parents[0] / "e05", HERE.parents[0] / "e02", HERE.parents[1]):
    sys.path.insert(0, str(p))
from common import CLASSES_EXT  # noqa: E402
from truect.data import WORK  # noqa: E402

COHORTS = ("ctrate", "merlin")


def infer(ext, out, rank, world, models):
    import torch
    import infer as ri
    import train as t2d
    import train3d as t3d
    t3d.C = len(CLASSES_EXT)
    # default slab 96 (+2x32 halo = 160 slices >= the 128 patch). The 2026-12-31 run used slab 48 (112 < 128: MONAI pads
    # every block) and is superseded (results/e11/clin, kept for the record).
    dev = torch.device("cuda")
    norm = json.load(open(t2d.NORM_PATH))
    M = {}
    for spec in models.split(","):
        name, _, step = spec.partition("@")
        s = torch.load(WORK / "checkpoints/e11" / name / (f"step_{step}.pt" if step else "last.pt"), map_location="cpu", weights_only=False)
        m = t3d.build(s["cfg"]).to(dev).eval(); m.load_state_dict(s["model"])
        M[name] = (m, s["cfg"], True, s["step"])
    from external import rows
    jobs = [(c, r["case"]) for c in COHORTS for r in rows(Path(ext) / c / "cases.csv")][int(rank)::int(world)]
    for cohort, case in jobs:
        d = Path(out) / cohort
        f = d / "metrics" / f"{case}.json"
        if f.exists():
            continue
        for s in ("pred", "overlays", "metrics"):
            (d / s).mkdir(parents=True, exist_ok=True)
        r = ri.run_case(case, Path(ext) / cohort, Path(ext) / cohort / "ts", d, M, norm, dev)
        json.dump(r, open(f, "w"), indent=1)


def measure_one(args):
    import nibabel as nib
    from nibabel.processing import resample_from_to, resample_to_output
    from scipy import ndimage as ndi
    from external import CLASS_MAP, GROUPS, RHO_STAR, organ_stats
    ext, out, cohort, case, model = args
    e, d = Path(ext) / cohort, Path(out) / cohort
    f = d / f"measure_{model}" / f"{case}.json"
    if f.exists():
        return case
    TA = ("I", "P", "L")
    tt = lambda im: im.as_reoriented(nib.orientations.ornt_transform(nib.io_orientation(im.affine), nib.orientations.axcodes2ornt(TA)))
    ct06 = resample_to_output(nib.as_closest_canonical(nib.load(e / "images" / f"{case}.nii.gz")), voxel_sizes=0.6, order=1, cval=-1024)
    lab = np.asarray(tt(resample_from_to(nib.load(e / "ts" / case / "total.nii.gz"), ct06, order=0)).dataobj).astype(np.int16)
    body = np.asarray(tt(resample_from_to(nib.load(e / "ts" / case / "body.nii.gz"), ct06, order=0)).dataobj) > 0
    ct = np.asarray(tt(ct06).dataobj, np.float32)
    pd = np.asarray(nib.load(d / "pred" / f"{case}__{model}__density.nii.gz").dataobj, np.float32)
    pc = np.asarray(nib.load(d / "pred" / f"{case}__{model}__class.nii.gz").dataobj)
    assert pd.shape == ct.shape == lab.shape, (pd.shape, ct.shape, lab.shape)
    names = {int(k): v for k, v in json.load(open(CLASS_MAP)).items()}
    res = dict(case=case, cohort=cohort, model=model)
    for g, fn in GROUPS.items():
        m = ndi.binary_erosion(np.isin(lab, [k for k, v in names.items() if fn(v)]) & body, iterations=2)
        if m.sum() < 200:
            continue
        r = res[g] = organ_stats(ct, pd, m)
        if g == "lungs":
            r.update(laa950=float((ct[m] < -950).mean()), pred_low=float((pd[m] < RHO_STAR).mean()),
                     pred_emph_class=float((pc[m] == CLASSES_EXT.index("emphysema")).mean()))
        if g in ("liver", "spleen"):
            r["pred_class_hist"] = np.bincount(pc[m].astype(np.int64), minlength=len(CLASSES_EXT)).tolist()
    json.dump(res, open(f, "w"), indent=1)
    return case


def measure(ext, out, model, workers=8):
    from external import rows
    jobs = []
    for c in COHORTS:
        (Path(out) / c / f"measure_{model}").mkdir(parents=True, exist_ok=True)
        jobs += [(ext, out, c, r["case"], model) for r in rows(Path(ext) / c / "cases.csv")
                 if (Path(out) / c / "pred" / f"{r['case']}__{model}__density.nii.gz").exists()]
    with Pool(int(workers)) as p:
        for _ in p.imap_unordered(measure_one, jobs):
            pass


if __name__ == "__main__":
    {"infer": infer, "measure": measure}[sys.argv[1]](*sys.argv[2:])
