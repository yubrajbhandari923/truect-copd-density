"""F02: matched views per cohort (cluster): recon CT, ideal 64 keV HU, mass density, material class, iodine fraction.

Subject per cohort = VAL subject with the median voxel-weighted u5a_wide density MAE (reports/e05/pres/organ_<c>.json;
a reproducible 'typical' case). Slice = middle of the lungs (chest cohorts) or of the liver (LiverLesions).
Ideal HU = 1000 (rho (mu/rho)_class(64 keV) / mu_w - 1) with the subject's class-median mass attenuation
(reports/e06/phantom_materials.csv): exact for single-material voxels, approximate at boundaries (box-majority class).
  python f02.py <out.npz>       (then figure locally: python f02.py fig <out.npz> <figdir>)
"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ROOT = Path(__file__).resolve().parents[2]
MUW64 = 0.20002496946311427


def pick(c):
    d = json.load(open(ROOT / f"reports/e05/pres/organ_{c}.json"))["u5a_wide"]
    mae = {s: sum(v["mae"] * v["n_voxels"] for k, v in o.items() if k != "_materials") /
              sum(v["n_voxels"] for k, v in o.items() if k != "_materials") for s, o in d.items()}
    s = sorted(mae, key=mae.get)
    return s[len(s) // 2], mae


def extract(out):
    import csv
    from common import CLASSES_EXT, load
    M = list(csv.DictReader(open(ROOT / "reports/e06/phantom_materials.csv")))
    res = {}
    for c in ("copd", "lunglesions", "liverlesions"):
        sid, mae = pick(c)
        t, meta = load(c, sid, ("ct", "density", "cls", "valid"))
        a, b = meta["valid_slices"]
        key = [CLASSES_EXT.index(n) for n in (("liver",) if c == "liverlesions" else ("lung_parenchyma", "emphysema", "lung"))]
        cnt = [np.isin(np.asarray(t["cls"][z]), key).sum() for z in range(a, b + 1)]
        zz = np.flatnonzero(np.array(cnt) > 0)
        z = a + int(zz[len(zz) // 2])
        cls = np.asarray(t["cls"][z]); rho = np.asarray(t["density"][z], np.float32)
        g = [r for r in M if r["cohort"] == c and r["sid"] == sid]
        mur = np.full(256, np.nan); wi = np.zeros(256)
        for k, n in enumerate(CLASSES_EXT):
            r = [x for x in g if x["name"] == n]
            if r:
                mur[k] = np.median([(float(x["hu_xrl_64"]) + 1000) / 1000 * MUW64 / float(x["density"]) for x in r])
                wi[k] = np.median([float(x["w_53"]) for x in r])
        hu = np.where(cls < 255, 1000 * (rho * mur[np.minimum(cls, 255)] / MUW64 - 1), np.nan)
        res.update({f"{c}_ct": np.asarray(t["ct"][z]), f"{c}_rho": rho, f"{c}_cls": cls, f"{c}_hu": hu.astype(np.float32),
                    f"{c}_iod": wi[cls].astype(np.float32), f"{c}_meta": json.dumps(dict(sid=sid, z=int(z), mae=mae[sid]))})
    np.savez_compressed(out, **res)


def fig(npz, fd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    z = np.load(npz)
    fd = Path(fd); fd.mkdir(parents=True, exist_ok=True)
    names = dict(copd="COPD", lunglesions="LungLesions", liverlesions="LiverLesions (+iodine)")
    cols = ["Official recon (HU)", "Ideal 64 keV (HU)", "Mass density (g/cm³)", "Material class", "Iodine mass fraction"]
    fig, ax = plt.subplots(3, 5, figsize=(13, 8.2))
    cmap = ListedColormap(np.vstack([[[0, 0, 0, 1]], plt.get_cmap("tab20")(range(20)), plt.get_cmap("tab20b")(range(9))]))  # 30 classes, air black
    for i, c in enumerate(names):
        m = json.loads(str(z[f"{c}_meta"]))
        cls = z[f"{c}_cls"]
        rr, cc = np.nonzero((cls < 255) & (cls > 0))
        sl = (slice(max(rr.min() - 8, 0), rr.max() + 8), slice(max(cc.min() - 8, 0), cc.max() + 8))
        win = (-1000, 400) if c != "liverlesions" else (-160, 340)
        ims = [(z[f"{c}_ct"], "gray", win), (z[f"{c}_hu"], "gray", win), (z[f"{c}_rho"], "viridis", (0, 1.4)),
               (np.where(cls == 255, 0, cls), cmap, (0, 29)), (z[f"{c}_iod"], "magma", (0, 0.005))]
        for j, (im, cm, (lo, hi)) in enumerate(ims):
            h = ax[i, j].imshow(im[sl], cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if j in (0, 2, 4):
                fig.colorbar(h, ax=ax[i, j], fraction=0.04, pad=0.01)
            if i == 0:
                ax[i, j].set_title(cols[j], fontsize=8.5)
        ax[i, 0].set_ylabel(f"{names[c]}\n{m['sid']} (median-MAE case)", fontsize=8)
    fig.suptitle("F02 · Matched views on the 0.6 mm CT grid (one validation phantom per cohort; same slice in every column)", fontsize=9.5)
    fig.tight_layout(); fig.savefig(fd / "f02_matched_views.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1] == "fig":
        fig(sys.argv[2], sys.argv[3])
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        extract(sys.argv[1])
