"""E05 error maps and segmentation overlays on COPD VALIDATION subjects (synthetic phantoms only; no patient images).

Usage: python figs_maps.py <results/e05> <out_dir>
Picks the best and worst validation subject by 3D-wide density MAE (organ_metrics.json, overall = all organs) and
one subject with severe emphysema; for each draws truth and three models (B3/B4 LUT, 2D U-Net, 3D U-Net wide) on an
axial mid-lung slice, an axial lower-thorax slice (heart/liver level) and a coronal slice: density, signed error,
class map. A zoom panel shows thin structures (spine/sternum/fissure) where models differ most.
"""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from truect.data import CLASSES, eval_mask, load  # noqa: E402

R, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
MODELS = [("B3B4", "B3/B4 LUT"), ("u3_s11", "2D U-Net"), ("u5a_wide", "3D U-Net wide")]
COL = {"air": "#000000", "aorta": "#d62728", "body": "#f5deb3", "emphysema": "#ff7f0e", "esophagus": "#8c564b",
       "fissure": "#e377c2", "lung": "#9edae5", "lung_parenchyma": "#1f77b4", "muscle": "#c49c94", "ribs_cortical": "#ffffff",
       "ribs_trabecular": "#dddddd", "scapulas": "#bcbd22", "scapulas_trabecular": "#dbdb8d", "skin": "#7f7f7f",
       "spine_cortical": "#ffff00", "spine_trabecular": "#ffee99", "sternum": "#17becf", "sternum_trabecular": "#aadfe8",
       "vessel": "#9467bd"}
CMAP = ListedColormap([COL[c] for c in CLASSES] + ["#303030"])


def bbox(m, pad=10):
    ys, xs = np.nonzero(m)
    return slice(max(ys.min() - pad, 0), ys.max() + pad), slice(max(xs.min() - pad, 0), xs.max() + pad)


def draw(sid, tag):
    t, meta = load(sid)
    a, b = meta["valid_slices"]
    P = {m: (np.load(R / "organ_eval/pred" / m / f"{sid}_density.npy", mmap_mode="r"),
             np.load(R / "organ_eval/pred" / m / f"{sid}_cls.npy", mmap_mode="r")) for m, _ in MODELS}
    cls = np.asarray(t["cls"])
    lung = np.isin(cls, [CLASSES.index(c) for c in ("lung_parenchyma", "emphysema")]).sum((1, 2))
    z_mid = int(np.argmax(lung)); zz = np.flatnonzero(lung > lung.max() * .1)
    z_low = int(zz.max() - (zz.max() - zz.min()) * 0.12)
    planes = [("axial mid-lung", lambda v: np.asarray(v[z_mid])), ("axial lower thorax", lambda v: np.asarray(v[z_low])),
              ("coronal", lambda v: np.asarray(v[a:b + 1, :, :][:, int(np.median(np.nonzero(cls[z_mid] == CLASSES.index("aorta"))[0])) if (cls[z_mid] == CLASSES.index("aorta")).any() else 384, :]))]
    for pname, f in planes:
        ev = f(np.stack([eval_mask(t, i) for i in range(t["valid"].shape[0])]) if pname == "coronal" else
               eval_mask(t, z_mid if "mid" in pname else z_low)[None])
        ev = ev if pname == "coronal" else ev[0]
        sy, sx = bbox(ev)
        gt_d, gt_c, ct = f(t["density"]).astype(np.float32), f(t["cls"]), f(t["ct"]).astype(np.float32)
        fig, ax = plt.subplots(4, 3, figsize=(11, 13.5))
        ax[0, 0].imshow(ct[sy, sx], cmap="gray", vmin=-1000, vmax=400); ax[0, 0].set_title("CT")
        ax[0, 1].imshow(gt_d[sy, sx], cmap="magma", vmin=0, vmax=1.5); ax[0, 1].set_title("phantom density (truth)")
        ax[0, 2].imshow(np.where(gt_c == 255, len(CLASSES), gt_c)[sy, sx], cmap=CMAP, vmin=-.5, vmax=len(CLASSES) + .5, interpolation="nearest")
        ax[0, 2].set_title("phantom class (truth)")
        for i, (m, lab) in enumerate(MODELS, 1):
            pd, pc = f(P[m][0]).astype(np.float32), f(P[m][1])
            err = np.where(ev, pd - gt_d, np.nan)
            mae = np.nanmean(np.abs(err))
            ax[i, 0].imshow(pd[sy, sx], cmap="magma", vmin=0, vmax=1.5); ax[i, 0].set_title(f"{lab}: density")
            ax[i, 1].imshow(err[sy, sx], cmap="RdBu_r", vmin=-.3, vmax=.3); ax[i, 1].set_title(f"error pred−true (MAE {mae:.3f} in plane)")
            ax[i, 2].imshow(pc[sy, sx], cmap=CMAP, vmin=-.5, vmax=len(CLASSES) + .5, interpolation="nearest"); ax[i, 2].set_title(f"{lab}: class")
        for x in ax.ravel():
            x.axis("off")
        handles = [plt.Rectangle((0, 0), 1, 1, color=COL[c]) for c in CLASSES]
        fig.legend(handles, CLASSES, ncol=7, fontsize=7, loc="lower center", frameon=False)
        fig.suptitle(f"VAL {sid} ({tag}) — {pname}; error colour ±0.3 g/cm³", fontsize=11)
        fig.tight_layout(rect=(0, .04, 1, .97))
        fig.savefig(OUT / f"maps_{sid}_{pname.split()[0]}{'_low' if 'lower' in pname else ''}.png", dpi=110); plt.close(fig)
    print("drew", sid, tag, z_mid, z_low, flush=True)


if __name__ == "__main__":
    T = json.load(open(R / "organ_eval/organ_metrics.json"))["u5a_wide"]
    overall = {s: sum(r[o]["mae"] * r[o]["n_voxels"] for o in r if not o.startswith("_") and o != "emphysema") /
               sum(r[o]["n_voxels"] for o in r if not o.startswith("_") and o != "emphysema") for s, r in T.items()}
    emph = {s: T[s]["emphysema"]["n_voxels"] / T[s]["lungs"]["n_voxels"] for s in T}
    best, worst = min(overall, key=overall.get), max(overall, key=overall.get)
    sev = max((s for s in emph if s not in (best, worst)), key=emph.get)
    json.dump(dict(overall_mae=overall, emphysema_fraction=emph, best=best, worst=worst, severe=sev), open(OUT / "maps_selection.json", "w"), indent=1)
    for s, tag in [(best, "lowest MAE"), (worst, "highest MAE"), (sev, "most emphysema")]:
        draw(s, tag)
