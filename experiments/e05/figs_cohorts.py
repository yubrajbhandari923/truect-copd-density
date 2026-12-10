"""E05 part 3 example maps on the new cohorts (synthetic phantoms; official TrueCT recons only).
Usage: python figs_cohorts.py <results/e05> <out_dir>
LungLesions: the VAL subject/slice with the largest lung-lesion cross-section; LiverLesions: pt89 mid-slab axial and
coronal. Rows: truth, 2D U-Net, 3D U-Net wide; columns: density, signed error (+-0.3 g/cm3), class.
Truth classes beyond the 19 model classes (liver, lesions, ...) are drawn in one extra colour per class.
"""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from cohort_eval import load, subjects  # noqa: E402
from figs_maps import COL, bbox  # noqa: E402
from truect.data import CLASSES, eval_mask  # noqa: E402

R, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
EXTRA = ["#00ff7f", "#8b0000", "#ff1493", "#ffd700", "#4682b4", "#da70d6", "#00ced1", "#adff2f", "#ff8c00", "#7b68ee", "#2f4f4f"]


def draw(cohort, sid, plane, idx, tag):
    t, meta = load(cohort, sid)
    names = meta["classes"]
    cmap = ListedColormap([COL[c] for c in CLASSES] + EXTRA[: len(names) - len(CLASSES)] + ["#303030"])
    P = {m: (np.load(R / "cohort_eval" / cohort / "pred" / m / f"{sid}_density.npy", mmap_mode="r"),
             np.load(R / "cohort_eval" / cohort / "pred" / m / f"{sid}_cls.npy", mmap_mode="r")) for m in ("u3_s11", "u5a_wide")}
    if plane == "axial":
        f = lambda v: np.asarray(v[idx]); ev = eval_mask(t, idx)
    else:
        a, b = meta["valid_slices"]
        f = lambda v: np.asarray(v[a:b + 1, idx, :]); ev = np.stack([eval_mask(t, i)[idx] for i in range(a, b + 1)])
    sy, sx = bbox(ev)
    gd, gc, ct = f(t["density"]).astype(np.float32), f(t["cls"]), f(t["ct"]).astype(np.float32)
    aspect = float(meta["scale"][0]) if plane != "axial" else 1.0  # liver slices ~2x thicker
    fig, ax = plt.subplots(3, 3, figsize=(11, 10.5))
    kw = dict(aspect=aspect)
    ax[0, 0].imshow(ct[sy, sx], cmap="gray", vmin=-1000, vmax=400, **kw); ax[0, 0].set_title("CT (official recon)")
    ax[0, 1].imshow(gd[sy, sx], cmap="magma", vmin=0, vmax=1.5, **kw); ax[0, 1].set_title("phantom density (truth)")
    ax[0, 2].imshow(np.where(gc == 255, len(names), gc)[sy, sx], cmap=cmap, vmin=-.5, vmax=len(names) + .5, interpolation="nearest", **kw)
    ax[0, 2].set_title("phantom class (truth)")
    for i, (m, lab) in enumerate([("u3_s11", "2D U-Net"), ("u5a_wide", "3D U-Net wide")], 1):
        pd, pc = f(P[m][0]).astype(np.float32), f(P[m][1])
        err = np.where(ev, pd - gd, np.nan)
        ax[i, 0].imshow(pd[sy, sx], cmap="magma", vmin=0, vmax=1.5, **kw); ax[i, 0].set_title(f"{lab}: density")
        ax[i, 1].imshow(err[sy, sx], cmap="RdBu_r", vmin=-.3, vmax=.3, **kw); ax[i, 1].set_title(f"error (MAE {np.nanmean(np.abs(err)):.3f} in plane)")
        ax[i, 2].imshow(pc[sy, sx], cmap=cmap, vmin=-.5, vmax=len(names) + .5, interpolation="nearest", **kw); ax[i, 2].set_title(f"{lab}: class")
    for x in ax.ravel():
        x.axis("off")
    present = sorted(set(np.unique(gc[ev])) | set(np.unique(f(P["u5a_wide"][1])[ev])))
    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(k)) for k in present if k < len(names)]
    fig.legend(handles, [names[k] for k in present if k < len(names)], ncol=6, fontsize=7, loc="lower center", frameon=False)
    fig.suptitle(f"{cohort} VAL {sid} ({tag}) — {plane}; zero-shot, models trained on COPD only", fontsize=11)
    fig.tight_layout(rect=(0, .05, 1, .97)); fig.savefig(OUT / f"cohort_{cohort}_{sid}_{plane}.png", dpi=105); plt.close(fig)
    print("drew", cohort, sid, plane, idx, flush=True)


if __name__ == "__main__":
    # lung lesions: largest lesion cross-section among VAL subjects
    best = (0, None, None)
    for sid in subjects("lunglesions"):
        t, meta = load("lunglesions", sid)
        k = meta["classes"].index("lung_lesion")
        cnt = (np.asarray(t["cls"]) == k).sum((1, 2))
        if cnt.max() > best[0]:
            best = (int(cnt.max()), sid, int(cnt.argmax()))
    draw("lunglesions", best[1], "axial", best[2], f"largest lesion section, {best[0]} voxels")
    t, meta = load("liverlesions", "pt89")
    a, b = meta["valid_slices"]
    draw("liverlesions", "pt89", "axial", (a + b) // 2, "mid slab")
    ao = np.asarray(t["cls"][(a + b) // 2]) == CLASSES.index("aorta")
    y = int(np.median(np.nonzero(ao)[0])) if ao.any() else 384
    draw("liverlesions", "pt89", "coronal", y, "through the aorta")
