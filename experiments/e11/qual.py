"""F19: matched qualitative views, every model on the same slice (cluster extract -> local figure).

Cases (reproducible): per cohort, the VAL subject with the median and the one with the largest whole-region density MAE
of M-ALL (reports/e11/matrix_subject.csv). Slice = middle of the lungs (chest cohorts) or of the liver (LiverLesions).
Columns: recon CT, true density, then each model's predicted density; second row per case: prediction - truth.
  python qual.py <matrix_subject.csv> <out.npz>          (cluster)
  python qual.py fig <out.npz> <figdir>                   (local)
"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import COLOR, LABEL, MODELS, PRED_DIR  # noqa: E402


def picks(msub):
    import csv
    rows = [r for r in csv.DictReader(open(msub)) if r["model"] == "m_all"]
    out = []
    for c in ("copd", "lunglesions", "liverlesions"):
        s = sorted((float(r["mae"]), r["sid"]) for r in rows if r["cohort"] == c)
        out += [(c, s[len(s) // 2][1], "median"), (c, s[-1][1], "worst")]
    return out


def extract(msub, out):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from common import CLASSES_EXT, load
    from truect.data import WORK
    res = {}
    for c, sid, kind in picks(msub):
        t, meta = load(c, sid, ("ct", "density", "cls", "valid"))
        a, b = meta["valid_slices"]
        key = [CLASSES_EXT.index(n) for n in (("liver",) if c == "liverlesions" else ("lung_parenchyma", "emphysema", "lung"))]
        cnt = np.array([np.isin(np.asarray(t["cls"][z]), key).sum() for z in range(a, b + 1)])
        zz = np.flatnonzero(cnt > 0)
        z = a + int(zz[len(zz) // 2])
        k = f"{c}_{kind}"
        res[f"{k}_ct"], res[f"{k}_rho"] = np.asarray(t["ct"][z], np.float32), np.asarray(t["density"][z], np.float32)
        res[f"{k}_cls"] = np.asarray(t["cls"][z])
        for m in MODELS:
            p = WORK / "results/e11/pred" / PRED_DIR.get(m, m) / c / f"{sid}_density.npy"
            res[f"{k}_{m}"] = np.load(p, mmap_mode="r")[z].astype(np.float32)
        res[f"{k}_meta"] = json.dumps(dict(sid=sid, z=int(z), kind=kind))
    np.savez_compressed(out, **res)


def fig(npz, fd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = np.load(npz)
    fd = Path(fd); fd.mkdir(parents=True, exist_ok=True)
    names = dict(copd="COPD", lunglesions="LungLesions", liverlesions="LiverLesions")
    for kind in ("median", "worst"):
        fig, ax = plt.subplots(6, 2 + len(MODELS), figsize=(2.0 * (2 + len(MODELS)), 10.5))
        for i, c in enumerate(names):
            k = f"{c}_{kind}"
            meta = json.loads(str(z[f"{k}_meta"]))
            cls, rho = z[f"{k}_cls"], z[f"{k}_rho"]
            rr, cc = np.nonzero((cls < 255) & (cls > 0))
            sl = (slice(max(rr.min() - 6, 0), rr.max() + 6), slice(max(cc.min() - 6, 0), cc.max() + 6))
            win = (-1000, 400) if c != "liverlesions" else (-160, 340)
            r0, r1 = ax[2 * i], ax[2 * i + 1]
            r0[0].imshow(z[f"{k}_ct"][sl], cmap="gray", vmin=win[0], vmax=win[1]); r0[0].set_ylabel(f"{names[c]} {meta['sid']}\n({kind} M-ALL MAE)", fontsize=8)
            h = r0[1].imshow(rho[sl], cmap="viridis", vmin=0, vmax=1.4)
            r1[0].axis("off"); r1[1].axis("off")
            ev = (cls[sl] > 0) & (cls[sl] < 255)  # tissue only (air, incl. outside the body, excluded)
            for j, m in enumerate(MODELS):
                p = z[f"{k}_{m}"]
                r0[2 + j].imshow(p[sl], cmap="viridis", vmin=0, vmax=1.4)
                d = np.where(ev, p[sl] - rho[sl], np.nan)
                he = r1[2 + j].imshow(d, cmap="RdBu_r", vmin=-0.15, vmax=0.15)
                mae = np.nanmean(np.abs(d))
                r1[2 + j].set_xlabel(f"tissue MAE {mae:.3f}", fontsize=7)
                if i == 0:
                    r0[2 + j].set_title(LABEL[m], fontsize=8, color=COLOR[m])
            if i == 0:
                r0[0].set_title("Recon CT", fontsize=8); r0[1].set_title("True density", fontsize=8)
            for a in (*r0, *r1):
                a.set_xticks([]); a.set_yticks([])
        fig.subplots_adjust(left=0.04, right=0.93, top=0.95, bottom=0.03, wspace=0.04, hspace=0.12)
        fig.colorbar(h, cax=fig.add_axes([0.94, 0.55, 0.008, 0.35]), label="density (g/cm³)")
        fig.colorbar(he, cax=fig.add_axes([0.94, 0.10, 0.008, 0.35]), label="prediction − truth (g/cm³)")
        fig.suptitle(f"F19 · Matched views, every model on the same slice ({kind}-error case per cohort; error rows: tissue voxels only, air white)", fontsize=10)
        for ext in ("png", "pdf"):
            fig.savefig(fd / f"f19_models_{kind}.{ext}", dpi=150 if ext == "png" else None, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1] == "fig":
        fig(sys.argv[2], sys.argv[3])
    else:
        extract(sys.argv[1], sys.argv[2])
