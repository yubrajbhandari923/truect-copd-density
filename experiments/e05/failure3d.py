"""E05 failure-mode volumes: NIfTI files + 3D surface renders for the organs that fail worst (model u5a_wide; u3_s11 too
for the real-CT 2D-aorta failure). Visual companion to the organ metrics; no new numbers enter the report tables.

Usage (TotalSegmentator env: has scikit-image/nibabel/matplotlib):
    python failure3d.py phantom <cohort> <sid> <out>    cohort = lunglesions | liverlesions (official TrueCT pairs, VAL)
    python failure3d.py real <rank> <out_private>        rank-th selected DUHS case (0..2); anonymous IDs only
Per case: ct, truth/pred class + density, signed error and one failure label map per organ
(1 = both, 2 = truth/reference only (missed), 3 = prediction only (false positive)), summary.json, PNG renders.
Real CT: the 'reference' is TotalSegmentator, so the maps show agreement, not accuracy; outputs stay in $W/private
(never committed: derived from patient CT).
Renders: segmentation = surfaces of hit (grey) / missed (red) / false-positive (blue) voxels; density = truth surface
coloured by the local mean signed density error inside the organ (normalised Gaussian average, sigma 1.2 mm), so
boundary partial-volume voxels do not dominate the colour.
"""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402
from skimage.measure import marching_cubes  # noqa: E402

from organs import ORGANS, ORGAN_IDX  # noqa: E402
from truect.data import CLASSES, WORK, eval_mask  # noqa: E402

R = WORK / "results/e05"
SEG = {"lunglesions": ["pulmonary_vessels", "airways"], "liverlesions": ["aorta"]}
DENS = {"lunglesions": ["lung_lesion", "pulmonary_vessels"], "liverlesions": ["kidney", "cartilage", "liver_lesion", "aorta"]}
REAL_SEG = [("sternum", "u5a_wide"), ("esophagus", "u5a_wide"), ("scapula", "u5a_wide"), ("aorta", "u5a_wide"), ("aorta", "u3_s11")]
MAX_FACES = 250_000


# ---------------------------------------------------------------- rendering
def mesh(m, sp):
    """Surface of a binary volume [z,y,x] in mm; coarser step for big structures to bound the face count."""
    for step in (1, 2, 3, 4, 6):
        v, f, *_ = marching_cubes(np.pad(m, 1).astype(np.float32), 0.5, spacing=sp, step_size=step, allow_degenerate=False)
        if len(f) <= MAX_FACES:
            return v - np.array(sp), f
    return v - np.array(sp), f


def shade(tri, rgb):
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    light = np.array([-0.6, -0.5, -0.6]); light /= np.linalg.norm(light)  # from front-left-above in (z,y,x)
    k = 0.35 + 0.65 * np.abs(n @ light)
    return np.clip(np.asarray(rgb)[..., :3] * k[:, None], 0, 1)


def to_plot(v):
    """(z,y,x) mm -> matplotlib (X=x, Y=y, Z=-z): head up, anterior towards the default front view."""
    return np.stack([v[:, 2], v[:, 1], -v[:, 0]], 1)


def draw(ax, parts, ext, view):
    for v, f, rgb, alpha in parts:
        if not len(f):
            continue
        tri = to_plot(v)[f]
        ax.add_collection3d(Poly3DCollection(tri, facecolors=shade(v[f], rgb if np.ndim(rgb) > 1 else np.tile(rgb, (len(f), 1))),
                                             edgecolor="none", alpha=alpha))
    (z0, y0, x0), (z1, y1, x1) = ext
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_zlim(-z1, -z0)
    ax.set_box_aspect((x1 - x0, y1 - y0, z1 - z0))
    ax.view_init(elev=view[0], azim=view[1]); ax.set_axis_off()


VIEWS = {"anterior": (5, -90), "left lateral": (5, 0), "oblique": (25, -55)}


def crop(*ms, pad=6):
    u = np.zeros_like(ms[0])
    for m in ms:
        u |= m
    if not u.any():
        return None
    idx = np.nonzero(u)
    return tuple(slice(max(i.min() - pad, 0), i.max() + pad + 1) for i in idx)


def render_seg(ref, pred, sp, title, path):
    sl = crop(ref, pred)
    if sl is None:
        return
    r, p = ref[sl], pred[sl]
    parts = [(*mesh(r & p, sp), np.array([.72, .72, .72]), 1.0) if (r & p).any() else (None, [], None, 0),
             (*mesh(r & ~p, sp), np.array([.86, .15, .15]), 1.0) if (r & ~p).any() else (None, [], None, 0),
             (*mesh(p & ~r, sp), np.array([.15, .35, .9]), 0.55) if (p & ~r).any() else (None, [], None, 0)]
    ext = (np.zeros(3), np.array(r.shape) * sp)
    fig = plt.figure(figsize=(15, 5.6))
    for i, (name, view) in enumerate(VIEWS.items()):
        draw(fig.add_subplot(1, 3, i + 1, projection="3d"), parts, ext, view)
        fig.axes[-1].set_title(name, fontsize=9)
    fig.suptitle(title + "\ngrey: both   red: reference only (missed)   blue: prediction only (false positive)", fontsize=10)
    fig.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)


def render_density(m, err, sp, title, path, lim=0.1):
    sl = crop(m)
    if sl is None:
        return
    mm, e = m[sl], err[sl]
    sig = [1.2 / s for s in sp]
    w = gaussian_filter(mm.astype(np.float32), sig)
    loc = gaussian_filter(np.where(mm, e, 0).astype(np.float32), sig) / np.maximum(w, 1e-3)
    v, f = mesh(mm, sp)
    c = (v[f].mean(1) / sp).round().astype(int)
    c = np.clip(c, 0, np.array(mm.shape) - 1)
    val = loc[c[:, 0], c[:, 1], c[:, 2]]
    cmap = plt.get_cmap("RdBu_r")
    rgb = cmap((np.clip(val, -lim, lim) + lim) / (2 * lim))
    ext = (np.zeros(3), np.array(mm.shape) * sp)
    fig = plt.figure(figsize=(15, 5.6))
    for i, (name, view) in enumerate(VIEWS.items()):
        draw(fig.add_subplot(1, 3, i + 1, projection="3d"), [(v, f, rgb, 1.0)], ext, view)
        fig.axes[-1].set_title(name, fontsize=9)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-lim, lim))
    fig.colorbar(sm, ax=fig.axes, shrink=0.6, label="local mean predicted − true density (g/cm³)")
    fig.suptitle(title, fontsize=10)
    fig.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- volumes
def save_nii(a, affine, path):
    nib.save(nib.Nifti1Image(np.ascontiguousarray(a), affine), path)


def zyx_affine(sp):
    """NIfTI stores (x,y,z): arrays are transposed on save; voxel size from the recon grid (phantom axes, not RAS)."""
    return np.diag([sp[2], sp[1], sp[0], 1.0])


def label_map(ref, pred):
    return (ref & pred) * 1 + (ref & ~pred) * 2 + (pred & ~ref) * 3


def top_classes(pc, m, k=4):
    cc = np.bincount(pc[m], minlength=len(CLASSES))
    return {CLASSES[i]: round(float(cc[i] / cc.sum()), 3) for i in np.argsort(cc)[::-1][:k] if cc[i]}


def phantom(cohort, sid, out):
    from cohort_eval import load, subjects
    assert sid in subjects(cohort), f"{sid}: not an evaluated VAL subject of {cohort}"
    t, meta = load(cohort, sid)
    names = meta["classes"]
    s = float(meta["scale"][0])
    sp = np.array([0.6 * s if abs(s - 1) > 0.1 else 0.6, 0.6, 0.6])
    a, b = meta["valid_slices"]
    ev = np.stack([eval_mask(t, i) for i in range(a, b + 1)])
    sl = (slice(a, b + 1),) + crop(ev.any(0)[None], pad=4)[1:]
    ev = ev[:, sl[1], sl[2]]
    g = lambda x: np.asarray(x[sl])
    ct, gc, gd = g(t["ct"]), g(t["cls"]), g(t["density"]).astype(np.float32)
    P = R / "cohort_eval" / cohort / "pred" / "u5a_wide"
    pd = np.load(P / f"{sid}_density.npy", mmap_mode="r")[sl].astype(np.float32)
    pc = np.load(P / f"{sid}_cls.npy", mmap_mode="r")[sl]
    err = np.where(ev, pd - gd, 0).astype(np.float32)
    d = out / f"{cohort}_{sid}"; d.mkdir(parents=True, exist_ok=True)
    A = zyx_affine(sp)
    T = lambda x: x.transpose(2, 1, 0)
    for n, x in dict(ct=ct.astype(np.int16), truth_class=gc.astype(np.uint8), pred_class=pc.astype(np.uint8),
                     truth_density=gd, pred_density=pd, density_error=err, eval_mask=ev.astype(np.uint8)).items():
        save_nii(T(x), A, d / f"{n}.nii.gz")
    groups = {**{k: [names.index(c) for c in v] for k, v in ORGANS.items()}, **{n: [i] for i, n in enumerate(names) if i >= len(CLASSES)}}
    summ = dict(cohort=cohort, subject=sid, model="u5a_wide", voxel_mm_zyx=sp.tolist(), slices=[a, b],
                classes_truth=names, classes_pred=CLASSES, organs={})
    for o in sorted(set(SEG[cohort]) | set(DENS[cohort])):
        tm = np.isin(gc, groups[o]) & ev
        rec = dict(n_truth=int(tm.sum()), true_mean=float(gd[tm].mean()), pred_mean=float(pd[tm].mean()),
                   bias=float(err[tm].mean()), predicted_as=top_classes(pc, tm))
        if o in SEG[cohort]:
            pm = np.isin(pc, ORGAN_IDX[o]) & ev
            lm = label_map(tm, pm)
            save_nii(T(lm.astype(np.uint8)), A, d / f"failure_{o}.nii.gz")
            rec.update(dice=float(2 * (tm & pm).sum() / (tm.sum() + pm.sum())), n_pred=int(pm.sum()),
                       n_missed=int((lm == 2).sum()), n_false_pos=int((lm == 3).sum()),
                       false_pos_truth={names[i]: round(float(c), 3) for i, c in
                                        sorted(enumerate(np.bincount(gc[lm == 3], minlength=len(names)) / max((lm == 3).sum(), 1)),
                                               key=lambda x: -x[1])[:4] if c})
            render_seg(tm, pm, sp, f"{cohort} {sid} · {o} · 3D U-Net wide · Dice {rec['dice']:.3f}", d / f"seg_{o}.png")
        if o in DENS[cohort]:
            render_density(tm, err, sp, f"{cohort} {sid} · {o} (truth surface) · bias {rec['bias']:+.3f} g/cm³ · "
                           f"predicted as {rec['predicted_as']}", d / f"density_{o}.png")
        summ["organs"][o] = rec
        print(sid, o, {k: v for k, v in rec.items() if k != "predicted_as"}, flush=True)
    json.dump(summ, open(d / "summary.json", "w"), indent=1)


def real_cases():
    """Worst sternum/scapula case, worst esophagus case, and the case closest to the median on all four Dice."""
    cases = {f.stem: json.load(open(f))["dice"] for f in sorted((R / "dist/real/cases").glob("*.json"))}
    dd = {c: {k: v[k]["u5a_wide_vs_ts"] for k in ("sternum", "esophagus", "scapula", "aorta") if v.get(k) and v[k]["u5a_wide_vs_ts"] is not None}
          for c, v in cases.items()}
    full = {c: v for c, v in dd.items() if len(v) == 4}
    worst_st = min(full, key=lambda c: full[c]["sternum"] + full[c]["scapula"])
    worst_es = min((c for c in full if c != worst_st), key=lambda c: full[c]["esophagus"])
    med = {k: np.median([v[k] for v in full.values()]) for k in ("sternum", "esophagus", "scapula", "aorta")}
    typical = min((c for c in full if c not in (worst_st, worst_es)), key=lambda c: sum(abs(full[c][k] - med[k]) for k in med))
    return [("worst_sternum_scapula", worst_st), ("worst_esophagus", worst_es), ("typical", typical)]


def real(rank, out):
    from nibabel.processing import resample_from_to, resample_to_output
    from organ_dist import DUHS, REAL_PRED, REAL_TS, organ_masks, to_train, ts_names
    anon = dict(l.rstrip("\n").split("\t")[::-1] for l in open(WORK / "private/realct_id_map.tsv") if not l.startswith("anon"))
    why, series = real_cases()[rank]
    aid = anon[series]
    ct06 = resample_to_output(nib.as_closest_canonical(nib.load(DUHS / "images" / f"{series}.nii.gz")), voxel_sizes=0.6, order=1, cval=-1024)
    ctT = to_train(ct06)
    seg = {k: to_train(resample_from_to(nib.load(REAL_TS / series / f"{k}.nii.gz"), ct06, order=0)) for k in ("total", "body")}
    ct = np.asarray(ctT.dataobj, np.float32)
    lab = np.asarray(seg["total"].dataobj).astype(np.int16)
    body = np.asarray(seg["body"].dataobj) > 0
    ts = {k: m & body for k, m in organ_masks(lab, ts_names()).items()}
    preds = {m: (np.asarray(nib.load(REAL_PRED[m] / f"{series}__{m}__density.nii.gz").dataobj, np.float32),
                 np.asarray(nib.load(REAL_PRED[m] / f"{series}__{m}__class.nii.gz").dataobj).astype(np.uint8)) for m in ("u5a_wide", "u3_s11")}
    sl = crop(body, pad=2)
    A = ctT.affine.copy(); A[:3, 3] = A[:3, :3] @ np.array([s.start for s in sl]) + A[:3, 3]
    d = out / aid; d.mkdir(parents=True, exist_ok=True)
    save_nii(ct[sl].astype(np.int16), A, d / "ct.nii.gz")
    tsl = np.zeros(ct.shape, np.uint8)
    for i, k in enumerate(("sternum", "esophagus", "scapula", "aorta", "trachea", "heart"), 1):
        tsl[ts[k]] = i
    save_nii(tsl[sl], A, d / "totalseg_organs.nii.gz")  # 1 sternum 2 esophagus 3 scapula 4 aorta 5 trachea 6 heart
    for m, (pd, pc) in preds.items():
        save_nii(pc[sl], A, d / f"pred_class_{m}.nii.gz")
    save_nii(preds["u5a_wide"][0][sl], A, d / "pred_density_u5a_wide.nii.gz")
    sp = nib.affines.voxel_sizes(ctT.affine)  # affine is permuted after to_train: diagonal has zeros
    from organ_dist import TS_ORGANS
    summ = dict(case=aid, selected_as=why, reference="TotalSegmentator (agreement, not accuracy)", voxel_mm=sp.tolist(), organs={})
    for o, m in REAL_SEG:
        ref = ts[o]
        pm = np.isin(preds[m][1], ORGAN_IDX[TS_ORGANS[o][1]]) & body
        lm = label_map(ref, pm)
        if m == "u5a_wide":
            save_nii(lm[sl].astype(np.uint8), A, d / f"failure_{o}.nii.gz")
        dsc = float(2 * (ref & pm).sum() / max(ref.sum() + pm.sum(), 1))
        missed_as = top_classes(preds[m][1], ref & ~pm)
        fp_ts = np.bincount(lab[pm & ~ref], minlength=lab.max() + 1)
        nm = ts_names()
        rec = dict(model=m, dice_vs_ts=dsc, n_ts=int(ref.sum()), n_pred=int(pm.sum()), n_missed=int((lm == 2).sum()),
                   n_false_pos=int((lm == 3).sum()), missed_predicted_as=missed_as,
                   false_pos_ts_label={nm.get(int(i), "none") if i else "background": round(float(fp_ts[i] / fp_ts.sum()), 3)
                                       for i in np.argsort(fp_ts)[::-1][:4] if fp_ts.sum() and fp_ts[i]},
                   pred_density_median_in_ts=float(np.median(preds[m][0][ref])) if ref.any() else None)
        summ["organs"][f"{o}__{m}"] = rec
        render_seg(ref, pm, sp, f"{aid} ({why}) · {o} · {m} vs TotalSegmentator · Dice {dsc:.2f}", d / f"seg_{o}_{m}.png")
        print(aid, o, m, rec, flush=True)
    json.dump(summ, open(d / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "phantom":
        phantom(sys.argv[2], sys.argv[3], Path(sys.argv[4]))
    elif mode == "real":
        real(int(sys.argv[2]), Path(sys.argv[3]))
    elif mode == "test":  # label map + mesh sanity on a synthetic sphere
        z, y, x = np.mgrid[:40, :40, :40]
        ball = (z - 20) ** 2 + (y - 20) ** 2 + (x - 20) ** 2 < 100
        shifted = np.roll(ball, 3, 2)
        lm = label_map(ball, shifted)
        assert (lm == 1).sum() == (ball & shifted).sum() and (lm == 2).sum() == (ball & ~shifted).sum() and (lm == 3).sum() == (shifted & ~ball).sum()
        v, f = mesh(ball, np.array([1.2, .6, .6]))
        r = np.linalg.norm(v / [1.2, .6, .6] - 20, axis=1)
        assert abs(np.median(r) - 10) < 0.7, np.median(r)
        render_seg(ball, shifted, np.array([1.2, .6, .6]), "test", Path(sys.argv[2]) / "test_seg.png")
        print("ok")
