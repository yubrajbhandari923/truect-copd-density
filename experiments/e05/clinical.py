"""E05 clinical CT (2026-12-17): what transfers from synthetic COPD to clinical chest CT, what fails, and why.

No model is run: the saved u5a_wide predictions on the 54 DUHS scans and the saved TotalSegmentator (TS) outputs are reused.
TS is an anatomical comparator, not density ground truth.

usage (cluster, envs/totalseg python; DUHS and TS read-only):
  python clinical.py stats <out_dir> <rank> <world>   per scan, inside the thorax slab: agreement decomposition (TP/FN/FP),
                                                      predicted-class histogram inside each TS structure, TS labels of the
                                                      false positives, HU and predicted density in the eroded TS core,
                                                      scan covariates. Files are named by anonymous ID only.
  python clinical.py copd <out_dir>                   COPD reference (TS organs on synthetic CT): per-subject truth density,
                                                      HU and (validation) prediction means + pooled histograms
  python clinical.py case <anon_id> <private_dir>     private images of one clinical case (never committed / published)
  python clinical.py test

"Thorax slab" (identical to realct_thorax.py, which produced the report's thorax Dice): the axial slices from the most
superior to the most inferior slice that contains any TS lung voxel (TS labels lung_*, inside the TS body mask),
full in-plane extent; prediction and reference are both cut to it.
"""
import json, sys
from pathlib import Path

import numpy as np

STRUCT = ["lungs", "trachea", "aorta", "heart", "esophagus", "sternum", "scapula", "spine", "ribs", "autochthon", "liver"]
D_EDGES = np.linspace(0, 2.5, 501)
H_EDGES = np.linspace(-1100, 2000, 621)


def thorax_slab(lung):
    zs = np.nonzero(lung.any((1, 2)))[0]
    t = np.zeros(lung.shape, bool)
    if len(zs):
        t[zs.min():zs.max() + 1] = True
    return t, zs


def anon_map():
    from truect.data import WORK
    return dict(l.rstrip("\n").split("\t")[:2] for l in open(WORK / "private/realct_id_map.tsv") if not l.startswith("anon"))


def load(series):
    import nibabel as nib
    from nibabel.processing import resample_from_to, resample_to_output
    from organ_dist import DUHS, REAL_PRED, REAL_TS, to_train
    src = nib.load(DUHS / "images" / f"{series}.nii.gz")
    ct06 = resample_to_output(nib.as_closest_canonical(src), voxel_sizes=0.6, order=1, cval=-1024)
    ctT = to_train(ct06)
    seg = {k: np.asarray(to_train(resample_from_to(nib.load(REAL_TS / series / f"{k}.nii.gz"), ct06, order=0)).dataobj) for k in ("total", "body")}
    P = REAL_PRED["u5a_wide"]
    pd = np.asarray(nib.load(P / f"{series}__u5a_wide__density.nii.gz").dataobj, np.float32)
    pc = np.asarray(nib.load(P / f"{series}__u5a_wide__class.nii.gz").dataobj).astype(np.uint8)
    ct = np.asarray(ctT.dataobj, np.float32)
    assert pd.shape == ct.shape == seg["total"].shape, series
    return dict(ct=ct, lab=seg["total"].astype(np.int16), body=seg["body"] > 0, pd=pd, pc=pc,
                sp=tuple(float(s) for s in nib.affines.voxel_sizes(ctT.affine)), src_zooms=[float(z) for z in src.header.get_zooms()[:3]])


def stats_case(series, aid, out):
    from organ_dist import DICE_ORGANS, TS_ORGANS, erode, organ_masks, ts_names
    from organs import ORGAN_IDX
    from truect.data import CLASSES
    d = load(series)
    nm = ts_names()
    body, lab, pc = d["body"], d["lab"], d["pc"]
    masks = {k: m & body for k, m in organ_masks(lab, nm).items()}
    thorax, zs = thorax_slab(masks["lungs"])
    res = dict(case=aid, src_voxel_mm=d["src_zooms"], n_slices=int(body.shape[0]), thorax_slices=int(len(np.arange(zs.min(), zs.max() + 1))) if len(zs) else 0,
               frac_body_outside_thorax=float((body & ~thorax).sum() / body.sum()), structures={})
    H = {}
    for k in STRUCT:
        m = masks[k] & thorax
        if not m.any():
            continue
        r = dict(n=int(m.sum()), pred_classes=np.bincount(pc[m], minlength=len(CLASSES)).tolist())
        core = erode(m)
        if core.any():
            hu, rho = d["ct"][core], d["pd"][core]
            r.update(n_core=int(core.sum()), hu_mean=float(hu.mean()), hu_median=float(np.median(hu)), hu_p95=float(np.percentile(hu, 95)),
                     rho_mean=float(rho.mean()), rho_sd=float(rho.std()))
            H[f"{k}|hu"] = np.histogram(np.clip(hu, H_EDGES[0], H_EDGES[-1] - 1e-6), H_EDGES)[0]
            H[f"{k}|rho"] = np.histogram(np.clip(rho, D_EDGES[0], D_EDGES[-1] - 1e-6), D_EDGES)[0]
        if k in DICE_ORGANS:
            p = np.isin(pc, ORGAN_IDX[TS_ORGANS[k][1]]) & body & thorax
            fp = p & ~m
            r.update(tp=int((p & m).sum()), fn=int((m & ~p).sum()), fp=int(fp.sum()))
            fl = np.bincount(lab[fp], minlength=max(nm) + 1)
            r["fp_ts_labels"] = {("unlabelled" if i == 0 else nm.get(int(i), str(i))): int(fl[i]) for i in np.argsort(fl)[::-1][:6] if fl[i]}
        res["structures"][k] = r
    res["laa950_thorax"] = float((d["ct"][masks["lungs"] & thorax] < -950).mean())
    json.dump(res, open(out / f"{aid}.json", "w"), indent=1)
    np.savez_compressed(out / f"{aid}_hist.npz", **H)
    print("stats", aid, {k: round(2 * v["tp"] / max(2 * v["tp"] + v["fn"] + v["fp"], 1), 3) for k, v in res["structures"].items() if "tp" in v}, flush=True)


def stats(out, rank, world):
    from truect.data import WORK
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    amap = {s: a for a, s in anon_map().items()}
    series = sorted(p.stem for p in (WORK / "results/e05/dist/real/cases").glob("*.json"))
    for s in series[int(rank)::int(world)]:
        aid = amap[s]
        if not (out / f"{aid}.json").exists():
            stats_case(s, aid, out)


def copd(out):
    """COPD reference from organ_dist.py (TS applied to the synthetic CT, 2-voxel-eroded cores): per subject means."""
    from truect.data import WORK
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    src = WORK / "results/e05/dist/copd"
    rows, pooled = [], {}
    for f in sorted((src / "cases").glob("*.json")):
        sid = f.stem
        split = json.load(open(f))["split"]
        z = np.load(src / "hist" / f"{sid}.npz")
        for k in STRUCT:
            for q in ("gt", "hu", "u5a_wide"):
                if f"{k}|{q}|n" not in z.files or z[f"{k}|{q}|n"] == 0:
                    continue
                rows.append(dict(subject=sid, split=split, structure=k, quantity=q, mean=float(z[f"{k}|{q}|s"] / z[f"{k}|{q}|n"]), n=int(z[f"{k}|{q}|n"])))
                key = f"{k}|{q}|{split}"
                pooled[key] = pooled.get(key, 0) + z[f"{k}|{q}|h"]
    json.dump(rows, open(out / "copd_ts_organs.json", "w"), indent=1)
    np.savez_compressed(out / "copd_pooled_hist.npz", **pooled)
    print("copd", len(rows), "rows", len({r["subject"] for r in rows}), "subjects", flush=True)


# ------------------------------------------------------------------ private case images
DIS = {"agree": (0.55, 0.55, 0.55), "missed": (0.86, 0.15, 0.15), "extra": (0.15, 0.35, 0.90)}
DIS_ORG = ["lungs", "aorta", "sternum", "scapula", "esophagus"]
TS_MAT = [  # TS label predicate -> COPD material id (pres_figs.MAT); heart -> soft tissue as in the phantom
    (lambda n: n.startswith("lung_"), 5), (lambda n: n == "trachea", 1),
    (lambda n: n in ("aorta", "pulmonary_vein", "pulmonary_artery", "superior_vena_cava", "inferior_vena_cava", "brachiocephalic_trunk")
     or n.startswith(("brachiocephalic_vein", "subclavian_artery", "common_carotid_artery")), 9),
    (lambda n: n.startswith("vertebrae_"), 7), (lambda n: n == "sternum", 3),
    (lambda n: n.startswith(("rib_", "scapula_", "clavicula_", "humerus_")), 6)]


def ts_material(lab, body, nm):
    lut = np.full(max(nm) + 1, 4, np.uint8); lut[0] = 0  # every other TS label = soft tissue; 0 = not labelled
    for i, n in nm.items():
        for f, m in TS_MAT:
            if f(n):
                lut[i] = m
                break
    out = lut[lab]
    return np.where(body, np.where(out == 0, 11, out), 0)  # 11 = inside body, not labelled by TS


def case(aid, pdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import ndimage as ndi
    from cvit_assets import (CO_TRIM, body_crop, density_with_colorbar, legend_3d, render_mesh, rgba_ct, rgba_dens, rgba_mat, save_rgba)
    from failure3d import draw, mesh
    from organ_dist import TS_ORGANS, organ_masks, ts_names
    from organs import ORGAN_IDX
    from pres_data import GROUPS, group_vols, meshes
    from pres_figs import ext_of, MAT
    from truect.data import CLASSES
    from cvit_assets import TS_GROUPS
    out = Path(pdir) / aid
    assert "private" in out.parts, "clinical images stay under $W/private"
    out.mkdir(parents=True, exist_ok=True)
    d = load(anon_map()[aid])
    nm = ts_names()
    body, lab, pc, ct = d["body"], d["lab"], d["pc"], d["ct"]
    masks = {k: m & body for k, m in organ_masks(lab, nm).items()}
    thorax, zs = thorax_slab(masks["lungs"])
    pred = {k: np.isin(pc, ORGAN_IDX[TS_ORGANS[k][1]]) & body for k in DIS_ORG}
    # axial slice: inside the slab, most of the five structures present, then largest lung area
    pres = np.stack([masks[k].sum((1, 2)) > 30 for k in DIS_ORG]).sum(0) * thorax.any((1, 2))
    z = int(np.lexsort((masks["lungs"].sum((1, 2)), pres))[-1])
    ya = np.nonzero((masks["aorta"] & thorax).any((0, 2)))[0]
    y = int(np.median(np.nonzero(masks["aorta"] & thorax)[1])) if len(ya) else ct.shape[1] // 2
    tsm = ts_material(lab, body, nm)
    mat_col = {m: c for m, _, c in MAT}
    def ts_rgba(a, msk):
        x = np.zeros(a.shape + (4,))
        for v in np.unique(a):
            if v:
                x[a == v] = matplotlib.colors.to_rgba("#ececec" if v == 11 else mat_col[int(v)])
        x[..., 3] = msk
        return x
    views = {"axial": (np.s_[z], 1.0), "coronal": (np.s_[:, y], d["sp"][0] / d["sp"][1])}
    for v, (s, asp) in views.items():
        b = ndi.binary_fill_holes(body[s])
        sl = body_crop(b, trim=CO_TRIM if v == "coronal" else 0); M = b[sl].astype(float)
        save_rgba(rgba_ct(ct[s][sl], M), out / f"{v}_ct", asp)
        save_rgba(rgba_mat(pc[s][sl], CLASSES, M), out / f"{v}_material_pred", asp, nearest=True)
        save_rgba(ts_rgba(tsm[s][sl], M), out / f"{v}_totalseg_material", asp, nearest=True)
        save_rgba(rgba_dens(d["pd"][s][sl], M), out / f"{v}_density_pred_bare", asp)
        density_with_colorbar(d["pd"][s], b, asp, out / f"{v}_density_pred", trim=CO_TRIM if v == "coronal" else 0)
        # 2D disagreement overlay on a lightened CT: grey agreement, red missed, blue extra (all five structures at once)
        base = rgba_ct(ct[s][sl], M); base[..., :3] = 0.55 + 0.45 * base[..., :3]
        for k in DIS_ORG:
            r, p = (masks[k] & thorax)[s][sl], (pred[k] & thorax)[s][sl]
            for key, mm in (("agree", r & p), ("missed", r & ~p), ("extra", p & ~r)):
                base[mm, :3] = DIS[key]
        save_rgba(base, out / f"{v}_disagreement_all", asp, nearest=True)
        for k in DIS_ORG:
            base = rgba_ct(ct[s][sl], M); base[..., :3] = 0.55 + 0.45 * base[..., :3]
            r, p = (masks[k] & thorax)[s][sl], (pred[k] & thorax)[s][sl]
            for key, mm in (("agree", r & p), ("missed", r & ~p), ("extra", p & ~r)):
                base[mm, :3] = DIS[key]
            save_rgba(base, out / f"{v}_disagreement_{k}", asp, nearest=True)
    # 3D disagreement per structure (anterior view, transparent background), inside the thorax slab
    sp = np.array(d["sp"])
    for k in DIS_ORG:
        r, p = masks[k] & thorax, pred[k] & thorax
        u = r | p
        if not u.any():
            continue
        idx = np.nonzero(u); sl = tuple(slice(max(i.min() - 4, 0), i.max() + 5) for i in idx)
        r, p = r[sl], p[sl]
        f2 = lambda a: a[: a.shape[0] // 2 * 2, : a.shape[1] // 2 * 2, : a.shape[2] // 2 * 2].reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2, a.shape[2] // 2, 2).any((1, 3, 5))
        r2, p2 = f2(r), f2(p)
        parts = []
        for key, mm, a in (("agree", r2 & p2, 1.0), ("missed", r2 & ~p2, 1.0), ("extra", p2 & ~r2, 0.6)):
            if mm.sum() > 20:
                parts.append((*mesh(mm, tuple(sp * 2)), np.array(DIS[key]), a))
        fig = plt.figure(figsize=(6, 6)); ax = fig.add_subplot(1, 1, 1, projection="3d")
        draw(ax, parts, (np.zeros(3), np.array(r2.shape) * sp * 2), (5, -90)); fig.subplots_adjust(0, 0, 1, 1)
        for tr, suf in ((True, "_transparent.png"), (False, ".png")):
            fig.savefig(out / f"disagreement3d_{k}{suf}", dpi=300, transparent=tr, **({} if tr else {"facecolor": "white"}))
        plt.close(fig)
    # 3D anatomy: TS vs prediction (same groups, camera and scale)
    vols_ts = {g: np.isin(lab, [i for i, n in nm.items() if f(n)]) & body for g, f in TS_GROUPS.items()}
    inner = ndi.binary_erosion(ndi.binary_fill_holes(body), iterations=6)
    vols_pr = {g: v & body for g, v in group_vols(pc, CLASSES, inner, GROUPS).items()}
    mt, mp = meshes(vols_ts, d["sp"]), meshes(vols_pr, d["sp"])
    np.savez_compressed(out / "mesh_ts.npz", sp=np.array(d["sp"]), **mt)
    np.savez_compressed(out / "mesh_pred.npz", sp=np.array(d["sp"]), **mp)
    zt, zp = np.load(out / "mesh_ts.npz"), np.load(out / "mesh_pred.npz")
    ext = ext_of(zt, zp)
    render_mesh(zt, ext, out / "totalseg3d")
    render_mesh(zp, ext, out / "structures3d_pred")
    legend_3d(["lungs", "airways", "blood", "bones"], out / "legend_3d")
    json.dump(dict(case=aid, axial_slice=z, coronal_row=y, thorax_slices=[int(zs.min()), int(zs.max())]), open(out / "slices.json", "w"))
    print("case", aid, "z", z, "y", y, sorted(p.name for p in out.glob("*.png") if "transparent" not in p.name), flush=True)


def selftest():
    lung = np.zeros((10, 4, 4), bool); lung[3, 1, 1] = lung[6, 2, 2] = True
    t, zs = thorax_slab(lung)
    assert t[3:7].all() and not t[:3].any() and not t[7:].any() and list(zs) == [3, 6]
    nm = {1: "lung_upper_lobe_left", 2: "aorta", 3: "liver", 4: "vertebrae_T5", 5: "sternum", 6: "rib_left_3", 7: "trachea"}
    lab = np.array([[0, 1, 2, 3, 4, 5, 6, 7]]); body = np.array([[True] * 7 + [True]]); body[0, 0] = True
    assert ts_material(lab, body, nm).tolist() == [[11, 5, 9, 4, 7, 3, 6, 1]]
    print("selftest ok")


if __name__ == "__main__":
    c = sys.argv[1]
    {"stats": lambda: stats(*sys.argv[2:5]), "copd": lambda: copd(sys.argv[2]), "case": lambda: case(sys.argv[2], sys.argv[3]),
     "test": selftest}[c]()
