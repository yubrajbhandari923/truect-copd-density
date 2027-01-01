"""Subject-level sufficient statistics for E07 (reference vs learned), E09 (reference-informed estimation), E11.3.

Region: truect.data.eval_mask minus the body-surface shell (class 'air' whose organ ID is not an airway ID), as E05
phase 2. Classes: common.CLASSES_EXT (30). Erosion: per class, Euclidean distance to the class boundary >= 3 mm
(physical spacing; liver cohort slices 0.6*s_z mm) -> 'interior'. HUs = CT smoothed with a 3D Gaussian, sigma 1 voxel.

  python subj.py truth <out> <workers> [cohort,cohort]
      every TRAIN and VAL subject of the three cohorts -> <out>/truth/<cohort>__<sid>.npz:
      per class x erosion (0, 3 mm): n, s_rho, ss_rho, s_hu, ss_hu, s_hus, med_hu, med_hus; and up to 4000 random
      voxels per class (interior and whole) of (hus, rho) for HU->density fits (used from TRAIN only).
  python subj.py pred <out> <model> <workers> <consts.json>
      VAL subjects with predictions in results/e11/pred/<model>/<cohort>/<sid>_{density,cls}.npy ->
      <out>/pred/<model>/<cohort>__<sid>.npz: per true class x erosion: s_pred and voxel sum |est - rho| for every
      estimator R0..R7 (consts.json: per-cohort constant tables, fitted on TRAIN only by fit.py); 30x30 confusion;
      per predicted class: n, s_pred, s_rho (organ means on the predicted mask).
  python subj.py within <out> <workers> <model,model,...>
      VAL subjects -> <out>/within/<cohort>__<sid>.npz: within-subject sums (pred, HU, truth) per class x erosion
  python subj.py test
"""
import json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from truect.data import WORK, eval_mask  # noqa: E402
from common import CLASSES_EXT, COHORTS, load, subjects  # noqa: E402

K = len(CLASSES_EXT)
AIR = 0
EROS = (0.0, 3.0)
NSAMP = 4000
PRED = WORK / "results/e11/pred"
METHODS = ["R0", "R1", "R2", "R3", "R4", "R5", "R6", "R6o", "R7", "R8c", "R8"]


def spacing(meta):
    return np.array([0.6 * float(meta.get("scale", [1, 1, 1])[0]), 0.6, 0.6])


def airway_ids(t, a, b):
    """Organ IDs whose pure eval voxels are mostly class 'air' (internal airways)."""
    cnt = np.zeros((256, K), np.int64)
    for i in range(a, b + 1, 2):
        ev = eval_mask(t, i) & (np.asarray(t["purity"][i]) == 255)
        np.add.at(cnt, (np.asarray(t["organ_pt"][i])[ev], np.asarray(t["cls"][i])[ev]), 1)
    return np.flatnonzero((cnt.sum(1) > 0) & (cnt.argmax(1) == AIR))


def region(t, meta):
    a, b = meta.get("valid_slices", [0, t["valid"].shape[0] - 1])
    ids = airway_ids(t, a, b)
    m = np.zeros(t["valid"].shape, bool)
    for i in range(a, b + 1):
        e = eval_mask(t, i)
        if e.any():
            c = np.asarray(t["cls"][i])
            m[i] = e & ~((c == AIR) & ~np.isin(np.asarray(t["organ_pt"][i]), ids))
    return m, (a, b)


def interior(cls, m, sp, mm):
    """Bool volume: region voxels >= mm from their own class boundary (EDT per class inside its bounding box)."""
    out = np.zeros(cls.shape, bool)
    for k in np.unique(cls[m]):
        mk = m & (cls == k)
        sl = ndi.find_objects(mk.astype(np.uint8))[0]
        sl = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in sl)
        out[sl] |= ndi.distance_transform_edt(mk[sl], sampling=sp) >= mm
    return out


def prepare(cohort, sid):
    """Region-ordered flat arrays: tc (true class), ct, hus, rho, inner (>= 3 mm interior)."""
    t, meta = load(cohort, sid)
    m, (a, b) = region(t, meta)
    z = slice(a, b + 1)
    m = m[z]
    cls = np.asarray(t["cls"][z])
    inner = interior(cls, m, spacing(meta), EROS[1])[m]
    tc = cls[m].astype(np.int64); del cls
    ct = np.asarray(t["ct"][z], np.float32)
    hus = ndi.gaussian_filter(ct, 1.0, mode="nearest")[m]
    return dict(meta=meta, z=z, m=m, tc=tc, ct=ct[m], hus=hus, rho=np.asarray(t["density"][z], np.float32)[m], inner=inner)


def masks(P, e):
    """[(class, flat mask)] for erosion index e."""
    return [(int(k), (P["tc"] == k) & (P["inner"] if e else True)) for k in np.unique(P["tc"])]


def truth_one(args):
    out, cohort, sid = args
    f = out / "truth" / f"{cohort}__{sid}.npz"
    if f.exists():
        return f.name, "cached"
    P = prepare(cohort, sid)
    st = {k: np.full((K, len(EROS)), np.nan) for k in ("n", "s_rho", "ss_rho", "s_hu", "ss_hu", "s_hus", "med_hu", "med_hus", "med_rho")}
    rng = np.random.default_rng([COHORTS.index(cohort), int("".join(c for c in sid if c.isdigit()))])
    samp = {}
    for e in range(len(EROS)):
        for k, mk in masks(P, e):
            r, h, hs = P["rho"][mk].astype(np.float64), P["ct"][mk].astype(np.float64), P["hus"][mk].astype(np.float64)
            st["n"][k, e] = r.size
            if r.size == 0:
                continue
            st["s_rho"][k, e], st["ss_rho"][k, e] = r.sum(), (r * r).sum()
            st["s_hu"][k, e], st["ss_hu"][k, e], st["s_hus"][k, e] = h.sum(), (h * h).sum(), hs.sum()
            st["med_hu"][k, e], st["med_hus"][k, e], st["med_rho"][k, e] = np.median(h), np.median(hs), np.median(r)
            j = rng.choice(r.size, min(NSAMP, r.size), replace=False)
            samp[f"samp_{e}_{k}"] = np.stack([hs[j], r[j]]).astype(np.float32)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(f)[:-4] + ".tmp.npz", **st, **samp, spacing=spacing(P["meta"]), n_region=int(P["m"].sum()))
    Path(str(f)[:-4] + ".tmp.npz").rename(f)
    return f.name, int(P["m"].sum())


def estimates(P, pd, pc, C, cohort):
    """Flat voxel estimates of every method (region order)."""
    tc, hus = P["tc"], P["hus"].astype(np.float64)
    cc = C["cohorts"][cohort]
    icru = np.array(C["icru"], float)
    # fallbacks so that a few voxels of a class without parameters do not void a whole organ (documented in fit.py):
    # train mean -> pooled train mean of all cohorts -> reference -> 1.0; R2 with no reference uses the train mean;
    # R6 / R8 without a fit use the train mean (no HU dependence, no shrinkage term).
    tmean = np.array(cc["train_mean"], float)
    tmean = np.where(np.isfinite(tmean), tmean, np.array(C["pooled_mean"], float))
    tmean = np.where(np.isfinite(tmean), tmean, np.where(np.isfinite(icru), icru, 1.0))
    a6, b6 = np.array(cc["r6_a"], float), np.array(cc["r6_b"], float)
    ok6 = np.isfinite(a6) & np.isfinite(b6)
    a6, b6 = np.where(ok6, a6, tmean), np.where(ok6, b6, 0.0)
    icru_p = np.where(np.isfinite(icru), icru, tmean)
    lut = C["r4_lut"]
    r4 = np.interp(np.clip(hus, lut["lo"], lut["hi"]), lut["centers"], lut["density"])
    r5 = np.interp(hus, C["r5"]["hu"], C["r5"]["rho"])
    # E09 (experiments/e07/fit.py): organ mean HU on the predicted mask -> classical calibration (HU = c + d rho,
    # inverted) -> empirical-Bayes shrinkage toward the TRAIN mean (lambda = tau2 / (tau2 + sigma2)); R8 adds the
    # within-organ HU residual with the TRAIN within-subject slope bw.
    nk = np.bincount(pc, minlength=K)
    hm = np.bincount(pc, hus, minlength=K) / np.maximum(nk, 1)
    c9, d9, lam, bw = (np.array(cc[k], float) for k in ("eb_c", "eb_d", "eb_lambda", "eb_bw"))
    ok9 = np.isfinite(c9) & np.isfinite(d9) & np.isfinite(lam) & (np.abs(np.nan_to_num(d9)) > 0)
    c9, d9, lam = np.where(ok9, c9, 0.0), np.where(ok9, d9, 1.0), np.where(ok9, lam, 0.0)
    bw = np.where(np.isfinite(bw), bw, 0.0)
    eb = tmean + lam * ((hm - c9) / d9 - tmean)
    return dict(R0=icru[tc], R1=tmean[tc], R2=icru_p[pc], R3=tmean[pc], R4=r4, R5=r5,
                R6=a6[pc] + b6[pc] * hus, R6o=a6[tc] + b6[tc] * hus, R7=pd.astype(np.float64),
                R8c=eb[pc], R8=eb[pc] + bw[pc] * (hus - hm[pc]))


def pred_one(args):
    out, model, cohort, sid, C = args
    f = out / "pred" / model / f"{cohort}__{sid}.npz"
    if f.exists():
        return f.name, "cached"
    P = prepare(cohort, sid)
    pd = np.load(PRED / model / cohort / f"{sid}_density.npy", mmap_mode="r")[P["z"]][P["m"]].astype(np.float32)
    pc = np.load(PRED / model / cohort / f"{sid}_cls.npy", mmap_mode="r")[P["z"]][P["m"]].astype(np.int64)
    assert np.isfinite(pd).all() and pc.max() < K, (model, sid, "bad prediction")
    est = estimates(P, pd, pc, C, cohort)
    rho, tc = P["rho"].astype(np.float64), P["tc"]
    res = dict(conf=np.bincount(tc * K + pc, minlength=K * K).reshape(K, K),
               pc_n=np.bincount(pc, minlength=K).astype(float),
               pc_s_pred=np.bincount(pc, est["R7"], minlength=K), pc_s_rho=np.bincount(pc, rho, minlength=K),
               pc_n_in=np.bincount(pc[P["inner"]], minlength=K).astype(float),
               pc_s_pred_in=np.bincount(pc[P["inner"]], est["R7"][P["inner"]], minlength=K),
               pc_s_rho_in=np.bincount(pc[P["inner"]], rho[P["inner"]], minlength=K),
               pc_s_hus=np.bincount(pc, P["hus"].astype(np.float64), minlength=K),
               pc_s_hus_in=np.bincount(pc[P["inner"]], P["hus"][P["inner"]].astype(np.float64), minlength=K))
    res["se_R7"], res["n"] = np.full((K, len(EROS)), np.nan), np.zeros((K, len(EROS)))
    for meth in METHODS:
        res[f"ae_{meth}"] = np.full((K, len(EROS)), np.nan)
        res[f"s_{meth}"] = np.full((K, len(EROS)), np.nan)
    for e in range(len(EROS)):
        for k, mk in masks(P, e):
            for meth, v in est.items():
                res[f"ae_{meth}"][k, e] = np.abs(v[mk] - rho[mk]).sum()  # nan if the method has no value for k
                res[f"s_{meth}"][k, e] = v[mk].sum()
            res["se_R7"][k, e] = ((est["R7"][mk] - rho[mk]) ** 2).sum()
            res["n"][k, e] = mk.sum()
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(f)[:-4] + ".tmp.npz", **res)
    Path(str(f)[:-4] + ".tmp.npz").rename(f)
    return f.name, "ok"


def within_one(args):
    """Within-subject sums per true class x erosion for several models at once (one prepare() per subject): pred p,
    smoothed HU h, truth rho -> n, s_p, ss_p, s_pr, s_h, ss_h, s_hr, s_r, ss_r. Gives within-subject SD, correlation and
    slope of local heterogeneity (voxel deviations from the subject's own class mean) for the model and for HU."""
    out, models, cohort, sid = args
    f = out / "within" / f"{cohort}__{sid}.npz"
    if f.exists():
        return f.name, "cached"
    P = prepare(cohort, sid)
    rho, h = P["rho"].astype(np.float64), P["hus"].astype(np.float64)
    res = {}
    for e in range(len(EROS)):
        for k, mk in masks(P, e):
            for key, v in (("n", mk.sum()), ("s_r", rho[mk].sum()), ("ss_r", (rho[mk] ** 2).sum()), ("s_h", h[mk].sum()),
                           ("ss_h", (h[mk] ** 2).sum()), ("s_hr", (h[mk] * rho[mk]).sum())):
                res.setdefault(key, np.full((K, len(EROS)), np.nan))[k, e] = v
    for model in models:
        src = PRED / model / cohort / f"{sid}_density.npy"
        if not src.exists():
            continue
        p = np.load(src, mmap_mode="r")[P["z"]][P["m"]].astype(np.float64)
        for key in ("s_p", "ss_p", "s_pr"):
            res[f"{model}|{key}"] = np.full((K, len(EROS)), np.nan)
        for e in range(len(EROS)):
            for k, mk in masks(P, e):
                res[f"{model}|s_p"][k, e], res[f"{model}|ss_p"][k, e] = p[mk].sum(), (p[mk] ** 2).sum()
                res[f"{model}|s_pr"][k, e] = (p[mk] * rho[mk]).sum()
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(f)[:-4] + ".tmp.npz", **res)
    Path(str(f)[:-4] + ".tmp.npz").rename(f)
    return f.name, "ok"


def run(fn, jobs, workers):
    with Pool(workers) as p:
        for r in p.imap_unordered(fn, jobs):
            print(*r, flush=True)


def _test():
    cls = np.zeros((20, 20, 20), np.uint8); cls[5:15, 5:15, 5:15] = 1
    m = np.ones_like(cls, bool)
    inn = interior(cls, m, np.array([0.6, 0.6, 0.6]), 3.0)
    # 10-voxel cube (6 mm): only voxels whose EDT to the background is >= 5 voxels (3 mm) remain, i.e. the centre
    assert inn[10, 10, 10] and not inn[6, 10, 10] and inn[2, 2, 2]  # [2,2,2]: 5.2 voxels from the cube (class 0)
    assert len(METHODS) == 11 and K == 30
    print("subj test ok")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "test":
        _test(); sys.exit()
    out = Path(sys.argv[2])
    if cmd == "truth":
        cs = sys.argv[4].split(",") if len(sys.argv) > 4 else COHORTS
        run(truth_one, [(out, c, s) for c in cs for p in ("train", "val") for s in subjects(c, p)], int(sys.argv[3]))
    elif cmd == "pred":
        model, C = sys.argv[3], json.load(open(sys.argv[5]))
        jobs = [(out, model, c, s, C) for c in COHORTS for s in subjects(c, "val")
                if (PRED / model / c / f"{s}_cls.npy").exists()]
        run(pred_one, jobs, int(sys.argv[4]))
    elif cmd == "within":
        models = sys.argv[4].split(",")
        run(within_one, [(out, models, c, s) for c in COHORTS for s in subjects(c, "val")], int(sys.argv[3]))
