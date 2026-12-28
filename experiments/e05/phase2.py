"""Phase II (2026-12-27): what the wide 3D U-Net (u5a_wide) recovers, on existing predictions only. No training, no test.

Per VAL subject of COPD, LungLesions, LiverLesions (same evaluation region as cohort_eval, body-surface shell excluded):
  organ  per organ x erosion distance (mm, Euclidean, physical spacing): sums for MAE/RMSE/bias/correlation and density
         histograms (truth, U-Net) for every method: U-Net, B3 (E01 frozen intensity map), B0 = max(1+HU/1000, 0.0012),
         'label' = COPD-TRAIN class-mean density of the U-Net's predicted class. Organ Dice (no erosion).
  bands  texture organs, interior voxels: agreement of band-pass (difference-of-Gaussian) mean-centred fields and the
         autocorrelation of the centred field, per spatial scale.
  lesion connected components of GT lesions (lung / liver lesions): lesion and host-ring means, truth vs estimates.
  joint  truth x U-Net 2D histogram inside the lungs (regression toward the mean).
COPD only, 'native': the 0.25 mm phantom on every 8th CT slice. Native density statistics per organ, and errors of a
  perfect CT-grid estimate (the target) and of the U-Net against the native phantom (resolution floor vs model error).

usage (PYTHONPATH=$D:$D/experiments/e05; $W/.venv python):
  python phase2.py run <out> [workers]        all cohorts, one npz per subject in <out>/<cohort>/
  python phase2.py native <out> [workers]     COPD VAL native-resolution audit, <out>/native/<sid>.npz
  python phase2.py test
"""
import json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from truect.data import CLASSES, WORK, eval_mask
from organs import ORGANS
from hetero import spatial, bbox
from cohort_eval import AIR, class_density, load, subjects, truth_lut

PRED = WORK / "results/e05/cohort_eval_noshell"
COHORTS = ["copd", "lunglesions", "liverlesions"]
ERODE_MM = [0.0, 0.6, 1.2, 1.8, 3.0]
H_BIN, H_MAX = 0.0005, 2.4                            # g/cm^3 histograms
NB = int(round(H_MAX / H_BIN))
FIELDS = ["unet", "b3", "b0", "label"]
TEX = ["lung_parenchyma", "spine_trabecular", "ribs_trabecular"]
BANDS = [0, 1, 2, 4, 8]                               # in-plane voxels (0.6 mm); band k = [BANDS[k], BANDS[k+1]]
LAGS = [1, 2, 4, 8]
J_BIN, J_N = 0.01, 120                                # lungs joint histogram 0..1.2
EXTRA = ["lung_lesion", "liver", "liver_lesion", "pancreas", "stomach", "spleen", "gall_bladder", "kidney",
         "small_intestine", "bronchi_wall", "cartilage"]
LESION_HOST = {"lung_lesion": ["lung_parenchyma", "emphysema", "lung"], "liver_lesion": ["liver"]}


def organ_defs(names):
    o = {**ORGANS, **{c: [c] for c in TEX}}
    o.update({c: [c] for c in EXTRA if c in names})
    return {k: [names.index(c) for c in v if c in names] for k, v in o.items()}


def hist(x):
    return np.bincount(np.clip((x / H_BIN).astype(np.int64), 0, NB - 1), minlength=NB).astype(np.int32)


def sums(t, p):
    t = t.astype(np.float64); p = p.astype(np.float64); e = p - t
    return np.array([t.size, t.sum(), (t * t).sum(), p.sum(), (p * p).sum(), (t * p).sum(), np.abs(e).sum(), (e * e).sum()])


def erosion_masks(m, sp):
    """{d: voxels of m farther than d mm (centre to nearest outside-voxel centre) from the outside}; d=0 is m."""
    bb = bbox(m, 1)
    dist = ndi.distance_transform_edt(m[bb], sampling=sp)
    out = {}
    for d in ERODE_MM:
        k = np.zeros_like(m)
        k[bb] = dist > d + 1e-3
        out[d] = k
    return out


def acf(f, m, lag):
    """Autocorrelation of a mean-centred field at an in-plane lag (both axes pooled), pairs inside m only."""
    c = np.where(m, f - f[m].mean(), 0).astype(np.float64)
    num = den = 0.0
    for ax in (1, 2):
        a = [slice(None)] * 3; b = [slice(None)] * 3
        a[ax] = slice(0, -lag); b[ax] = slice(lag, None)
        pm = m[tuple(a)] & m[tuple(b)]
        num += (c[tuple(a)][pm] * c[tuple(b)][pm]).sum(); den += pm.sum()
    v = (c[m] ** 2).mean()
    return float(num / max(den, 1) / v) if v > 0 else float("nan")


def fields(cohort, sid):
    t, meta = load(cohort, sid)
    names = meta["classes"]
    a, b = meta.get("valid_slices", [0, t["valid"].shape[0] - 1])
    air_ids = np.nonzero(truth_lut(t, a, b) == AIR)[0]
    em = []
    for i in range(a, b + 1):
        e = eval_mask(t, i)
        e &= ~((np.asarray(t["cls"][i]) == AIR) & ~np.isin(np.asarray(t["organ_pt"][i]), air_ids))   # body-surface shell
        em.append(e)
    em = np.stack(em)
    box = (slice(a, b + 1),) + bbox(em, 4)[1:]
    em = em[:, box[1], box[2]]
    g = lambda n: np.asarray(t[n][box])
    ct = g("ct").astype(np.float32)
    P = lambda m, k: np.load(PRED / cohort / "pred" / m / f"{sid}_{k}.npy", mmap_mode="r")[box]
    pcls = np.asarray(P("u5a_wide", "cls")).astype(np.int64)
    f = dict(true=g("density").astype(np.float32), unet=P("u5a_wide", "density").astype(np.float32),
             b3=P("B3B4", "density").astype(np.float32), b0=np.maximum(1 + ct / 1000, 0.0012).astype(np.float32),
             label=class_density().astype(np.float32)[np.minimum(pcls, len(CLASSES) - 1)])
    sp = (0.6 * float(meta.get("scale", [1, 1, 1])[0]), 0.6, 0.6)
    return f, g("cls").astype(np.int64), g("purity") == 255, pcls, em, names, sp, box


def subject(args):
    cohort, sid, out = args
    dst = Path(out) / cohort / f"{sid}.npz"
    if dst.exists():
        return sid
    f, cls, pure, pcls, em, names, sp, box = fields(cohort, sid)
    O = organ_defs(names)
    R = dict(sp=np.array(sp))
    org_names = []
    for o, idx in O.items():
        m = np.isin(cls, idx) & em
        if m.sum() < 50:
            continue
        org_names.append(o)
        E = erosion_masks(m, sp)
        S = np.zeros((len(ERODE_MM), len(FIELDS), 8)); Ht = np.zeros((len(ERODE_MM), NB), np.int32); Hp = Ht.copy()
        for i, d in enumerate(ERODE_MM):
            k = E[d]
            if not k.any():
                continue
            tv = f["true"][k]
            for j, fn in enumerate(FIELDS):
                S[i, j] = sums(tv, f[fn][k])
            Ht[i], Hp[i] = hist(tv), hist(f["unet"][k])
        R[f"S|{o}"], R[f"Ht|{o}"], R[f"Hp|{o}"] = S, Ht, Hp
        R[f"pure|{o}"] = np.array([int((m & pure).sum()), int(m.sum())])
        mc = [i for i in idx if i < len(CLASSES)]
        if mc:
            pm = np.isin(pcls, mc) & em
            R[f"dice|{o}"] = np.array([2 * (pm & m).sum(), pm.sum() + m.sum()])
        R[f"pcls|{o}"] = np.bincount(np.minimum(pcls[m], 19), minlength=20)
        if o in TEX:                                    # spatial scales on interior voxels (pure, > 0.6 mm inside)
            mi = E[0.6] & pure
            if mi.sum() < 1000:
                continue
            bb = bbox(mi, 3 * BANDS[-1] + 1); mi = mi[bb]
            zs = sp[1] / sp[0]
            sm = lambda x, s: x if s == 0 else msmooth_aniso(x, mi, s, zs)
            low = {k: [sm(f[k][bb], s) for s in BANDS] for k in ("true", "unet", "b3", "b0")}
            B = np.zeros((len(BANDS), 3, 3))            # band (last = low-pass >= 8), method, [r, sd ratio, crmse]
            for bi in range(len(BANDS)):
                gt = low["true"][bi] - (low["true"][bi + 1] if bi + 1 < len(BANDS) else 0)
                for mj, k in enumerate(("unet", "b3", "b0")):
                    pv = low[k][bi] - (low[k][bi + 1] if bi + 1 < len(BANDS) else 0)
                    s_ = spatial(gt[mi], pv[mi])
                    B[bi, mj] = [s_["r"], s_["sd_pred"] / max(s_["sd_true"], 1e-9), s_["crmse"]]
            R[f"band|{o}"] = B
            R[f"acf|{o}"] = np.array([[acf(f[k][bb], mi, L) for L in LAGS] for k in ("true", "unet", "b0")])
    R["organs"] = np.array(org_names)
    # lungs joint histogram truth x U-Net (all lung voxels and > 1.2 mm inside)
    lung = np.isin(cls, O["lungs"]) & em
    El = erosion_masks(lung, sp)
    for d in (0.0, 1.2):
        ti = np.clip((f["true"][El[d]] / J_BIN).astype(int), 0, J_N - 1); pi = np.clip((f["unet"][El[d]] / J_BIN).astype(int), 0, J_N - 1)
        R[f"joint|lungs|{d}"] = np.bincount(ti * J_N + pi, minlength=J_N * J_N).reshape(J_N, J_N).astype(np.int32)
    # lesions: connected components, lesion vs host ring (1.2-3.0 mm outside the lesion, inside the host organ)
    for les, host in LESION_HOST.items():
        if les not in names:
            continue
        lm = (cls == names.index(les)) & em
        if not lm.any():
            continue
        hm = np.isin(cls, [names.index(h) for h in host if h in names]) & em
        lab, n = ndi.label(lm, np.ones((3, 3, 3)))
        rows = []
        for ci, sl in enumerate(ndi.find_objects(lab), 1):
            bb = tuple(slice(max(s.start - 8, 0), min(s.stop + 8, N)) for s, N in zip(sl, lm.shape))
            c = lab[bb] == ci
            if c.sum() < 20:
                continue
            dout = ndi.distance_transform_edt(~c, sampling=sp)
            ring = (dout > 1.2) & (dout <= 3.0) & hm[bb]
            core = ndi.distance_transform_edt(c, sampling=sp) > 0.6 + 1e-3
            row = [c.sum() * np.prod(sp), c.sum(), core.sum(), ring.sum()]
            for k in ("true", "unet", "b0", "label"):
                v = f[k][bb]
                row += [v[c].mean(), v[core].mean() if core.any() else np.nan, v[ring].mean() if ring.any() else np.nan]
            row += [np.mean(np.isin(pcls[bb][c], O[h])) for h in ("lungs", "pulmonary_vessels", "soft_tissue_muscle")]
            rows.append(row)
        R[f"lesion|{les}"] = np.array(rows, dtype=np.float64).reshape(-1, 4 + 12 + 3)
    np.savez_compressed(dst, **R)
    print("done", cohort, sid, len(org_names), "organs", flush=True)
    return sid


LESION_COLS = ["vol_mm3", "n", "n_core", "n_ring"] + [f"{k}_{w}" for k in ("true", "unet", "b0", "label") for w in ("all", "core", "ring")] \
    + ["pfrac_lung", "pfrac_vessel", "pfrac_muscle"]


def msmooth_aniso(f, m, s, zs):
    """msmooth with an anisotropic Gaussian: s voxels in-plane, s*zs voxels along z (zs = in-plane/z spacing)."""
    sig = (s * zs, s, s)
    w = ndi.gaussian_filter(m.astype(np.float32), sig)
    return ndi.gaussian_filter(np.where(m, f, 0).astype(np.float32), sig) / np.maximum(w, 1e-6)


def run(out, workers=6):
    jobs = []
    for c in COHORTS:
        (Path(out) / c).mkdir(parents=True, exist_ok=True)
        jobs += [(c, s, out) for s in subjects(c)]
    with Pool(int(workers)) as p:
        for _ in p.imap_unordered(subject, jobs):
            pass


# ---------------------------------------------------------------- native-resolution audit (COPD VAL)
def native(args):
    sid, out = args
    dst = Path(out) / "native" / f"{sid}.npz"
    if dst.exists():
        return sid
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e00"))
    from common import phantom_file, xlsx_table           # e00 branch code, copied into the job snapshot
    VR, VP = 0.6, 0.25
    t, meta = load("copd", sid)
    a, b = meta["valid_slices"]
    air_ids = np.nonzero(truth_lut(t, a, b) == AIR)[0]
    A, s, perm, flips = meta["A_mm"], meta["scale"], meta["perm"], meta["flips"]
    pf, pshape = phantom_file(sid)
    vol = np.memmap(pf, dtype=np.uint8, mode="r").reshape(pshape)
    tab, _ = xlsx_table(sid)
    names = sorted({v["name"] for v in tab.values()})
    assert names == CLASSES
    dlut = np.zeros(256, np.float32); clut = np.full(256, 255, np.uint8)
    for k, v in tab.items():
        dlut[k], clut[k] = v["density"], names.index(v["name"])
    inv = [perm.index(ax) for ax in range(3)]
    assert inv[0] == 0
    rec = lambda j, m: np.floor(((j + 0.5) * VP - A[m]) / ((-1 if flips[m] else 1) * s[m] * VR)).astype(np.int64)
    zmap = rec(np.arange(pshape[0]), 0)
    r1, r2 = rec(np.arange(pshape[1]), inv[1]), rec(np.arange(pshape[2]), inv[2])   # phantom y, x -> recon axis inv[1], inv[2]
    O = organ_defs(CLASSES)
    org = list(O)
    oc = {o: i for i, o in enumerate(org)}
    nO = len(org)
    Nt = np.zeros((2, nO, 8)); Hn = np.zeros((2, nO, NB), np.int64); Hg = np.zeros((2, nO, NB), np.int64)
    G = np.zeros((2, nO, 3))                                   # CT-grid truth by majority class: n, sum, sum^2
    chk = []
    pred = np.load(PRED / "copd/pred/u5a_wide" / f"{sid}_density.npy", mmap_mode="r")
    for i in range(a, b + 1, 8):
        js = np.nonzero(zmap == i)[0]
        if not len(js):
            continue
        em = eval_mask(t, i) & ~((np.asarray(t["cls"][i]) == AIR) & ~np.isin(np.asarray(t["organ_pt"][i]), air_ids))
        tgt = np.asarray(t["density"][i], np.float32); pr = np.asarray(pred[i], np.float32)
        gcls = np.asarray(t["cls"][i]); pure = np.asarray(t["purity"][i]) == 255
        # interior CT voxels per organ (> 0.6 mm inside, in-plane only: one slice) for the 'interior' split
        inner = np.zeros(em.shape, bool)
        for o, idx in O.items():
            m = np.isin(gcls, idx) & em
            if m.any():
                inner |= ndi.binary_erosion(m) & pure & m
        acc_s = np.zeros(em.shape); acc_n = np.zeros(em.shape)
        for j in js:
            L = np.asarray(vol[j])
            rr, cc = (r1[:, None], r2[None, :]) if inv[1] == 1 else (r2[None, :], r1[:, None])
            rr, cc = np.broadcast_to(rr, L.shape), np.broadcast_to(cc, L.shape)
            ok = (rr >= 0) & (rr < em.shape[0]) & (cc >= 0) & (cc < em.shape[1])
            rr, cc, Lv = rr[ok], cc[ok], L[ok]
            keep = em[rr, cc] & (clut[Lv] != 255)
            rr, cc, Lv = rr[keep], cc[keep], Lv[keep]
            rho = dlut[Lv]
            np.add.at(acc_s, (rr, cc), rho); np.add.at(acc_n, (rr, cc), 1)
            nc = clut[Lv]
            for o, idx in O.items():
                mo = np.isin(nc, idx)
                if not mo.any():
                    continue
                for w, sel in enumerate((mo, mo & inner[rr, cc])):
                    if not sel.any():
                        continue
                    x = rho[sel]; tg = tgt[rr[sel], cc[sel]]; pp = pr[rr[sel], cc[sel]]
                    Nt[w, oc[o]] += [x.size, x.sum(), (x.astype(np.float64) ** 2).sum(), np.abs(tg - x).sum(), (tg - x).sum(),
                                     np.abs(pp - x).sum(), (pp - x).sum(), ((tg - x).astype(np.float64) ** 2).sum()]
                    Hn[w, oc[o]] += hist(x)
        for o, idx in O.items():
            m = np.isin(gcls, idx) & em
            for w, sel in enumerate((m, m & inner)):
                x = tgt[sel].astype(np.float64)
                G[w, oc[o]] += [x.size, x.sum(), (x * x).sum()]
                Hg[w, oc[o]] += hist(tgt[sel])
        full = acc_n >= 8                                       # CT voxels whose native centres were all seen (8-27 per voxel)
        if full.any():
            chk.append([full.sum(), np.abs(acc_s[full] / acc_n[full] - tgt[full]).mean(), np.corrcoef(acc_s[full] / acc_n[full], tgt[full])[0, 1]])
    (Path(out) / "native").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, organs=np.array(org), native=Nt, Hn=Hn, Hg=Hg, grid=G, check=np.array(chk))
    print("native", sid, "check mean |centre-avg - target|", np.mean([c[1] for c in chk]), flush=True)
    return sid


def run_native(out, workers=5):
    from truect.data import split
    with Pool(int(workers)) as p:
        for _ in p.imap_unordered(native, [(s, out) for s in split()["val"]]):
            pass


def selftest():
    m = np.zeros((9, 21, 21), bool); m[2:7, 3:18, 3:18] = True
    E = erosion_masks(m, (0.6, 0.6, 0.6))
    assert E[0.0].sum() == m.sum() and E[0.6].sum() == 3 * 13 * 13 and E[1.2].sum() == 1 * 11 * 11
    s = sums(np.array([1.0, 2.0]), np.array([1.5, 1.5]))
    assert s[6] == 1.0 and s[7] == 0.5 and s[0] == 2
    rng = np.random.default_rng(0)
    w = rng.normal(size=(4, 64, 64)); mm = np.ones_like(w, bool)
    assert abs(acf(w, mm, 1)) < 0.05 and acf(ndi.gaussian_filter(w, (0, 3, 3)), mm, 1) > 0.9
    sm = msmooth_aniso(np.where(m, 1.0, 50.0), m, 2, 0.5)
    assert np.allclose(sm[m], 1, atol=1e-4)
    assert hist(np.array([0.0, 0.0004, 0.0006, 9.0])).tolist()[:2] == [2, 1] and hist(np.array([9.0]))[-1] == 1
    print("phase2 selftest ok")


if __name__ == "__main__":
    {"run": run, "native": run_native, "test": selftest}[sys.argv[1]](*sys.argv[2:])
