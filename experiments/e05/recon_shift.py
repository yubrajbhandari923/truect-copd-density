"""E05 part 3b: reconstruction shift with anatomy and acquisition held fixed (COPD VAL subjects).

TrueCT22 challenge participants reconstructed the SAME sinograms with their own algorithms (Tara
/data3/TrueCT22_entries; copied read-only for the 10 VAL subjects to $W/cache/truect22_entries). Each entry volume
is registered to our recon of the same subject (CT-to-CT: 48 axis orientations x FFT NCC at 3 mm, then Nelder-Mead on
translation + z/in-plane scale at 1.8 mm), resampled onto our CT grid (trilinear), and the COPD-trained models are run
on it unchanged. Metrics use the existing phantom targets and eval mask, restricted to voxels the entry covers, and
are compared PAIRED with the same models on our recon over the same voxels: any difference is reconstruction shift.

Usage: python recon_shift.py <out> <rank> <world>   (one GPU per rank)
Entry -> candidate files per series index s (pairing map; exact naming of each entry is verified by the fit r):
  youxia512: dcm{s:03d}.zip; wangwei_data / wangwei_data1: copd_{s+1:02d}.zip (or copd_{s:02d}).
Assumed spacings: ours 0.6 mm (E00); entries 500/512 mm in-plane (challenge format) and the DICOM SliceThickness.
"""
import glob, itertools, json, os, sys, time, zipfile
from pathlib import Path

import numpy as np
import pydicom
import scipy.fft as sfft
from scipy.ndimage import map_coordinates, zoom
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e02"))
from organ_eval import baseline  # noqa: E402
from organs import accumulate, organ_table  # noqa: E402
from truect.data import CLASSES, WORK, eval_mask, load, split  # noqa: E402

ENTRIES = WORK / "cache/truect22_entries"
PAIRING = Path("/scratch/railabs/yb107/Datasets/TrueCT/pairing/copd_index_map.txt")


def series_index(sid):
    return {l.split(",")[0]: int(l.split(",")[1]) for l in PAIRING.read_text().replace("\r", "").split("\n") if l.strip()}[sid]
MODELS = ["B3B4", "u3_s11", "u5a_wide"]
WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", "16")) // 4
VR = 0.6


def candidates(entry, s):
    if entry == "youxia512":
        return [ENTRIES / entry / f"dcm{s:03d}.zip"]
    return [ENTRIES / entry / f"copd_{s + 1:02d}.zip", ENTRIES / entry / f"copd_{s:02d}.zip"]


def read_zip(path, tmp):
    d = tmp / path.parent.name / path.stem  # entries reuse file names (wangwei_data/_data1: copd_NN.zip)
    if not d.exists():
        zipfile.ZipFile(path).extractall(d)
    fs = sorted(glob.glob(str(d / "**/*.dcm"), recursive=True), key=lambda f: int(Path(f).stem))
    ds = [pydicom.dcmread(f) for f in fs]
    vol = np.stack([x.pixel_array for x in ds]).astype(np.float32)
    slope, icpt = float(getattr(ds[0], "RescaleSlope", 1) or 1), float(getattr(ds[0], "RescaleIntercept", 0) or 0)
    dz = float(getattr(ds[0], "SliceThickness", 0.55) or 0.55)
    ps = getattr(ds[0], "PixelSpacing", None)
    dxy = float(ps[0]) if ps else 500 / vol.shape[1]
    return vol * slope + icpt, (dz, dxy, dxy), dict(n_files=len(fs), shape=list(vol.shape), slope=slope, intercept=icpt,
                                                       spacing_assumed=[dz, dxy, dxy], pixelspacing_tag=ps is not None)


class NCC:  # copied from experiments/e00/align.py (E00 registration), unchanged logic
    def __init__(self, B):
        self.B = B - B.mean(); self.cache = {}

    def __call__(self, A, min_frac=0.5):
        B = self.B
        shp = tuple(sfft.next_fast_len(a + b - 1, real=True) for a, b in zip(A.shape, B.shape))
        f = lambda x: sfft.rfftn(x, shp, workers=WORKERS)
        F1b, Fb, Fbb, F1a = f(np.ones(B.shape)), f(B), f(B * B), f(np.ones(A.shape))
        A = (A - A.mean())[::-1, ::-1, ::-1]
        Fa, Faa = f(A), f(A * A)
        full = tuple(slice(0, a + b - 1) for a, b in zip(A.shape, B.shape))
        g = lambda x: sfft.irfftn(x, shp, workers=WORKERS)[full]
        n, sa, saa = np.rint(g(F1a * F1b)), g(Fa * F1b), g(Faa * F1b)
        sb, sbb, sab = g(F1a * Fb), g(F1a * Fbb), g(Fa * Fb)
        with np.errstate(all="ignore"):
            r = (sab - sa * sb / n) / np.sqrt(np.clip(saa - sa ** 2 / n, 0, None) * np.clip(sbb - sb ** 2 / n, 0, None))
        r[(n < min_frac * min(A.size, B.size)) | ~np.isfinite(r)] = -2
        i = np.unravel_index(np.argmax(r), r.shape)
        return float(r[i]), [int(a - (s - 1)) for a, s in zip(i, A.shape)]


def blocks(a, k):
    s = [n // k * k for n in a.shape]
    a = a[: s[0], : s[1], : s[2]]
    return a.reshape(s[0] // k, k, s[1] // k, k, s[2] // k, k).mean(axis=(1, 3, 5), dtype=np.float32)


def orient(V, perm, flips):
    Q = np.transpose(V, perm)
    return np.ascontiguousarray(Q[tuple(slice(None, None, -1) if f else slice(None) for f in flips)])


def sample(V, sp, A, s, shape, step):
    """Entry volume V (oriented, spacing sp) sampled at our voxel centres p = step*(u+0.5) mm: q = A + s*p."""
    ax = [(A[m] + s[m] * step * (np.arange(shape[m]) + 0.5)) / sp[m] - 0.5 for m in range(3)]
    inside = [(a >= 0) & (a <= V.shape[m] - 1) for m, a in enumerate(ax)]
    out = map_coordinates(V, np.meshgrid(*ax, indexing="ij"), order=1, mode="constant", cval=np.nan)
    return out, np.ix_(*inside)


def register(ours, V, sp):
    O3 = blocks(np.clip(ours, -1000, 1500).astype(np.float32), 5)  # 3.0 mm
    E = np.clip(V, -1000, 1500)
    best, ncc = None, NCC(O3)
    for perm in itertools.permutations(range(3)):
        spp = [sp[p] for p in perm]
        E3 = zoom(np.transpose(E, perm), [x / 3.0 for x in spp], order=1)
        for flips in itertools.product((0, 1), repeat=3):
            r, sh = ncc(orient(E3, (0, 1, 2), flips))
            if best is None or r > best["r"]:
                best = dict(perm=list(perm), flips=list(flips), r=r, A=[-3.0 * x for x in sh])
    Vo = orient(np.transpose(E, best["perm"]), (0, 1, 2), best["flips"])
    spo = [sp[p] for p in best["perm"]]
    O18 = blocks(np.clip(ours, -1000, 1500).astype(np.float32), 3)

    def neg_r(x):
        s = (x[3], x[4], x[4])
        e, _ = sample(Vo, spo, x[:3], s, O18.shape, 1.8)
        ok = np.isfinite(e)
        return -np.corrcoef(e[ok][::7], O18[ok][::7])[0, 1] if ok.mean() > 0.3 else 1.0

    x0 = np.array(best["A"] + [1.0, 1.0])
    simplex = np.vstack([x0, x0 + np.diag([3, 3, 3, .02, .02])])
    res = minimize(neg_r, x0, method="Nelder-Mead",
                   options=dict(xatol=0.05, fatol=1e-5, maxiter=600, initial_simplex=simplex))
    best.update(A=res.x[:3].tolist(), s=[res.x[3], res.x[4], res.x[4]], r_refined=-float(res.fun), coarse_r=best["r"])
    return best, Vo, spo


def run(sid, entry, out, dev, nets, norm, tmp):
    import train as t2d, train3d as t3d
    od = out / entry
    if (od / f"{sid}.json").exists():
        return
    od.mkdir(parents=True, exist_ok=True)
    t, meta = load(sid)
    ours = np.asarray(t["ct"], np.float32)
    tried = []
    for zp in candidates(entry, series_index(sid)):
        if not zp.exists():
            continue
        V, sp, info = read_zip(zp, tmp)
        reg, Vo, spo = register(ours, V, sp)
        tried.append(dict(file=zp.name, info=info, **reg))
        if reg["r_refined"] > 0.9:
            break
    if not tried:
        json.dump(dict(sid=sid, entry=entry, error="no file"), open(od / f"{sid}.json", "w")); return
    reg = max(tried, key=lambda d: d["r_refined"])
    if reg["file"] != tried[-1]["file"]:
        V, sp, _ = read_zip(ENTRIES / entry / reg["file"], tmp)
        Vo = orient(np.transpose(V, reg["perm"]), (0, 1, 2), reg["flips"]); spo = [sp[p] for p in reg["perm"]]
    res = dict(sid=sid, entry=entry, registration=reg, tried=[{k: v for k, v in d.items() if k != "info"} for d in tried])
    if reg["r_refined"] < 0.9:
        res["error"] = "registration r < 0.9: wrong case or failed fit; not evaluated"
        json.dump(res, open(od / f"{sid}.json", "w"), indent=1); return
    e, _ = sample(Vo, spo, reg["A"], reg["s"], ours.shape, VR)
    cover = np.isfinite(e)
    ct_e = np.where(cover, np.clip(e, -1024, 3071), -1000).astype(np.float32)
    res["coverage_of_eval_region"] = float((cover & eval_mask(t)).sum() / eval_mask(t).sum())
    for m in MODELS:
        if m == "B3B4":
            pd, pc = baseline(dict(ct=ct_e))
        else:
            net, cfg, is3d, _ = nets[m]
            pd, pc = (t3d if is3d else t2d).predict_volume(net, ct_e, cfg, norm, meta["valid_slices"])
        ref_d = np.load(WORK / "results/e05/organ_eval/pred" / m / f"{sid}_density.npy", mmap_mode="r")
        ref_c = np.load(WORK / "results/e05/organ_eval/pred" / m / f"{sid}_cls.npy", mmap_mode="r")
        acc_e, acc_o = {}, {}
        for i in range(ours.shape[0]):
            msk = eval_mask(t, i) & cover[i]
            if not msk.any():
                continue
            cls = np.asarray(t["cls"][i])[msk].astype(np.int64); td = np.asarray(t["density"][i], np.float64)[msk]
            pure = np.asarray(t["purity"][i])[msk] == 255
            accumulate(acc_e, cls, td, np.asarray(pd[i], np.float64)[msk], pure, np.asarray(pc[i])[msk].astype(np.int64))
            accumulate(acc_o, cls, td, np.asarray(ref_d[i], np.float64)[msk], pure, np.asarray(ref_c[i])[msk].astype(np.int64))
        res[m] = dict(entry=organ_table(acc_e), ours=organ_table(acc_o))
        tot = lambda a: dict(mae=float(a["ae"].sum() / a["n"].sum()), bias=float(a["err"].sum() / a["n"].sum()))
        res[m]["overall"] = dict(entry=tot(acc_e), ours=tot(acc_o))
        if m == "u5a_wide":
            np.save(od / f"{sid}_ct_on_ours.npy", ct_e.astype(np.int16))
            np.save(od / f"{sid}_{m}_density.npy", pd.astype(np.float16)); np.save(od / f"{sid}_{m}_cls.npy", pc)
    # HU calibration: pure-voxel CT per class, entry vs ours, same voxels
    ev = eval_mask(t) & cover & (np.asarray(t["purity"]) == 255)
    cls = np.asarray(t["cls"])[ev]
    res["hu_pure_median"] = {c: dict(entry=float(np.median(ct_e[ev][cls == k])), ours=float(np.median(ours[ev][cls == k])))
                             for k, c in enumerate(CLASSES) if (cls == k).sum() > 1000}
    # noise proxy: sd of CT in pure muscle voxels (texture + noise), entry vs ours
    k = CLASSES.index("muscle")
    res["sd_pure_muscle"] = dict(entry=float(ct_e[ev][cls == k].std()), ours=float(ours[ev][cls == k].std()))
    json.dump(res, open(od / f"{sid}.json", "w"), indent=1)
    print("done", entry, sid, reg["file"], round(reg["r_refined"], 4), {m: res[m]["overall"] for m in MODELS}, flush=True)


if __name__ == "__main__":
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "realct"))
    from infer import load_models
    import train as t2d
    out, rank, world = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    dev = torch.device("cuda")
    nets = load_models(dev, [m for m in MODELS if m != "B3B4"])
    norm = json.load(open(t2d.NORM_PATH))
    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / "entries"
    jobs = [(s, e) for e in ("youxia512", "wangwei_data", "wangwei_data1") for s in split()["val"]][rank::world]
    for sid, entry in jobs:
        t0 = time.time()
        try:
            run(sid, entry, out, dev, nets, norm, tmp)
        except Exception as ex:  # one bad entry must not stop the others; recorded, not hidden
            import traceback; traceback.print_exc()
            (out / entry).mkdir(parents=True, exist_ok=True)
            json.dump(dict(sid=sid, entry=entry, error=repr(ex)), open(out / entry / f"{sid}.json", "w"))
        print(f"{entry} {sid} {time.time() - t0:.0f}s", flush=True)
