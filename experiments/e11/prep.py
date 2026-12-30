"""E11 training cache: same format as the E02 U5 cache (experiments/e02/prep3d.py), for TRAIN subjects of all cohorts.

COPD: symlink to the existing E02 cache (identical targets/format; u5a_wide trained on it).
Other cohorts: ct int16, density float16, lab uint8 (= cls inside truect.data.eval_mask, 255 elsewhere), centers int32.
LiverLesions recons have ~1.2 mm slices (fitted s_z ~2); models train at ~0.6 mm, so these are resampled along z to
0.6 mm exactly as at evaluation (cohort_eval.predict_resampled): CT and density linear, lab nearest.
shortcut: density at the new mid-slices is interpolated from 1.2 mm box averages, not re-averaged from the phantom;
upgrade by building 0.6 mm-slab targets in build_targets.py if liver-cohort density error turns out to be z-limited.
Usage: python prep.py <n_procs> [cohort,cohort]. Idempotent.
"""
import json, os, shutil, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from truect.data import WORK, eval_mask  # noqa: E402
from common import COHORTS, load, subjects  # noqa: E402

CACHE = WORK / "cache/e11_3d"
E02 = WORK / "cache/e02_3d"
MARGIN, N_CENTERS = 32, 500_000


def zresample(a, s, order):
    """Resample axis 0 from slice spacing s (in units of the 0.6 mm grid) to 1; same convention as cohort_eval."""
    nf = int(round(a.shape[0] * s))
    zf = (np.arange(nf) + 0.5) / s - 0.5
    if order == 0:
        return a[np.clip(np.rint(zf).astype(int), 0, a.shape[0] - 1)]
    i0 = np.clip(np.floor(zf).astype(int), 0, a.shape[0] - 1); i1 = np.clip(i0 + 1, 0, a.shape[0] - 1)
    w = np.clip(zf - np.floor(zf), 0, 1)[:, None, None]
    return (a[i0].astype(np.float32) * (1 - w) + a[i1].astype(np.float32) * w)


def prep(item):
    cohort, sid = item
    out = CACHE / cohort / sid
    if (out / "meta.json").exists():
        return item, "cached"
    if cohort == "copd":
        assert (E02 / sid / "meta.json").exists(), sid
        out.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(E02 / sid, out)
        return item, "linked"
    t, meta = load(cohort, sid)
    a, b = meta.get("valid_slices", [0, t["valid"].shape[0] - 1])
    m = np.stack([eval_mask(t, z) for z in range(a, b + 1)])
    rows, cols = np.flatnonzero(m.any((0, 2))), np.flatnonzero(m.any((0, 1)))
    H, W = m.shape[1:]
    r0, r1 = max(rows[0] - MARGIN, 0), min(rows[-1] + 1 + MARGIN, H)
    c0, c1 = max(cols[0] - MARGIN, 0), min(cols[-1] + 1 + MARGIN, W)
    box = (slice(a, b + 1), slice(r0, r1), slice(c0, c1))
    m = m[:, r0:r1, c0:c1]
    ct, dens = np.asarray(t["ct"][box]), np.asarray(t["density"][box])
    lab = np.where(m, t["cls"][box], 255).astype(np.uint8)
    assert (lab[m] < 30).all(), (item, "unknown class inside the loss region")
    s = float(meta.get("scale", [1, 1, 1])[0])
    if abs(s - 1) >= 0.1:
        ct = np.rint(zresample(ct, s, 1)).astype(np.int16)
        dens = zresample(dens, s, 1).astype(np.float16)
        lab = zresample(lab, s, 0)
    tmp = CACHE / cohort / f".{sid}.tmp"
    shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    np.save(tmp / "ct.npy", ct); np.save(tmp / "density.npy", dens); np.save(tmp / "lab.npy", lab)
    idx = np.flatnonzero(lab != 255)
    rng = np.random.default_rng([COHORTS.index(cohort), int("".join(c for c in sid if c.isdigit()))])
    idx = rng.choice(idx, min(N_CENTERS, idx.size), replace=False)
    np.save(tmp / "centers.npy", np.stack(np.unravel_index(idx, lab.shape), 1).astype(np.int32))
    json.dump(dict(id=sid, cohort=cohort, box_zrc=[[a, b + 1], [int(r0), int(r1)], [int(c0), int(c1)]],
                   s_z=s, z_resampled=abs(s - 1) >= 0.1, shape=list(lab.shape), n_eval_voxels=int((lab != 255).sum()),
                   class_counts=np.bincount(lab[lab != 255], minlength=30).tolist(), margin_px=MARGIN,
                   loss_region="body (truect.data.eval_mask)"), open(tmp / "meta.json", "w"), indent=1)
    os.replace(tmp, out)
    return item, list(lab.shape)


if __name__ == "__main__":
    cs = sys.argv[2].split(",") if len(sys.argv) > 2 else COHORTS
    items = [(c, s) for c in cs for s in subjects(c, "train")]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as p:
        for r in p.imap_unordered(prep, items):
            print(*r, flush=True)
