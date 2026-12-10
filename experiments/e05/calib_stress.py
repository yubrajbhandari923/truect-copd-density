"""E05 controlled acquisition/calibration shift on COPD VAL (anatomy fixed, ground truth known).

Real clinical CT is 40-80 HU brighter than TrueCT recons in soft tissue (E05 part 2). E00 fitted the TrueCT stored
value as ~4820*mu70 - 963 (meta ct_vs_mu70), while calibrated 70 keV HU = 1000*(mu/mu_water - 1) ~ 5185*mu - 1000.
Transforms applied to the VAL CT (truth unchanged), each run through the models unchanged:
  calib   : HU' = (HU + 963) * 5185/4820 - 1000   (TrueCT -> physically calibrated 70 keV HU; per-subject fit not used)
  noise   : HU' = HU + N(0, 20 HU), white, seed per subject (crude stand-in for real-CT noise level differences)
  offset40: HU' = HU + 40 for HU > -500 only (soft tissue/bone brighter, lung untouched; matches the observed gap)
Question: does the calibration difference alone reproduce the real-CT pattern (soft tissue/bone predicted lower)?
Usage: python calib_stress.py <out> <rank> <world>
"""
import json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e02"))
from organ_eval import baseline  # noqa: E402
from organs import accumulate, organ_table  # noqa: E402
from truect.data import eval_mask, load, split  # noqa: E402

MODELS = ["B3B4", "u3_s11", "u5a_wide"]
TRANSFORMS = {
    "calib": lambda ct, rng: (ct + 963.0) * (5185 / 4820) - 1000,
    "noise": lambda ct, rng: ct + rng.normal(0, 20, ct.shape).astype(np.float32),
    "offset40": lambda ct, rng: np.where(ct > -500, ct + 40, ct),
}


def run(sid, tr, out, nets, norm):
    import train as t2d, train3d as t3d
    f = out / f"{tr}__{sid}.json"
    if f.exists():
        return
    t, meta = load(sid)
    ct = TRANSFORMS[tr](np.asarray(t["ct"], np.float32), np.random.default_rng(int(sid)))
    ct = np.clip(ct, -1024, 3071).astype(np.float32)
    res = {}
    for m in MODELS:
        if m == "B3B4":
            pd, pc = baseline(dict(ct=ct))
        else:
            net, cfg, is3d, _ = nets[m]
            pd, pc = (t3d if is3d else t2d).predict_volume(net, ct, cfg, norm, meta["valid_slices"])
        acc = {}
        for i in range(ct.shape[0]):
            msk = eval_mask(t, i)
            if msk.any():
                accumulate(acc, np.asarray(t["cls"][i])[msk].astype(np.int64), np.asarray(t["density"][i], np.float64)[msk],
                           np.asarray(pd[i], np.float64)[msk], np.asarray(t["purity"][i])[msk] == 255,
                           np.asarray(pc[i])[msk].astype(np.int64))
        res[m] = dict(organs=organ_table(acc), mae=float(acc["ae"].sum() / acc["n"].sum()), bias=float(acc["err"].sum() / acc["n"].sum()))
    json.dump(res, open(f, "w"), indent=1)
    print("done", tr, sid, {m: round(res[m]["mae"], 4) for m in MODELS}, flush=True)


if __name__ == "__main__":
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "realct"))
    from infer import load_models
    import train as t2d
    out, rank, world = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    nets = load_models(torch.device("cuda"), [m for m in MODELS if m != "B3B4"])
    norm = json.load(open(t2d.NORM_PATH))
    for sid, tr in [(s, tr) for tr in TRANSFORMS for s in split()["val"]][rank::world]:
        t0 = time.time(); run(sid, tr, out, nets, norm); print(tr, sid, f"{time.time() - t0:.0f}s", flush=True)
