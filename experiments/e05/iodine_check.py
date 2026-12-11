"""E05: does the COPD-trained model handle iodinated contrast in LiverLesions? (owner question 2026-12-10)

The LiverLesions phantoms put iodine into liver, spleen, kidney, pancreas, aorta and liver lesions (mass fraction
0.001-0.0047). The models only know the 19 COPD materials (none iodinated), so a predicted phantom can carry iodine
contrast only through density. Per truth class (pure voxels, eval region, VAL subjects) at 70 keV:
  truth   mu_t  = rho_t * (mu/rho)_ID              (subject's own DukeSim LAC row, iodine included)
  iodine  mu_I  = rho_t * w_I * (mu/rho)_I          (xraylib CS_Total of iodine; the contrast part of mu_t)
  pred    mu_p  = rho_p * (mu/rho)_class_p          (COPD 10313 table: what an exported predicted phantom simulates)
  split   mu_p - mu_t = [rho_p - rho_t] * (mu/rho)_ID (density part) + rho_p * [(mu/rho)_cp - (mu/rho)_ID] (material part)
All reported as HU at 70 keV (1000 * mu / mu_water). Recon CT mean shown for reference (the iodine is visible there).
usage: python iodine_check.py <out_json> [model]     self-test: python iodine_check.py test
"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cohort_eval import load, subjects  # noqa: E402
from truect.data import CLASSES, WORK, eval_mask  # noqa: E402

TC = Path("/scratch/railabs/yb107/Datasets/TrueCT/phantoms")
ELEM = Path("/home/yb107/ctsynth_truect/data/element_mass_atten_xraylib.json")  # xraylib 4.3.0 CS_Total per element
KEV = 70


def lac_table(d):
    """organ ID -> (name, (mu/rho)(70 keV) cm^2/g) from a DukeSim material_lac dir (same parsing as realct/simct)."""
    lac = np.fromfile(d / "lin_att_120kV_121materials.bin", np.float32).reshape(121, 120).astype(np.float64)  # cm^-1
    out = {}
    for line in next(d.glob("conversion_table_*.in")).read_text().splitlines():
        if line.startswith("#[Monte"):
            break
        f = line.split()
        if len(f) == 4 and f[0].isdigit():
            out[int(f[0])] = (f[1], lac[int(f[0]), KEV - 1] / float(f[3]))
    return out


def elem(z):
    e = json.load(open(ELEM))
    return float(np.interp(KEV, e["energies_keV"], e["elements"][str(z)])), float(np.interp(KEV, e["energies_keV"], e["water_H2O_CS_Total_CP"]))


def copd_class_massatt():
    t = lac_table(TC / "COPD/material_lac/10313")
    return np.array([np.mean([m for n, m in t.values() if n == c]) for c in CLASSES])


def run(out, model="u5a_wide"):
    mI, mw = elem(53)
    mc = copd_class_massatt()
    pred_dir = WORK / "results/e05/cohort_eval/liverlesions/pred" / model
    acc, per_subj = {}, {}
    for sid in subjects("liverlesions"):
        t, meta = load("liverlesions", sid)
        cls_names = meta["classes"]
        lt = lac_table(TC / "LiverLesions/material_lac" / sid)
        m_id = np.zeros(256)
        wI = meta["iodine_mass_fraction"]
        for o, (n, m) in lt.items():
            m_id[o] = m
        pc_all, pd_all = np.load(pred_dir / f"{sid}_cls.npy", mmap_mode="r"), np.load(pred_dir / f"{sid}_density.npy", mmap_mode="r")
        a, b = meta["valid_slices"]
        for i in range(a, b + 1):
            ev = eval_mask(t, i) & (np.asarray(t["purity"][i]) == 255)
            if not ev.any():
                continue
            c = np.asarray(t["cls"][i])[ev]; o = np.asarray(t["organ_pt"][i])[ev].astype(int)
            rt = np.asarray(t["density"][i])[ev].astype(np.float64); ct = np.asarray(t["ct"][i])[ev].astype(np.float64)
            rp = np.asarray(pd_all[i])[ev].astype(np.float64); cp = np.asarray(pc_all[i])[ev].astype(int)
            mt = m_id[o]
            wi = np.array([wI.get(cls_names[k], 0.0) for k in range(len(cls_names))])[c]
            mu_t, mu_I = rt * mt, rt * wi * mI
            mu_d = rp * mt
            mu_p = rp * mc[cp]
            for k in np.unique(c):
                s = c == k
                a_ = acc.setdefault(cls_names[k], np.zeros(9))
                a_ += [s.sum(), ct[s].sum(), mu_t[s].sum(), mu_I[s].sum(), mu_p[s].sum(), (mu_d - mu_t)[s].sum(),
                       (mu_p - mu_d)[s].sum(), (rp - rt)[s].sum(), np.abs(mu_p - mu_t)[s].sum()]
                ps = per_subj.setdefault(cls_names[k], {}).setdefault(sid, np.zeros(4))
                ps += [s.sum(), ct[s].sum(), mu_t[s].sum(), mu_p[s].sum()]
        print(sid, flush=True)
    mu_w = mw  # water, rho = 1
    hu = lambda mu: 1000 * (mu / mu_w - 1)  # noqa: E731
    dhu = lambda mu: 1000 * mu / mu_w  # noqa: E731
    res = {}
    for name, v in acc.items():
        n = v[0]
        res[name] = dict(n=int(n), iodine_w=float(json.load(open(WORK / "results/e05/cohorts/liverlesions/targets" / subjects("liverlesions")[0] / "meta.json"))["iodine_mass_fraction"].get(name, 0.0)),
                         recon_ct_hu=v[1] / n, truth_hu70=hu(v[2] / n), iodine_hu70=dhu(v[3] / n), pred_hu70=hu(v[4] / n),
                         err_hu70=dhu((v[4] - v[2]) / n), err_density_part=dhu(v[5] / n), err_material_part=dhu(v[6] / n),
                         mae_hu70=dhu(v[8] / n), density_bias=v[7] / n,
                         per_subject={s: dict(n=int(p[0]), recon_ct_hu=p[1] / p[0], truth_hu70=hu(p[2] / p[0]), pred_hu70=hu(p[3] / p[0]))
                                      for s, p in per_subj[name].items()})
    rec = dict(model=model, kev=KEV, mu_rho_iodine=mI, mu_rho_water=mw, subjects=subjects("liverlesions"), classes=res)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rec, open(out, "w"), indent=1)
    print(f"{'class':16s} {'n':>9s} {'w_I':>7s} {'reconCT':>8s} {'truth70':>8s} {'iodine':>7s} {'pred70':>7s} {'err':>7s} {'dens':>7s} {'mat':>7s} {'MAE':>6s} {'rho_bias':>8s}")
    for k, r in sorted(res.items(), key=lambda kv: -kv[1]["iodine_w"]):
        print(f"{k:16s} {r['n']:9d} {r['iodine_w']:7.4f} {r['recon_ct_hu']:8.1f} {r['truth_hu70']:8.1f} {r['iodine_hu70']:7.1f} {r['pred_hu70']:7.1f} "
              f"{r['err_hu70']:7.1f} {r['err_density_part']:7.1f} {r['err_material_part']:7.1f} {r['mae_hu70']:6.1f} {r['density_bias']:+8.4f}")


def selftest():
    mI, mw = elem(53)
    assert 3 < mI < 8 and 0.18 < mw < 0.20, (mI, mw)  # NIST: I ~5 cm^2/g, water 0.193 cm^2/g at 70 keV
    mc = copd_class_massatt()
    assert abs(mc[CLASSES.index("air")] - 0.165) < 0.01 and abs(mc[CLASSES.index("muscle")] / mw - 1) < 0.03, mc
    lt = lac_table(TC / "LiverLesions/material_lac" / subjects("liverlesions")[0])
    # iodinated liver tissue must attenuate more per gram than COPD muscle, by about w_I * (mu/rho)_I
    liv = [m for n, m in lt.values() if n == "liver"][0]
    print("I", mI, "water", mw, "liver", liv, "copd muscle", mc[CLASSES.index("muscle")])
    assert liv > mc[CLASSES.index("muscle")]
    print("selftest ok")


if __name__ == "__main__":
    selftest() if sys.argv[1] == "test" else run(*sys.argv[1:])
