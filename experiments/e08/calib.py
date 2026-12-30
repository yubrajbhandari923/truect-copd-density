"""E08.1 forward-pipeline audit, image-free part: is the official TrueCT recon HU explained by an effective energy?

Per TRAIN/VAL subject and class, pure voxels (the whole 0.6 mm box is one class; targets meta.json 'pure_voxel_stats'):
recon mean HU vs the ideal monoenergetic HU of the same voxels, HU_E = 1000 (rho_mean (mu/rho)_class(E) / mu_w(E) - 1),
(mu/rho)_class from the subject's material table (median over organ IDs of that class; validated against DukeSim LAC).
  1) effective energy per class: E where HU_E = recon HU (20-150 keV); none if out of reach.
  2) per subject: recon = alpha + beta * HU_64 over classes (weighted equally), i.e. a global HU offset / gain.
  3) per subject: recon = a + b * HU_E with E chosen by least squares (one effective energy + offset + gain), over
     large uniform tissues only (LARGE): pure voxels of thin structures (skin, vessels, small lesions) are still
     blurred by the recon point-spread function, so they are not used for calibration.
  python calib.py <reports/e06> <reports/e08>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e06"))
from atten import ELEMS, mu_rho, mu_water  # noqa: E402

EGRID = np.arange(20, 150.5, 0.5)
MIN_N = 200
LARGE = {"air", "lung_parenchyma", "body", "muscle", "aorta", "liver", "spleen", "kidney", "spine_trabecular", "ribs_trabecular"}


def main(r6, r8):
    r6, r8 = Path(r6), Path(r8)
    pv = pd.read_csv(r6 / "pure_voxel_stats.csv", dtype={"sid": str})
    mt = pd.read_csv(r6 / "phantom_materials.csv", dtype={"sid": str})
    mt = mt[mt.organ_id < 121]
    W = mt[[f"w_{z}" for z in ELEMS]].values
    W = W / W.sum(1, keepdims=True)
    murho = np.stack([mu_rho(dict(zip(ELEMS, w)), EGRID) for w in W])  # rows x energies
    mt = mt.reset_index(drop=True)
    key = mt.groupby(["cohort", "sid", "name"]).indices
    muw = mu_water(EGRID)
    rows, HUE = [], {}
    for r in pv[pv.n >= MIN_N].itertuples():
        ix = key.get((r.cohort, r.sid, r.cls))
        if ix is None:
            continue
        mr = np.median(murho[ix], 0)
        h = 1000 * (r.density_mean * mr / muw - 1)
        d = h - r.ct_mean
        s = np.flatnonzero(np.sign(d[:-1]) != np.sign(d[1:]))
        e_eff = float(np.interp(0, [d[s[0]], d[s[0] + 1]][::(1 if d[s[0]] < d[s[0] + 1] else -1)],
                                [EGRID[s[0]], EGRID[s[0] + 1]][::(1 if d[s[0]] < d[s[0] + 1] else -1)])) if len(s) else np.nan
        HUE.setdefault((r.cohort, r.sid), []).append((r.cls, r.ct_mean, h))
        rows.append(dict(cohort=r.cohort, sid=r.sid, cls=r.cls, n=r.n, recon=r.ct_mean, recon_sd=r.ct_sd, density=r.density_mean,
                         hu40=h[EGRID == 40][0], hu64=h[EGRID == 64][0], hu70=h[EGRID == 70][0], hu120=h[EGRID == 120][0],
                         hu_min=h.min(), hu_max=h.max(), e_eff=e_eff, reachable=len(s) > 0))
    D = pd.DataFrame(rows)
    D["d64"] = D.recon - D.hu64
    D.to_csv(r8 / "recon_vs_ideal_classes.csv", index=False)
    fits = []
    for (c, s), g in D.groupby(["cohort", "sid"]):
        if len(g) >= 4:
            b, a = np.polyfit(g.hu64, g.recon, 1)
            soft = g[g.hu64.between(-200, 200)]
            fits.append(dict(cohort=c, sid=s, alpha=a, beta=b, n_cls=len(g),
                             soft_offset=float((soft.recon - soft.hu64).median()) if len(soft) else np.nan))
    for f in fits:
        L = [(c, y, h) for c, y, h in HUE[(f["cohort"], f["sid"])] if c in LARGE]
        y = np.array([v[1] for v in L]); H = np.array([v[2] for v in L])
        best = None
        for j, E in enumerate(EGRID):
            if 40 <= E <= 140:
                b, a = np.polyfit(H[:, j], y, 1)
                rms = np.sqrt(np.mean((a + b * H[:, j] - y) ** 2))
                if best is None or rms < best[0]:
                    best = (rms, E, a, b)
        f.update(E_fit=best[1], a_fit=best[2], b_fit=best[3], rms_fit=best[0], n_large=len(L),
                 rms_64=float(np.sqrt(np.mean((np.polyval(np.polyfit(H[:, EGRID == 64][:, 0], y, 1), H[:, EGRID == 64][:, 0]) - y) ** 2))))
    F = pd.DataFrame(fits)
    F.to_csv(r8 / "recon_gain_offset.csv", index=False)
    S = D.groupby(["cohort", "cls"]).agg(n_subj=("sid", "nunique"), hu64=("hu64", "median"), recon=("recon", "median"),
                                          d64=("d64", "median"), d64_sd=("d64", "std"), e_eff=("e_eff", "median"),
                                          reachable=("reachable", "mean")).reset_index()
    S.to_csv(r8 / "recon_vs_ideal_summary.csv", index=False)
    return D, F, S


if __name__ == "__main__":
    D, F, S = main(*sys.argv[1:3])
    pd.set_option("display.width", 200)
    print(S.round(2).to_string())
    print(F.groupby("cohort")[["E_fit", "a_fit", "b_fit", "rms_fit", "rms_64", "n_large"]].describe().round(2).T)
