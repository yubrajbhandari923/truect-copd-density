"""E07.1: constant tables for the reference / training-statistics baselines R0-R6 (TRAIN subjects only).

R0/R2  literature reference density per class (REF below; sources in reports/e06/tissue_properties.csv), on true / predicted class
R1/R3  training-population mean of subject class means (whole class, 0 mm), per cohort, true / predicted class
R4     E01 frozen isotonic HU->density map (COPD TRAIN; reports/e01/frozen_comparators.json), on 3D-smoothed HU
R5     Schneider-style piecewise-linear HU->density calibration: anchor points (median smoothed HU of a reference
       phantom class over COPD TRAIN, literature density of the matching reference tissue). Adapted, not an exact
       reproduction of Schneider et al. 2000 (no stoichiometric scanner fit: the anchors are measured on the recon).
R6     tissue-conditioned linear HU->density: per cohort and class, OLS of voxel density on smoothed HU (pooled TRAIN
       voxel samples); applied with the predicted class (R6) or the true class (R6o, oracle).
  python fit.py <truth_dir> <out consts.json>
"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e11"))
from common import CLASSES_EXT, COHORTS  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
# class -> (density, source). NaN = no defensible reference tissue (method undefined for that class).
REF = {"air": (0.001205, "NIST dry air"), "aorta": (1.06, "ICRU 46 blood"), "body": (0.95, "ICRU 46 adipose #2"),
       "emphysema": (np.nan, "none"), "esophagus": (np.nan, "none"), "fissure": (np.nan, "none"),
       "lung": (0.26, "inflated lung (WW86 via Schneider 2000)"), "lung_parenchyma": (0.26, "inflated lung (WW86 via Schneider 2000)"),
       "muscle": (1.05, "ICRU 46 skeletal muscle"), "ribs_cortical": (1.92, "ICRU 44 cortical bone"),
       "ribs_trabecular": (1.165, "ICRP 110 rib spongiosa (male)"), "scapulas": (1.92, "ICRU 44 cortical bone"),
       "scapulas_trabecular": (np.nan, "none"), "skin": (1.09, "ICRU 46 skin"), "spine_cortical": (1.92, "ICRU 44 cortical bone"),
       "spine_trabecular": (1.074, "ICRP 110 thoracic spine spongiosa (male)"), "sternum": (1.92, "ICRU 44 cortical bone"),
       "sternum_trabecular": (1.041, "ICRP 110 sternum spongiosa (male)"), "vessel": (1.06, "ICRU 46 blood"),
       "lung_lesion": (np.nan, "none"), "liver": (1.06, "ICRU 46 liver"), "liver_lesion": (np.nan, "none"),
       "pancreas": (1.04, "ICRU 46 pancreas"), "stomach": (1.04, "ICRP 110 stomach"), "spleen": (1.06, "ICRU 46 spleen"),
       "gall_bladder": (1.03, "WW86 bile via Schneider 2000"), "kidney": (1.05, "ICRU 46 kidney"),
       "small_intestine": (1.04, "ICRP 110 small intestine"), "bronchi_wall": (1.03, "ICRP 110 trachea group"),
       "cartilage": (1.10, "ICRP 110 cartilage")}
R5_ANCHORS = [("air", "air"), ("lung_parenchyma", "lung_parenchyma"), ("body", "body"), ("muscle", "muscle"),
              ("spine_cortical", "spine_cortical")]  # (phantom class giving HU, reference tissue giving density)


def eb_fit(fs, samp_w, K):
    """E09 per class from TRAIN subjects (whole-class means): classical calibration HU = c + d rho (OLS of the subject
    mean smoothed HU on the subject mean density), measurement variance sigma2 of the inverted calibration from
    leave-one-subject-out predictions, between-subject variance tau2 = var(rho) - (none: truth is exact),
    lambda = tau2 / (tau2 + sigma2). bw: within-subject slope of voxel density on smoothed HU (samples, subject-demeaned)."""
    X, Y = [], []
    for f in fs:
        z = np.load(f)
        X.append(z["s_hus"][:, 0] / z["n"][:, 0]); Y.append(z["s_rho"][:, 0] / z["n"][:, 0])
    X, Y = np.array(X), np.array(Y)
    out = {k: np.full(K, np.nan) for k in ("eb_c", "eb_d", "eb_lambda", "eb_sigma2", "eb_tau2", "eb_bw")}
    for k in range(K):
        m = np.isfinite(X[:, k]) & np.isfinite(Y[:, k])
        x, y = X[m, k], Y[m, k]
        if len(x) < 8 or y.std() == 0:
            continue
        d, c = np.polyfit(y, x, 1)
        loo = []
        for i in range(len(x)):
            j = np.arange(len(x)) != i
            di, cc = np.polyfit(y[j], x[j], 1)
            loo.append((x[i] - cc) / di - y[i])
        s2, t2 = float(np.var(loo)), float(np.var(y, ddof=1))
        out["eb_c"][k], out["eb_d"][k], out["eb_sigma2"][k], out["eb_tau2"][k] = c, d, s2, t2
        out["eb_lambda"][k] = t2 / (t2 + s2)
    for k in range(K):  # within-subject (local) slope
        xs, ys = [], []
        for s in samp_w[k]:
            if s.shape[1] >= 20:
                xs.append(s[0] - s[0].mean()); ys.append(s[1] - s[1].mean())
        if xs and np.concatenate(xs).std() > 0:
            out["eb_bw"][k] = np.polyfit(np.concatenate(xs), np.concatenate(ys), 1)[0]
    return {k: v.tolist() for k, v in out.items()}


def main(truth, out):
    files = sorted(Path(truth).glob("*.npz"))
    tr = {c: set(json.load(open(ROOT / f"configs/splits_{c}.json"))["train"]) for c in COHORTS}
    K = len(CLASSES_EXT)
    C = dict(classes=CLASSES_EXT, icru=[REF[c][0] for c in CLASSES_EXT], icru_source=[REF[c][1] for c in CLASSES_EXT], cohorts={})
    fz = json.load(open(ROOT / "reports/e01/frozen_comparators.json"))
    g = fz["grid"]
    C["r4_lut"] = dict(lo=g["lo"], hi=g["hi"], centers=(g["lo"] + g["bin_width"] * (np.arange(len(fz["B3"]["density_lut"])) + 0.5)).tolist(),
                       density=fz["B3"]["density_lut"])
    anchor_hu = {}
    for coh in COHORTS:
        fs = [f for f in files if f.name.split("__")[0] == coh and f.name.split("__")[1][:-4] in tr[coh]]
        means, samp = [], {k: [] for k in range(K)}
        for f in fs:
            z = np.load(f)
            means.append(z["s_rho"][:, 0] / z["n"][:, 0])
            for k in range(K):
                if f"samp_0_{k}" in z:
                    samp[k].append(z[f"samp_0_{k}"])
            if coh == "copd":
                for cls, _ in R5_ANCHORS:
                    anchor_hu.setdefault(cls, []).append(z["med_hus"][CLASSES_EXT.index(cls), 0])
        M = np.array(means)
        a6, b6 = np.full(K, np.nan), np.full(K, np.nan)
        for k in range(K):
            if samp[k]:
                s = np.concatenate(samp[k], 1)
                if s.shape[1] >= 50 and np.ptp(s[0]) > 0:
                    b6[k], a6[k] = np.polyfit(s[0], s[1], 1)
        eb = eb_fit(fs, samp_w=samp, K=K)
        C["cohorts"][coh] = dict(**eb, n_train=len(fs), train_mean=np.nanmean(M, 0).tolist() if len(fs) else [np.nan] * K,
                                 train_sd=np.nanstd(M, 0, ddof=1).tolist() if len(fs) > 1 else [np.nan] * K,
                                 n_with_class=np.isfinite(M).sum(0).tolist() if len(fs) else [0] * K,
                                 r6_a=a6.tolist(), r6_b=b6.tolist())
    C["pooled_mean"] = np.nanmean([C["cohorts"][c]["train_mean"] for c in COHORTS if C["cohorts"][c]["n_train"]], 0).tolist()
    hu = [float(np.nanmedian(anchor_hu[c])) for c, _ in R5_ANCHORS]
    rho = [REF[t][0] for _, t in R5_ANCHORS]
    o = np.argsort(hu)
    C["r5"] = dict(hu=[hu[i] for i in o], rho=[rho[i] for i in o], anchors=[R5_ANCHORS[i] for i in o])
    json.dump(C, open(out, "w"), indent=1, default=lambda x: None if isinstance(x, float) and np.isnan(x) else x)
    print(json.dumps({k: C["cohorts"][k]["n_train"] for k in COHORTS}), "R5", C["r5"])


if __name__ == "__main__":
    main(*sys.argv[1:3])
