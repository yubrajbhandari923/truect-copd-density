"""E05 quick fixes: summaries for the report (CPU, light). Reads job 212867 outputs; writes reports/e05/quickfix.
Usage: python summarize_q.py <out_dir>

1. Shell-corrected organ metrics (SHELL_VOXELS=exclude) vs as first reported, subject medians, all cohorts/models.
2. LiverLesions organ ID 25 ('aorta' = blood-pool tree) scored against predicted aorta OR vessel (from confusion).
3. Density vs labels (truth class level): network density error vs the error of the label-implied density (mean COPD
   TRAIN density of the predicted class), and whether organ-mean predicted density tracks organ-mean truth across
   organs that all get the same label (pure voxels, per subject x organ).
4. Real CT: TotalSegmentator agreement whole-body vs thorax slices only (aggregates only; no case names).
"""
import csv, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cohort_eval import D2_EDGES, subjects  # noqa: E402
from organ_eval import MODELS  # noqa: E402
from truect.data import CLASSES, WORK  # noqa: E402

R = WORK / "results/e05"
NEW, OLD = R / "cohort_eval_noshell", R / "cohort_eval"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
COHORTS = ("copd", "lunglesions", "liverlesions")
LIVER_SOFT = ["muscle", "aorta", "liver", "spleen", "pancreas", "stomach", "gall_bladder", "kidney", "small_intestine",
              "liver_lesion", "cartilage"]
COPD_SOFT = ["muscle", "aorta", "esophagus"]


def med(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else None


def organ_tables():
    rows = []
    for c in COHORTS:
        new, old = (json.load(open(d / c / "organ_metrics.json")) for d in (NEW, OLD))
        for m in MODELS:
            organs = [o for o in new[m][subjects(c)[0]] if not o.startswith("_")]
            for o in organs:
                r = dict(cohort=c, model=m, organ=o)
                for k in ("organ_dice", "mae", "bias"):
                    r[f"{k}_new"] = med([new[m][s][o].get(k) for s in new[m] if o in new[m][s]])
                    r[f"{k}_old"] = med([old[m][s][o].get(k) for s in old[m] if o in old[m][s]])
                rows.append(r)
    with open(OUT / "organ_noshell_vs_reported.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    changed = [r for r in rows if any(r[f"{k}_new"] is not None and r[f"{k}_old"] is not None and abs(r[f"{k}_new"] - r[f"{k}_old"]) > 5e-4
                                      for k in ("organ_dice", "mae", "bias"))]
    return rows, changed


def acc(c, m, s):
    return np.load(NEW / c / "acc" / f"{m}__{s}.npz")


def names(c):
    return CLASSES if c == "copd" else json.load(open(R / "cohorts" / c / "classes.json"))["classes"]


def blood_pool():
    nm = names("liverlesions"); T = nm.index("aorta"); P = [CLASSES.index("aorta"), CLASSES.index("vessel")]
    res = {}
    for m in MODELS:
        d = {}
        for s in subjects("liverlesions"):
            cf = acc("liverlesions", m, s)["conf"]
            d[s] = dict(dice_aorta_only=float(2 * cf[T, P[0]] / (cf[T].sum() + cf[:, P[0]].sum())),
                        dice_aorta_or_vessel=float(2 * cf[T, P].sum() / (cf[T].sum() + cf[:, P].sum())),
                        frac_called_aorta_or_vessel=float(cf[T, P].sum() / cf[T].sum()),
                        frac_called_muscle=float(cf[T, CLASSES.index("muscle")] / cf[T].sum()))
        res[m] = dict(per_subject=d, median={k: med([v[k] for v in d.values()]) for k in next(iter(d.values()))})
    return res


def density_vs_labels():
    dl = json.load(open(R / "class_density_copd_train.json"))
    out = dict(label_density=dict(zip(dl["classes"], dl["mean"])), cohorts={})
    pts = {}
    for c in COHORTS:
        nm = names(c); soft = LIVER_SOFT if c == "liverlesions" else COPD_SOFT
        out["cohorts"][c] = {}
        for m in MODELS:
            tab, P = {}, []
            for k, o in enumerate(nm):
                per = []
                for s in subjects(c):
                    a = acc(c, m, s)
                    n = a["n"][k]
                    if n == 0:
                        continue
                    lab_ok = a["conf"][k, k] / n if k < len(CLASSES) else 0.0
                    per.append((n, a["ae"][k] / n, a["err"][k] / n, a["ae_label"][k] / n, a["e_label"][k] / n, lab_ok))
                    if o in soft and a["n_pure"][k] > 500:
                        P.append((o, s, a["st_pure"][k] / a["n_pure"][k], a["sp_pure"][k] / a["n_pure"][k]))
                if per:
                    x = np.array(per)
                    tab[o] = dict(n_subjects=len(per), mae=med(x[:, 1]), bias=med(x[:, 2]), mae_label_implied=med(x[:, 3]),
                                  bias_label_implied=med(x[:, 4]), label_correct=med(x[:, 5]))
            fit = None
            if len(P) > 3:
                t, p = np.array([q[2] for q in P]), np.array([q[3] for q in P])
                sl, ic = np.polyfit(t, p, 1)
                fit = dict(n_points=len(P), slope=float(sl), intercept=float(ic), r=float(np.corrcoef(t, p)[0, 1]),
                           true_range=[float(t.min()), float(t.max())], pred_range=[float(p.min()), float(p.max())])
            out["cohorts"][c][m] = dict(classes=tab, organ_mean_fit=fit)
            pts[(c, m)] = P
    return out, pts


def fig_density(dv, pts):
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    P = pts[("liverlesions", "u5a_wide")]
    orgs = sorted({q[0] for q in P}, key=LIVER_SOFT.index)
    cm = plt.get_cmap("tab20")
    for i, o in enumerate(orgs):
        q = np.array([(x[2], x[3]) for x in P if x[0] == o])
        ax[0].scatter(q[:, 0], q[:, 1], s=28, color=cm(i), label=o)
    lo, hi = 1.0, 1.12
    ax[0].plot([lo, hi], [lo, hi], "k:", lw=1, label="identity")
    ax[0].axhline(dv["label_density"]["muscle"], color="grey", ls="--", lw=1, label="'muscle' label density")
    f = dv["cohorts"]["liverlesions"]["u5a_wide"]["organ_mean_fit"]
    ax[0].set(xlim=(lo, hi), ylim=(lo, hi), xlabel="true organ mean density (pure voxels, g/cm³)", ylabel="predicted (3D wide)",
              title=f"LiverLesions: subject × organ means, slope {f['slope']:.2f}, r {f['r']:.2f}")
    ax[0].legend(fontsize=7, ncol=2)
    for j, c in enumerate(("copd", "liverlesions")):
        h = sum(acc(c, "u5a_wide", s)["h2"].sum(0) for s in subjects(c)).astype(float)
        ax[j + 1].imshow(np.log10(h.T + 1), origin="lower", extent=[D2_EDGES[0], D2_EDGES[-1]] * 2, cmap="magma", aspect="auto")
        ax[j + 1].plot(D2_EDGES[[0, -1]], D2_EDGES[[0, -1]], "w:", lw=1)
        ax[j + 1].set(xlabel="true density (pure voxels)", ylabel="predicted", title=f"{c}: pure voxels, log10 count (3D wide)")
    fig.tight_layout(); fig.savefig(OUT / "density_vs_labels.png", dpi=120); plt.close(fig)


def realct():
    d = json.load(open(R / "realct_thorax.json"))
    res = dict(n_cases=len(d), frac_body_outside_thorax_median=med([v["frac_body_outside_thorax"] for v in d.values()]),
               n_cases_over_10pct_outside=int(sum(v["frac_body_outside_thorax"] > 0.1 for v in d.values())), dice={})
    for o in ("lungs", "trachea", "aorta", "esophagus", "spine", "ribs", "sternum", "scapula"):
        res["dice"][o] = {}
        for m in ("u5a_wide", "u5_s11", "u4f_s11", "u3_s11"):
            vals = [v["dice"][o][m] for v in d.values() if o in v["dice"] and m in v["dice"][o]]
            res["dice"][o][m] = dict(all=med([x["all"] for x in vals]), thorax=med([x["thorax"] for x in vals]), n=len(vals))
    return res


if __name__ == "__main__":
    rows, changed = organ_tables()
    bp = blood_pool()
    dv, pts = density_vs_labels()
    fig_density(dv, pts)
    rc = realct()
    json.dump(dict(blood_pool_liver=bp, density_vs_labels=dv, realct_thorax=rc,
                   changed_by_shell_exclusion=changed), open(OUT / "quickfix.json", "w"), indent=1)
    print("changed (|delta|>5e-4):")
    for r in changed:
        print(" ", r["cohort"], r["model"], r["organ"], {k: (round(r[k + "_old"], 4), round(r[k + "_new"], 4)) for k in ("organ_dice", "mae", "bias")})
    print("blood pool median:", {m: {k: round(v, 3) for k, v in bp[m]["median"].items()} for m in bp})
    for c in COHORTS:
        print(c, "fit", dv["cohorts"][c]["u5a_wide"]["organ_mean_fit"])
        for o, t in dv["cohorts"][c]["u5a_wide"]["classes"].items():
            print("  ", o, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()})
    print("realct", json.dumps(rc, indent=0)[:3000])
