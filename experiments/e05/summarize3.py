"""E05 part 3 summary: recon shift (challenge entries), calibration stress, other cohorts (zero-shot).
Usage: python summarize3.py <results/e05> <out_dir>   (each block is skipped if its inputs are missing)
"""
import csv, glob, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from organs import ORGAN_IDX  # noqa: E402

R, OUT = Path(sys.argv[1]), Path(sys.argv[2]); FIG = OUT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
ORG = list(ORGAN_IDX)
LABEL = {"B3B4": "B3/B4 LUT", "u3_s11": "2D U-Net", "u4f_s11": "2.5D U-Net", "u5_s11": "3D U-Net", "u5a_wide": "3D U-Net wide"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
med = lambda v: float(np.median(v)) if len(v) else None


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)


def recon_shift():
    files = sorted(glob.glob(str(R / "recon_shift/*/*.json")))
    if not files:
        return
    rows, org_rows = [], []
    for f in files:
        d = json.load(open(f))
        r = dict(entry=d["entry"], subject=d["sid"], error=d.get("error"))
        reg = d.get("registration", {})
        r.update(file=reg.get("file"), reg_r=reg.get("r_refined"), scale_z=(reg.get("s") or [None])[0],
                 scale_xy=(reg.get("s") or [None, None])[1], coverage=d.get("coverage_of_eval_region"))
        for m in ("B3B4", "u3_s11", "u5a_wide"):
            if m in d:
                for src in ("entry", "ours"):
                    r[f"{m}_{src}_mae"] = d[m]["overall"][src]["mae"]; r[f"{m}_{src}_bias"] = d[m]["overall"][src]["bias"]
                for o in ORG:
                    e, u = d[m]["entry"].get(o), d[m]["ours"].get(o)
                    if e and u:
                        org_rows.append(dict(entry=d["entry"], subject=d["sid"], model=m, organ=o,
                                             mae_entry=e["mae"], mae_ours=u["mae"], bias_entry=e["bias"], bias_ours=u["bias"],
                                             dice_entry=e.get("organ_dice"), dice_ours=u.get("organ_dice")))
        for c, v in d.get("hu_pure_median", {}).items():
            r[f"hu_{c}_entry"] = v["entry"]; r[f"hu_{c}_ours"] = v["ours"]
        if "sd_pure_muscle" in d:
            r["sd_muscle_entry"] = d["sd_pure_muscle"]["entry"]; r["sd_muscle_ours"] = d["sd_pure_muscle"]["ours"]
        rows.append(r)
    write_csv(OUT / "recon_shift_cases.csv", rows); write_csv(OUT / "recon_shift_organs.csv", org_rows)
    ok = [r for r in rows if not r["error"]]
    entries = sorted({r["entry"] for r in ok})
    summ = {}
    for e in entries:
        E = [r for r in ok if r["entry"] == e]
        s = dict(n=len(E), n_failed=sum(1 for r in rows if r["entry"] == e and r["error"]),
                 reg_r_median=med([r["reg_r"] for r in E]), scale_z_median=med([r["scale_z"] for r in E]),
                 scale_xy_median=med([r["scale_xy"] for r in E]), coverage_median=med([r["coverage"] for r in E]))
        for m in ("B3B4", "u3_s11", "u5a_wide"):
            de = [r[f"{m}_entry_mae"] - r[f"{m}_ours_mae"] for r in E if f"{m}_entry_mae" in r]
            s[m] = dict(mae_entry=med([r[f"{m}_entry_mae"] for r in E]), mae_ours=med([r[f"{m}_ours_mae"] for r in E]),
                        delta_median=med(de), n_worse=int(sum(x > 0 for x in de)),
                        bias_entry=med([r[f"{m}_entry_bias"] for r in E]), bias_ours=med([r[f"{m}_ours_bias"] for r in E]))
        for c in ("muscle", "body", "lung_parenchyma", "spine_trabecular", "aorta", "emphysema"):
            v = [r[f"hu_{c}_entry"] - r[f"hu_{c}_ours"] for r in E if f"hu_{c}_entry" in r]
            s[f"hu_shift_{c}"] = med(v)
        s["noise_sd_muscle_entry_over_ours"] = med([r["sd_muscle_entry"] / r["sd_muscle_ours"] for r in E if "sd_muscle_entry" in r])
        org = {}
        for o in ORG:
            v = [x for x in org_rows if x["entry"] == e and x["model"] == "u5a_wide" and x["organ"] == o]
            org[o] = dict(mae_entry=med([x["mae_entry"] for x in v]), mae_ours=med([x["mae_ours"] for x in v]),
                          bias_entry=med([x["bias_entry"] for x in v]), bias_ours=med([x["bias_ours"] for x in v]),
                          dice_entry=med([x["dice_entry"] for x in v]), dice_ours=med([x["dice_ours"] for x in v]))
        s["u5a_wide_organs"] = org
        summ[e] = s
    json.dump(summ, open(OUT / "recon_shift_summary.json", "w"), indent=1)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for j, m in enumerate(("B3B4", "u3_s11", "u5a_wide")):
        for i, e in enumerate(entries):
            E = [r for r in ok if r["entry"] == e and f"{m}_entry_mae" in r]
            ax[0].scatter([r[f"{m}_ours_mae"] for r in E], [r[f"{m}_entry_mae"] for r in E], s=14,
                          marker="os^"[i], color=["#999999", "#E69F00", "#0072B2"][j], label=f"{LABEL[m]} / {e}")
    lim = ax[0].get_xlim(); ax[0].plot(lim, lim, "k:", lw=.6)
    ax[0].set(xlabel="density MAE on our recon (g/cm³)", ylabel="density MAE on challenge entry recon"); ax[0].legend(frameon=False, fontsize=6)
    x = np.arange(len(ORG)); w = .8 / max(len(entries), 1)
    for i, e in enumerate(entries):
        ax[1].bar(x + i * w, [summ[e]["u5a_wide_organs"][o]["mae_entry"] - summ[e]["u5a_wide_organs"][o]["mae_ours"] for o in ORG], w, label=e)
    ax[1].axhline(0, color="k", lw=.6); ax[1].set_xticks(x + .4 - w / 2, ORG, rotation=60, ha="right", fontsize=7)
    ax[1].set_ylabel("Δ organ MAE, entry − ours (3D wide)"); ax[1].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "recon_shift.png", dpi=150); plt.close(fig)


def calib():
    files = sorted(glob.glob(str(R / "calib_stress/*.json")))
    if not files:
        return
    base = json.load(open(R / "organ_eval/organ_metrics.json"))
    rows = []
    for f in files:
        tr, sid = Path(f).stem.split("__")
        d = json.load(open(f))
        for m, v in d.items():
            for o in ORG:
                if o in v["organs"]:
                    b = base[m][sid][o]; a = v["organs"][o]
                    rows.append(dict(transform=tr, subject=sid, model=m, organ=o, mae=a["mae"], mae_base=b["mae"],
                                     bias=a["bias"], bias_base=b["bias"], pred_mean=a["pred_mean"], pred_mean_base=b["pred_mean"],
                                     dice=a.get("organ_dice"), dice_base=b.get("organ_dice")))
    write_csv(OUT / "calib_stress.csv", rows)
    trs = sorted({r["transform"] for r in rows}); ms = sorted({r["model"] for r in rows})
    summ = {tr: {m: {o: dict(d_pred_mean=med([r["pred_mean"] - r["pred_mean_base"] for r in rows if (r["transform"], r["model"], r["organ"]) == (tr, m, o)]),
                             d_mae=med([r["mae"] - r["mae_base"] for r in rows if (r["transform"], r["model"], r["organ"]) == (tr, m, o)]),
                             d_dice=med([r["dice"] - r["dice_base"] for r in rows if (r["transform"], r["model"], r["organ"]) == (tr, m, o) and r["dice"] is not None]),
                             n=len([1 for r in rows if (r["transform"], r["model"], r["organ"]) == (tr, m, o)]))
                     for o in ORG} for m in ms} for tr in trs}
    json.dump(summ, open(OUT / "calib_stress_summary.json", "w"), indent=1)
    fig, ax = plt.subplots(1, len(trs), figsize=(5 * len(trs), 4.4), sharey=True)
    for a, tr in zip(np.atleast_1d(ax), trs):
        for j, m in enumerate(ms):
            a.barh(np.arange(len(ORG)) + j * .27, [summ[tr][m][o]["d_pred_mean"] or 0 for o in ORG], .27, label=LABEL.get(m, m))
        a.axvline(0, color="k", lw=.6); a.set_title(f"{tr}: Δ mean predicted density"); a.set_xlabel("g/cm³ (transformed − original CT)")
        a.set_yticks(np.arange(len(ORG)) + .27, ORG)
    np.atleast_1d(ax)[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "calib_stress.png", dpi=150); plt.close(fig)


def cohorts():
    T = {c: json.load(open(f)) for c in ("copd", "lunglesions", "liverlesions")
         if (f := R / "cohort_eval" / c / "organ_metrics.json").exists()}
    if len(T) < 2:
        return
    rows = []
    for c, M in T.items():
        for m, S in M.items():
            organs = sorted({o for s in S.values() for o in s if not o.startswith("_")})
            for o in organs:
                v = [S[s][o] for s in S if o in S[s]]
                rows.append(dict(cohort=c, model=m, organ=o, n_subjects=len(v), n_voxels_median=med([x["n_voxels"] for x in v]),
                                 dice=med([x["organ_dice"] for x in v if "organ_dice" in x]) if any("organ_dice" in x for x in v) else None,
                                 mae=med([x["mae"] for x in v]), bias=med([x["bias"] for x in v]), true_mean=med([x["true_mean"] for x in v]),
                                 pred_mean=med([x["pred_mean"] for x in v]), mae_pure=med([x["mae_pure"] for x in v]),
                                 boundary_fraction=med([x["boundary_fraction"] for x in v]),
                                 confused_with=json.dumps({k: round(med([x["confused_with"].get(k, 0) for x in v]), 3)
                                                           for k in {k for x in v for k in x.get("confused_with", {})}})))
            tot = []
            for s in S:
                n = sum(S[s][o]["n_voxels"] for o in S[s] if not o.startswith("_") and o not in ("emphysema",))
                tot.append(sum(S[s][o]["mae"] * S[s][o]["n_voxels"] for o in S[s] if not o.startswith("_") and o not in ("emphysema",)) / n)
            rows.append(dict(cohort=c, model=m, organ="_ALL (voxel-weighted)", n_subjects=len(tot), mae=med(tot)))
    write_csv(OUT / "cohort_organs.csv", rows)
    # HU per class in pure voxels (from B3B4 accumulators: h_ct)
    edges = np.linspace(-1100, 2000, 621); mid = (edges[:-1] + edges[1:]) / 2
    hu = {}
    for c in T:
        for f in glob.glob(str(R / "cohort_eval" / c / "acc" / "B3B4__*.npz")):
            a = np.load(f)
            if "h_ct" not in a.files:
                continue
            meta_classes = None
            for k in range(a["h_ct"].shape[0]):
                h = a["h_ct"][k]
                if h.sum() > 1000:
                    hu.setdefault(c, {}).setdefault(k, []).append(float(mid[np.searchsorted(np.cumsum(h) / h.sum(), .5)]))
    json.dump({c: {str(k): med(v) for k, v in d.items()} for c, d in hu.items()}, open(OUT / "cohort_hu_pure_median_by_class_index.json", "w"), indent=1)
    shared = [o for o in ORG if all(any(r["cohort"] == c and r["organ"] == o and r["model"] == "u5a_wide" for r in rows) for c in T)]
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    for a, k, ttl in zip(ax, ("dice", "mae", "bias"), ("organ Dice", "density MAE (g/cm³)", "signed bias (g/cm³)")):
        for i, c in enumerate(T):
            v = [next((r[k] for r in rows if r["cohort"] == c and r["organ"] == o and r["model"] == "u5a_wide"), None) for o in shared]
            a.barh(np.arange(len(shared)) + i * .27, [x if x is not None else 0 for x in v], .27, label=c)
        a.set_yticks(np.arange(len(shared)) + .27, shared if a is ax[0] else [""] * len(shared)); a.set_title(f"3D wide: {ttl}")
        if k == "bias":
            a.axvline(0, color="k", lw=.6)
    ax[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Zero-shot on other TrueCT cohorts (VAL, median over subjects); COPD VAL = reference"); fig.tight_layout()
    fig.savefig(FIG / "cohorts_shared_organs.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    for f in (recon_shift, calib, cohorts):
        try:
            f(); print("ok", f.__name__)
        except Exception as e:  # report, keep the other blocks
            import traceback; traceback.print_exc(); print("FAILED", f.__name__, e)
