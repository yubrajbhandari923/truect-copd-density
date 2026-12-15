"""Build the results registry from saved evidence: recompute every value, compare it with what the docs report.

Usage (repo root): python3 scripts/build_registry.py
Reads  reports/** (no cluster access, no new inference). Writes reports/registry/results.csv and the Markdown tables in
docs/report/chapters/_registry/. Fails if a recomputed value disagrees with a reported one that is not in KNOWN.
Rows are comparable ONLY inside one comparison group (GROUPS): same cohort, region and metric definition.
"""
import csv, json, math, statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R, OUT, MD = ROOT / "reports", ROOT / "reports/registry", ROOT / "docs/report/chapters/_registry"
GH = "https://github.com/yubrajbhandari923/truect-copd-density/blob/main/"

GROUPS = {
    "A": "COPD VAL, 10 subjects, whole valid volume, original evaluation mask (E01/E02 definition). Development data: "
         "also used for model and filter selection.",
    "B": "COPD VAL, 10 subjects, central 64-slice slab only, density only (E03 definition). Not comparable with A.",
    "C1": "COPD VAL, 10 subjects, whole volume, body-surface shell excluded (E05 corrected definition).",
    "C2": "LungLesions VAL, 10 subjects, zero-shot, corrected definition.",
    "C3": "LiverLesions VAL, 9 subjects (pt93 excluded: failed registration), zero-shot, corrected definition; abdominal "
          "slab, ~1.2 mm slices. Material Dice uses only the voxels whose tissue is in the COPD catalogue (75%).",
    "D": "COPD VAL, subject-mean density per tissue, 10 subjects (how well between-subject differences are recovered).",
    "E": "COPD VAL, controlled input perturbation: change relative to the same model on the original CT (largest organ "
         "median).",
    "F1": "Clinical CT, 54 series / 53 patients, whole scan: Dice AGREEMENT with TotalSegmentator (not accuracy).",
    "F2": "Clinical CT, same scans, thorax slices only: Dice agreement with TotalSegmentator (not accuracy).",
    "G": "LiverLesions VAL, 9 subjects, pure voxels, HU at 70 keV implied by density and material.",
    "H": "Clinical CT, 54 series: simulated CT from predicted phantoms (LEAP, not DukeSim) vs the real scan.",
}
SCOPE = {"A": "development", "B": "development", "F1": "plausibility", "F2": "plausibility", "H": "plausibility"}
TRACK = {"E01": "intensity", "u1": "2D (archive)", "u2": "2D (archive)", "u3": "2D (archive)", "u4": "2D (archive)"}
# Values printed in existing docs that do NOT match the evidence (explained in the report, section "Discrepancies").
KNOWN = {("E", "u3_s11", "calib max |delta mean density|"),  # text gives 0.006; emphysema moves 0.0137
         ("A", "u4f_s11", "class macro Dice (19)")}        # 0.7575 was rounded twice, to 0.758

rows = []


def load(p):
    return json.load(open(R / p))


def track(m):
    if m.startswith(("B0", "B1", "B2", "B3", "B4", "HU")):
        return "intensity"
    if m.startswith(("D1", "d1")):
        return "3D diffusion"
    return TRACK.get(m[:2], "3D")


def add(group, exp, method, metric, vals, art, stat="median", reported=None, dec=3, where="", status="VERIFIED"):
    """vals: list of per-subject values (VERIFIED: recomputed) or one number (TRACED: read from an aggregate)."""
    per = isinstance(vals, list)
    vals = [v for v in vals if v is not None and not math.isnan(v)] if per else [vals]
    v = st.median(vals) if stat == "median" else st.mean(vals)
    match = "" if reported is None else ("yes" if abs(v - reported) <= 0.5 * 10 ** -dec + 1e-6 else "NO")
    rows.append(dict(id=f"R{len(rows) + 1:03d}", group=group, experiment=exp, track=track(method), method=method,
                     metric=metric, statistic=stat if per else "aggregate", value=f"{v:.4g}" if abs(v) >= 10 else f"{v:.4f}",
                     min=f"{min(vals):.4f}" if per else "", max=f"{max(vals):.4f}" if per else "",
                     n=len(vals) if per else "", evidence=status if per else "TRACED",
                     scope=SCOPE.get(group, "exploratory"), reported="" if reported is None else reported,
                     reported_in=where, matches=match, artifact=art))


def e01_e02():
    v = load("e01/validation.json")
    rep = {"B0": .084, "B1": .060, "B2": .065, "B3": .053}
    names = {"density_mae": "density MAE (g/cm3)", "density_rmse": "density RMSE (g/cm3)", "density_bias": "density bias (g/cm3)",
             "density_mae_pure": "density MAE, pure voxels", "density_mae_boundary": "density MAE, boundary voxels",
             "material_macro_dice": "material macro Dice (9)", "macro_dice": "class macro Dice (19)"}
    for b, var in v["chosen_variant"].items():
        S = [s[var] for s in v["per_subject"].values()]
        for k, n in names.items():
            if k in S[0]:
                r = rep.get(b) if k == "density_mae" else .345 if (b, k) == ("B4", "material_macro_dice") else None
                add("A", "E01", b, n, [s[k] for s in S], "reports/e01/validation.json", reported=r, where="results.qmd" if r else "")
    hu = load("e05/pres/tables.json")["hu_threshold"]
    add("A", "E05", "HU thresholds", names["material_macro_dice"], [s["material_macro_dice"] for s in hu.values()],
        "reports/e05/pres/tables.json", reported=.319, where="presentation.qmd")
    rep = {"u3_s11": (.0233, .934, .745), "u4f_s11": (.0228, .933, .758), "u5_s11": (.0207, .958, .839), "u5a_wide": (.0201, .961, .845),
           "u5a_ref75k": (.0213, .955, .835), "u5a_small": (.0253, .946, .790), "u1_s11": (.0227, None, None), "u2_s11": (None, .933, .742)}
    runs = {}
    for f in sorted((R / "e02/per_subject").glob("*.json")):
        run = f.stem.split("_val_")[0]
        d = runs[run] = json.load(open(f))
        assert len(d) == 10, f
        for k, n in names.items():
            if k in next(iter(d.values())):
                j = {"density_mae": 0, "material_macro_dice": 1, "macro_dice": 2}.get(k)
                r = rep.get(run, (None,) * 3)[j] if j is not None else None
                add("A", "E02", run, n, [s[k] for s in d.values()], f"reports/e02/per_subject/{f.name}", reported=r,
                    dec=4 if j == 0 else 3, where="results.qmd / e02.md" if r else "")
    cmp_ = load("e02/validation_compare.json")["paired"]  # cross-check the saved paired differences
    for key, p in cmp_.items():
        a, rest = key.split(" - "); b, k = rest.split(": ")
        if b in runs and k in names:
            m = st.mean(runs[a][s][k] - runs[b][s][k] for s in runs[a])
            assert abs(m - p["mean_diff"]) < 1e-9, key
    return runs, cmp_


def e03():
    names = {"density_mae": "density MAE (g/cm3)", "density_rmse": "density RMSE (g/cm3)", "density_mae_boundary": "density MAE, boundary voxels",
             "density_bias": "density bias (g/cm3)", "hist_w1": "density-histogram W1 distance", "grad_ratio": "gradient ratio (1 = truth sharpness)",
             "sample_sd": "between-sample SD (g/cm3)", "sec": "inference seconds per 96-slice slab"}
    rep = {("u5_s11", "density_mae"): .0232, ("u5a_ref75k", "density_mae"): .0239, ("D1b", "ddim25_s0"): .0520, ("D1b", "ddim50_s0"): .0369,
           ("D1b", "ddim100_s0"): .0318, ("D1b", "ddim25_mean"): .0354, ("D1b", "ddim50_mean"): .0282, ("D1b", "ddim100_mean"): .0258}
    for tag, f in (("D1b", "d1b"), ("D1 pilot", "d1_pilot")):
        art = f"reports/e03/{f}_eval_80000.json"
        P = load(f"e03/{f}_eval_80000.json")["per_subject"]
        assert len(P) == 10
        for m in (["u5_s11", "u5a_ref75k"] if tag == "D1b" else []) + [f"ddim{s}_{k}" for s in (25, 50, 100) for k in ("s0", "mean")]:
            S = [p[m] for p in P.values()]
            name = m if m.startswith("u5") else f"{tag} {m.replace('_s0', ', 1 sample').replace('_mean', ', mean of 4')}"
            for k, n in names.items():
                if k in S[0]:
                    r = rep.get((m, k)) or (rep.get((tag, m)) if k == "density_mae" else None)
                    add("B", "E03", name, n, [s[k] for s in S], art, stat="mean", reported=r, dec=4, where="e03.md" if r else "")


ORGANS = ["lungs", "emphysema", "pulmonary_vessels", "airways", "aorta", "esophagus", "soft_tissue_muscle", "body_fat", "skin", "spine",
          "ribs", "scapulae", "sternum", "lung_lesion", "liver", "spleen", "pancreas", "stomach", "small_intestine", "gall_bladder", "kidney",
          "liver_lesion", "cartilage", "bronchi_wall"]
REP_C = {"C1": {"lungs": (.994, .037), "emphysema": (.961, .020), "pulmonary_vessels": (.914, .073), "airways": (.929, .047), "aorta": (.965, .008),
                "esophagus": (.876, .010), "soft_tissue_muscle": (.980, .010), "body_fat": (.977, .010), "skin": (.910, .062), "spine": (.981, .036),
                "ribs": (.969, .028), "scapulae": (.974, .032), "sternum": (.988, .037)},
         "C2": {"lungs": (.993, .038), "pulmonary_vessels": (.884, .084), "airways": (.920, .043), "aorta": (.957, .010), "lung_lesion": (None, .099)},
         "C3": {"lungs": (.987, .048), "pulmonary_vessels": (.712, .114), "aorta": (.064, .019), "soft_tissue_muscle": (.527, .018), "liver": (None, .008),
                "kidney": (None, .023), "cartilage": (None, .062), "liver_lesion": (None, .017)}}


def e05():
    T = load("e05/pres/tables.json")
    cohorts = {"C1": "copd", "C2": "lunglesions", "C3": "liverlesions"}
    rep = {"C1": (.964, .0200, .0527), "C2": (.956, .0214, .0486), "C3": (.728, .0174, .0300)}
    for g, c in cohorts.items():
        for m in ("u5a_wide", "B3B4"):
            S = list(T["cohort_overall"][c][m].values())
            add(g, "E05", m, "density MAE (g/cm3), all voxels", [s["density_mae"] for s in S], "reports/e05/pres/tables.json",
                reported=rep[g][1 if m == "u5a_wide" else 2], dec=4, where="presentation.qmd")
            add(g, "E05", m, "material macro Dice, catalogue voxels", [s["material_macro_dice"] for s in S], "reports/e05/pres/tables.json",
                reported=rep[g][0] if m == "u5a_wide" else None, where="presentation.qmd" if m == "u5a_wide" else "")
        d = load(f"e05/pres/organ_{c}.json")
        for m in ("u5a_wide", "B3B4"):
            for o in ORGANS:
                S = [x[o] for x in d[m].values() if o in x]
                if not S:
                    continue
                r = REP_C[g].get(o, (None, None)) if m == "u5a_wide" else (None, None)
                art = f"reports/e05/pres/organ_{c}.json"
                if S[0].get("organ_dice") is not None:
                    add(g, "E05", m, f"organ Dice: {o}", [s["organ_dice"] for s in S], art, reported=r[0], where="anatomy.qmd" if r[0] else "")
                add(g, "E05", m, f"organ density MAE: {o}", [s["mae"] for s in S], art, reported=r[1], where="anatomy.qmd" if r[1] else "")
                if m == "u5a_wide":
                    add(g, "E05", m, f"organ density bias: {o}", [s["bias"] for s in S], art)
    # subject-mean density vs the TRAIN constant
    base, d = T["train_organ_mean"]["mean"], load("e05/pres/organ_copd.json")["u5a_wide"]
    rep = {"lungs": (.0088, .0351), "emphysema": (.0188, .0184), "soft_tissue_muscle": (.0056, .0056), "body_fat": (.0068, .0091),
           "spine": (.0067, .0080), "aorta": (.0058, .0060)}
    for o, (a, b) in rep.items():
        S = [x[o] for x in d.values()]
        add("D", "E05", "u5a_wide", f"abs. error of subject-mean density: {o}", [abs(s["pred_mean"] - s["true_mean"]) for s in S],
            "reports/e05/pres/organ_copd.json", stat="mean", reported=a, dec=4, where="presentation.qmd")
        add("D", "E05", "TRAIN constant", f"abs. error of subject-mean density: {o}", [abs(base[o] - s["true_mean"]) for s in S],
            "reports/e05/pres/tables.json", stat="mean", reported=b, dec=4, where="presentation.qmd")
        rows[-1]["track"] = "constant baseline"
    # stress test
    cs = list(csv.DictReader(open(R / "e05/calib/calib_stress.csv")))
    for tr in ("calib", "offset40", "noise"):
        for m in ("u5a_wide", "u3_s11", "B3B4"):
            by = {}
            for x in cs:
                if (x["transform"], x["model"]) == (tr, m):
                    by.setdefault(x["organ"], []).append(float(x["pred_mean"]) - float(x["pred_mean_base"]))
            v = max((abs(st.median(a)) for a in by.values()))
            rep_ = {("calib", "u5a_wide"): .003, ("calib", "u3_s11"): .006}.get((tr, m))
            add("E", "E05", m, f"{tr} max |delta mean density|", v, "reports/e05/calib/calib_stress.csv", reported=rep_, where="anatomy.qmd" if rep_ else "")
            rows[-1].update(n=10, evidence="VERIFIED", statistic="max over organs of subject median")


def clinical():
    for p, ms in (("realct/u5a_wide/per_case.csv", ["u5a_wide"]), ("realct/per_case.csv", ["u5_s11", "u5a_ref75k", "u3_s11"])):
        C = list(csv.DictReader(open(R / p)))
        for m in ms:
            for o, r in dict(lung=.926, aorta=.758, spine=.691, ribs=.666, sternum=.349, esophagus=.369, scapula=.212).items():
                v = [float(x[f"dice_ts_{o}"]) for x in C if x["model"] == m and x[f"dice_ts_{o}"] not in ("", "nan")]
                add("F1", "realct", m, f"agreement Dice: {o}", v, f"reports/{p}", reported=r if m == "u5a_wide" else None,
                    where="anatomy.qmd" if m == "u5a_wide" else "")
    T = load("e05/pres/tables.json")["realct_thorax"]
    for o, r in dict(lungs=.940, aorta=.767, spine=.730, ribs=.695, sternum=.402, esophagus=.363, scapula=.245).items():
        v = [x["dice"][o]["thorax"] for x in T.values() if o in x["dice"] and x["dice"][o]["thorax"] is not None]
        add("F2", "E05", "u5a_wide", f"agreement Dice: {o}", v, "reports/e05/pres/tables.json", reported=r, where="presentation.qmd")
    q = load("e05/iodine_check/u5a_wide.json")["classes"]
    for o, r in dict(liver=-98, kidney=-116, spleen=-91, pancreas=-78, aorta=-132, liver_lesion=-54, muscle=-5).items():
        add("G", "E05", "u5a_wide", f"HU70 error of predicted phantom: {o}", q[o]["err_hu70"], "reports/e05/iodine_check/u5a_wide.json",
            reported=r, dec=0, where="iodine_check/README.md")
    s = load("realct/simct_u5a_wide/simct_summary.json")["p25_p50_p75"]
    for arm, r in dict(ideal70=-40.0, sim_noiseless=-66.3, sim_noisy=-66.4).items():
        add("H", "realct", "u5a_wide", f"muscle HU bias vs real scan ({arm})", s[arm]["muscle_bias_hu"][1],
            "reports/realct/simct_u5a_wide/simct_summary.json")


def table(header, body, widths=None):  # widths: relative column widths (Pandoc reads them from the dashes)
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "".join("-" * w + "|" for w in widths or [3] * len(header))] + ["| " + " | ".join(map(str, b)) + " |" for b in body]) + "\n"


def link(p):
    return f"[`{p}`]({GH}{p})"


def markdown(runs, paired):
    MD.mkdir(exist_ok=True)
    out = []
    for g, desc in GROUPS.items():
        out.append(f"## Group {g} {{#sec-group-{g.lower()}}}\n\n{desc}\n\nScope: **{SCOPE.get(g, 'exploratory')}**.\n")
        out.append('::: {.callout-note collapse="true" title="' + f"{sum(r['group'] == g for r in rows)} values" + '"}\n')
        out.append(table(["ID", "Method", "Track", "Metric", "Stat", "Value", "Range", "n", "Evidence", "Reported", "Match", "Artifact"],
                         [[r["id"], r["method"], r["track"], r["metric"], r["statistic"], r["value"], f"{r['min']} to {r['max']}" if r["min"] else "",
                           r["n"], r["evidence"], r["reported"], r["matches"], link(r["artifact"])] for r in rows if r["group"] == g]) + "\n:::\n")
    (MD / "results.md").write_text("\n".join(out))
    get = lambda run, k: st.median(s[k] for s in runs[run].values())
    order = ["u5a_wide", "u5_s11", "u5a_wcls03", "u5a_ref75k", "u5a_res", "u5a_lr3e4", "u5a_dice", "u5a_p160", "u5a_small"]
    R_ = {r["run"]: r for r in csv.DictReader(open(OUT / "runs.csv"))}
    (MD / "e02_3d.md").write_text(table(
        ["Run", "Params (M)", "Steps", "GPU-h", "MAE", "RMSE", "MAE pure", "MAE boundary", "Material Dice", "19-class Dice"],
        [[f"`{r}`", f"{int(R_[r]['n_params']) / 1e6:.1f}", R_[r]["final_step"], R_[r]["gpu_hours"]] +
         [f"{get(r, k):.4f}" for k in ("density_mae", "density_rmse", "density_mae_pure", "density_mae_boundary")] +
         [f"{get(r, k):.3f}" for k in ("material_macro_dice", "macro_dice")] for r in order]))
    arch = [r for r in runs if not r.startswith("u5")]
    f = lambda r, k, d: f"{get(r, k):.{d}f}" if k in next(iter(runs[r].values())) else "–"
    (MD / "e02_2d.md").write_text(table(["Run", "Loss region", "MAE", "MAE boundary", "Material Dice", "19-class Dice"],
        [[f"`{r}`", R_[r]["loss_region"], f(r, "density_mae", 4), f(r, "density_mae_boundary", 3), f(r, "material_macro_dice", 3), f(r, "macro_dice", 3)] for r in arch]))
    (MD / "runs.md").write_text(table(["Run", "Job(s)", "Code snapshot(s)", "GPUs", "Train h", "Peak VRAM (GB)", "Checkpoint SHA-256 (first 16)"],
        [[f"`{r['run']}`", r["jobs"], r["snapshots"], f"{r['gpus']}x {r['gpu'].replace('NVIDIA ', '')}", r["train_hours"], r["peak_vram_gb"],
          f"`{r['checkpoint_sha256'][:16]}`"] for r in R_.values() if not r["run"].startswith(("u1", "u2", "u3", "u4"))]))
    X = list(csv.DictReader(open(OUT / "experiments.tsv"), delimiter="\t"))
    (MD / "experiments.md").write_text("\n".join(
        f"## {t}\n\n" + table(["ID", "What was tried", "Status", "Outcome", "Jobs", "Code", "Evidence"],
                              [[f"**{x['id']}**", x["what"], x["status"], x["outcome"], x["jobs"], x["code"], x["evidence"]] for x in X if x["section"] == t], [9, 20, 12, 34, 13, 14, 22])
        for t in dict.fromkeys(x["section"] for x in X)))
    G = list(csv.DictReader(open(OUT / "figures.tsv"), delimiter="\t"))
    out = []
    for sec in dict.fromkeys(x["section"] for x in G):
        out.append(f"## {sec}\n")
        for x in (x for x in G if x["section"] == sec):
            warn = f" **Caution:** {x['caution']}" if x["caution"] else ""
            if x["path"].startswith("docs/report/figures/"):
                p = x["path"].removeprefix("docs/report/")
                assert (ROOT / x["path"]).exists(), x["path"]
                vec = f" [SVG](../{p[:-4]}.svg)." if (ROOT / x["path"]).with_suffix(".svg").exists() else ""
                out.append(f'![{x["caption"]} *{x["cohort"]}.*{warn}{vec}](../{p}){{loading="lazy" group="{sec[:8]}"}}\n')
            else:
                if not x["path"].startswith("$W"):
                    assert (ROOT / x["path"]).exists(), x["path"]
                out.append(f"- `{x['path']}`: {x['caption']} *{x['cohort']}.*{warn}\n")
    (MD / "figures.md").write_text("\n".join(out))
    have = {x["path"] for x in G}
    missing = [str(p.relative_to(ROOT)) for d in ("docs/report/figures",) for p in (ROOT / d).rglob("*") if p.suffix in (".png", ".jpg")
               and str(p.relative_to(ROOT)) not in have]
    assert not missing, f"figures not in figures.tsv: {missing}"


if __name__ == "__main__":
    runs, paired = e01_e02()
    e03(); e05(); clinical()
    with open(OUT / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
    for r in rows:
        assert (ROOT / r["artifact"]).exists(), r["artifact"]
    bad = [r for r in rows if r["matches"] == "NO"]
    for r in bad:
        print("MISMATCH", r["id"], r["group"], r["method"], r["metric"], r["value"], "reported", r["reported"], r["reported_in"])
    print(len(rows), "values,", sum(r["matches"] == "yes" for r in rows), "match a reported value,", len(bad), "mismatch")
    assert all((r["group"], r["method"], r["metric"]) in KNOWN for r in bad), "undocumented mismatch"
    if (OUT / "experiments.tsv").exists() and (OUT / "figures.tsv").exists():
        markdown(runs, paired)
