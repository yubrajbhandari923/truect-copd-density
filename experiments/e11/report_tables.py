"""Markdown tables for the Quarto supplement, from the Phase III evidence CSVs (no computation beyond formatting).
  python report_tables.py <rep11> <rep10> <out_dir>
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import LABEL, MODELS  # noqa: E402

COH = {"copd": "COPD", "lunglesions": "LungLesions", "liverlesions": "LiverLesions", "ctrate": "CT-RATE", "merlin": "Merlin", "both": "both"}
TIS = ["lungs", "emphysema", "lung_parenchyma", "vessel", "lung_lesion", "body", "muscle", "aorta", "spine_trabecular",
       "liver", "liver_lesion", "spleen", "kidney"]
lab = lambda m: LABEL[m].split(" (")[0]


def ci(v, lo, hi, f="{:.2f}"):
    return f"{f.format(v)} [{f.format(lo)}, {f.format(hi)}]" if pd.notna(lo) else f.format(v)


def pers(P, out):
    lines = []
    for c in ("copd", "lunglesions", "liverlesions"):
        lines += [f"**{COH[c]}** (3 mm interior; slope / G vs training mean with 95% CI; SD ratio; voxel MAE mg/cm³, boundary in brackets)\n",
                  "| Tissue | truth SD between / within (mg/cm³) | " + " | ".join(lab(m) for m in MODELS) + " |",
                  "|---|---|" + "---|" * len(MODELS)]
        for t in TIS:
            g = P[(P.cohort == c) & (P.tissue == t)]
            gi = g[g.region == "interior"].set_index("model")
            gb = g[g.region == "boundary"].set_index("model")
            if gi.empty:
                continue
            cells = []
            for m in MODELS:
                if m not in gi.index:
                    cells.append("—"); continue
                r = gi.loc[m]
                G = "< −10" if r.G_train < -10 else f"{r.G_train:.2f}"
                b = f" ({gb.loc[m].vox_mae * 1000:.0f})" if m in gb.index else ""
                cells.append(f"{r.slope:.2f} / {G} / {r.sd_ratio:.2f} / {r.vox_mae * 1000:.0f}{b}")
            r0 = gi.iloc[0]
            lines.append(f"| {t} | {r0.sd_between_truth * 1000:.1f} / {r0.sd_within_truth * 1000:.1f} | " + " | ".join(cells) + " |")
        lines.append("")
    (out / "p3_pers_tables.md").write_text("\n".join(lines))


def calib(C, out):
    C = C[C.tissue.isin(TIS) & C.model.isin(["m_copd", "m_chest", "m_all", "m_mix46", "m_all_long", "m_liver", "m_lung"])]
    lines = ["| Model | Cohort | Tissue | subject MAE raw → calibrated (mg/cm³) [95% CI of change] | slope raw → cal. | voxel RMSE raw / global / offset-only (mg/cm³) |",
             "|---|---|---|---|---|---|"]
    for _, r in C.iterrows():
        lines.append(f"| {lab(r.model)} | {COH[r.cohort]} | {r.tissue} | {r.mae_raw * 1000:.1f} → {r.mae_cal * 1000:.1f} [{r.d_mae_lo * 1000:+.1f}, {r.d_mae_hi * 1000:+.1f}] | "
                     f"{r.slope_raw:.2f} → {r.slope_cal:.2f} | {r.rmse_vox_raw * 1000:.1f} / {r.rmse_vox_global * 1000:.1f} / {r.rmse_vox_offset * 1000:.1f} |")
    (out / "p3_calibration.md").write_text("\n".join(lines) + "\n")


def clin(E, K, out):
    lines = ["| Cohort | Quantity | " + " | ".join(lab(m) for m in MODELS if m in set(E.model)) + " |", "|---|---|" + "---|" * E.model.nunique()]
    ms = [m for m in MODELS if m in set(E.model)]
    for (c, q), g in E.groupby(["cohort", "quantity"], sort=False):
        g = g.set_index("model")
        f = "{:.3f}" if abs(g.est).max() < 1 else "{:.1f}"
        lines.append(f"| {COH[c]} | {q} | " + " | ".join(ci(g.loc[m].est, g.loc[m].lo, g.loc[m].hi, f) if m in g.index else "—" for m in ms) + " |")
    lines += ["", "**CT-RATE lungs by reconstruction kernel** (residual = predicted density − (1 + HU/1000), mean ± SD; emphysema-class fraction; raw LAA−950)", "",
              "| Model | Kernel | n | residual (g/cm³) | emphysema class | LAA−950 |", "|---|---|---|---|---|---|"]
    for _, r in K.iterrows():
        lines.append(f"| {lab(r.model)} | {r.kernel_id} | {r.n} | {r.resid_mean:+.3f} ± {r.resid_sd:.3f} | {r.pred_emph:.2f} | {r.laa950:.3f} |")
    (out / "p3_clinical.md").write_text("\n".join(lines) + "\n")


def matrix(Pv, out):
    Pv = Pv[Pv.metric.isin(["mae", "dice_all"])]
    lines = ["| Model | vs | Metric | COPD | LungLesions | LiverLesions |", "|---|---|---|---|---|---|"]
    for (m, ref, met), g in Pv.groupby(["model", "ref", "metric"], sort=False):
        g = g.set_index("cohort")
        f = "{:+.4f}" if met == "mae" else "{:+.3f}"
        cell = lambda c: (f"{f.format(g.loc[c].mean_diff)} [{f.format(g.loc[c].lo)}, {f.format(g.loc[c].hi)}] ({int(g.loc[c].n_better)}/{int(g.loc[c].n)})" if c in g.index else "—")
        lines.append(f"| {lab(m)} | {lab(ref)} | {met} | {cell('copd')} | {cell('lunglesions')} | {cell('liverlesions')} |")
    (out / "p3_matrix.md").write_text("\n".join(lines) + "\n")


def lesions(L, out):
    lines = ["| Model | Cohort | Diameter (mm) | n lesions (subjects) | median recovery or contrast [95% CI] | lesion-class recall | raw HU recovery |", "|---|---|---|---|---|---|---|"]
    for _, r in L.iterrows():
        lines.append(f"| {lab(r.model)} | {COH[r.cohort]} | {r.bin} | {r.n} ({r.n_subj}) | {ci(r['median'], r.lo, r.hi, '{:.3f}')} | {r.recall:.2f} | {'' if pd.isna(r.get('median_hu')) else f'{r.median_hu:.2f}'} |")
    (out / "p3_lesions.md").write_text("\n".join(lines) + "\n")


def main(rep11, rep10, out):
    rep11, rep10, out = Path(rep11), Path(rep10), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pers(pd.read_csv(rep11 / "pers_summary.csv"), out)
    calib(pd.read_csv(rep11 / "calibration_loo.csv"), out)
    clin(pd.read_csv(rep11 / "clin_effects.csv"), pd.read_csv(rep11 / "clin_kernel.csv"), out)
    matrix(pd.read_csv(rep11 / "paired_vs_ref.csv"), out)
    lesions(pd.read_csv(rep10 / "lesion_size_summary.csv"), out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
