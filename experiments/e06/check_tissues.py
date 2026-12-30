"""E06.1 sanity checks on reports/e06/tissue_properties.csv: mass fractions sum to 1 +/- 0.01, densities in 0.2-2.5,
then a compact per-tissue summary.  usage: uv run -q --no-project --with pandas python experiments/e06/check_tissues.py"""
from pathlib import Path

import pandas as pd

CSV = Path(__file__).resolve().parents[2] / "reports" / "e06" / "tissue_properties.csv"
df = pd.read_csv(CSV)
w = df[[c for c in df.columns if c.startswith("w_")]]
has_comp = w.notna().any(axis=1)
s = w.sum(axis=1)
bad_sum = df[has_comp & ((s - 1).abs() > 0.01)]
rho = df["mass_density_g_cm3"]
bad_rho = df[rho.notna() & ~rho.between(0.2, 2.5)]

print(f"{len(df)} rows, {df.tissue.nunique()} tissues, {df.source_key.nunique()} sources; "
      f"status counts: {df.status.value_counts().to_dict()}")
print(f"composition rows: {has_comp.sum()}; sum check |sum-1|<=0.01 fails: {len(bad_sum)}; "
      f"max |sum-1| = {(s[has_comp] - 1).abs().max():.4f}")
print(f"density rows: {rho.notna().sum()}; outside 0.2-2.5: {len(bad_rho)}")
for _, r in pd.concat([bad_sum, bad_rho]).iterrows():
    print("  FAIL:", r.tissue, "|", r.variant, "|", r.source_key)
ed = df.dropna(subset=["electron_density_rel_water", "electron_density_computed"])
if len(ed):
    print("source vs computed electron density:", (ed.electron_density_rel_water - ed.electron_density_computed).abs().max())

print("\nper-tissue summary (reference/derived densities; measured rows listed separately)")
print(f"{'tissue':22s} {'n':>3s} {'rho min':>8s} {'rho max':>8s} {'w_H range':>12s} {'w_C range':>12s}  sources")
for t, g in df.groupby("tissue"):
    ref = g[g.status.isin(["reference", "derived"])]
    rr = ref.mass_density_g_cm3.dropna()
    wh, wc = ref.w_H.dropna(), ref.w_C.dropna()
    f = lambda x, d=3: (f"{x.min():.{d}f}-{x.max():.{d}f}" if len(x) else "")
    print(f"{t:22s} {len(g):3d} {rr.min() if len(rr) else float('nan'):8.3f} {rr.max() if len(rr) else float('nan'):8.3f} "
          f"{f(wh):>12s} {f(wc):>12s}  {','.join(sorted(g.source_key.unique()))}")
    for _, m in g[g.status.isin(["measured", "imaging-derived"])].iterrows():
        val = m.mass_density_g_cm3 if pd.notna(m.mass_density_g_cm3) else m.density_range
        if pd.isna(val):
            val = f"lipid {m.lipid_frac}"
        print(f"{'':26s}[{m.status}] {m.variant}: {val} (n={m.n_samples}, {m.source_key})")
assert bad_sum.empty and bad_rho.empty, "checks failed"
