"""E11.0 inventory and target QC for TRAIN/VAL subjects of all cohorts (cluster, light; never opens TEST data).

Per subject: split, target present, alignment r (CT vs ideal mu70 after registration), fitted slice scale s_z, recon
slices, valid (fully-inside-phantom) slices, valid fraction, CT vs mu70 r, voxel counts of every class in the training
cache (if built), exclusion reason. TEST subjects: only counted from the split file.
  python inventory.py <out.csv>
"""
import csv, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import CLASSES_EXT, COHORTS, EXCLUDED, split, target_dir  # noqa: E402
from prep import CACHE  # noqa: E402


def main(out):
    rows = []
    for c in COHORTS:
        sp = split(c)
        for part in ("train", "val"):
            for sid in sp[part]:
                d = target_dir(c, sid)
                r = dict(cohort=c, sid=sid, split=part, excluded=EXCLUDED.get(c, {}).get(sid, ""), target=(d / "meta.json").exists())
                if r["target"]:
                    m = json.load(open(d / "meta.json"))
                    r.update(alignment_r=m.get("alignment_r"), s_z=m.get("scale", [1])[0], recon_slices=m["recon_shape"][0],
                             valid_first=m["valid_slices"][0], valid_last=m["valid_slices"][1], valid_fraction=m.get("valid_fraction"),
                             ct_vs_mu70_r=m.get("ct_vs_mu70", {}).get("r"))
                cm = CACHE / c / sid / "meta.json"
                if cm.exists():
                    k = json.load(open(cm))
                    r.update(cache_voxels=k["n_eval_voxels"], cache_shape="x".join(map(str, k["shape"])))
                    for i, n in enumerate(k.get("class_counts", [])):
                        r[f"n_{CLASSES_EXT[i]}"] = n
                rows.append(r)
        rows.append(dict(cohort=c, sid="(test, not opened)", split="test", excluded=f"{len(sp['test'])} subjects"))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(len(rows), "rows")


if __name__ == "__main__":
    main(sys.argv[1])
