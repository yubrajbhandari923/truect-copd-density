"""Subject-level splits for the independent TrueCT cohorts (LungLesions, LiverLesions); frozen BEFORE any model output.

Audit (reports/e05/cohort_audit/audit.md): no ID or anatomy overlap with COPD (lung lesions = a separate set of 67
COPDGene patients; liver = XCAT library), one phantom per ID, so a split by ID is a split by subject. 12403 (lung) has
no material table / LAC / pairing row: no density ground truth, excluded. Liver vf50/vm50 (XCAT reference anatomies)
kept in one split as a precaution. Stratified on the filename texture batch k (lung) and sex + batch (liver),
seeded shuffle within strata, then proportional allocation (TEST=11, VAL=10, rest TRAIN) (COPD used 46/10/11).
Usage: python make_cohort_splits.py reports/e05/cohort_audit/phantom_files.json configs/
"""
import json, re, sys
from pathlib import Path

import numpy as np

SEED = 20261210
files = json.load(open(sys.argv[1])); out = Path(sys.argv[2])


def split(ids, stratum, n_test=11, n_val=10, groups=()):
    rng = np.random.default_rng(SEED)
    units = [[i] for i in ids if not any(i in g for g in groups)] + [list(g) for g in groups]
    strata = {}
    for u in units:
        strata.setdefault(stratum(u[0]), []).append(u)
    order = []
    for k in sorted(strata):
        u = strata[k]; rng.shuffle(u); order += u
    res = dict(train=[], val=[], test=[])
    N = sum(len(u) for u in order)
    quota = dict(test=n_test, val=n_val, train=N - n_test - n_val)
    for j, u in enumerate(order):  # largest deficit vs proportional quota -> every split spans all strata evenly
        seen = sum(len(v) for v in res.values()) + len(u)
        tgt = max(quota, key=lambda k: quota[k] * seen / N - len(res[k]))
        res[tgt] += u
    return {k: sorted(v) for k, v in res.items()}


lung = files["LungLesions"]
lung_ids = sorted(i for i in lung if i != "12403")
batch = lambda i: int(re.search(r"textured_(?:liver_)?(\d+)_", lung[i][0]["file"]).group(1))
s = split(lung_ids, batch)
s.update(cohort="LungLesions", seed=SEED, excluded={"12403": "no material table, LAC or pairing row (no density truth)"},
         stratified_on="texture batch k from filename", note="independent subjects; COPD split untouched")
json.dump(s, open(out / "splits_lunglesions.json", "w"), indent=1)

liv = files["LiverLesions"]
key = lambda i: (liv[i][0]["file"].split("_")[0], int(re.search(r"liver_(\d+)_", liv[i][0]["file"]).group(1)))
s = split(sorted(liv), lambda i: key(i), groups=[("vf50", "vm50")])
s.update(cohort="LiverLesions", seed=SEED, excluded={}, stratified_on="sex + texture batch from filename",
         grouped=[["vf50", "vm50"]], highvasc_material_table=["pt142", "pt269", "pt476"])
json.dump(s, open(out / "splits_liverlesions.json", "w"), indent=1)
for c in ("lunglesions", "liverlesions"):
    d = json.load(open(out / f"splits_{c}.json")); print(c, {k: len(d[k]) for k in ("train", "val", "test")}, "val:", d["val"])
