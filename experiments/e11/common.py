"""E11 shared definitions: cohorts, splits, the shared 30-class ontology, target loading (TRAIN/VAL only).

Shared ontology = CLASSES_EXT of the cohort pipeline (experiment/e05-cohorts, experiments/e00/common.py): the 19 COPD
classes in their original order, then cohort-only classes. Each name is one phantom material/anatomy class; no class
is merged with another because of similar density. Contrast (iodine) is not a class: it is a property of the voxel's
material, recorded per organ ID from the material tables (iodine_fraction()).
"""
import json
from pathlib import Path

import numpy as np

from truect.data import CLASSES, ROOT, WORK
from truect.data import load as load_copd
from truect.data import split as split_copd

CLASSES_EXT = CLASSES + ['lung_lesion', 'liver', 'liver_lesion', 'pancreas', 'stomach', 'spleen', 'gall_bladder',
                         'kidney', 'small_intestine', 'bronchi_wall', 'cartilage']
assert len(CLASSES_EXT) == 30
COHORTS = ("copd", "lunglesions", "liverlesions")
ARR = ("ct", "density", "cls", "purity", "organ_pt", "valid")
# Decided from the alignment fit before any model output (state/experiments/e05.md): wrong flips, s_z 0.78, r 0.906.
EXCLUDED = {"liverlesions": {"pt93": "registration failed (job 212818)"}}


def split(cohort):
    if cohort == "copd":
        return split_copd()
    return json.load(open(ROOT / f"configs/splits_{cohort}.json"))


def qc(cohort, sid):
    """Registration QC from the alignment fit only (decided before any E11 model output; same criteria that excluded
    pt93): target exists, flips equal the cohort's majority, slice scale within 5 % of 1 or 2 (0.6 / 1.2 mm slices), alignment
    r >= 0.93. Returns '' if OK, else the reason."""
    m = target_dir(cohort, sid) / "meta.json"
    if not m.exists():
        return "no target (alignment/target build failed)"
    m = json.load(open(m))
    ref = _QC_REF.get(cohort) or _qc_ref(cohort)
    if list(m["flips"]) != ref["flips"]:
        return f"orientation flips {m['flips']} != cohort {ref['flips']}"
    # revised 2026-12-30 before any E11 model output: LiverLesions recons come with ~0.6 mm (s_z 1, 6 train subjects,
    # r 0.987-0.996, full phantom length reconstructed) and ~1.2 mm slices (s_z 2); a cohort-median rule wrongly
    # rejected the first group. Accept s_z within 5 % of 1 or 2.
    if min(abs(m["scale"][0] - 1), abs(m["scale"][0] / 2 - 1)) > 0.05:
        return f"slice scale {m['scale'][0]:.3f} (neither ~1 nor ~2)"
    if m.get("alignment_r", 1) < 0.93:
        return f"alignment r {m['alignment_r']:.3f} < 0.93"
    return ""


_QC_REF = {}


def _qc_ref(cohort):
    from collections import Counter
    ms = [json.load(open(target_dir(cohort, s) / "meta.json")) for p in ("train", "val") for s in split(cohort)[p]
          if (target_dir(cohort, s) / "meta.json").exists()]
    _QC_REF[cohort] = dict(flips=list(Counter(tuple(m["flips"]) for m in ms).most_common(1)[0][0]),
                           s_z=float(np.median([m["scale"][0] for m in ms])))
    return _QC_REF[cohort]


def subjects(cohort, part, use_qc=True):
    assert part in ("train", "val"), "E11 never touches test subjects"
    out = [s for s in split(cohort)[part] if s not in EXCLUDED.get(cohort, {})]
    return [s for s in out if not qc(cohort, s)] if use_qc else out


def target_dir(cohort, sid):
    return WORK / "results/e00/targets" / sid if cohort == "copd" else WORK / "results/e05/cohorts" / cohort / "targets" / sid


def load(cohort, sid, names=ARR):
    """Arrays (memmaps) + meta with 'classes' (index list, prefix of CLASSES_EXT) and 'scale' (slice-axis s_z)."""
    sp = split(cohort)
    assert sid in sp["train"] or sid in sp["val"], (cohort, sid, "not train/val")
    if cohort == "copd":
        t, meta = load_copd(sid, names)
        return t, dict(meta, classes=CLASSES)
    d = target_dir(cohort, sid)
    meta = json.load(open(d / "meta.json"))
    assert meta["classes"] == CLASSES_EXT[:len(meta["classes"])], (cohort, sid, "class list mismatch")
    return {n: np.load(d / f"{n}.npy", mmap_mode="r") for n in names}, meta
