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


def subjects(cohort, part):
    assert part in ("train", "val"), "E11 never touches test subjects"
    return [s for s in split(cohort)[part] if s not in EXCLUDED.get(cohort, {})]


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
