"""Organ definitions on the COPD phantom ontology and organ-level metrics from per-class accumulators.

The phantom has no heart, liver, kidney or diaphragm label: everything soft tissue that is not aorta, esophagus,
skin or fat is organ ID 4 'muscle' (checked on 10379: muscle voxels roughly double in the lower thorax, where heart
and liver are). 'vessel' is the pulmonary vessel tree (mean CT ~ -270 HU: partial volume with lung). Inside the
evaluation region 'air' is internal air only (organ ID 70: trachea/bronchi), because outside air (ID 0) is excluded.

Organ groups (anatomical, unions of the 19 classes) versus DukeSim materials (MC IDs): a material can span organs
(soft_tissue = muscle + esophagus + fissure; blood = aorta + vessel; rib_scapula_bone = ribs + scapulae; lung =
parenchyma + emphysema + 'lung' ID 6), so material Dice is not organ segmentation Dice.
"""
import numpy as np

from truect.data import CLASSES, MC_OF_CLASS, MATERIALS

C = len(CLASSES)
ci = CLASSES.index
ORGANS = {
    "lungs": ["lung_parenchyma", "emphysema", "lung", "fissure"],
    "emphysema": ["emphysema"],
    "pulmonary_vessels": ["vessel"],
    "airways": ["air"],
    "aorta": ["aorta"],
    "esophagus": ["esophagus"],
    "soft_tissue_muscle": ["muscle"],   # includes heart, liver and other unlabelled viscera in this phantom
    "body_fat": ["body"],
    "skin": ["skin"],
    "spine": ["spine_cortical", "spine_trabecular"],
    "ribs": ["ribs_cortical", "ribs_trabecular"],
    "scapulae": ["scapulas", "scapulas_trabecular"],
    "sternum": ["sternum", "sternum_trabecular"],
}
ORGAN_IDX = {k: [ci(c) for c in v] for k, v in ORGANS.items()}
MC = np.array(MC_OF_CLASS)


def accumulate(acc, cls, td, pd, pure, pc, nbins=300, hmax=3.0):
    """Add one slice (already restricted to the evaluation region) to per-class accumulators."""
    if not acc:
        z = lambda: np.zeros(C)
        acc.update(n=z(), n_pure=z(), st=z(), sp=z(), ae=z(), ae_pure=z(), err=z(), st_pure=z(), sp_pure=z(),
                   conf=np.zeros((C, C), np.int64), h_true=np.zeros((C, nbins), np.int64),
                   h_pred=np.zeros((C, nbins), np.int64))
    acc["n"] += np.bincount(cls, minlength=C)
    acc["n_pure"] += np.bincount(cls[pure], minlength=C)
    if pd is not None:
        e = pd - td
        acc["st"] += np.bincount(cls, td, C); acc["sp"] += np.bincount(cls, pd, C)
        acc["ae"] += np.bincount(cls, np.abs(e), C); acc["err"] += np.bincount(cls, e, C)
        acc["ae_pure"] += np.bincount(cls[pure], np.abs(e[pure]), C)
        acc["st_pure"] += np.bincount(cls[pure], td[pure], C); acc["sp_pure"] += np.bincount(cls[pure], pd[pure], C)
        b = lambda x: np.clip((x * nbins / hmax).astype(np.int64), 0, nbins - 1)
        acc["h_true"] += np.bincount(cls * nbins + b(td), minlength=C * nbins).reshape(C, nbins)
        acc["h_pred"] += np.bincount(cls * nbins + b(pd), minlength=C * nbins).reshape(C, nbins)
    if pc is not None:
        acc["conf"] += np.bincount(cls * C + np.minimum(pc, C - 1), minlength=C * C).reshape(C, C)
    return acc


def organ_table(acc, has_density=True, has_cls=True):
    """Organ-level metrics from accumulators. Density on the TRUE organ mask; Dice from the class confusion."""
    out = {}
    conf = acc["conf"]
    for org, idx in ORGAN_IDX.items():
        n = acc["n"][idx].sum()
        if n == 0:
            continue
        r = dict(n_voxels=int(n), boundary_fraction=float(1 - acc["n_pure"][idx].sum() / n))
        if has_density:
            npu = max(acc["n_pure"][idx].sum(), 1)
            ae_edge = acc["ae"][idx].sum() - acc["ae_pure"][idx].sum()
            r.update(true_mean=acc["st"][idx].sum() / n, pred_mean=acc["sp"][idx].sum() / n,
                     mae=acc["ae"][idx].sum() / n, bias=acc["err"][idx].sum() / n,
                     mae_pure=acc["ae_pure"][idx].sum() / npu,
                     mae_boundary=ae_edge / max(n - acc["n_pure"][idx].sum(), 1),
                     true_mean_pure=acc["st_pure"][idx].sum() / npu, pred_mean_pure=acc["sp_pure"][idx].sum() / npu)
            r["rel_bias"] = r["bias"] / r["true_mean"]
        if has_cls:
            tp = conf[np.ix_(idx, idx)].sum()
            r["organ_dice"] = 2 * tp / (conf[idx, :].sum() + conf[:, idx].sum())
            # material accuracy inside the true organ: predicted DukeSim material == true material
            same_mat = MC[None, :] == MC[idx][:, None]
            r["material_recall_in_organ"] = conf[idx][same_mat].sum() / n
            # where the organ's misclassified voxels go (top 3 predicted organs/classes)
            row = conf[idx].sum(0).astype(float)
            row[idx] = 0
            top = np.argsort(row)[::-1][:3]
            r["confused_with"] = {CLASSES[j]: row[j] / n for j in top if row[j] > 0}
        out[org] = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in r.items()}
    if has_cls:
        mats = {}
        for k in np.unique(MC):
            ids = np.flatnonzero(MC == k)
            tp = conf[np.ix_(ids, ids)].sum()
            mats[MATERIALS[int(k)]] = dict(dice=float(2 * tp / max(conf[ids, :].sum() + conf[:, ids].sum(), 1)),
                                           organs={CLASSES[i]: float(acc["n"][i] / max(acc["n"][ids].sum(), 1)) for i in ids})
        out["_materials"] = mats
    return out


def _selftest():
    acc = {}
    cls = np.array([ci("aorta")] * 4 + [ci("vessel")] * 4)
    pc = np.array([ci("aorta")] * 2 + [ci("vessel")] * 2 + [ci("vessel")] * 4)
    td = np.full(8, 1.06); pd = td + 0.01
    accumulate(acc, cls, td, pd, np.ones(8, bool), pc)
    t = organ_table(acc)
    assert abs(t["aorta"]["organ_dice"] - 2 * 2 / (4 + 2)) < 1e-9
    assert t["aorta"]["material_recall_in_organ"] == 1.0  # aorta->vessel is still 'blood'
    assert t["_materials"]["blood"]["dice"] == 1.0
    assert abs(t["aorta"]["bias"] - 0.01) < 1e-9 and abs(t["pulmonary_vessels"]["mae"] - 0.01) < 1e-9
    print("organs selftest ok")


if __name__ == "__main__":
    _selftest()
