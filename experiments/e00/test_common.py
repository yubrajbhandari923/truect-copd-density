import importlib

import common
from truect.data import CLASSES


def _load(monkeypatch, cohort):
    monkeypatch.setenv("TRUECT_COHORT", cohort)
    return importlib.reload(common)


def test_cohort_paths_and_phantom_layout(monkeypatch, tmp_path):
    try:
        c = _load(monkeypatch, "liverlesions")
        assert c.OUT == c.WORK / "results/e05/cohorts/liverlesions"
        assert c.recon_dir("pt89") == c.SRC / "recons/dcm_recons_liver/dcm_recon_pt89"
        c.PH = tmp_path
        for n in ("female_pt89_1876_1376_836_textured_liver_3_x_flipped.bin", "male_pt893_1_2_3_y.bin"):
            (tmp_path / n).touch()
        assert c.phantom_file("pt89")[1] == (836, 1876, 1376)  # [z,y,x] = (c,a,b) for liver
        (tmp_path / "material_tables").mkdir()
        assert c.xlsx_path("pt89").name == "challenge_materials_liver_smeared_pt89.xlsx"
        (tmp_path / "material_tables/challenge_materials_liver_smeared_highvasc_pt89.xlsx").touch()
        assert c.xlsx_path("pt89").name == "challenge_materials_liver_smeared_highvasc_pt89.xlsx"

        c = _load(monkeypatch, "lunglesions")
        c.PH = tmp_path
        (tmp_path / "phantom_12752_1012_1444_1300_8bit_textured_1_lung_lesions_flipped.bin").touch()
        assert c.phantom_file("12752")[1] == (1300, 1444, 1012)  # [z,y,x] = (c,b,a) as COPD
        assert c.recon_dir("12752").name == "dcm_recon_12752" and c.recon_dir("12752").parent.name == "dcm_recons_lung_lesion"
        assert c.CLASSES_EXT[:19] == CLASSES and len(set(c.CLASSES_EXT)) == len(c.CLASSES_EXT)
    finally:
        monkeypatch.delenv("TRUECT_COHORT")
        c = importlib.reload(common)
        assert c.OUT == c.WORK / "results/e00" and c.PH == c.SRC / "phantoms/COPD"
