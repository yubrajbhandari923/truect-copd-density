"""E06.1: build reports/e06/tissue_properties.csv from values transcribed from the sources (see reports/e06/README.md).

usage: python experiments/e06/build_tissue_table.py
Every number below was read from the cited table/section; nothing is interpolated. ICRP 110 Table B.1/B.2 rows were
parsed from the PDF text by column position (all parsed rows summed to 100.0 %) and stored in icrp110_tableB.json.
"""
import csv, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "reports" / "e06" / "tissue_properties.csv"
EL = ["H", "C", "N", "O", "Na", "Mg", "P", "S", "Cl", "K", "Ca", "Fe", "I"]
COLS = (["tissue", "variant", "source_key", "source_table", "status", "mass_density_g_cm3", "density_sd", "density_range",
         "n_samples", "population", "method", "electron_density_rel_water", "electron_density_computed"]
        + [f"w_{e}" for e in EL] + ["w_other", "water_frac", "lipid_frac", "protein_frac", "mineral_frac", "access", "notes"])
# Z/A with IUPAC standard atomic weights; water <Z/A> = 0.55508 (NIST SRD 126 Table 2)
ZA = {"H": 1 / 1.008, "C": 6 / 12.011, "N": 7 / 14.007, "O": 8 / 15.999, "Na": 11 / 22.990, "Mg": 12 / 24.305,
      "P": 15 / 30.974, "S": 16 / 32.06, "Cl": 17 / 35.45, "K": 19 / 39.098, "Ca": 20 / 40.078, "Fe": 26 / 55.845,
      "I": 53 / 126.904}
ZA_WATER = 0.55508
ROWS = []


def row(tissue, variant, key, table, status, rho=None, comp=None, other=None, access="", notes="", **kw):
    r = dict(tissue=tissue, variant=variant, source_key=key, source_table=table, status=status, mass_density_g_cm3=rho,
             access=access, notes=notes, **kw)
    if comp:  # percent by mass -> fraction
        for e, v in comp.items():
            r[f"w_{e}"] = round(v / 100, 5)
    if other is not None:
        r["w_other"] = round(other / 100, 5)
    # computed relative electron density only when the composition is fully resolved into elements
    if rho and comp and other is None:
        r["electron_density_computed"] = round(rho * sum(v / 100 * ZA[e] for e, v in comp.items()) / ZA_WATER, 4)
    ROWS.append(r)


def pct(*vals, cols=EL):
    return {e: v for e, v in zip(cols, vals) if v is not None}


# ---------------------------------------------------------------- Schneider et al. 2000, Tables 3-5 (full text read).
# Values there are "taken from Woodard and White (1986)" (Table 5 also White et al. 1987); "others" = Na,Mg,S,Cl,K,Fe lumped.
S_ACC = "full text read (reproduces woodard_white_1986 / white_woodard_hammond_1987)"
S_NOTE = "Composition as reprinted by Schneider 2000; w_other lumps Na, Mg, S, Cl, K, Fe. "
SC = ["H", "C", "N", "O", "P", "Ca"]
schneider = [  # tissue, variant (WW86 name), table, rho, H C N O P Ca, others, extra note
    ("lung_parenchyma", "Lung, blood-filled (WW86)", "Table 3", 0.26, (10.3, 10.5, 3.1, 74.9, 0.2, None), 1.0,
     "Label 'blood-filled' with rho 0.26 as printed; 0.26 is the inflated-lung density in ICRU 44/46 compilations while the deflated tissue is 1.05 (NIST ICRU-44)."),
    ("adipose_tissue", "Adipose tissue 3 (WW86 #3)", "Table 3", 0.93, (11.6, 68.1, 0.2, 19.8, None, None), 0.3,
     "Schneider text: fat = 87 pp for adipose tissue 3."),
    ("adipose_tissue", "Adipose tissue 2 (WW86 #2, mean)", "Table 3", 0.95, (11.4, 59.8, 0.7, 27.8, None, None), 0.3, ""),
    ("adipose_tissue", "Adipose tissue 1 (WW86 #1)", "Table 3", 0.97, (11.2, 51.7, 1.3, 35.5, None, None), 0.3, ""),
    ("small_intestine_wall", "Small intestine (wall)", "Table 3", 1.03, (10.6, 11.5, 2.2, 75.1, 0.1, None), 0.5,
     "Schneider text: water = 81 pp."),
    ("gallbladder_bile", "Gallbladder bile", "Table 3", 1.03, (10.8, 6.1, 0.1, 82.2, None, None), 0.8, ""),
    ("pancreas", "Pancreas", "Table 3", 1.04, (10.6, 16.9, 2.2, 69.4, 0.2, None), 0.7, ""),
    ("skeletal_muscle", "Muscle, skeletal 1 (WW86 #1)", "Table 3", 1.05, (10.1, 17.1, 3.6, 68.1, 0.2, None), 0.9, ""),
    ("stomach_wall", "Stomach", "Table 3", 1.05, (10.4, 13.9, 2.9, 72.1, 0.1, None), 0.6, ""),
    ("heart", "Heart 1 (WW86 #1)", "Table 3", 1.05, (10.3, 17.5, 3.1, 68.1, 0.2, None), 0.8, ""),
    ("kidney", "Kidney 1 (WW86 #1)", "Table 3", 1.05, (10.2, 16.0, 3.4, 69.3, 0.2, 0.1), 0.8, ""),
    ("heart", "Heart 2 (WW86 #2, mean)", "Table 3", 1.05, (10.4, 13.9, 2.9, 71.8, 0.2, None), 0.8, ""),
    ("kidney", "Kidney 2 (WW86 #2, mean)", "Table 3", 1.05, (10.3, 13.2, 3.0, 72.4, 0.2, 0.1), 0.8, ""),
    ("liver", "Liver 1 (WW86 #1)", "Table 3", 1.05, (10.3, 15.6, 2.7, 70.1, 0.3, None), 1.0, ""),
    ("skeletal_muscle", "Muscle, skeletal 2 (WW86 #2, mean)", "Table 3", 1.05, (10.2, 14.3, 3.4, 71.0, 0.2, None), 0.9, ""),
    ("skeletal_muscle", "Muscle, skeletal 3 (WW86 #3)", "Table 3", 1.05, (10.2, 11.2, 3.0, 74.5, 0.2, None), 0.9, ""),
    ("heart", "Heart 3 (WW86 #3)", "Table 3", 1.05, (10.4, 10.3, 2.7, 75.6, 0.2, None), 0.8, ""),
    ("kidney", "Kidney 3 (WW86 #3)", "Table 3", 1.05, (10.4, 10.6, 2.7, 75.2, 0.2, 0.1), 0.8, ""),
    ("liver", "Liver 2 (WW86 #2, mean)", "Table 4", 1.06, (10.2, 13.9, 3.0, 71.6, 0.3, None), 1.0, ""),
    ("spleen", "Spleen", "Table 4", 1.06, (10.3, 11.3, 3.2, 74.1, 0.3, None), 0.8, ""),
    ("heart", "Heart, blood filled", "Table 4", 1.06, (10.3, 12.1, 3.2, 73.4, 0.1, None), 0.9, ""),
    ("blood_whole", "Blood, whole", "Table 4", 1.06, (10.2, 11.0, 3.3, 74.5, 0.1, None), 0.9, ""),
    ("liver", "Liver 3 (WW86 #3)", "Table 4", 1.07, (10.1, 12.6, 3.3, 72.7, 0.3, None), 1.0, ""),
    ("skin", "Skin 1 (WW86 #1)", "Table 4", 1.09, (10.0, 25.0, 4.6, 59.4, 0.1, None), 0.9, ""),
    ("skin", "Skin 2 (WW86 #2, mean)", "Table 4", 1.09, (10.0, 20.4, 4.2, 64.5, 0.1, None), 0.8, ""),
    ("skin", "Skin 3 (WW86 #3)", "Table 4", 1.09, (10.1, 15.8, 3.7, 69.5, 0.1, None), 0.8, ""),
    ("yellow_marrow", "Yellow marrow", "Table 5", 0.98, (11.5, 64.4, 0.7, 23.1, None, None), 0.3, ""),
    ("mixed_marrow", "Yellow/red marrow (1:1)", "Table 5", 1.00, (11.0, 52.9, 2.1, 33.5, 0.1, None), 0.4,
     "Mixture defined by Schneider 2000, not a WW86 tissue."),
    ("red_marrow", "Red marrow", "Table 5", 1.03, (10.5, 41.4, 3.4, 43.9, 0.1, None), 0.7, ""),
    ("cartilage", "Cartilage", "Table 5", 1.1, (9.6, 9.9, 2.2, 74.4, 2.2, None), 1.7, ""),
    ("sternum_spongiosa", "Sternum", "Table 5", 1.25, (7.8, 31.6, 3.7, 43.8, 4.0, 8.5), 0.6, ""),
    ("vertebral_spongiosa", "D6, L3 incl. cartilage (male)", "Table 5", 1.3, (7.3, 26.5, 3.6, 47.3, 4.8, 9.8), 0.7,
     "Whole vertebra (incl. cortical shell and cartilage), not trabecular centrum only."),
    ("vertebral_spongiosa", "Whole vertebral column (male)", "Table 5", 1.33, (7.1, 25.8, 3.6, 47.2, 5.1, 10.5), 0.7,
     "Whole vertebral column, not trabecular centrum only."),
    ("vertebral_spongiosa", "D6, L3 excl. cartilage (male)", "Table 5", 1.33, (7.0, 28.7, 3.8, 43.7, 5.1, 11.1), 0.6,
     "Whole vertebra excl. cartilage."),
    ("vertebral_spongiosa", "C4 incl. cartilage (male)", "Table 5", 1.38, (6.6, 24.3, 3.7, 47.1, 5.7, 11.9), 0.7, ""),
    ("vertebral_spongiosa", "C4 excl. cartilage (male)", "Table 5", 1.42, (6.3, 26.1, 3.9, 43.6, 6.1, 13.3), 0.7, ""),
    ("rib", "Ribs 2nd, 6th (male)", "Table 5", 1.41, (6.4, 26.3, 3.9, 43.6, 6.0, 13.1), 0.7, "Whole rib specimen."),
    ("rib", "Ribs 10th (male)", "Table 5", 1.52, (5.6, 23.5, 4.0, 43.4, 7.2, 15.6), 0.7, "Whole rib specimen."),
    ("cortical_bone", "Cortical bone", "Table 5", 1.92, (3.4, 15.5, 4.2, 43.5, 10.3, 22.5), 0.6, ""),
]
for t, v, tab, rho, c, oth, n in schneider:
    lipid = 0.87 if v.startswith("Adipose tissue 3") else None
    water = 0.81 if t == "small_intestine_wall" else None
    row(t, v, "schneider_2000", tab, "reference", rho, pct(*c, cols=SC), oth, S_ACC, (S_NOTE + n).strip(),
        population="healthy adult (WW86 compilation)", method="literature compilation", lipid_frac=lipid,
        water_frac=water)

# ---------------------------------------------------------------- FitzGerald et al. 2017, Table 1 ("All data are from ICRU Report 46", adult)
F_COLS = ["Na", "P", "S", "Cl", "K", "Ca", "Fe"]
fitz = [
    ("adipose_tissue", "ICRU adipose #3", 0.93, (11.6, 68.1, 0.2, 19.8), (0.1, None, 0.1, 0.1, None, None, None)),
    ("adipose_tissue", "ICRU adipose #2", 0.95, (11.4, 59.8, 0.7, 27.8), (0.1, None, 0.1, 0.1, None, None, None)),
    ("blood_whole", "ICRU blood", 1.06, (10.2, 11.0, 3.3, 74.5), (0.1, 0.1, 0.2, 0.3, 0.2, None, 0.1)),
    ("kidney", "ICRU kidney (adult)", 1.05, (10.3, 13.2, 3.0, 72.4), (0.2, 0.2, 0.2, 0.2, 0.2, 0.1, None)),
    ("liver", "ICRU liver (adult)", 1.06, (10.2, 13.9, 3.0, 71.6), (0.2, 0.3, 0.3, 0.2, 0.3, None, None)),
    ("skeletal_muscle", "ICRU muscle (adult)", 1.05, (10.2, 14.3, 3.4, 71.0), (0.1, 0.2, 0.3, 0.1, 0.4, None, None)),
    ("pancreas", "ICRU pancreas (adult)", 1.04, (10.6, 16.9, 2.2, 69.4), (0.2, 0.2, 0.1, 0.2, 0.2, None, None)),
    ("skin", "ICRU skin (adult)", 1.09, (10.0, 20.4, 4.2, 64.5), (0.2, 0.1, 0.2, 0.3, 0.1, None, None)),
    ("spleen", "ICRU spleen (adult)", 1.06, (10.3, 11.3, 3.2, 74.1), (0.1, 0.3, 0.2, 0.2, 0.3, None, None)),
]
for t, v, rho, hcno, rest in fitz:
    comp = pct(*hcno, cols=["H", "C", "N", "O"]) | pct(*rest, cols=F_COLS)
    row(t, v, "icru_1992_report46", "Table A1 (via FitzGerald 2017 Table 1)", "reference", rho, comp, None,
        "secondary source: fitzgerald_2017 (Table 1, full text read)", "Mg column not printed in FitzGerald Table 1.",
        population="adult reference (ICRU 46)", method="literature compilation")

# ---------------------------------------------------------------- NIST SRD 126 Table 2 (ICRU-44 tissues; full web table read)
nist = [  # tissue, NIST name, rho, {Z: fraction}
    ("adipose_tissue", "Adipose Tissue (ICRU-44)", 0.95, {1: .114, 6: .598, 7: .007, 8: .278, 11: .001, 16: .001, 17: .001}),
    ("blood_whole", "Blood, Whole (ICRU-44)", 1.06, {1: .102, 6: .110, 7: .033, 8: .745, 11: .001, 15: .001, 16: .002, 17: .003, 19: .002, 26: .001}),
    ("cortical_bone", "Bone, Cortical (ICRU-44)", 1.92, {1: .034, 6: .155, 7: .042, 8: .435, 11: .001, 12: .002, 15: .103, 16: .003, 20: .225}),
    ("lung_parenchyma", "Lung Tissue (ICRU-44) (deflated tissue)", 1.05, {1: .103, 6: .105, 7: .031, 8: .749, 11: .002, 15: .002, 16: .003, 17: .003, 19: .002}),
    ("skeletal_muscle", "Muscle, Skeletal (ICRU-44)", 1.05, {1: .102, 6: .143, 7: .034, 8: .710, 11: .001, 15: .002, 16: .003, 17: .001, 19: .004}),
]
Z2E = {1: "H", 6: "C", 7: "N", 8: "O", 11: "Na", 12: "Mg", 15: "P", 16: "S", 17: "Cl", 19: "K", 20: "Ca", 26: "Fe"}
for t, v, rho, zf in nist:
    row(t, v, "icru_1989_report44", "NIST SRD 126 Table 2", "reference", rho, {Z2E[z]: f * 100 for z, f in zf.items()}, None,
        "secondary source: hubbell_seltzer_nist126 (Table 2, full web table read)",
        "NIST states tissue compositions were taken from ICRU Report 44 (1989).",
        population="adult reference (ICRU 44)", method="literature compilation")

# ---------------------------------------------------------------- ICRP 110 Annex B, Tables B.1 (male) / B.2 (female); full text read
I_MAP = {2: ("cortical_bone", "Mineral bone (cortical+trabecular bone tissue, marrow-free)"),
         15: ("rib", "Ribs, spongiosa"), 18: ("vertebral_spongiosa", "Thoracic spine, spongiosa"),
         19: ("vertebral_spongiosa", "Lumbar spine, spongiosa"), 21: ("sternum_spongiosa", "Sternum, spongiosa"),
         22: ("yellow_marrow", "Humeri and femora, upper halves, medullary cavity"), 26: ("cartilage", "Cartilage"),
         27: ("skin", "Skin"), 28: ("blood_whole", "Blood"), 29: ("skeletal_muscle", "Muscle tissue"),
         30: ("liver", "Liver"), 31: ("pancreas", "Pancreas"), 33: ("heart", "Heart"), 35: ("kidney", "Kidneys"),
         36: ("stomach_wall", "Stomach"), 37: ("small_intestine_wall", "Small intestine"), 39: ("spleen", "Spleen"),
         45: ("gallbladder_wall", "Gall bladder, pituitary gland, trachea, thymus, tonsils, ureters"),
         49: ("adipose_tissue", "Adipose tissue"), 50: ("lung_parenchyma", "Lung tissue (compressed lungs)")}
for r in json.load(open(HERE / "icrp110_tableB.json")):
    t, v = I_MAP[r["no"]]
    comp = {e: r[f"{e}{z}"] for e, z in [("H", 1), ("C", 6), ("N", 7), ("O", 8), ("Na", 11), ("Mg", 12), ("P", 15), ("S", 16),
                                         ("Cl", 17), ("K", 19), ("Ca", 20), ("Fe", 26), ("I", 53)] if f"{e}{z}" in r}
    tab = "Table B.1" if r["sex"] == "male" else "Table B.2"
    note = f"Medium no. {r['no']}."
    if r["no"] == 50:
        note += " Density is the phantom lung average incl. air (bronchiolar tissue + air), not tissue density."
    if r["no"] == 45:
        note += " Bulk soft-tissue medium assigned to the gallbladder (wall+contents), not bile."
    row(t, f"{v} ({r['sex']})", "icrp_2009_pub110", tab, "reference", r["Density"], comp, None, "full text read", note,
        population=f"ICRP adult reference {r['sex']}", method="reference phantom medium")
# ICRP 110 Table 4.1 densities "mass density values (ICRU, 1992)" for skeletal constituents
for t, v, rho in [("red_marrow", "Active bone marrow", 1.03), ("yellow_marrow", "Inactive bone marrow", 0.98),
                  ("cartilage", "Cartilage (skeletal)", 1.10), ("cortical_bone", "Mineral bone", 1.92)]:
    row(t, v, "icrp_2009_pub110", "Table 4.1", "reference", rho, access="full text read",
        notes="Density attributed in ICRP 110 to ICRU Report 46 (ICRU 1992).", population="adult reference",
        method="literature compilation")

# ---------------------------------------------------------------- ICRP 89 Tables 13.2 / 13.4 (no densities) + Section 9.2.10
P89 = "Table 13.2"
C132 = ["H", "C", "N", "O", "Na", "P", "S", "Cl", "K"]
icrp89 = [
    ("liver", "Liver", (10.3, 18.6, 2.8, 67.1, 0.2, 0.2, 0.3, 0.2, 0.3), {}),
    ("stomach_wall", "Stomach", (10.6, 11.5, 2.2, 75.1, 0.1, 0.1, 0.1, 0.2, 0.1), {}),
    ("small_intestine_wall", "Small intestine", (10.6, 11.5, 2.2, 75.1, 0.1, 0.1, 0.1, 0.2, 0.1), {}),
    ("gallbladder_wall", "Gallbladder (composition assigned to bulk soft tissue)", (10.5, 25.6, 2.7, 60.2, 0.1, 0.2, 0.3, 0.2, 0.2), {}),
    ("pancreas", "Pancreas", (10.6, 16.9, 2.2, 69.4, 0.2, 0.2, 0.1, 0.2, 0.2), {}),
    ("blood_whole", "Blood", (10.2, 11.0, 3.3, 74.5, 0.1, 0.1, 0.2, 0.3, 0.2), {"Fe": 0.1}),
    ("heart", "Heart", (10.4, 13.9, 2.9, 71.8, 0.1, 0.2, 0.2, 0.2, 0.3), {}),
    ("adipose_tissue", "Fat", (11.4, 59.8, 0.7, 27.8, 0.1, 0.1, 0.1, None, None), {}),
    ("skin", "Skin", (10.0, 20.4, 4.2, 64.5, 0.2, 0.1, 0.2, 0.3, 0.1), {}),
    ("skeletal_muscle", "Muscle", (10.2, 14.3, 3.4, 71.0, 0.1, 0.2, 0.3, 0.1, 0.4), {}),
    ("lung_parenchyma", "Lung", (10.3, 10.5, 3.1, 74.9, 0.2, 0.2, 0.3, 0.3, 0.2), {}),
    ("spleen", "Spleen", (10.3, 11.3, 3.2, 74.1, 0.1, 0.3, 0.2, 0.2, 0.3), {}),
    ("kidney", "Kidneys", (10.3, 13.2, 3.0, 72.4, 0.2, 0.2, 0.2, 0.2, 0.2), {"Ca": 0.1}),
]
N89 = "ICRP 89 gives no density with this table; composition 'based on composition data tabulated in Report 46'."
for t, v, c, extra in icrp89:
    note = N89
    if t == "liver":
        note += " Differs from ICRU 46 adult liver #2 (C 13.9, O 71.6) - C 18.6 / O 67.1 here."
    if t == "adipose_tissue":
        note += " Printed minor elements Na/P/S (ICRU 46 adipose #2 has Na/S/Cl) - possible column offset in the printed table."
    row(t, v, "icrp_2002_pub89", P89, "reference", None, pct(*c, cols=C132) | extra, None, "full text read", note,
        population="children and adults (not newborn)", method="literature compilation")
C134 = ["H", "C", "N", "O", "Na", "Mg", "P", "S", "Cl", "Ca", "Fe"]
for t, v, c in [("red_marrow", "Active marrow", (10.5, 41.4, 3.4, 43.9, 0.1, 0.2, 0.2, 0.2, None, None, 0.1)),
                ("yellow_marrow", "Inactive marrow", (11.5, 64.4, 0.7, 23.1, 0.1, None, 0.1, 0.1, None, None, None)),
                ("cartilage", "Cartilage", (9.6, 9.9, 2.2, 74.4, 0.5, None, 2.2, 0.9, 0.3, None, None)),
                ("cortical_bone", "Bone mineral, adult", (3.5, 16, 4.2, 44.5, 0.3, 0.2, 9.5, 0.3, None, 21.5, None))]:
    note = "No density in this table; skeleton data from ICRP Publication 70."
    if "marrow" in t:
        note += (" Printed minor elements differ from ICRU 46 marrow (red: P0.1 S0.2 Cl0.2 K0.2 Fe0.1; yellow: Na0.1 S0.1 Cl0.1)"
                 " - table has no K column, possible column offset.")
    row(t, v, "icrp_2002_pub89", "Table 13.4", "reference", None, pct(*c, cols=C134), None, "full text read", note,
        population="adult reference", method="literature compilation")
row("cortical_bone", "Hydrated cortical bone, adult", "icrp_2002_pub89", "Section 9.2.10 (reference values table)", "reference",
    1.90, access="full text read", population="adult reference", method="literature review",
    notes="Text: fresh marrow-free bone typically 1.9-2.0 g/cm3; dry mineralised matrix ~2.3; whole fresh skeleton ~1.3.")
row("vertebral_spongiosa", "Trabecular bone with marrow (any site), typical", "icrp_2002_pub89", "Section 9.2.10 para 434",
    "reference", 1.1, density_range="0.8-1.4", access="full text read", population="adult", method="literature review",
    notes="'of the order of 1.1 (0.8-1.4) g/cm3'; generic trabecular bone, not vertebra-specific; no n.")

# ---------------------------------------------------------------- Kanematsu et al. 2016, Tables 2-3 (author manuscript, full text read)
K_ACC = "full text read (author manuscript, QST repository)"
for t, v, rho, ne, c, res in [
        ("lung_parenchyma", "Representative 'Lung' (no. 2)", 0.384, 0.380, (10.3, 10.7, 3.2, 74.6, 0.2, 0.0), 1.0),
        ("adipose_tissue", "Representative 'Adipose/Marrow' (no. 5)", 0.950, 0.952, (11.40, 58.92, 0.74, 28.64, 0.00, 0.00), 0.30),
        ("skeletal_muscle", "Representative 'Muscle/General' (no. 6)", 1.049, 1.040, (10.25, 14.58, 3.20, 70.87, 0.21, 0.02), 0.87),
        ("vertebral_spongiosa", "Representative 'Heavy Spongiosa' (no. 8)", 1.136, 1.115, (9.30, 39.15, 2.22, 41.71, 2.36, 4.60), 0.66),
        ("cortical_bone", "Representative 'Mineral Bone' (no. 9)", 1.92, 1.784, (3.6, 15.9, 4.2, 44.8, 9.4, 21.3), 0.8)]:
    row(t, v, "kanematsu_2016", "Tables 2-3", "derived", rho, pct(*c, cols=SC), res, K_ACC,
        "Mass-weighted average of ICRP 110 media grouped by density; w_other = residual weight (mean residual Z in source)."
        + (" Heavy spongiosa = all spongiosa sites, not vertebra only." if "Spongiosa" in v else ""),
        electron_density_rel_water=ne, population="ICRP 110 reference male+female", method="group average of reference media")

# ---------------------------------------------------------------- measured / imaging-derived population data
row("adipose_tissue", "Whole-body dissected adipose tissue, per cadaver", "martin_1994_adipose", "Abstract", "measured",
    density_range="0.925-0.970", n_samples=6, population="male unembalmed cadavers (adiposity 17.8-43.9 %)",
    method="dissection + hydrostatic weighing of all adipose tissue", access="abstract only",
    notes="No mean/SD in abstract. Lipid fraction 0.54-0.85 derived with F = 6.256/D - 5.912 (assumed component densities).")
row("blood_whole", "Whole blood at 37 C", "trudnowski_rico_1974", "Abstract", "measured", 1.0506,
    density_range="1.0475-1.0537 (reported '95% confidence interval')", n_samples=25, population="healthy volunteers",
    method="gravimetric specific gravity", access="abstract only",
    notes="Specific gravity relative to water at 4 C (= g/cm3 to <1e-4). At 4 C: 1.0621 (1.0590-1.0652). Hct 40-56 %; weak non-significant Hct trend.")
row("cortical_bone", "Fresh compact bone", "blanton_biggs_1968", "Abstract", "measured", 1.85, n_samples="107 (all groups)",
    population="human cadaver bone specimens", method="specimen weight / volume", access="abstract only",
    notes="Mean only; n=107 covers fresh+embalmed compact+cancellous; per-group n and SD not in abstract. Embalmed compact: 1.85.")
row("vertebral_spongiosa", "Fresh cancellous bone with marrow (site unspecified)", "blanton_biggs_1968", "Abstract",
    "measured", 1.08, n_samples="107 (all groups)", population="human cadaver bone specimens",
    method="specimen weight / volume", access="abstract only",
    notes="Marrow intact. Site not vertebra-specific in abstract. Embalmed cancellous: 1.09. Large intra-bone variation noted.")
row("liver", "Hepatic triglyceride content, Dallas Heart Study (all)", "szczepaniak_2005", "Results", "imaging-derived",
    n_samples=2349, population="urban US population-based sample", method="1H-MRS hepatic triglyceride content",
    lipid_frac=0.0469, access="full text (journal page excerpts read)",
    notes="lipid_frac = median HTGC (% wet weight). Percentiles 5/25/75/95: 0.99/2.74/8.56/22.86 %. 95th pct in 345 subjects without risk factors: 5.56 %. Not a density measurement.")

# ---------------------------------------------------------------- repo cross-check value (experiments/e05/cvit_assets.py ICRU dict)
row("vertebral_spongiosa", "Spongiosa (adult; 33% cortical bone + 67% marrow by mass) as quoted from ICRU 46 Table A1",
    "icru_1992_report46", "Table A1 (via bolch_2010_osti)", "reference", 1.18,
    access="secondary source: bolch_2010_osti (as recorded in experiments/e05/cvit_assets.py; not re-read in E06)",
    population="adult reference", method="literature compilation",
    notes="cvit_assets.py attributes the report to 'Sinclair, Pafundi & Bolch'; OSTI lists Bolch W as author.")

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, COLS)
    w.writeheader()
    for r in sorted(ROWS, key=lambda r: (r["tissue"], r["source_key"], r["variant"])):
        w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in COLS})
print(f"{len(ROWS)} rows -> {OUT}")
