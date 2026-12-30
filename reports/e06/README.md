# E06.1 — Literature table of human tissue physical properties

`tissue_properties.csv` holds one row per tissue x source x variant: 127 rows, 22 tissue labels, 10 cited sources. The table is built by
`experiments/e06/build_tissue_table.py`. That script holds the transcribed values, plus `icrp110_tableB.json`, the ICRP 110
rows parsed from the PDF text. `experiments/e06/check_tissues.py` checks the table: mass fractions sum to 1 ± 0.01 and densities lie in 0.2–2.5 g/cm³.
New bib entries are in `refs_e06.bib`. `schneider_2000` is reused from `docs/report/references.bib`.

Conventions:
- Mass fractions are converted from source percent to fractions, with no renormalisation.
- `w_other` holds lumped elements that the source does not resolve: Schneider's "others" (Na, Mg, S, Cl, K, Fe), or Kanematsu's residual weight.
- `electron_density_computed` = ρ · Σ wᵢ Zᵢ/Aᵢ / 0.55508. It uses IUPAC standard atomic weights and NIST's water ⟨Z/A⟩ = 0.55508 with ρ_water = 1.000 g/cm³. It is only computed when the composition is fully resolved and a density is given. For a check, Kanematsu gives 0.952 for representative adipose; the formula gives 0.951 for the ICRP 110 adipose medium.
- Status `reference` covers standard-man and compilation values, including the Woodard & White #1/#2/#3 variants. `derived` covers Kanematsu's group averages. `measured` covers physical measurements on human material with n. `imaging-derived` covers in-vivo MRS.
- `density_sd` is empty everywhere: no accessible source reported an SD together with n.

## Sources and how they were accessed

| key | what it is | access |
|---|---|---|
| woodard_white_1986 | Primary compilation: 56 adult tissues, with composition variants #1–#3 for adipose tissue, heart, kidney, liver, mammary gland, muscle and skin | **Not read.** The OUP PDF was not retrievable (bot challenge). Values reach the table only through Schneider 2000 Tables 3–5. |
| white_woodard_hammond_1987 | Average soft-tissue and bone models (Br J Radiol 60:907) | Not read; cited by Schneider Table 5 for the skeletal tissues |
| schneider_2000 | Tables 3–5: 71 tissues with ρ, H/C/N/O/P/Ca and lumped "others", taken from WW86 and White 1987 | **Full text read** (IOP PDF) |
| icru_1992_report46 | ICRU 46 Table A1 | Not read (paywalled). Secondary: FitzGerald 2017 Table 1 (adult rows, full text) and the repo's spongiosa value (see below) |
| icru_1989_report44 | ICRU 44 tissue compositions | Secondary: NIST SRD 126 Table 2 (full web table) |
| icrp_2002_pub89 | ICRP 89: Tables 13.2 and 13.4 (compositions, no densities) and §9.2.10 (bone densities) | **Full text read** (PDF) |
| icrp_2009_pub110 | ICRP 110: Annex B Tables B.1/B.2 (53 phantom media, male and female, with density) and Table 4.1 (skeletal densities attributed to ICRU 46) | **Full text read** (PDF). Parsed by column position; every parsed medium sums to 100.0 %. |
| kanematsu_2016 | Representative tissues as mass-weighted averages of ICRP 110 media (Tables 2–3), with ρ, ρₑ/ρₑw and residual | **Full text read** (author manuscript, QST repository) |
| fitzgerald_2017 | Table 1 reprints ICRU 46 adult compositions | Full text read (open PMC/Wiley) |
| hubbell_seltzer_nist126 | NIST X-ray attenuation tables, Table 2 material constants (ICRU-44 tissues) | Full web table read |
| martin_1994_adipose | 6 male cadavers, whole-body adipose density from hydrostatic weighing | Abstract only (PubMed) |
| trudnowski_rico_1974 | Whole-blood specific gravity at 4 and 37 °C, n = 25 healthy volunteers | Abstract only |
| blanton_biggs_1968 | Fresh and embalmed compact and cancellous bone density, 107 specimens | Abstract only |
| szczepaniak_2005 | Distribution of hepatic triglyceride content by ¹H-MRS, Dallas Heart Study (n = 2349) | Excerpts of the full-text journal page read. Imaging-derived. |
| bolch_2010_osti | DOE/OSTI report used by `experiments/e05/cvit_assets.py` for ICRU 46 spongiosa 1.18 | Not re-read in E06. Its value is carried over with the e05 provenance note. |

Bib verification: the 14 entries were checked with `verify_bibtex`/`verify_reference` and against Crossref/DataCite/PubMed metadata (2026-12-30).
- 9 entries verified by DOI.
- The ICRU 44/46 "mismatches" are only the organisational author against the DOI records "Report 44"/"Report 46".
- NIST: DataCite lists Seltzer as first creator. The entry keeps NIST's usual "Hubbell & Seltzer" citation.
- ICRP 110 DOI `10.1016/j.icrp.2009.07.001` resolves to the publication's "Abstract" front-matter item, which is the DOI usually cited.
- Martin 1994 has no DOI. Its authors, volume and pages are confirmed by PubMed 8148928; OpenAIRE's author mismatch is an index artifact.
- WW86 pages are 1209–1218 (Crossref and PubMed). Kanematsu's reference list says 1209–1223.

## Cross-check against `experiments/e05/cvit_assets.py` (ICRU dict)

| e05 value | E06 finding |
|---|---|
| muscle 1.05, adipose #2 0.95, blood 1.06, liver 1.06, kidney 1.05 | Match FitzGerald/ICRU 46 and Schneider/WW86 #2 |
| cortical 1.92 | Matches ICRU 44 (NIST), Schneider and ICRP 110 Table 4.1 |
| lung 0.26 (QRM catalogue) | Supported by Schneider Table 3. Schneider labels the row "Lung, blood-filled" at ρ = 0.26, so the label looks swapped: 0.26 is inflated lung, and the deflated tissue is 1.05. |
| spongiosa 1.18 | Not independently confirmed. OSTI lists the report's author as Bolch W, while e05 says "Sinclair, Pafundi & Bolch". ICRP 110 spine spongiosa is 1.05–1.17. |

## Discrepancies between sources (same tissue)

- **Spleen:** 1.06 in ICRU 46 / WW86 against 1.04 in ICRP 110. **Liver:** 1.06 (ICRU 46, WW86 #2) against 1.05 (ICRP 110). **Kidney, heart and pancreas** agree to 0.01.
- **Liver composition:** ICRP 89 Table 13.2 gives C 18.6 / O 67.1, which matches no WW86 variant (#1 C 15.6, #2 C 13.9, #3 C 12.6). ICRP 110 uses C 13.0–13.1.
- **Cortical bone:**
  - ICRU 44/46 composition: H 3.4, C 15.5, O 43.5, P 10.3, Ca 22.5.
  - ICRP 110 "mineral bone": H 3.6, C 15.9, O 44.8, P 9.4, Ca 21.3.
  - ICRP 89 adult bone mineral: Ca 21.5, P 9.5.
  - Density: 1.92 in the compilations, 1.90 for "hydrated cortical bone, adult" in ICRP 89, and 1.85 measured on fresh compact bone (Blanton & Biggs).
- **Vertebral / trabecular bone:** the same label covers very different objects.
  - Marrow-containing spongiosa: ICRP 110 thoracic 1.074 (M) / 1.084 (F), lumbar 1.112 (M) / 1.171 (F).
  - Kanematsu heavy spongiosa: 1.136.
  - ICRU 46 spongiosa via e05: 1.18.
  - Whole vertebrae including the cortical shell (Schneider / White 1987): 1.30–1.42.
  - Measured fresh cancellous bone with marrow, site unspecified: 1.08.
  - ICRP 89 text: "≈1.1 (0.8–1.4)".
- **Lung:** 1.05 is the tissue alone. 0.26 is the WW86 inflated lung. 0.382 (M) and 0.385 (F) are ICRP 110 phantom averages, tissue plus air. Kanematsu's 0.384 is that average.
- **Adipose:** ICRP 110 gives C 58.8 / O 28.7 against ICRU #2 C 59.8 / O 27.8, a minor difference.
  - A secondary source found but **not used**, PMC3000503 Table 3, lists "adult #2" adipose with #3-like composition and ρ 0.99, which looks like a transcription error. This is why every secondary value here is cross-checked against a second source.
- **ICRP 89 minor elements:** the printed minor elements for fat, active marrow and inactive marrow are shifted relative to ICRU 46. For example, active marrow prints Na 0.1, Mg 0.2, P 0.2, S 0.2, whereas ICRU 46 red marrow has P 0.1, S 0.2, Cl 0.2, K 0.2. Table 13.4 has no K column, so a column offset is likely. Values are kept as printed and flagged in `notes`.
- **Blood:** reference 1.06 against the measured 1.0506 at 37 °C (1.0621 at 4 °C). The reference value is about 0.01 high for body temperature.

## Values that could NOT be obtained

- **Woodard & White 1986 itself**, so the following are missing:
  - water, lipid and protein fractions for every tissue;
  - the spread or ranges behind variants #1–#3, and how many studies each rests on;
  - WW86 electron densities;
  - full minor-element splits for the #1/#3 variants.
  
  Schneider lumps the minor elements. The only lipid and water values present are Schneider's text figures: adipose #3 fat 87 pp, small-intestine wall water 81 pp.
- **ICRU 46 Table A1 directly** (paywalled): there is no primary ICRU 46 row for lung, cortical bone, marrow, spongiosa, cartilage, stomach, heart or gallbladder bile. ICRU 44 via NIST covers lung, cortical bone, muscle, adipose and blood.
- **ICRP 89 tissue densities:** Table 13.x has none.
- **Measured variability with an SD and n:**
  - None of the four measured sources gives SD and n together in the accessible text.
  - Martin 1994 gives only a range (n = 6). Trudnowski gives a "95 % CI" (n = 25). Blanton gives means only, with n = 107 pooled.
  - Xavier et al. 2017 (Int J Spine Surg, PMC5375017) measured wet bulk density of T10 trabecular cores with marrow, but reports it only in a figure (mean ± SE), so it was not transcribed.
  - The full texts of the measured studies are needed for SDs.
- **Emphysematous lung:** no physical (non-CT) density or composition measurement was found. CT lung density is imaging-derived and was deliberately not added.
- **No measured mass density was found** for liver, spleen, kidney, heart, pancreas, stomach wall, skin or cartilage in human tissue. Duck (1990), *Physical Properties of Tissue*, is the likely compilation but was not accessible.
- **Liver fat** is represented only by MRS hepatic triglyceride content. That is a lipid fraction, not a density.
