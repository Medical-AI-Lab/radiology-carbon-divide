# The Radiology Carbon Divide

Data and analysis code for:

> **The Radiology Carbon Divide: a Cross-National Accounting and Scenario
> Analysis of CT and MRI Operational Carbon in 29 OECD Health Systems,
> 2012-2021.** (Under review)

The study estimates population-normalised operational CT/MRI carbon
footprints (examinations per 1000 population × per-examination electricity
use × electricity-grid carbon intensity) for 29 OECD health systems,
2012-2021, and decomposes cross-national differences and within-country
change into activity, energy-intensity, and grid components.

## Repository layout

```
data/external/     Committed source extracts (each row carries its source URL)
data/processed/    Derived analysis panel + coverage audit
scripts/           Panel construction pipeline
src/greenradiology Analysis pipeline (figures, tables, statistics)
outputs/analysis/data/key_numbers.json   Ledger of headline numbers as published
```

## Data provenance

| File | Source | Notes |
| --- | --- | --- |
| `data/external/oecd_diagnostic_exams.csv` | OECD Health Statistics, `OECD.ELS.HD,DSD_HEALTH_PROC@DF_DIAG_EXAM` (SDMX API) | CT/MRI examinations per 1000 population, 2005-2023, all provider scopes |
| `data/external/oecd_scanner_density.csv` | OECD Health Statistics (medical technology) | CT/MRI scanners per million population (utilisation sensitivity) |
| `data/external/jpn_national_exams.csv` | MHLW NDB Open Data (1st-8th eds); Static Survey of Medical Institutions | Japan examination counts; per-row source URLs |
| `data/external/tur_national_exams.csv` | Republic of Türkiye Ministry of Health, Health Statistics Yearbooks 2012-2021 | Hospital-scope examination counts; archived per-row URLs |
| `data/external/ember_carbon_intensity_yearly.csv` | Ember yearly electricity data API | Grid carbon intensity (gCO2/kWh) |
| `data/external/owid_carbon_intensity_electricity.csv` | Our World in Data grapher mirror of the Ember series | Fallback used for Chile |
| `data/external/population.csv` | Our World in Data grapher population series (UN World Population Prospects compilation); each row carries its source, with World Bank WDI for the Japan 2011 anchor | Population denominators |

SHA-256 checksums of the committed extracts are listed in
`data/external/MANIFEST.sha256`.

The derived panel (`data/processed/panel_carbon_divide.csv`) flags every
imputed examination-rate cell (`ct_imputed`, `mri_imputed`; 16/580 cells,
2.8%) and records each country's reporting scope (`provider_scope`: Total,
Hospitals, Ambulatory for Hungary, National for Japan/Turkey).
`data/processed/panel_coverage.csv` documents, for every OECD member and
modality, the observed years and the inclusion decision with its reason.

## Reproducing the analysis

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt

# 1) Rebuild the panel from the committed extracts (no network needed)
.venv/bin/python scripts/build_panel.py

# 2) Run the full analysis (figures, tables, statistics)
PYTHONPATH=src .venv/bin/python -m greenradiology.analysis --skip-map
```

Outputs are written under `outputs/`. Headline values can be compared
against `outputs/analysis/data/key_numbers.json`, which records every
manuscript number with its bootstrap interval where applicable.

Inclusion rules (both modalities ≥6 observed in-window years; interior
gaps interpolated across brackets ≤3 years using 2005-2023 anchors; edge
fill ≤1 year; all imputations flagged) are implemented and documented in
`scripts/build_panel.py`.

## Licences

- **Code** (`scripts/`, `src/`): MIT License (see `LICENSE`).
- **Committed data extracts**: remain subject to the terms of their
  original providers — OECD (OECD terms of use), Ember and Our World in
  Data (CC BY 4.0), World Bank (CC BY 4.0), MHLW open data (Government of
  Japan Standard Terms of Use, CC BY 4.0-compatible), Türkiye Ministry of
  Health yearbooks (cited factual statistics). Please attribute the
  original sources listed above when reusing the extracts.
