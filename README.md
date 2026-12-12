# Operational carbon footprint of CT and MRI: data and analysis code

Data and analysis code for:

> **Scanner Numbers, Grid Carbon Intensity, and the Operational Carbon
> Footprint of CT and MRI: a Cross-Country Modelling Study.** (Manuscript in
> preparation)

The study has two parts.

1. **Global estimate.** The operational footprint of CT and MRI in 2021 is
   estimated from installed scanners in every country with scanner numbers
   (175 countries), with electricity use per scanner-year calibrated to
   published measurements of 49 scanners.
2. **Analysis of OECD health systems.** For health systems with examination
   data, electricity use is divided into fixed use per scanner and variable
   use per examination. The change from 2012 to 2021 is decomposed (LMDI-I)
   into contributions of scanner numbers, examinations per scanner, and grid
   carbon intensity, and scenarios are compared.

## Repository layout

```
data/external/          Committed source extracts (rows carry their source)
data/processed/         Derived examination panel and coverage record
scripts/                Panel construction, integrity check, global estimate
src/greenradiology/     Analysis package
outputs/analysis/data/  Derived datasets and results written by the pipeline
tests/                  Tests of the scanner fleet and global estimate modules
```

## Data provenance

| File | Source | Content |
| --- | --- | --- |
| `data/external/iaea_imagine_ct_mri.csv` | IAEA IMAGINE database (public dashboards, compiled on 6 December 2026) | CT and MRI scanner numbers by country |
| `data/external/oecd_diagnostic_exams.csv` | OECD Health Statistics, diagnostic exams | CT and MRI examinations per 1000 population |
| `data/external/oecd_scanner_density.csv`, `oecd_scanner_density_by_scope.csv` | OECD Health Statistics, medical technology | CT and MRI scanners per million population, by provider scope |
| `data/external/jpn_national_exams.csv` | MHLW NDB Open Data; Static Survey of Medical Institutions | Examination numbers for Japan |
| `data/external/tur_national_exams.csv` | Ministry of Health of Türkiye, Health Statistics Yearbooks | Examination numbers for Türkiye |
| `data/external/scanner_energy_measurements.csv` | Published metering studies (source in each row) | Electricity use per scanner-year of 17 CT and 32 MRI scanners |
| `data/external/ember_carbon_intensity_yearly.csv` | Ember | Grid carbon intensity for the OECD health systems |
| `data/external/owid_carbon_intensity_electricity.csv` | Our World in Data (Ember series) | Grid carbon intensity for the global estimate |
| `data/external/owid_global_population.csv`, `population.csv` | Our World in Data (UN World Population Prospects) | Population |
| `data/external/world_bank_income_groups.csv` | World Bank | Income groups |
| `data/external/national_scanner_counts.csv` | National sources (source in each row) | Scanner numbers for China and India used in a sensitivity analysis |
| `data/external/owid_electricity_trade.csv`, `global_co2_emissions.csv` | Our World in Data | Inputs to additional calculations run by the pipeline and not reported in the article |

SHA-256 checksums of the committed extracts are in
`data/external/MANIFEST.sha256`.

The scanner numbers in `iaea_imagine_ct_mri.csv` were compiled by the authors
from the public dashboards of the IMAGINE database of the International
Atomic Energy Agency (IAEA,
https://humanhealth.iaea.org/HHW/DBStatistics/IMAGINE.html) as displayed on
6 December 2026. The dashboards do not offer a data download and do not show
survey years. The file holds the country, its region, and the two scanner
numbers; an empty cell means that the dashboard showed no value. The IAEA is
the source of these numbers. It has not reviewed or endorsed this compilation
or the analysis, and the file is not an official IAEA data product. The
general terms of use of the IAEA website apply
(https://www.iaea.org/about/terms-of-use).

## Reproducing the analysis

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt

# 1) Check the committed extracts against their checksums
.venv/bin/python scripts/check_data_integrity.py

# 2) Rebuild the examination panel from the committed extracts (no network)
PYTHONPATH=src .venv/bin/python scripts/build_panel.py

# 3) Run the analysis (scanner fleet model and global estimate)
PYTHONPATH=src .venv/bin/python -m greenradiology.analysis
```

Step 3 takes about four minutes and writes the datasets in
`outputs/analysis/data/`. The committed copies of these files are the
outputs of this pipeline, and a rerun reproduces them to within
floating-point rounding. The code that draws the figures and renders the
tables of the article is not part of this repository.
`requirements.lock.txt` lists the package versions used.

Main outputs:

| File | Content |
| --- | --- |
| `global_fleet_summary.csv`, `global_fleet_income_groups.csv`, `global_fleet_country.csv` | Global estimate: totals, income groups, countries |
| `global_fleet_access_expansion.csv` | Scenario with higher scanner density |
| `global_fleet_sensitivity.csv`, `global_fleet_imagine_vs_oecd.csv` | Sensitivity analyses of the global estimate |
| `fleet_country_2021.csv`, `fleet_summary_2021.csv` | OECD health systems in 2021, with uncertainty intervals |
| `fleet_lmdi_2012_2021.csv` | Decomposition of change from 2012 to 2021 |
| `fleet_base_load_summary_2021.csv`, `fleet_sensitivity.csv`, `fleet_leave_one_out_2021.csv`, `fleet_leave_one_source_out.csv` | Lower bound and sensitivity analyses |
| `fleet_calibration.csv`, `fleet_base_load_inputs.csv` | Electricity use values |

The pipeline also writes outputs of an earlier examination-based analysis
(for example `lmdi_decomposition.csv`, `scenario_2030.csv`) and of
additional calculations that the article does not report.

## Tests

```bash
.venv/bin/pip install pytest
PYTHONPATH=src:. .venv/bin/python -m pytest -q tests
```

## Licence

Code is released under the MIT License (see `LICENSE`). The source extracts
remain subject to the terms of their original providers.
