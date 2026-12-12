#!/usr/bin/env python3
"""Refresh two committed extracts used by the scanner fleet analysis.

1. data/external/oecd_scanner_density_by_scope.csv
   OECD medical technology dataflow: CT and MRI units per million population
   by provider scope (all providers, hospitals, ambulatory), 2005-2023, with
   the OECD observation status (A normal, B series break, D definition
   differs, E estimated).

2. data/external/owid_electricity_trade.csv
   Our World in Data energy dataset (electricity series compiled from Ember):
   electricity generation and net electricity imports (TWh) for the panel
   countries, and the generation carbon intensity of the European Union,
   2012-2021. Used only for the sensitivity analysis that assigns the
   European Union intensity to net imports.

Upstream sources revise historical values, so a refreshed extract may differ
from the committed one. Update data/external/MANIFEST.sha256 after a refresh.

Usage: PYTHONPATH=src python scripts/fetch_external_extracts.py
"""
import io
import urllib.request
from pathlib import Path

import pandas as pd

from greenradiology.oecd_devices import SCOPE_FILE, fetch_scanner_density_by_scope

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / "data" / "external"
PANEL = ROOT / "data" / "processed" / "panel_carbon_divide.csv"
TRADE_FILE = EXTERNAL / "owid_electricity_trade.csv"
OWID_ENERGY = "https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv"
EU_NAME = "European Union (27)"


def fetch_electricity_trade(start_year=2012, end_year=2021):
    request = urllib.request.Request(OWID_ENERGY, headers={"User-Agent": "research-client/1.0"})
    with urllib.request.urlopen(request, timeout=240) as response:
        owid = pd.read_csv(io.BytesIO(response.read()), low_memory=False)
    owid = owid[owid["year"].between(start_year, end_year)]
    codes = sorted(pd.read_csv(PANEL)["country_code"].unique())
    cols = ["year", "electricity_generation", "net_elec_imports", "carbon_intensity_elec"]
    countries = owid[owid["iso_code"].isin(codes)][["iso_code"] + cols].rename(
        columns={"iso_code": "country_code"})
    eu = owid[owid["country"] == EU_NAME][cols].assign(country_code="EU27")
    out = pd.concat([countries, eu], ignore_index=True).rename(columns={
        "electricity_generation": "generation_twh",
        "net_elec_imports": "net_imports_twh",
        "carbon_intensity_elec": "generation_gco2_per_kwh"})
    out["source"] = "OWID energy dataset (electricity series from Ember)"
    return out[["country_code", "year", "generation_twh", "net_imports_twh",
                "generation_gco2_per_kwh", "source"]].sort_values(["country_code", "year"])


def main():
    density = fetch_scanner_density_by_scope()
    density.to_csv(SCOPE_FILE, index=False)
    print(f"{SCOPE_FILE.name}: {len(density)} rows")
    trade = fetch_electricity_trade()
    trade.to_csv(TRADE_FILE, index=False)
    print(f"{TRADE_FILE.name}: {len(trade)} rows")


if __name__ == "__main__":
    main()
