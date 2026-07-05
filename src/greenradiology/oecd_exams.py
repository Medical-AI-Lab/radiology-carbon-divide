#!/usr/bin/env python3
"""OECD CT/MRI diagnostic-exam loader (exams per 1000 population).

Provides observed country-year CT and MRI examination rates (anchor window
2005-2023; observations outside the 2012-2021 analysis window serve as
interpolation anchors in scripts/build_panel.py) from the OECD
Data Explorer dataflow OECD.ELS.HD / DSD_HEALTH_PROC@DF_DIAG_EXAM
("Diagnostic exams"), unit "Exams per 1 000 persons".

Resolution order:
1. Committed cache: data/external/oecd_diagnostic_exams.csv
2. OECD SDMX API fetch, writing the cache

The tidy extract keeps every provider scope reported by the OECD
(Total, Hospitals, Providers of ambulatory healthcare) so that panel
construction (scripts/build_panel.py) can apply an explicit, documented
provider-preference rule and record which scope each country uses.

Cache columns: country_code, year, modality, provider, exams_per_1000,
source.
"""

import io
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_DATA = ROOT / "data" / "external"
EXAMS_FILE = EXTERNAL_DATA / "oecd_diagnostic_exams.csv"

SDMX_BASE = "https://sdmx.oecd.org/public/rest"
SDMX_AGENCY = "OECD.ELS.HD"
DATAFLOW = "DSD_HEALTH_PROC@DF_DIAG_EXAM"
DATAFLOW_VERSION = "1.1"

UNIT_LABEL = "Exams per 1 000 persons"
MODALITY_LABELS = {
    "Computed Tomography": "CT",
    "Magnetic Resonance Imaging (MRI)": "MRI",
}

REQUIRED_COLUMNS = {
    "country_code", "year", "modality", "provider", "exams_per_1000",
}


def _http_get(url, timeout=300):
    request = urllib.request.Request(url)
    # The OECD gateway rejects requests without a browser-like User-Agent.
    request.add_header(
        "User-Agent",
        "greenradiology-analysis/1.0 (research; python-urllib)",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def fetch_from_oecd(start_year=2005, end_year=2023):
    """Fetch CT/MRI exams per 1000 persons from the OECD SDMX API."""
    url = (
        f"{SDMX_BASE}/data/{SDMX_AGENCY},{DATAFLOW},{DATAFLOW_VERSION}/all"
        f"?startPeriod={start_year}&endPeriod={end_year}"
        f"&dimensionAtObservation=AllDimensions&format=csvfilewithlabels"
    )
    raw = _http_get(url)
    df = pd.read_csv(io.BytesIO(raw), low_memory=False)
    sub = df[
        (df["Unit of measure"] == UNIT_LABEL)
        & (df["Medical technology"].isin(MODALITY_LABELS))
    ].copy()
    sub["modality"] = sub["Medical technology"].map(MODALITY_LABELS)
    out = pd.DataFrame({
        "country_code": sub["REF_AREA"].astype(str).str.upper(),
        "year": sub["TIME_PERIOD"].astype(int),
        "modality": sub["modality"],
        "provider": sub["Provider"].astype(str),
        "exams_per_1000": pd.to_numeric(sub["OBS_VALUE"], errors="coerce"),
        "source": f"OECD SDMX {DATAFLOW} v{DATAFLOW_VERSION}",
    }).dropna(subset=["exams_per_1000"])
    out = out[out["country_code"].str.fullmatch(r"[A-Z]{3}")]
    out = (out.groupby(["country_code", "year", "modality", "provider"],
                       as_index=False)
              .agg({"exams_per_1000": "mean", "source": "first"})
              .sort_values(["country_code", "modality", "provider", "year"]))
    return out.reset_index(drop=True)


def load_exam_rates(start_year=2005, end_year=2023):
    """Load observed CT/MRI exam rates (cache first, then OECD SDMX)."""
    if EXAMS_FILE.exists():
        cached = pd.read_csv(EXAMS_FILE)
        if REQUIRED_COLUMNS.issubset(cached.columns):
            exams = cached.copy()
        else:
            raise ValueError(
                f"{EXAMS_FILE.name}: missing required columns "
                f"{sorted(REQUIRED_COLUMNS - set(cached.columns))}"
            )
    else:
        exams = fetch_from_oecd(start_year, end_year)
        EXTERNAL_DATA.mkdir(parents=True, exist_ok=True)
        exams.to_csv(EXAMS_FILE, index=False)
        print(f"  cached {EXAMS_FILE.name}: {len(exams)} rows")
    exams = exams[(exams["year"] >= start_year) & (exams["year"] <= end_year)]
    return exams.reset_index(drop=True)
