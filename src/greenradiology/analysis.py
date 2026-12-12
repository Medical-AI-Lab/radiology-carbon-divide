#!/usr/bin/env python3
"""
The Radiology Carbon Divide
==============================
Carbon-aware imaging across OECD health systems.

Data sources:
  - OECD Health Statistics: CT/MRI exams per 1,000 population (national
    sources for Japan and Turkey; see data/external/ and Supp Table 1)
  - Ember: country-year electricity carbon intensity (OWID mirror for Chile)
  - OECD medical technology: CT/MRI scanner density (utilisation sensitivity)
  - OWID grapher population (UN World Population Prospects compilation)

Output: analysis data. The code that draws the figures and renders the tables of
the article is not part of this repository.
"""

import argparse
import json
import os
import urllib.parse
import urllib.request
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from pathlib import Path

from greenradiology.oecd_devices import load_scanner_density

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
TMP = ROOT / "tmp"
PROCESSED_DATA = ROOT / "data" / "processed"
EXTERNAL_DATA = ROOT / "data" / "external"
OUTPUTS = ROOT / "outputs"
ANALYSIS_OUTPUTS = OUTPUTS / "analysis"
MANUSCRIPT_OUTPUTS = OUTPUTS / "manuscript"
OUTPUT_DATA = ANALYSIS_OUTPUTS / "data"
SUPPLEMENT = MANUSCRIPT_OUTPUTS / "supplement"
SUPPLEMENT_TABLES = SUPPLEMENT / "tables"


def ensure_output_dirs():
    """Create the output directory tree used by the analysis."""
    for path in [
        PROCESSED_DATA, EXTERNAL_DATA, OUTPUT_DATA, SUPPLEMENT_TABLES,
    ]:
        path.mkdir(parents=True, exist_ok=True)

COUNTRY_NAMES = {
    "AUS":"Australia","AUT":"Austria","BEL":"Belgium","CAN":"Canada",
    "CHL":"Chile","CZE":"Czechia","DNK":"Denmark","EST":"Estonia",
    "FIN":"Finland","FRA":"France","DEU":"Germany","GRC":"Greece",
    "HUN":"Hungary","ISL":"Iceland","IRL":"Ireland","ISR":"Israel",
    "ITA":"Italy","JPN":"Japan","KOR":"Korea","LVA":"Latvia",
    "LTU":"Lithuania","LUX":"Luxembourg","MEX":"Mexico","NLD":"Netherlands",
    "NZL":"New Zealand","NOR":"Norway","POL":"Poland","PRT":"Portugal",
    "SVK":"Slovakia","SVN":"Slovenia","ESP":"Spain","SWE":"Sweden",
    "CHE":"Switzerland","TUR":"Turkey","GBR":"United Kingdom","USA":"United States",
}

CLEAN_GRID_FLOOR = 20.0
OWID_GRID_FILE = EXTERNAL_DATA / "owid_carbon_intensity_electricity.csv"
EMBER_GRID_FILE = EXTERNAL_DATA / "ember_carbon_intensity_yearly.csv"
POPULATION_FILE = EXTERNAL_DATA / "population.csv"
LOCAL_ENV = ROOT / ".env"

# Per-examination electricity anchors. The 2021 anchors are the
# best-measured values (Heye et al., Radiology 2020, University Hospital
# Basel full-year metering): CT is all-state annual consumption amortised
# per examination (78,679 kWh / 23,712 examinations = 3.3), MRI is the
# directly reported active-state (room-time) mean (19.9). The
# measurement-boundary asymmetry is disclosed in the Methods.
CT_KWH_2021 = 3.3
MRI_KWH_2021 = 19.9
# Literature-mean anchors (Kouropoulos, J Urban Environ Eng 2018, Table 1):
# mixed-boundary per-examination means compiled from Heye 2017, Twomey
# 2012, and NREL 2014 for CT (5.53 +/- 31.55%) and from Herrmann 2012,
# COCIR 2012, and NREL 2014 for MRI (15.63 +/- 22.96%). Used as an
# anchor-choice sensitivity that perturbs both the level and the CT:MRI
# mix; these are not year-specific measurements.
CT_KWH_LITERATURE_MEAN = 5.5
MRI_KWH_LITERATURE_MEAN = 15.6
# Highest per-examination MRI value in the same compilation (NREL
# day-amortised unit); Monte Carlo upper corner.
MRI_KWH_LITERATURE_MAX = 25.8
# Roletto et al. (Eur Radiol Exp 2026) measured a 16.3% reduction in
# 10-year cumulative total energy between consecutive MRI scanner
# generations (Magnetom Aera -> Sola). Dividing the 2021 anchors by
# (1 - 0.163) yields earlier-generation anchors for the reference
# scenario; multiplying yields the 2030 efficiency sensitivity. The
# measured saving is predominantly idle/standby (-39% idle, -10%
# stand-by, -2% active), so applying it uniformly to the anchors is an
# analytic assumption, stated as such in the Methods.
GENERATIONAL_EFFICIENCY_SAVING = 0.163
CT_KWH_EARLIER_GENERATION = 3.9    # 3.3 / (1 - 0.163) = 3.94
MRI_KWH_EARLIER_GENERATION = 23.8  # 19.9 / (1 - 0.163) = 23.78
CT_KWH_2030_EFFICIENCY_SENSITIVITY = 2.8    # 3.3 * (1 - 0.163) = 2.76
MRI_KWH_2030_EFFICIENCY_SENSITIVITY = 16.7  # 19.9 * (1 - 0.163) = 16.66

ENERGY_INTENSITY_SCENARIOS = {
    "constant_2021": {
        "label": "Primary (constant 2021)",
        "role": "Primary",
        "ct_start": CT_KWH_2021,
        "ct_end": CT_KWH_2021,
        "mri_start": MRI_KWH_2021,
        "mri_end": MRI_KWH_2021,
    },
    "literature_mean": {
        "label": "Sensitivity (literature-mean anchors)",
        "role": "Sensitivity",
        "ct_start": CT_KWH_LITERATURE_MEAN,
        "ct_end": CT_KWH_LITERATURE_MEAN,
        "mri_start": MRI_KWH_LITERATURE_MEAN,
        "mri_end": MRI_KWH_LITERATURE_MEAN,
    },
    "generational_efficiency": {
        "label": "Reference scenario (generational efficiency)",
        "role": "Reference scenario",
        "ct_start": CT_KWH_EARLIER_GENERATION,
        "ct_end": CT_KWH_2021,
        "mri_start": MRI_KWH_EARLIER_GENERATION,
        "mri_end": MRI_KWH_2021,
    },
}

def format_p_value(p):
    """Format p values for compact display."""
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


# Registry of headline numbers cited in the manuscript prose. Each analysis
# records its citable estimates here; emit_key_numbers() writes the registry
# so manual transcription into manuscript/*.md can be checked mechanically
# (scripts/check_manuscript_numbers.py).
KEY_NUMBERS = {}


def record_key_number(name, value, lo=None, hi=None, unit="", formatted=None,
                      patterns=None, source=""):
    """Register a headline number cited in the manuscript.

    `formatted` is the exact rendering expected in the English prose;
    `patterns` lists alternate renderings (e.g. Japanese full-width variants)
    that also count as a match when checking the manuscript.
    """
    def _clean(x):
        return None if x is None else float(x)

    KEY_NUMBERS[name] = {
        "value": _clean(value),
        "lower_95": _clean(lo),
        "upper_95": _clean(hi),
        "unit": unit,
        "formatted": formatted,
        "patterns": list(patterns or []),
        "source": source,
    }


def emit_key_numbers():
    """Write the key-number registry as JSON (canonical) and CSV (diffable)."""
    path_json = OUTPUT_DATA / "key_numbers.json"
    with open(path_json, "w") as f:
        json.dump(KEY_NUMBERS, f, indent=2, ensure_ascii=False, sort_keys=True)
    rows = [
        {"name": k, **{c: v[c] for c in
                       ["value", "lower_95", "upper_95", "unit", "formatted", "source"]}}
        for k, v in sorted(KEY_NUMBERS.items())
    ]
    pd.DataFrame(rows).to_csv(OUTPUT_DATA / "key_numbers.csv", index=False)
    print(f"  key_numbers.json ({len(KEY_NUMBERS)} entries)")


def load_ember_api_key():
    """Load an Ember API key from the environment or a repo-local .env."""
    key = os.environ.get("EMBER_API_KEY")
    if key:
        return key
    if not LOCAL_ENV.exists():
        return None
    for line in LOCAL_ENV.read_text().splitlines():
        if not line.startswith("EMBER_API_KEY="):
            continue
        return line.split("=", 1)[1].strip().strip("'\"")
    return None


def fetch_ember_grid_intensity(country_codes, start_year=2012, end_year=2021):
    """Fetch yearly country electricity carbon intensity from Ember API."""
    api_key = load_ember_api_key()
    if not api_key:
        return None
    rows = []
    for code in sorted(country_codes):
        params = urllib.parse.urlencode({
            "entity_code": code,
            "start_date": str(start_year),
            "end_date": str(end_year),
            "api_key": api_key,
        })
        url = f"https://api.ember-energy.org/v1/carbon-intensity/yearly?{params}"
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                payload = json.loads(response.read())
        except Exception as exc:
            print(f"  Ember grid fetch failed for {code}: {exc}")
            return None
        for item in payload.get("data", payload if isinstance(payload, list) else []):
            value = item.get("emissions_intensity_gco2_per_kwh")
            if value is None:
                continue
            rows.append({
                "country_code": item.get("entity_code", code),
                "year": int(str(item.get("date"))[:4]),
                "grid_gco2_measured": float(value),
                "grid_source": "Ember API carbon-intensity/yearly",
            })
    if not rows:
        return None
    grid = pd.DataFrame(rows).drop_duplicates(["country_code", "year"])
    grid.to_csv(EMBER_GRID_FILE, index=False)
    return grid[["country_code", "year", "grid_gco2_measured", "grid_source"]]


def load_population(country_codes, start_year=2011, end_year=2021):
    """Load country-year total population.

    Cache-first from data/external/population.csv — the committed cache is
    the OWID grapher population series (United Nations World Population
    Prospects compilation), with the Japan 2011 anchor from World Bank
    SP.POP.TOTL (per-row provenance in the source column). If the cache is
    absent, the OWID grapher series is tried first (this is the documented
    denominator source in the manuscript), then World Bank SP.POP.TOTL as a
    fallback. The fetch starts at 2011 so that build_panel.py's Japan 2011
    anchor survives a cache rebuild. Returns a tidy DataFrame
    (country_code, year, population) or None.
    """
    if POPULATION_FILE.exists():
        pop = pd.read_csv(POPULATION_FILE)
        if {"country_code", "year", "population"}.issubset(pop.columns):
            return pop[["country_code", "year", "population"]]
    rows = []
    source = None
    url = (
        "https://ourworldindata.org/grapher/population.csv"
        "?csvType=filtered&useColumnShortNames=true"
        f"&country={'~'.join(sorted(country_codes))}"
        f"&time={start_year}..{end_year}"
    )
    try:
        request = urllib.request.Request(
            url, headers={"User-Agent": "greenradiology-analysis/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            import io as _io
            owid = pd.read_csv(_io.BytesIO(response.read()))
        value_col = [c for c in owid.columns if c.startswith("population")][0]
        rows = [
            {"country_code": r["code"], "year": int(r["year"]),
             "population": float(r[value_col])}
            for _, r in owid.dropna(subset=[value_col]).iterrows()
        ]
        source = "OWID grapher population"
    except Exception as exc:
        print(f"  OWID population fetch failed: {exc}")
    if not rows:
        # Fallback: World Bank mirror of the same UN-compiled series.
        codes = ";".join(sorted(country_codes))
        url = (
            f"https://api.worldbank.org/v2/country/{codes}/indicator/SP.POP.TOTL"
            f"?date={start_year}:{end_year}&format=json&per_page=1000"
        )
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                payload = json.loads(response.read())
            if isinstance(payload, list) and len(payload) >= 2 and payload[1]:
                rows = [
                    {"country_code": item["countryiso3code"],
                     "year": int(item["date"]),
                     "population": float(item["value"])}
                    for item in payload[1] if item.get("value") is not None
                ]
                source = "World Bank SP.POP.TOTL"
        except Exception as exc:
            print(f"  World Bank population fetch failed: {exc}")
            return None
    if not rows:
        return None
    pop = pd.DataFrame(rows).sort_values(["country_code", "year"])
    pop["source"] = source
    pop.to_csv(POPULATION_FILE, index=False)
    print(f"  cached {POPULATION_FILE.name}: {len(pop)} rows ({source})")
    return pop[["country_code", "year", "population"]]


def load_measured_grid_intensity(country_codes=None):
    """Load country-year electricity carbon intensity from Ember, then OWID fallback."""
    if EMBER_GRID_FILE.exists():
        grid = pd.read_csv(EMBER_GRID_FILE)
        if {"country_code", "year", "grid_gco2_measured"}.issubset(grid.columns):
            if "grid_source" not in grid.columns:
                grid["grid_source"] = "Ember API carbon-intensity/yearly"
            if country_codes is None:
                return grid[["country_code", "year", "grid_gco2_measured", "grid_source"]]
            expected = pd.MultiIndex.from_product(
                [sorted(country_codes), range(2012, 2022)],
                names=["country_code", "year"],
            )
            observed = pd.MultiIndex.from_frame(grid[["country_code", "year"]])
            if expected.difference(observed).empty:
                return grid[["country_code", "year", "grid_gco2_measured", "grid_source"]]
    if country_codes is not None:
        fetched = fetch_ember_grid_intensity(country_codes)
        if fetched is not None:
            return fetched
    if not OWID_GRID_FILE.exists():
        return None
    grid = pd.read_csv(OWID_GRID_FILE)
    value_col = "Carbon intensity of electricity per kWh"
    required = {"Code", "Year", value_col}
    if not required.issubset(grid.columns):
        return None
    grid = grid.dropna(subset=["Code", "Year", value_col]).copy()
    grid = grid.rename(columns={
        "Code": "country_code",
        "Year": "year",
        value_col: "grid_gco2_measured",
    })
    grid["year"] = grid["year"].astype(int)
    grid["grid_source"] = "OWID grapher mirror of Ember electricity carbon intensity"
    grid = grid[["country_code", "year", "grid_gco2_measured", "grid_source"]]
    return grid


def energy_intensity_values(years, scenario_key):
    """Return year-specific CT and MRI kWh assumptions for a named scenario."""
    if scenario_key not in ENERGY_INTENSITY_SCENARIOS:
        valid = ", ".join(sorted(ENERGY_INTENSITY_SCENARIOS))
        raise ValueError(f"Unknown energy-intensity scenario '{scenario_key}'. Valid: {valid}")
    scenario = ENERGY_INTENSITY_SCENARIOS[scenario_key]
    years = sorted(int(y) for y in years)
    ct_values = np.round(
        np.linspace(scenario["ct_start"], scenario["ct_end"], len(years)), 1
    )
    mri_values = np.round(
        np.linspace(scenario["mri_start"], scenario["mri_end"], len(years)), 1
    )
    return dict(zip(years, ct_values)), dict(zip(years, mri_values))


def apply_energy_intensity_scenario(panel, scenario_key):
    """Apply a kWh-per-examination scenario and recalculate carbon estimates."""
    panel = panel.copy()
    years = panel["year"].dropna().unique()
    kwh_ct, kwh_mri = energy_intensity_values(years, scenario_key)
    panel["kwh_ct"] = panel["year"].map(kwh_ct)
    panel["kwh_mri"] = panel["year"].map(kwh_mri)
    panel["carbon_ct_kg"] = (
        panel["ct_exams_per_1000"] * panel["kwh_ct"] * panel["grid_gco2"] / 1000
    )
    panel["carbon_mri_kg"] = (
        panel["mri_exams_per_1000"] * panel["kwh_mri"] * panel["grid_gco2"] / 1000
    )
    panel["carbon_total_kg"] = panel["carbon_ct_kg"] + panel["carbon_mri_kg"]
    return panel


# ==================================================================
# 1. LOAD & PREPARE PANEL
# ==================================================================

def load_panel():
    """Load the panel built by scripts/build_panel.py from source extracts."""
    fp = PROCESSED_DATA / "panel_carbon_divide.csv"
    if not fp.exists():
        raise FileNotFoundError(
            "data/processed/panel_carbon_divide.csv not found; "
            "run scripts/build_panel.py first")
    panel = pd.read_csv(fp)
    print(f"Loaded {fp.name}: {len(panel)} obs, "
          f"{panel['country_code'].nunique()} countries")

    # Ensure key columns
    panel["country_name"] = panel["country_code"].map(COUNTRY_NAMES)

    # Grid carbon intensity (gCO2/kWh). The panel builder merges measured
    # country-year electricity carbon intensity (Ember; OWID grapher mirror
    # of the same Ember series as a per-country fallback). The fossil-share
    # approximation is retained as a fallback and sensitivity variable, not
    # as the primary exposure.
    panel["grid_gco2_proxy"] = CLEAN_GRID_FLOOR + (panel["fossil_elec_pct"] / 100) * 780
    if ({"grid_gco2_measured", "grid_source"}.issubset(panel.columns)
            and panel["grid_gco2_measured"].notna().all()):
        print("Grid intensity: complete measured series merged at panel build")
    else:
        measured_grid = load_measured_grid_intensity(panel["country_code"].dropna().unique())
        if measured_grid is not None:
            panel = panel.drop(columns=["grid_gco2_measured", "grid_source"], errors="ignore")
            panel = panel.merge(measured_grid, on=["country_code", "year"], how="left")
            measured_coverage = panel["grid_gco2_measured"].notna().mean() * 100
            print(f"Measured electricity carbon intensity coverage: {measured_coverage:.0f}%")
        else:
            panel["grid_gco2_measured"] = np.nan
            panel["grid_source"] = "fossil-share proxy"
            print("Measured electricity carbon intensity file not found; using fossil-share proxy.")
    panel["grid_source"] = panel["grid_source"].fillna("fossil-share proxy")
    panel["grid_gco2"] = panel["grid_gco2_measured"].fillna(panel["grid_gco2_proxy"])

    # Literature-anchored electricity use per examination. The primary
    # analysis holds the measured 2021 anchors constant across all years,
    # avoiding an implicit claim that the 2012-2021 fleet followed a
    # measured efficiency trajectory. Alternative anchor choices and a
    # generational-efficiency decline are retained as non-primary
    # specifications (ENERGY_INTENSITY_SCENARIOS).
    panel = apply_energy_intensity_scenario(panel, "constant_2021")

    # COVID dummy
    panel["covid"] = (panel["year"] == 2020).astype(int)

    print(f"Panel ready: {len(panel)} obs, columns: {list(panel.columns)}")
    return panel


# ==================================================================
# 2. DESCRIPTIVE ANALYSIS
# ==================================================================

def descriptive(panel):
    """Core descriptive statistics."""
    L = []
    L.append("=" * 70)
    L.append("DESCRIPTIVE STATISTICS")
    L.append("=" * 70)

    # Growth rates
    L.append("\n--- Imaging Growth (CAGR 2012-2021) ---")
    growth = []
    for iso3, cdf in panel.groupby("country_code"):
        cdf = cdf.sort_values("year")
        ct0, ct1 = cdf["ct_exams_per_1000"].iloc[0], cdf["ct_exams_per_1000"].iloc[-1]
        mri0, mri1 = cdf["mri_exams_per_1000"].iloc[0], cdf["mri_exams_per_1000"].iloc[-1]
        ct_cagr = (ct1/ct0)**(1/9) - 1 if ct0 > 0 else 0
        mri_cagr = (mri1/mri0)**(1/9) - 1 if mri0 > 0 else 0
        growth.append({"country_code": iso3, "name": COUNTRY_NAMES.get(iso3, iso3),
                       "ct_cagr": ct_cagr, "mri_cagr": mri_cagr,
                       "ct_2021": ct1, "mri_2021": mri1,
                       "fossil_2021": cdf["fossil_elec_pct"].iloc[-1],
                       "grid_gco2_2021": cdf["grid_gco2"].iloc[-1]})
    gdf = pd.DataFrame(growth)
    L.append(f"  CT  CAGR: median={gdf['ct_cagr'].median()*100:.1f}%, "
             f"range=[{gdf['ct_cagr'].min()*100:.1f}%, {gdf['ct_cagr'].max()*100:.1f}%]")
    L.append(f"  MRI CAGR: median={gdf['mri_cagr'].median()*100:.1f}%, "
             f"range=[{gdf['mri_cagr'].min()*100:.1f}%, {gdf['mri_cagr'].max()*100:.1f}%]")
    L.append(
        f"  Countries with CT growth: {(gdf['ct_cagr'] > 0).sum()}/"
        f"{len(gdf)}")

    # Carbon disparity
    L.append("\n--- Carbon Cost Disparity (2021) ---")
    c2021 = panel[panel["year"] == 2021]
    L.append(f"  Grid emission factor range: "
             f"{c2021['grid_gco2'].min():.0f} - {c2021['grid_gco2'].max():.0f} gCO2/kWh "
             f"({c2021['grid_gco2'].max()/c2021['grid_gco2'].min():.0f}x)")
    L.append(f"  Carbon per 1000 pop (CT+MRI): "
             f"{c2021['carbon_total_kg'].min():.1f} - {c2021['carbon_total_kg'].max():.1f} kg")
    L.append(f"  Ratio max/min: {c2021['carbon_total_kg'].max()/c2021['carbon_total_kg'].min():.0f}x")

    report = "\n".join(L)
    print(report)
    return gdf, report


# ==================================================================
# 3. PANEL REGRESSION — What drives imaging demand?
# ==================================================================

def demand_drivers(panel):
    """Exploratory panel FE regression when substantive covariates exist."""
    print("\n" + "=" * 70)
    print("PANEL REGRESSION: Drivers of Imaging Demand")
    print("=" * 70)

    results = {}
    substantive_x = [
        "gdp_pc_ppp", "pop65_pct", "urban_pct", "health_exp_gdp",
        "ct_per_million",
    ]
    available_substantive_x = [v for v in substantive_x if v in panel.columns]
    if not available_substantive_x:
        print(
            "  Skipped: the released panel contains no prespecified "
            "socioeconomic or capacity covariates. A COVID-only fixed-effects "
            "model would not identify demand drivers."
        )
        return {}
    base_x = available_substantive_x + (
        ["covid"] if "covid" in panel.columns else [])

    for outcome, label in [("ct_exams_per_1000", "CT"), ("mri_exams_per_1000", "MRI")]:
        cols = [outcome, "country_code", "year"] + base_x
        df = panel[cols].dropna().copy()
        y = df[outcome].values
        X = df[base_x].copy()
        x_std = X.std().replace(0, 1)
        X_z = ((X - X.mean()) / x_std).replace([np.inf, -np.inf], 0).fillna(0)

        c_dum = pd.get_dummies(df["country_code"], prefix="c", drop_first=True, dtype=float)
        y_dum = pd.get_dummies(df["year"], prefix="y", drop_first=True, dtype=float)
        Xfull = pd.concat([X_z.reset_index(drop=True),
                           c_dum.reset_index(drop=True),
                           y_dum.reset_index(drop=True)], axis=1)
        Xfull = sm.add_constant(Xfull)

        model = sm.OLS(y, Xfull).fit(
            cov_type="cluster", cov_kwds={"groups": df["country_code"].values})

        print(f"\n  {label} exams/1000:  N={len(df)}, R²={model.rsquared:.4f}")
        print(f"  {'Variable':22s} {'β(std)':>9s} {'SE':>9s} {'p':>8s}")
        print(f"  {'-'*50}")
        for v in base_x:
            b, se, p = model.params[v], model.bse[v], model.pvalues[v]
            sig = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else "." if p<.1 else ""
            print(f"  {v:22s} {b:9.3f} {se:9.3f} {p:8.4f} {sig}")

        results[label] = {"model": model, "xvars": base_x, "n": len(df),
                          "r2": model.rsquared}

    return results


# ==================================================================
# 4. CARBON ANALYSIS
# ==================================================================

def carbon_analysis(panel):
    """Decompose carbon footprint into demand vs grid intensity."""
    print("\n" + "=" * 70)
    print("CARBON DECOMPOSITION")
    print("=" * 70)

    c2021 = panel[panel["year"] == 2021].copy()

    # Quartiles by grid carbon
    c2021["grid_q"] = pd.qcut(c2021["grid_gco2"], 4,
                               labels=["Q1 Clean", "Q2", "Q3", "Q4 Dirty"])

    print("\n  By grid quartile (2021):")
    print(c2021.groupby("grid_q", observed=False).agg({
        "grid_gco2": "mean",
        "ct_exams_per_1000": "mean",
        "mri_exams_per_1000": "mean",
        "carbon_total_kg": "mean",
    }).round(1).to_string())

    # Counterfactual: if all had cleanest quartile grid while preserving
    # observed CT/MRI activity.
    q1_grid = c2021[c2021["grid_q"] == "Q1 Clean"]["grid_gco2"].mean()
    c2021["carbon_counterfactual"] = (
        c2021["ct_exams_per_1000"] * c2021["kwh_ct"] * q1_grid / 1000 +
        c2021["mri_exams_per_1000"] * c2021["kwh_mri"] * q1_grid / 1000
    )
    actual = c2021["carbon_total_kg"].sum()
    counter = c2021["carbon_counterfactual"].sum()
    print(f"\n  2021 total carbon ({len(c2021)} countries): {actual:.0f} kg/1000pop")
    print(f"  If all had Q1 grid ({q1_grid:.0f} gCO2/kWh): {counter:.0f} kg/1000pop")
    print(f"  Reduction potential: {(actual-counter)/actual*100:.0f}%")

    return c2021


def decoupling_statistics(panel, bootstrap_cis=None, within=None):
    """Statistical support for activity-grid decoupling in 2021.

    When `bootstrap_cis` is supplied (from bootstrap_headline_cis), the
    Spearman correlations carry 95% percentile CIs from a country-level
    cluster bootstrap; bootstrap-derived rows report the full-sample point
    estimate with percentile CIs. When `within` is supplied (from
    within_country_decoupling), the panel fixed-effects elasticity,
    first-difference elasticity rows are appended.
    """
    c2021 = panel[panel["year"] == 2021].copy()
    c2021["energy_weighted_activity"] = (
        c2021["ct_exams_per_1000"] * c2021["kwh_ct"] +
        c2021["mri_exams_per_1000"] * c2021["kwh_mri"]
    )
    boot_keys = {
        "ct_exams_per_1000": "rho_grid_ct",
        "mri_exams_per_1000": "rho_grid_mri",
        "energy_weighted_activity": "rho_grid_energy_weighted",
        "carbon_total_kg": "rho_grid_carbon",
    }
    rows = []
    for variable, label in [
        ("ct_exams_per_1000", "CT examinations per 1000 population"),
        ("mri_exams_per_1000", "MRI examinations per 1000 population"),
        ("energy_weighted_activity", "CT/MRI kWh-demand estimate"),
        ("carbon_total_kg", "Estimated CT/MRI operational carbon footprint"),
    ]:
        rho, p_value = stats.spearmanr(c2021["grid_gco2"], c2021[variable])
        ci_lo = ci_hi = ""
        if bootstrap_cis and boot_keys[variable] in bootstrap_cis:
            ci_lo = round(bootstrap_cis[boot_keys[variable]]["lo"], 3)
            ci_hi = round(bootstrap_cis[boot_keys[variable]]["hi"], 3)
        # The footprint-grid correlation is partly definitional (grid intensity
        # enters the carbon accounting formula), so no p value is reported;
        # an explicit dash avoids the cell reading as an accidental omission.
        p_display = "—" if variable == "carbon_total_kg" else format_p_value(p_value)
        rows.append({
            "Analysis": "Spearman correlation with grid carbon intensity",
            "Outcome": label,
            "Estimate": round(rho, 3),
            "Lower 95% CI": ci_lo,
            "Upper 95% CI": ci_hi,
            "P value": p_display,
        })

    # Exact cross-sectional variance decomposition: because the footprint is
    # multiplicative, log footprint = log kWh-demand + log grid intensity, so
    # the cross-national variance decomposes exactly into the two variances
    # plus twice the covariance.
    la = np.log(c2021["energy_weighted_activity"])
    lg = np.log(c2021["grid_gco2"])
    vf = float(np.var(la + lg, ddof=1))
    var_rows = [
        ("grid intensity", float(np.var(lg, ddof=1) / vf * 100),
         "var_share_grid_pct"),
        ("kWh-demand estimate", float(np.var(la, ddof=1) / vf * 100),
         "var_share_activity_pct"),
        ("activity-grid covariance (2x)",
         float(2 * np.cov(la, lg, ddof=1)[0, 1] / vf * 100),
         "var_share_cov_pct"),
    ]
    for label, share, boot_key in var_rows:
        ci_lo = ci_hi = ""
        if bootstrap_cis and boot_key in bootstrap_cis:
            ci_lo = round(bootstrap_cis[boot_key]["lo"], 1)
            ci_hi = round(bootstrap_cis[boot_key]["hi"], 1)
        rows.append({
            "Analysis": "Variance decomposition of 2021 log footprint",
            "Outcome": f"Share of cross-national variance: {label} (%)",
            "Estimate": round(share, 1),
            "Lower 95% CI": ci_lo,
            "Upper 95% CI": ci_hi,
            "P value": "—",
        })
        record_key_number(
            boot_key, share,
            bootstrap_cis[boot_key]["lo"] if bootstrap_cis and boot_key in bootstrap_cis else None,
            bootstrap_cis[boot_key]["hi"] if bootstrap_cis and boot_key in bootstrap_cis else None,
            unit="%", formatted=f"{share:.1f}",
            source="decoupling_statistics")

    c2021["grid_q"] = pd.qcut(
        c2021["grid_gco2"], 4, labels=["Q1 (Cleanest)", "Q2", "Q3", "Q4 (Dirtiest)"]
    )
    c2021["log_carbon"] = np.log(c2021["carbon_total_kg"])
    c2021["log_activity"] = np.log(c2021["energy_weighted_activity"])
    dummies = pd.get_dummies(c2021["grid_q"], drop_first=True, dtype=float)
    model_df = pd.concat([
        c2021[["log_carbon", "log_activity"]].reset_index(drop=True),
        dummies.reset_index(drop=True),
    ], axis=1)
    X = sm.add_constant(model_df.drop(columns=["log_carbon"]))
    model = sm.OLS(model_df["log_carbon"], X).fit(cov_type="HC3")
    conf = model.conf_int()
    for term in ["Q2", "Q3", "Q4 (Dirtiest)"]:
        if term not in model.params:
            continue
        # Quartile membership is defined by ranking the same grid intensity
        # that enters the footprint identity, so these contrasts differ from
        # zero by construction; a hypothesis test carries no inferential
        # content and the p value is dashed (as for the footprint-grid
        # correlation above). HC3 CIs are kept as descriptive
        # country-sampling uncertainty.
        rows.append({
            "Analysis": "Same-activity grid quartile contrast",
            "Outcome": f"{term} versus Q1 clean grid",
            "Estimate": round(float(np.exp(model.params[term])), 2),
            "Lower 95% CI": round(float(np.exp(conf.loc[term, 0])), 2),
            "Upper 95% CI": round(float(np.exp(conf.loc[term, 1])), 2),
            "P value": "—",
        })
    if within is not None:
        for _, wrow in within["table"].iterrows():
            rows.append({
                "Analysis": f"Within-country panel elasticity: {wrow['Model']}",
                "Outcome": wrow["Term"],
                "Estimate": wrow["Estimate"],
                "Lower 95% CI": wrow["Lower 95% CI"],
                "Upper 95% CI": wrow["Upper 95% CI"],
                "P value": wrow["P value"],
            })

    if bootstrap_cis:
        boot_extras = [
            ("rho_dactivity_dgrid",
             "Spearman rho, kWh-demand CAGR vs change in log grid intensity"),
            ("q1_clean_reduction_pct",
             "Reduction at Q1 clean-grid intensity (2021 counterfactual, %)"),
            ("ct_cagr_median_pct",
             "Median country-level CT CAGR, 2012-2021 (%)"),
            ("mri_cagr_median_pct",
             "Median country-level MRI CAGR, 2012-2021 (%)"),
            ("lmdi_total_activity_kg",
             "LMDI activity effect, 2012-2021 (kg CO2 / 1000 pop, summed)"),
            ("lmdi_total_intensity_kg",
             "LMDI energy-intensity effect (kg CO2 / 1000 pop, summed)"),
            ("lmdi_total_grid_kg",
             "LMDI grid effect (kg CO2 / 1000 pop, summed)"),
            ("lmdi_total_net_kg",
             "LMDI net change (kg CO2 / 1000 pop, summed)"),
        ]
        for key, label in boot_extras:
            ci = bootstrap_cis.get(key)
            if not ci:
                continue
            estimate = ci.get("est")
            rows.append({
                "Analysis": "Country-level bootstrap (2000 iterations)",
                "Outcome": label,
                "Estimate": round(estimate if estimate is not None
                                  else ci["median"], 2),
                "Lower 95% CI": round(ci["lo"], 2),
                "Upper 95% CI": round(ci["hi"], 2),
                "P value": "",
            })

    stats_df = pd.DataFrame(rows)
    stats_df.to_csv(OUTPUT_DATA / "statistical_support.csv", index=False)
    return stats_df


def within_country_decoupling(panel):
    """Within-country elasticity of imaging activity to grid intensity.

    Primary model: log(CT/MRI kWh-demand estimate) on log(grid carbon
    intensity) with country and year fixed effects and country-clustered
    standard errors, estimated on all country-year observations. Under the
    primary constant-2021 energy-intensity specification the kWh weights are
    constant, so the elasticity reflects examination volumes weighted by the
    2021 anchors. Robustness: a first-difference variant, and the
    cross-country Spearman correlation between kWh-demand growth and the
    2012-2021 change in log grid intensity. Inference uses n_clusters - 1
    degrees of freedom (df_resid would be misleading with the fixed-effect
    dummies included). These are checks on treating imaging activity as
    independent of grid intensity in the accounting analyses.
    """
    print("\n" + "=" * 70)
    print("WITHIN-COUNTRY ACTIVITY-GRID ELASTICITY (panel FE, 2012-2021)")
    print("=" * 70)

    df = panel.copy()
    df["energy_weighted_activity"] = (
        df["ct_exams_per_1000"] * df["kwh_ct"] +
        df["mri_exams_per_1000"] * df["kwh_mri"]
    )
    df = df[(df["energy_weighted_activity"] > 0) & (df["grid_gco2"] > 0)].copy()
    df["log_act"] = np.log(df["energy_weighted_activity"])
    df["log_grid"] = np.log(df["grid_gco2"])
    df = df.sort_values(["country_code", "year"]).reset_index(drop=True)

    n_clusters = df["country_code"].nunique()
    dof = n_clusters - 1

    def cluster_t_summary(model, term):
        beta = float(model.params[term])
        se = float(model.bse[term])
        t95 = stats.t.ppf(0.975, dof)
        t90 = stats.t.ppf(0.95, dof)
        p = 2 * (1 - stats.t.cdf(abs(beta / se), dof))
        return {
            "beta": beta, "se": se, "p": p,
            "ci95": (beta - t95 * se, beta + t95 * se),
            "ci90": (beta - t90 * se, beta + t90 * se),
        }

    # Fixed-effects elasticity (raw scale; no z-standardisation).
    c_dum = pd.get_dummies(df["country_code"], prefix="c", drop_first=True, dtype=float)
    y_dum = pd.get_dummies(df["year"], prefix="y", drop_first=True, dtype=float)
    X_fe = sm.add_constant(pd.concat(
        [df[["log_grid"]], c_dum, y_dum], axis=1))
    fe_model = sm.OLS(df["log_act"].values, X_fe).fit(
        cov_type="cluster", cov_kwds={"groups": df["country_code"].values},
        use_t=True)
    fe = cluster_t_summary(fe_model, "log_grid")

    # First-difference robustness model.
    df["d_log_act"] = df.groupby("country_code")["log_act"].diff()
    df["d_log_grid"] = df.groupby("country_code")["log_grid"].diff()
    fd_df = df.dropna(subset=["d_log_act", "d_log_grid"])
    y_dum_fd = pd.get_dummies(fd_df["year"], prefix="y", drop_first=True, dtype=float)
    X_fd = sm.add_constant(pd.concat(
        [fd_df[["d_log_grid"]].reset_index(drop=True),
         y_dum_fd.reset_index(drop=True)], axis=1))
    fd_model = sm.OLS(fd_df["d_log_act"].values, X_fd).fit(
        cov_type="cluster", cov_kwds={"groups": fd_df["country_code"].values},
        use_t=True)
    fd = cluster_t_summary(fd_model, "d_log_grid")

    # Cross-country change correlation: kWh-demand growth vs grid change.
    changes = []
    for iso3, cdf in df.groupby("country_code"):
        cdf = cdf.sort_values("year")
        n = len(cdf) - 1
        if n <= 0:
            continue
        ewa0 = cdf["energy_weighted_activity"].iloc[0]
        ewa1 = cdf["energy_weighted_activity"].iloc[-1]
        changes.append({
            "country_code": iso3,
            "ewa_cagr_pct": ((ewa1 / ewa0) ** (1 / n) - 1) * 100,
            "d_log_grid": cdf["log_grid"].iloc[-1] - cdf["log_grid"].iloc[0],
        })
    ch = pd.DataFrame(changes)
    rho_change, p_change = stats.spearmanr(ch["d_log_grid"], ch["ewa_cagr_pct"])

    rows = [
        {
            "Model": "Country and year fixed effects",
            "Term": "Elasticity of CT/MRI kWh-demand estimate to grid intensity",
            "Estimate": round(fe["beta"], 3),
            "Lower 95% CI": round(fe["ci95"][0], 3),
            "Upper 95% CI": round(fe["ci95"][1], 3),
            "Lower 90% CI": round(fe["ci90"][0], 3),
            "Upper 90% CI": round(fe["ci90"][1], 3),
            "P value": format_p_value(fe["p"]),
            "N": len(df),
            "Clusters": n_clusters,
        },
        {
            "Model": "First differences (robustness)",
            "Term": "Elasticity, year-on-year changes",
            "Estimate": round(fd["beta"], 3),
            "Lower 95% CI": round(fd["ci95"][0], 3),
            "Upper 95% CI": round(fd["ci95"][1], 3),
            "Lower 90% CI": round(fd["ci90"][0], 3),
            "Upper 90% CI": round(fd["ci90"][1], 3),
            "P value": format_p_value(fd["p"]),
            "N": len(fd_df),
            "Clusters": fd_df["country_code"].nunique(),
        },
        {
            "Model": "Country-level changes (robustness)",
            "Term": "Spearman rho, kWh-demand CAGR vs change in log grid intensity",
            "Estimate": round(float(rho_change), 3),
            "Lower 95% CI": "",
            "Upper 95% CI": "",
            "Lower 90% CI": "",
            "Upper 90% CI": "",
            "P value": format_p_value(p_change),
            "N": len(ch),
            "Clusters": len(ch),
        },
    ]
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DATA / "within_country_decoupling.csv", index=False)

    print(f"  FE elasticity: {fe['beta']:.3f} "
          f"(95% CI {fe['ci95'][0]:.3f} to {fe['ci95'][1]:.3f}, "
          f"P={format_p_value(fe['p'])}, df={dof})")
    print(f"  FD elasticity: {fd['beta']:.3f} "
          f"(95% CI {fd['ci95'][0]:.3f} to {fd['ci95'][1]:.3f})")
    print(f"  Change correlation: rho={rho_change:.3f} (P={format_p_value(p_change)})")

    record_key_number(
        "fe_elasticity", fe["beta"], fe["ci95"][0], fe["ci95"][1],
        unit="elasticity",
        formatted=f"{fe['beta']:.3f}",
        patterns=[f"{fe['ci95'][0]:.3f} to {fe['ci95'][1]:.3f}",
                  f"{fe['ci95'][0]:.3f}〜{fe['ci95'][1]:.3f}"],
        source="within_country_decoupling")
    record_key_number(
        "fd_elasticity", fd["beta"], fd["ci95"][0], fd["ci95"][1],
        unit="elasticity", formatted=f"{fd['beta']:.3f}",
        patterns=[f"{fd['ci95'][0]:.3f} to {fd['ci95'][1]:.3f}",
                  f"{fd['ci95'][0]:.3f}〜{fd['ci95'][1]:.3f}"],
        source="within_country_decoupling")
    record_key_number(
        "rho_change_activity_grid", rho_change, unit="rho",
        formatted=f"{rho_change:.2f}", source="within_country_decoupling")

    return {
        "table": out,
        "fe": {**fe, "n": len(df), "clusters": n_clusters, "df": dof},
        "fd": {**fd, "n": len(fd_df)},
        "change_corr": {"rho": float(rho_change), "p": float(p_change),
                        "changes": ch},
    }


def bootstrap_headline_cis(panel, lmdi_df, n_iter=2000, seed=20260520):
    """Country-level cluster bootstrap for headline numbers.

    Resamples the included countries with replacement n_iter times and returns
    median and 95% percentile bounds for each tracked statistic. These
    descriptive intervals quantify sensitivity to the composition of the
    included country set; they are not measurement-error intervals and do not
    turn this finite-country accounting analysis into a superpopulation study.
    """
    rng = np.random.default_rng(seed)

    c2021 = panel[panel["year"] == 2021].copy()
    c2021["energy_weighted_activity"] = (
        c2021["ct_exams_per_1000"] * c2021["kwh_ct"]
        + c2021["mri_exams_per_1000"] * c2021["kwh_mri"]
    )
    c2021_by_country = {row["country_code"]: row for _, row in c2021.iterrows()}
    lmdi_by_country = {row["country_code"]: row for _, row in lmdi_df.iterrows()}

    cagr_by_country = {}
    for iso3, cdf in panel.groupby("country_code"):
        cdf = cdf.sort_values("year")
        n = len(cdf) - 1
        if n <= 0:
            continue
        ct0 = cdf["ct_exams_per_1000"].iloc[0]
        mri0 = cdf["mri_exams_per_1000"].iloc[0]
        ct_cagr = (cdf["ct_exams_per_1000"].iloc[-1] / ct0) ** (1 / n) - 1 if ct0 > 0 else 0
        mri_cagr = (cdf["mri_exams_per_1000"].iloc[-1] / mri0) ** (1 / n) - 1 if mri0 > 0 else 0
        cagr_by_country[iso3] = (ct_cagr * 100, mri_cagr * 100)

    # Per-country 2012-2021 changes for the change-correlation robustness
    # metric (kWh-demand growth vs change in log grid intensity).
    change_by_country = {}
    for iso3, cdf in panel.groupby("country_code"):
        cdf = cdf.sort_values("year")
        n = len(cdf) - 1
        if n <= 0:
            continue
        ewa0 = (cdf["ct_exams_per_1000"].iloc[0] * cdf["kwh_ct"].iloc[0]
                + cdf["mri_exams_per_1000"].iloc[0] * cdf["kwh_mri"].iloc[0])
        ewa1 = (cdf["ct_exams_per_1000"].iloc[-1] * cdf["kwh_ct"].iloc[-1]
                + cdf["mri_exams_per_1000"].iloc[-1] * cdf["kwh_mri"].iloc[-1])
        g0 = cdf["grid_gco2"].iloc[0]
        g1 = cdf["grid_gco2"].iloc[-1]
        if ewa0 <= 0 or g0 <= 0 or g1 <= 0:
            continue
        change_by_country[iso3] = (
            ((ewa1 / ewa0) ** (1 / n) - 1) * 100,
            float(np.log(g1) - np.log(g0)),
        )

    countries = np.array(sorted(c2021_by_country.keys()))
    n_c = len(countries)

    metrics = {k: [] for k in [
        "rho_grid_ct", "rho_grid_mri", "rho_grid_energy_weighted", "rho_grid_carbon",
        "rho_dactivity_dgrid", "q1_clean_reduction_pct",
        "ct_cagr_median_pct", "mri_cagr_median_pct",
        "lmdi_total_activity_kg", "lmdi_total_intensity_kg",
        "lmdi_total_grid_kg", "lmdi_total_net_kg", "lmdi_total_net_pct",
        "var_share_grid_pct", "var_share_activity_pct", "var_share_cov_pct",
    ]}

    for _ in range(n_iter):
        sampled = rng.choice(countries, size=n_c, replace=True)
        rows = [c2021_by_country[c] for c in sampled]
        boot = pd.DataFrame(rows)
        grid = boot["grid_gco2"].to_numpy()
        for col, key in [
            ("ct_exams_per_1000", "rho_grid_ct"),
            ("mri_exams_per_1000", "rho_grid_mri"),
            ("energy_weighted_activity", "rho_grid_energy_weighted"),
            ("carbon_total_kg", "rho_grid_carbon"),
        ]:
            if np.unique(grid).size < 3 or np.unique(boot[col]).size < 3:
                continue
            rho, _ = stats.spearmanr(grid, boot[col].to_numpy())
            if np.isfinite(rho):
                metrics[key].append(float(rho))
        # Exact variance decomposition of the log footprint (levels identity).
        la = np.log(boot["energy_weighted_activity"].to_numpy())
        lg = np.log(grid)
        vf = float(np.var(la + lg, ddof=1))
        if vf > 0:
            metrics["var_share_activity_pct"].append(
                float(np.var(la, ddof=1) / vf * 100))
            metrics["var_share_grid_pct"].append(
                float(np.var(lg, ddof=1) / vf * 100))
            metrics["var_share_cov_pct"].append(
                float(2 * np.cov(la, lg, ddof=1)[0, 1] / vf * 100))
        q1_threshold = float(np.quantile(grid, 0.25))
        q1_mask = grid <= q1_threshold
        if q1_mask.any():
            q1_grid_mean = float(grid[q1_mask].mean())
            clean_carbon = boot["energy_weighted_activity"].to_numpy() * q1_grid_mean / 1000.0
            obs = boot["carbon_total_kg"].to_numpy()
            if obs.sum() > 0:
                metrics["q1_clean_reduction_pct"].append(
                    float((obs.sum() - clean_carbon.sum()) / obs.sum() * 100)
                )
        ct_cs = [cagr_by_country[c][0] for c in sampled if c in cagr_by_country]
        mri_cs = [cagr_by_country[c][1] for c in sampled if c in cagr_by_country]
        if ct_cs:
            metrics["ct_cagr_median_pct"].append(float(np.median(ct_cs)))
        if mri_cs:
            metrics["mri_cagr_median_pct"].append(float(np.median(mri_cs)))
        chg = [change_by_country[c] for c in sampled if c in change_by_country]
        if len(chg) >= 3:
            ewa_growth = np.array([x[0] for x in chg])
            d_log_grid = np.array([x[1] for x in chg])
            if np.unique(d_log_grid).size >= 3 and np.unique(ewa_growth).size >= 3:
                rho, _ = stats.spearmanr(d_log_grid, ewa_growth)
                if np.isfinite(rho):
                    metrics["rho_dactivity_dgrid"].append(float(rho))
        lmdi_rows = [lmdi_by_country[c] for c in sampled if c in lmdi_by_country]
        if lmdi_rows:
            l = pd.DataFrame(lmdi_rows)
            metrics["lmdi_total_activity_kg"].append(float(l["delta_activity_kg"].sum()))
            metrics["lmdi_total_intensity_kg"].append(float(l["delta_intensity_kg"].sum()))
            metrics["lmdi_total_grid_kg"].append(float(l["delta_grid_kg"].sum()))
            metrics["lmdi_total_net_kg"].append(float(l["delta_total_kg"].sum()))
            baseline = float(l["carbon_2012_kg"].sum())
            if baseline > 0:
                metrics["lmdi_total_net_pct"].append(
                    float(l["delta_total_kg"].sum() / baseline * 100))

    # Full-sample point estimates: the manuscript pairs these with the
    # bootstrap percentile intervals (rather than bootstrap medians).
    grid_full = c2021["grid_gco2"].to_numpy()
    ewa_full = c2021["energy_weighted_activity"].to_numpy()
    carbon_full = c2021["carbon_total_kg"].to_numpy()
    q1_mask_full = grid_full <= float(np.quantile(grid_full, 0.25))
    clean_full = ewa_full * float(grid_full[q1_mask_full].mean()) / 1000.0
    chg_all = list(change_by_country.values())
    est = {
        "rho_grid_ct": float(stats.spearmanr(
            grid_full, c2021["ct_exams_per_1000"].to_numpy())[0]),
        "rho_grid_mri": float(stats.spearmanr(
            grid_full, c2021["mri_exams_per_1000"].to_numpy())[0]),
        "rho_grid_energy_weighted": float(stats.spearmanr(grid_full, ewa_full)[0]),
        "rho_grid_carbon": float(stats.spearmanr(grid_full, carbon_full)[0]),
        "rho_dactivity_dgrid": float(stats.spearmanr(
            [x[1] for x in chg_all], [x[0] for x in chg_all])[0]),
        "q1_clean_reduction_pct": float(
            (carbon_full.sum() - clean_full.sum()) / carbon_full.sum() * 100),
        "ct_cagr_median_pct": float(np.median(
            [v[0] for v in cagr_by_country.values()])),
        "mri_cagr_median_pct": float(np.median(
            [v[1] for v in cagr_by_country.values()])),
        "lmdi_total_activity_kg": float(lmdi_df["delta_activity_kg"].sum()),
        "lmdi_total_intensity_kg": float(lmdi_df["delta_intensity_kg"].sum()),
        "lmdi_total_grid_kg": float(lmdi_df["delta_grid_kg"].sum()),
        "lmdi_total_net_kg": float(lmdi_df["delta_total_kg"].sum()),
        "lmdi_total_net_pct": float(
            lmdi_df["delta_total_kg"].sum()
            / lmdi_df["carbon_2012_kg"].sum() * 100),
    }
    la_full = np.log(ewa_full)
    lg_full = np.log(grid_full)
    vf_full = float(np.var(la_full + lg_full, ddof=1))
    est["var_share_activity_pct"] = float(np.var(la_full, ddof=1) / vf_full * 100)
    est["var_share_grid_pct"] = float(np.var(lg_full, ddof=1) / vf_full * 100)
    est["var_share_cov_pct"] = float(
        2 * np.cov(la_full, lg_full, ddof=1)[0, 1] / vf_full * 100)

    cis = {}
    for k, vals in metrics.items():
        if not vals:
            continue
        arr = np.asarray(vals)
        cis[k] = {
            "est": est.get(k),
            "median": float(np.median(arr)),
            "lo": float(np.quantile(arr, 0.025)),
            "hi": float(np.quantile(arr, 0.975)),
            "n_iter_used": int(len(arr)),
        }

    summary = pd.DataFrame([
        {"metric": k, "estimate": v["est"], "median": v["median"],
         "lower_95_ci": v["lo"], "upper_95_ci": v["hi"],
         "iterations": v["n_iter_used"]}
        for k, v in cis.items()
    ])
    summary.to_csv(OUTPUT_DATA / "bootstrap_headline_cis.csv", index=False)

    for key, unit, digits in [
        ("rho_grid_energy_weighted", "rho", 2),
        ("rho_grid_carbon", "rho", 2),
        ("rho_dactivity_dgrid", "rho", 2),
        ("ct_cagr_median_pct", "%", 1),
        ("mri_cagr_median_pct", "%", 1),
        ("q1_clean_reduction_pct", "%", 1),
    ]:
        ci = cis.get(key)
        if not ci or ci["est"] is None:
            continue
        record_key_number(
            key, ci["est"], ci["lo"], ci["hi"], unit=unit,
            formatted=f"{ci['est']:.{digits}f}",
            patterns=[f"{ci['lo']:.{digits}f}", f"{ci['hi']:.{digits}f}",
                      f"{ci['est']:.3f}"],
            source="bootstrap_headline_cis")
    for key in ["lmdi_total_activity_kg", "lmdi_total_grid_kg",
                "lmdi_total_net_kg"]:
        ci = cis.get(key)
        if not ci or ci["est"] is None:
            continue
        record_key_number(
            key, ci["est"], ci["lo"], ci["hi"], unit="kg CO2 / 1000 pop",
            formatted=f"{ci['est']:+.0f}",
            patterns=[f"{ci['lo']:+.0f}", f"{ci['hi']:+.0f}",
                      f"{round(ci['est']):+,}"],
            source="bootstrap_headline_cis")
    ci = cis.get("lmdi_total_net_pct")
    if ci and ci["est"] is not None:
        record_key_number(
            "lmdi_total_net_pct", ci["est"], ci["lo"], ci["hi"], unit="%",
            formatted=f"{ci['est']:+.1f}",
            patterns=[
                f"{ci['lo']:+.1f}", f"{ci['hi']:+.1f}",
                f"{ci['lo']:.1f}", f"{ci['hi']:.1f}",
            ],
            source="bootstrap_headline_cis")

    return cis


def lmdi_decomposition(
    panel,
    output_path=OUTPUT_DATA / "lmdi_decomposition.csv",
    label="Primary energy-intensity assumption",
    verbose=True,
):
    """LMDI-I additive decomposition of country-level footprint change, 2012-2021.

    For each country, the change in operational CT/MRI footprint is split
    exactly into activity, energy-intensity, and grid-intensity effects, so
    that the three components sum to the observed change.
    """
    def log_mean(a, b):
        a = float(a)
        b = float(b)
        if np.isclose(a, b):
            return a
        return (a - b) / np.log(a / b)

    if verbose:
        print("\n" + "=" * 70)
        print(f"LMDI DECOMPOSITION (2012-2021): {label}")
        print("=" * 70)

    panel = panel.sort_values(["country_code", "year"])
    start = int(panel["year"].min())
    end = int(panel["year"].max())
    p0 = panel[panel["year"] == start].set_index("country_code")
    p1 = panel[panel["year"] == end].set_index("country_code")

    rows = []
    for iso3 in p0.index.intersection(p1.index):
        g0 = float(p0.loc[iso3, "grid_gco2"])
        g1 = float(p1.loc[iso3, "grid_gco2"])
        e0_total = 0.0
        e1_total = 0.0
        d_act = d_int = d_grd = 0.0
        for act_col, int_col in [
            ("ct_exams_per_1000", "kwh_ct"),
            ("mri_exams_per_1000", "kwh_mri"),
        ]:
            a0 = float(p0.loc[iso3, act_col])
            a1 = float(p1.loc[iso3, act_col])
            i0 = float(p0.loc[iso3, int_col])
            i1 = float(p1.loc[iso3, int_col])
            e0 = a0 * i0 * g0 / 1000.0
            e1 = a1 * i1 * g1 / 1000.0
            w = log_mean(e1, e0)
            d_act += w * np.log(a1 / a0) if a0 > 0 and a1 > 0 else 0.0
            d_int += w * np.log(i1 / i0) if i0 > 0 and i1 > 0 else 0.0
            d_grd += w * np.log(g1 / g0) if g0 > 0 and g1 > 0 else 0.0
            e0_total += e0
            e1_total += e1
        rows.append({
            "country_code": iso3,
            "country_name": COUNTRY_NAMES.get(iso3, iso3),
            "carbon_2012_kg": round(e0_total, 2),
            "carbon_2021_kg": round(e1_total, 2),
            "delta_total_kg": round(e1_total - e0_total, 2),
            "delta_activity_kg": round(d_act, 2),
            "delta_intensity_kg": round(d_int, 2),
            "delta_grid_kg": round(d_grd, 2),
            "lmdi_residual_kg": round(
                (e1_total - e0_total) - (d_act + d_int + d_grd), 4
            ),
        })
    df = pd.DataFrame(rows).sort_values("delta_total_kg").reset_index(drop=True)
    if output_path is not None:
        df.to_csv(output_path, index=False)

    totals = df[
        ["delta_total_kg", "delta_activity_kg",
         "delta_intensity_kg", "delta_grid_kg"]
    ].sum()
    n_total_up = int((df["delta_total_kg"] > 0).sum())
    n_grid_down = int((df["delta_grid_kg"] < 0).sum())
    if verbose:
        print(f"  Period: {start}-{end}, countries with valid endpoints: {len(df)}")
        print(f"  Countries with emission increase 2012-2021: {n_total_up}/{len(df)}")
        print(f"  Countries with negative grid effect:         {n_grid_down}/{len(df)}")
        print(f"  Aggregate effects (kg CO2 per 1,000 population, summed):")
        print(f"    Activity:      {totals['delta_activity_kg']:+9.0f}")
        print(f"    Intensity:     {totals['delta_intensity_kg']:+9.0f}")
        print(f"    Grid:          {totals['delta_grid_kg']:+9.0f}")
        print(f"    Total observed:{totals['delta_total_kg']:+9.0f}")
    max_resid = df["lmdi_residual_kg"].abs().max()
    if verbose:
        print(f"  Max absolute residual (should be ~0): {max_resid:.2e}")
    return df


def energy_intensity_scenario_sensitivity(panel):
    """Compare 2012-2021 changes across per-examination kWh assumptions."""
    print("\n" + "=" * 70)
    print("ENERGY-INTENSITY SCENARIO SENSITIVITY (2012-2021)")
    print("=" * 70)

    rows = []
    lmdi_by_scenario = {}
    start = int(panel["year"].min())
    end = int(panel["year"].max())
    scenario_order = [
        "constant_2021",
        "literature_mean",
        "generational_efficiency",
    ]
    for scenario_key in scenario_order:
        scenario = ENERGY_INTENSITY_SCENARIOS[scenario_key]
        scenario_panel = apply_energy_intensity_scenario(panel, scenario_key)
        lmdi_df = lmdi_decomposition(
            scenario_panel,
            output_path=None,
            label=scenario["label"],
            verbose=False,
        )
        lmdi_by_scenario[scenario_key] = lmdi_df
        totals = lmdi_df[
            [
                "carbon_2012_kg", "carbon_2021_kg", "delta_total_kg",
                "delta_activity_kg", "delta_intensity_kg", "delta_grid_kg",
            ]
        ].sum()
        pct_change = totals["delta_total_kg"] / totals["carbon_2012_kg"] * 100
        n_up = int((lmdi_df["delta_total_kg"] > 0).sum())
        rows.append({
            "Scenario": scenario["label"],
            "Role": scenario["role"],
            "CT kWh 2012": scenario["ct_start"],
            "CT kWh 2021": scenario["ct_end"],
            "MRI kWh 2012": scenario["mri_start"],
            "MRI kWh 2021": scenario["mri_end"],
            "Carbon 2012 (kg)": round(totals["carbon_2012_kg"], 1),
            "Carbon 2021 (kg)": round(totals["carbon_2021_kg"], 1),
            "Net change (kg)": round(totals["delta_total_kg"], 1),
            "Net change (%)": round(pct_change, 1),
            "Activity effect (kg)": round(totals["delta_activity_kg"], 1),
            "Energy-intensity effect (kg)": round(totals["delta_intensity_kg"], 1),
            "Grid effect (kg)": round(totals["delta_grid_kg"], 1),
            "Countries with net increase": n_up,
            "Period": f"{start}-{end}",
        })
        direction = "increase" if pct_change >= 0 else "decrease"
        print(
            f"  {scenario['label']}: {abs(pct_change):.1f}% {direction} "
            f"({totals['delta_total_kg']:+.0f} kg CO2 / 1000 pop)"
        )

    sensitivity = pd.DataFrame(rows)
    sensitivity.to_csv(
        OUTPUT_DATA / "energy_intensity_scenario_sensitivity.csv",
        index=False,
    )
    reference_lmdi = lmdi_by_scenario["generational_efficiency"]
    reference_lmdi.to_csv(
        OUTPUT_DATA / "lmdi_reference_efficiency_decomposition.csv",
        index=False,
    )
    return sensitivity, reference_lmdi


# CT:MRI ratios for the anchor-ratio sweep (Supplementary Table 7). Multiplying
# both time-invariant per-examination electricity anchors by a common factor
# rescales absolute footprints but leaves relative statistics unchanged, so
# those statistics depend on the anchors only through the CT:MRI energy ratio.
# The endpoints bracket all boundary-consistent anchor combinations from the
# cited sources: 1:2 lies below the literature-mean ratio (15.6/5.5 = 1:2.8,
# Kouropoulos) and 1:17 above the active-state-consistent ratio from the
# primary source (19.9/1.2 = 1:16.6, Heye productive CT vs room-time MRI).
ANCHOR_RATIO_SWEEP = [2.0, 2.8, 4.0, MRI_KWH_2021 / CT_KWH_2021,
                      8.0, 10.0, 12.0, 14.0, 17.0]


def anchor_ratio_sweep(panel, n_iter=2000, seed=20260520):
    """Robustness of headline contrasts to the CT:MRI energy ratio."""
    print("\n" + "=" * 70)
    print("ANCHOR-RATIO SWEEP (Supplementary Table 7)")
    print("=" * 70)

    primary_ratio = MRI_KWH_2021 / CT_KWH_2021
    rows = []
    for ratio in ANCHOR_RATIO_SWEEP:
        p = panel.copy()
        p["kwh_ct"] = CT_KWH_2021
        p["kwh_mri"] = CT_KWH_2021 * ratio
        p["demand"] = (p["ct_exams_per_1000"] * p["kwh_ct"]
                       + p["mri_exams_per_1000"] * p["kwh_mri"])
        p["carbon"] = p["demand"] * p["grid_gco2"] / 1000.0

        c = p[p["year"] == 2021].copy()
        c["grid_q"] = pd.qcut(c["grid_gco2"], 4,
                              labels=["Q1", "Q2", "Q3", "Q4"])
        qmeans = c.groupby("grid_q", observed=True)["carbon"].mean()

        la = np.log(c["demand"])
        lg = np.log(c["grid_gco2"])
        vf = float(np.var(la + lg, ddof=1))
        rho = float(stats.spearmanr(c["grid_gco2"], c["demand"])[0])

        dummies = pd.get_dummies(c["grid_q"], drop_first=True, dtype=float)
        X = sm.add_constant(pd.concat(
            [la.rename("log_demand").reset_index(drop=True),
             dummies.reset_index(drop=True)], axis=1))
        model = sm.OLS(np.log(c["carbon"]).reset_index(drop=True), X).fit(
            cov_type="HC3")

        q1_grid = c.loc[c["grid_q"] == "Q1", "grid_gco2"].mean()
        clean = c["demand"] * q1_grid / 1000.0
        clean_reduction = float(
            (c["carbon"].sum() - clean.sum()) / c["carbon"].sum() * 100)

        p0 = p[p["year"] == p["year"].min()].set_index("country_code")
        p1 = p[p["year"] == p["year"].max()].set_index("country_code")
        c2012 = p0["carbon"]
        c2021_by_country = p1["carbon"]
        net_pct = float(
            (c2021_by_country.sum() - c2012.sum()) / c2012.sum() * 100)

        # Recompute the percentage change within every resample so numerator
        # and 2012 denominator correspond to the same sampled countries.
        rng = np.random.default_rng(seed)
        countries = c2012.index.to_numpy()
        boots = []
        for _ in range(n_iter):
            sample = rng.choice(countries, size=len(countries), replace=True)
            sampled_2012 = float(c2012.loc[sample].sum())
            sampled_2021 = float(c2021_by_country.loc[sample].sum())
            boots.append((sampled_2021 / sampled_2012 - 1) * 100)
        lo, hi = np.percentile(boots, [2.5, 97.5])

        label = f"1:{ratio:.1f}"
        if np.isclose(ratio, primary_ratio):
            label += " (primary, 3.3:19.9)"
        elif np.isclose(ratio, 2.8):
            label += " (literature-mean ratio)"
        elif np.isclose(ratio, 17.0):
            label += " (above active-state-consistent 1:16.6)"
        rows.append({
            "CT:MRI energy ratio": label,
            "Q4 vs Q1 mean footprint (fold)": round(qmeans["Q4"] / qmeans["Q1"], 2),
            "Variance share: grid intensity (%)": round(
                float(np.var(lg, ddof=1) / vf * 100), 1),
            "Variance share: kWh demand (%)": round(
                float(np.var(la, ddof=1) / vf * 100), 1),
            "Variance share: covariance x2 (%)": round(
                float(2 * np.cov(la, lg, ddof=1)[0, 1] / vf * 100), 1),
            "Spearman rho: kWh demand vs grid": round(rho, 2),
            "Same-activity Q4 contrast (fold)": round(
                float(np.exp(model.params["Q4"])), 2),
            "Clean-quartile reduction (%)": round(clean_reduction, 1),
            "Net change 2012-2021 (%)": round(net_pct, 1),
            "Net change country-resampling 95% interval": (
                f"{lo:.1f} to {hi:.1f}"),
        })
        print(f"  {label}: Q4/Q1 {rows[-1]['Q4 vs Q1 mean footprint (fold)']}, "
              f"grid var {rows[-1]['Variance share: grid intensity (%)']}%, "
              f"clean reduction {rows[-1]['Clean-quartile reduction (%)']}%, "
              f"net {rows[-1]['Net change 2012-2021 (%)']}% "
              f"({rows[-1]['Net change country-resampling 95% interval']})")

    sweep = pd.DataFrame(rows)
    sweep.to_csv(
        SUPPLEMENT_TABLES / "anchor_ratio_sweep.csv",
        index=False)
    print("  anchor_ratio_sweep.csv")
    return sweep


def aggregation_weighting_sensitivity(panel, pop, n_iter=2000, seed=20260704):
    """Population-weighted aggregation sensitivity for the headline index.

    The primary country-sum footprint index weights all 29 countries
    equally. This sensitivity recomputes the 2012-2021 net change and the
    2021 cleanest-quartile counterfactual reduction with country-year
    population weights (an OECD-wide per-capita rate, scaled per 1000
    population). The Q1 reference grid intensity is kept identical to the
    primary counterfactual so that only the aggregation choice varies.
    Uses its own RNG; the primary bootstrap stream is untouched.
    """
    if pop is None:
        return None
    print("\n" + "=" * 70)
    print("AGGREGATION WEIGHTING SENSITIVITY (population weights)")
    print("=" * 70)

    merged = panel.merge(pop, on=["country_code", "year"], how="left")
    if merged["population"].isna().any():
        missing = merged.loc[merged["population"].isna(), "country_code"].unique()
        print(f"  population missing for {missing}; skipping")
        return None

    start = int(merged["year"].min())
    end = int(merged["year"].max())
    p0 = merged[merged["year"] == start].set_index("country_code").sort_index()
    p1 = merged[merged["year"] == end].set_index("country_code").sort_index()

    c0 = p0["carbon_total_kg"].to_numpy()
    c1 = p1["carbon_total_kg"].to_numpy()
    w0 = p0["population"].to_numpy()
    w1 = p1["population"].to_numpy()
    grid1 = p1["grid_gco2"].to_numpy()
    ewa1 = (p1["ct_exams_per_1000"] * p1["kwh_ct"]
            + p1["mri_exams_per_1000"] * p1["kwh_mri"]).to_numpy()

    q1_mask = grid1 <= float(np.quantile(grid1, 0.25))
    q1_grid = float(grid1[q1_mask].mean())
    cf1 = ewa1 * q1_grid / 1000.0

    def net_change_pct(weights0, weights1):
        m0 = np.average(c0, weights=weights0)
        m1 = np.average(c1, weights=weights1)
        return (m1 / m0 - 1) * 100

    def q1_reduction_pct(weights1):
        obs = np.average(c1, weights=weights1)
        cf = np.average(cf1, weights=weights1)
        return (obs - cf) / obs * 100

    ones = np.ones_like(w1)
    results = {
        "net_change_unweighted_pct": net_change_pct(ones, ones),
        "net_change_weighted_pct": net_change_pct(w0, w1),
        "q1_reduction_unweighted_pct": q1_reduction_pct(ones),
        "q1_reduction_weighted_pct": q1_reduction_pct(w1),
    }

    rng = np.random.default_rng(seed)
    n_c = len(c0)
    boots = {"net_change_weighted_pct": [], "q1_reduction_weighted_pct": []}
    for _ in range(n_iter):
        s = rng.integers(0, n_c, size=n_c)
        m0 = np.average(c0[s], weights=w0[s])
        m1 = np.average(c1[s], weights=w1[s])
        boots["net_change_weighted_pct"].append((m1 / m0 - 1) * 100)
        obs = np.average(c1[s], weights=w1[s])
        cf = np.average(cf1[s], weights=w1[s])
        boots["q1_reduction_weighted_pct"].append((obs - cf) / obs * 100)
    cis = {k: (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975)))
           for k, v in boots.items()}

    table = pd.DataFrame([
        {
            "Metric": "Net change in footprint index, 2012-2021 (%)",
            "Unweighted (primary)": round(results["net_change_unweighted_pct"], 1),
            "Population-weighted": round(results["net_change_weighted_pct"], 1),
            "Population-weighted country-resampling 95% interval": (
                f"{cis['net_change_weighted_pct'][0]:.1f} to "
                f"{cis['net_change_weighted_pct'][1]:.1f}"),
        },
        {
            "Metric": "Q1 clean-grid counterfactual reduction, 2021 (%)",
            "Unweighted (primary)": round(results["q1_reduction_unweighted_pct"], 1),
            "Population-weighted": round(results["q1_reduction_weighted_pct"], 1),
            "Population-weighted country-resampling 95% interval": (
                f"{cis['q1_reduction_weighted_pct'][0]:.1f} to "
                f"{cis['q1_reduction_weighted_pct'][1]:.1f}"),
        },
    ])
    table.to_csv(OUTPUT_DATA / "aggregation_weighting_sensitivity.csv", index=False)

    print(f"  net change 2012-2021: unweighted "
          f"{results['net_change_unweighted_pct']:+.1f}% -> weighted "
          f"{results['net_change_weighted_pct']:+.1f}% "
          f"[{cis['net_change_weighted_pct'][0]:.1f}, "
          f"{cis['net_change_weighted_pct'][1]:.1f}]")
    print(f"  Q1 reduction 2021: unweighted "
          f"{results['q1_reduction_unweighted_pct']:.1f}% -> weighted "
          f"{results['q1_reduction_weighted_pct']:.1f}%")

    record_key_number(
        "weighted_net_change_pct", results["net_change_weighted_pct"],
        cis["net_change_weighted_pct"][0], cis["net_change_weighted_pct"][1],
        unit="%", formatted=f"{results['net_change_weighted_pct']:+.1f}",
        patterns=[f"{results['net_change_weighted_pct']:.1f}"],
        source="aggregation_weighting_sensitivity")
    record_key_number(
        "weighted_q1_reduction_pct", results["q1_reduction_weighted_pct"],
        cis["q1_reduction_weighted_pct"][0], cis["q1_reduction_weighted_pct"][1],
        unit="%", formatted=f"{results['q1_reduction_weighted_pct']:.1f}",
        source="aggregation_weighting_sensitivity")
    return table


def counterfactual_2021(panel):
    """Observed-activity counterfactuals replacing only grid intensity."""
    c2021 = panel[panel["year"] == 2021].copy()
    c2021["energy_weighted_activity"] = (
        c2021["ct_exams_per_1000"] * c2021["kwh_ct"] +
        c2021["mri_exams_per_1000"] * c2021["kwh_mri"]
    )
    c2021["grid_q"] = pd.qcut(
        c2021["grid_gco2"], 4, labels=["Q1 (Cleanest)", "Q2", "Q3", "Q4 (Dirtiest)"]
    )
    q1_grid = c2021.loc[c2021["grid_q"] == "Q1 (Cleanest)", "grid_gco2"].mean()
    median_grid = c2021["grid_gco2"].median()
    rows = []
    for _, row in c2021.iterrows():
        observed = row["carbon_total_kg"]
        median_carbon = row["energy_weighted_activity"] * median_grid / 1000
        clean_carbon = row["energy_weighted_activity"] * q1_grid / 1000
        rows.append({
            "Country": row["country_name"],
            "Grid 2021 (gCO2/kWh)": row["grid_gco2"],
            "Observed carbon (kg)": observed,
            "Carbon at OECD median grid (kg)": median_carbon,
            "Carbon at Q1 clean grid (kg)": clean_carbon,
            "Difference at median grid (kg)": observed - median_carbon,
            "Difference at Q1 clean grid (kg)": observed - clean_carbon,
            "Change at Q1 clean grid (%)": (1 - clean_carbon / observed) * 100,
        })
    cf = pd.DataFrame(rows).sort_values("Difference at Q1 clean grid (kg)", ascending=False)
    # Totals are computed on unrounded values so the total row is consistent
    # with sums of the (differently rounded) per-country cells elsewhere.
    totals = {
        "Country": f"TOTAL ({c2021['country_code'].nunique()} OECD)",
        "Grid 2021 (gCO2/kWh)": np.nan,
        "Observed carbon (kg)": cf["Observed carbon (kg)"].sum(),
        "Carbon at OECD median grid (kg)": cf["Carbon at OECD median grid (kg)"].sum(),
        "Carbon at Q1 clean grid (kg)": cf["Carbon at Q1 clean grid (kg)"].sum(),
        "Difference at median grid (kg)": (
            cf["Observed carbon (kg)"].sum() - cf["Carbon at OECD median grid (kg)"].sum()
        ),
        "Difference at Q1 clean grid (kg)": (
            cf["Observed carbon (kg)"].sum() - cf["Carbon at Q1 clean grid (kg)"].sum()
        ),
        "Change at Q1 clean grid (%)": (
            (1 - cf["Carbon at Q1 clean grid (kg)"].sum() / cf["Observed carbon (kg)"].sum()) * 100
        ),
    }
    cf = pd.concat([cf, pd.DataFrame([totals])], ignore_index=True)
    numeric_cols = [c for c in cf.columns if c != "Country"]
    cf[numeric_cols] = cf[numeric_cols].astype(float).round(1)

    # Sensitivity: restrict to OECD-sourced countries (exclude national-source
    # extensions such as Japan) and recompute the clean-grid reduction.
    if "provider_scope" in c2021.columns:
        oecd_only = c2021[~c2021["provider_scope"].astype(str)
                          .str.startswith("National")]
        if len(oecd_only) < len(c2021):
            act = (oecd_only["ct_exams_per_1000"] * oecd_only["kwh_ct"]
                   + oecd_only["mri_exams_per_1000"] * oecd_only["kwh_mri"])
            observed_sub = float((act * oecd_only["grid_gco2"] / 1000).sum())
            q1_mean = oecd_only.loc[
                pd.qcut(oecd_only["grid_gco2"], 4, labels=False) == 0,
                "grid_gco2"].mean()
            clean_sub = float((act * q1_mean / 1000).sum())
            reduction_sub = (1 - clean_sub / observed_sub) * 100
            print(f"  Q1 clean-grid reduction, OECD-sourced countries only "
                  f"(n={oecd_only.shape[0]}): {reduction_sub:.1f}%")
            record_key_number(
                "q1_clean_reduction_oecd_source_pct", reduction_sub,
                unit="%", formatted=f"{reduction_sub:.1f}",
                source="counterfactual_2021")

    # Sensitivity: countries with no imputed examination-rate cells at all.
    if {"ct_imputed", "mri_imputed"}.issubset(panel.columns):
        imputed_any = panel.groupby("country_code")[
            ["ct_imputed", "mri_imputed"]].any().any(axis=1)
        fully_observed = set(imputed_any[~imputed_any].index)
        sub = c2021[c2021["country_code"].isin(fully_observed)]
        if 0 < len(sub) < len(c2021):
            act = (sub["ct_exams_per_1000"] * sub["kwh_ct"]
                   + sub["mri_exams_per_1000"] * sub["kwh_mri"])
            observed_sub = float((act * sub["grid_gco2"] / 1000).sum())
            q1_mean = sub.loc[
                pd.qcut(sub["grid_gco2"], 4, labels=False) == 0,
                "grid_gco2"].mean()
            clean_sub = float((act * q1_mean / 1000).sum())
            reduction_fo = (1 - clean_sub / observed_sub) * 100
            print(f"  Q1 clean-grid reduction, fully observed countries only "
                  f"(n={sub.shape[0]}): {reduction_fo:.1f}%")
            record_key_number(
                "q1_clean_reduction_fully_observed_pct", reduction_fo,
                unit="%", formatted=f"{reduction_fo:.1f}",
                source="counterfactual_2021")
    cf.to_csv(OUTPUT_DATA / "counterfactual_2021.csv", index=False)
    return cf


def monte_carlo_sensitivity(panel, n_iter=5000, seed=20260512):
    """Sensitivity analysis for kWh/exam and grid-intensity uncertainty."""
    rng = np.random.default_rng(seed)
    c2021 = panel[panel["year"] == 2021].copy()
    ct = c2021["ct_exams_per_1000"].to_numpy()
    mri = c2021["mri_exams_per_1000"].to_numpy()
    grid = c2021["grid_gco2"].to_numpy()
    q = pd.qcut(c2021["grid_gco2"], 4, labels=False)
    q1_mask = q == 0
    q4_mask = q == 3
    q4_q1_ratios = []
    clean_reductions = []
    for _ in range(n_iter):
        # Modes are the 2021 anchors; corners are citable literature
        # values: CT lower = Roletto-derived efficiency value (2.8),
        # CT upper = Kouropoulos literature mean (5.5); MRI lower =
        # Kouropoulos literature mean (15.6), MRI upper = highest value
        # in the same compilation (NREL day-amortised, 25.8).
        ct_kwh = rng.triangular(2.8, 3.3, 5.5)
        mri_kwh = rng.triangular(15.6, 19.9, 25.8)
        grid_multiplier = rng.normal(1.0, 0.10, size=len(grid))
        grid_sample = grid * np.clip(grid_multiplier, 0.75, 1.25)
        activity = ct * ct_kwh + mri * mri_kwh
        carbon = activity * grid_sample / 1000
        q1_grid = grid_sample[q1_mask].mean()
        clean_carbon = activity * q1_grid / 1000
        q4_q1_ratios.append(carbon[q4_mask].mean() / carbon[q1_mask].mean())
        clean_reductions.append((carbon.sum() - clean_carbon.sum()) / carbon.sum() * 100)
    summary = pd.DataFrame([
        {
            "Sensitivity outcome": "Q4 versus Q1 total carbon ratio",
            "Median": np.median(q4_q1_ratios),
            "Lower 95% UI": np.quantile(q4_q1_ratios, 0.025),
            "Upper 95% UI": np.quantile(q4_q1_ratios, 0.975),
        },
        {
            "Sensitivity outcome": "Reduction if all countries had Q1 clean-grid intensity (%)",
            "Median": np.median(clean_reductions),
            "Lower 95% UI": np.quantile(clean_reductions, 0.025),
            "Upper 95% UI": np.quantile(clean_reductions, 0.975),
        },
    ]).round(2)
    summary.to_csv(OUTPUT_DATA / "monte_carlo_sensitivity.csv", index=False)
    return summary


# Two-part (fixed + variable) energy model parameters. f_fixed is the
# throughput-independent share of the per-examination kWh anchor, derived
# from the state-level measurements in Heye et al., Radiology 2020;
# 295:593-605 (University Hospital Basel, full-year 2015 metering):
# - CT: the anchor corresponds to all-state annual consumption per
#   examination (fleet total 78,679 kWh / 23,712 examinations = 3.3
#   kWh/exam, matching the 2021 anchor), so the fixed share is
#   1 - active-state share = 1 - 23,797/78,679 = 0.70 (idle + system-off).
# - MRI: the 19.9 kWh/exam anchor is measured room-time (active-state)
#   energy, so the fixed share within the anchor is the baseline
#   (idle-rate) power share of active-state power, mean 0.65 across the
#   measured units (0.63, 0.75, 0.57); the system-off cold-head energy is
#   outside the anchor entirely, making MRI estimates conservative.
# The reference utilization u_ref is set to the 2021 OECD median
# examinations per scanner, so the anchors are interpreted as amortised at
# a median-utilization system; f_fixed is varied by +/-0.15 as sensitivity.
TWO_PART_PARAMS = {
    "CT": {"f_fixed": 0.70},
    "MRI": {"f_fixed": 0.65},
}


def two_part_energy_model(panel, density, params=None, ratio_clip=(0.25, 4.0)):
    """Utilization-adjusted per-examination energy sensitivity (2021).

    The uniform kWh anchors implicitly assume every country operates
    scanners at the reference site's utilization. Because baseline and
    idle energy is quasi-fixed, effective kWh per examination rises when
    throughput per scanner falls. This sensitivity re-expresses per-exam
    energy as

        kwh_eff = kwh_ref * (f_fixed * clip(u_ref / U) + (1 - f_fixed))

    where U is the country-year examinations per scanner derived from OECD
    scanner density, and recomputes the 2021 footprint contrasts. The
    utilization ratio is clipped to `ratio_clip` to bound extrapolation
    beyond the reference measurement. Primary pipeline quantities are not
    modified.
    """
    from greenradiology.oecd_devices import interpolate_density

    if density is None or not len(density):
        return None
    params = params or TWO_PART_PARAMS

    print("\n" + "=" * 70)
    print("TWO-PART ENERGY MODEL (utilization-adjusted kWh, 2021)")
    print("=" * 70)

    years = sorted(panel["year"].unique())
    countries = sorted(panel["country_code"].dropna().unique())
    dens_panel, coverage = interpolate_density(density, countries, years)
    if dens_panel is None or not len(dens_panel):
        print("  no usable scanner-density series; skipping")
        return None

    wide = dens_panel.pivot_table(
        index=["country_code", "year"], columns="modality",
        values="units_per_million").reset_index()
    c2021 = panel[panel["year"] == 2021].merge(
        wide[wide["year"] == 2021], on=["country_code", "year"], how="left")
    included = c2021.dropna(subset=[m for m in ["CT", "MRI"] if m in c2021.columns])
    if "CT" not in c2021.columns or "MRI" not in c2021.columns or len(included) < 8:
        print("  insufficient CT/MRI density coverage in 2021; skipping")
        return None
    excluded = sorted(set(c2021["country_code"]) - set(included["country_code"]))

    d = included.copy()
    rows = []
    u_refs = {}
    for modality, act_col, dens_col in [
        ("CT", "ct_exams_per_1000", "CT"),
        ("MRI", "mri_exams_per_1000", "MRI"),
    ]:
        u = d[act_col] * 1000.0 / d[dens_col]
        d[f"u_{modality.lower()}"] = u
        # Anchors are interpreted as amortised at a median-utilization system.
        u_refs[modality] = float(u.median())

    def effective_kwh(modality, kwh_series, f_offset=0.0):
        f_fixed = min(max(params[modality]["f_fixed"] + f_offset, 0.0), 0.95)
        ratio = np.clip(u_refs[modality] / d[f"u_{modality.lower()}"],
                        ratio_clip[0], ratio_clip[1])
        return kwh_series * (f_fixed * ratio + (1 - f_fixed))

    def carbon_two_part(f_offset=0.0):
        return (
            d["ct_exams_per_1000"] * effective_kwh("CT", d["kwh_ct"], f_offset)
            + d["mri_exams_per_1000"] * effective_kwh("MRI", d["kwh_mri"], f_offset)
        ) * d["grid_gco2"] / 1000.0

    d["kwh_eff_ct"] = effective_kwh("CT", d["kwh_ct"])
    d["kwh_eff_mri"] = effective_kwh("MRI", d["kwh_mri"])
    d["carbon_2p_kg"] = carbon_two_part()

    rank_base = d["carbon_total_kg"].rank(ascending=False)
    rank_adj = d["carbon_2p_kg"].rank(ascending=False)
    rho_rank, _ = stats.spearmanr(rank_base, rank_adj)

    grid_q = pd.qcut(d["grid_gco2"], 4, labels=False)
    q4_q1_base = (d.loc[grid_q == 3, "carbon_total_kg"].mean()
                  / d.loc[grid_q == 0, "carbon_total_kg"].mean())
    q4_q1_adj = (d.loc[grid_q == 3, "carbon_2p_kg"].mean()
                 / d.loc[grid_q == 0, "carbon_2p_kg"].mean())
    q1_grid = d.loc[grid_q == 0, "grid_gco2"].mean()
    ewa_adj = (d["ct_exams_per_1000"] * d["kwh_eff_ct"]
               + d["mri_exams_per_1000"] * d["kwh_eff_mri"])
    reduction_adj = float(
        (d["carbon_2p_kg"].sum() - (ewa_adj * q1_grid / 1000.0).sum())
        / d["carbon_2p_kg"].sum() * 100)
    ewa_base = (d["ct_exams_per_1000"] * d["kwh_ct"]
                + d["mri_exams_per_1000"] * d["kwh_mri"])
    reduction_base = float(
        (d["carbon_total_kg"].sum() - (ewa_base * q1_grid / 1000.0).sum())
        / d["carbon_total_kg"].sum() * 100)

    f_sensitivity = {}
    for offset in (-0.15, 0.15):
        c2p = carbon_two_part(offset)
        ewa_o = c2p / d["grid_gco2"] * 1000.0
        f_sensitivity[offset] = {
            "q1_reduction_pct": float(
                (c2p.sum() - (ewa_o * q1_grid / 1000.0).sum()) / c2p.sum() * 100),
            "q4_q1_ratio": float(
                c2p[grid_q == 3].mean() / c2p[grid_q == 0].mean()),
        }

    for _, row in d.sort_values("carbon_2p_kg", ascending=False).iterrows():
        rows.append({
            "Country": row["country_name"],
            "CT per million": round(row["CT"], 1),
            "MRI per million": round(row["MRI"], 1),
            "CT exams per scanner": int(row["u_ct"]),
            "MRI exams per scanner": int(row["u_mri"]),
            "Effective CT kWh/exam": round(row["kwh_eff_ct"], 1),
            "Effective MRI kWh/exam": round(row["kwh_eff_mri"], 1),
            "Base carbon (kg)": round(row["carbon_total_kg"], 1),
            "Utilisation-adjusted carbon (kg)": round(row["carbon_2p_kg"], 1),
            "Rank (base)": int(rank_base.loc[row.name]),
            "Rank (adjusted)": int(rank_adj.loc[row.name]),
        })
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT_DATA / "two_part_energy_sensitivity.csv", index=False)

    summary = {
        "n_included": int(len(d)),
        "excluded": excluded,
        "rank_agreement_rho": float(rho_rank),
        "q4_q1_ratio_base": float(q4_q1_base),
        "q4_q1_ratio_adjusted": float(q4_q1_adj),
        "q1_reduction_base_pct": reduction_base,
        "q1_reduction_adjusted_pct": reduction_adj,
        "params": params,
        "u_refs": u_refs,
        "f_sensitivity": f_sensitivity,
        "ratio_clip": ratio_clip,
    }
    print(f"  countries included: {len(d)}/{len(countries)} "
          f"(excluded: {', '.join(excluded) if excluded else 'none'})")
    print(f"  rank agreement (base vs adjusted): rho={rho_rank:.3f}")
    print(f"  Q4/Q1 carbon ratio: base {q4_q1_base:.2f} -> adjusted {q4_q1_adj:.2f}")
    print(f"  Q1 clean-grid reduction: base {reduction_base:.1f}% "
          f"-> adjusted {reduction_adj:.1f}%")

    record_key_number(
        "twopart_rank_agreement_rho", rho_rank, unit="rho",
        formatted=f"{rho_rank:.2f}", source="two_part_energy_model")
    record_key_number(
        "twopart_q1_reduction_adjusted_pct", reduction_adj, unit="%",
        formatted=f"{reduction_adj:.1f}", source="two_part_energy_model")
    record_key_number(
        "twopart_q4_q1_ratio_adjusted", q4_q1_adj, unit="fold",
        formatted=f"{q4_q1_adj:.2f}", source="two_part_energy_model")

    return {"table": table, "summary": summary, "coverage": coverage,
            "data": d}


def growth_rate_robustness(panel):
    """Sensitivity of country-level growth rates to the estimation method.

    The primary analysis uses endpoint compound annual growth (2012-2021).
    This compares it with (a) a log-linear OLS trend fitted to all ten
    annual observations per country and (b) an endpoint CAGR restricted to
    2012-2019, which excludes the COVID-affected years.
    """
    print("\n" + "=" * 70)
    print("GROWTH-RATE ROBUSTNESS")
    print("=" * 70)

    def endpoint_cagr(series, years, end_year=None):
        s = pd.Series(series.values, index=years.values).sort_index()
        if end_year is not None:
            s = s[s.index <= end_year]
        if len(s) < 2 or s.iloc[0] <= 0:
            return np.nan
        n = s.index[-1] - s.index[0]
        return ((s.iloc[-1] / s.iloc[0]) ** (1 / n) - 1) * 100

    def trend_growth(series, years):
        mask = series > 0
        if mask.sum() < 3:
            return np.nan
        slope = np.polyfit(years[mask], np.log(series[mask]), 1)[0]
        return (np.exp(slope) - 1) * 100

    rows = []
    for iso3, cdf in panel.sort_values("year").groupby("country_code"):
        row = {"Country": COUNTRY_NAMES.get(iso3, iso3)}
        for col, label in [("ct_exams_per_1000", "CT"), ("mri_exams_per_1000", "MRI")]:
            row[f"{label} CAGR 2012-2021 (%)"] = round(
                endpoint_cagr(cdf[col], cdf["year"]), 1)
            row[f"{label} log-linear trend (%)"] = round(
                trend_growth(cdf[col].to_numpy(dtype=float),
                             cdf["year"].to_numpy(dtype=float)), 1)
            row[f"{label} CAGR 2012-2019 (%)"] = round(
                endpoint_cagr(cdf[col], cdf["year"], end_year=2019), 1)
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("Country").reset_index(drop=True)

    medians = {"Country": "OECD median"}
    agreement = {"Country": "Spearman rho vs primary CAGR"}
    for label in ["CT", "MRI"]:
        for variant in [f"{label} CAGR 2012-2021 (%)",
                        f"{label} log-linear trend (%)",
                        f"{label} CAGR 2012-2019 (%)"]:
            medians[variant] = round(df[variant].median(), 1)
            if variant == f"{label} CAGR 2012-2021 (%)":
                agreement[variant] = ""
            else:
                ok = df[[f"{label} CAGR 2012-2021 (%)", variant]].dropna()
                rho, _ = stats.spearmanr(ok.iloc[:, 0], ok.iloc[:, 1])
                agreement[variant] = round(float(rho), 2)
    df = pd.concat([df, pd.DataFrame([medians, agreement])], ignore_index=True)
    df.to_csv(OUTPUT_DATA / "growth_rate_robustness.csv", index=False)

    print(f"  CT  medians: CAGR {medians['CT CAGR 2012-2021 (%)']}%, "
          f"trend {medians['CT log-linear trend (%)']}%, "
          f"pre-COVID {medians['CT CAGR 2012-2019 (%)']}%")
    print(f"  MRI medians: CAGR {medians['MRI CAGR 2012-2021 (%)']}%, "
          f"trend {medians['MRI log-linear trend (%)']}%, "
          f"pre-COVID {medians['MRI CAGR 2012-2019 (%)']}%")

    for label in ["CT", "MRI"]:
        record_key_number(
            f"{label.lower()}_trend_growth_median_pct",
            medians[f"{label} log-linear trend (%)"], unit="%",
            formatted=f"{medians[f'{label} log-linear trend (%)']}",
            source="growth_rate_robustness")
        record_key_number(
            f"{label.lower()}_cagr_2019_median_pct",
            medians[f"{label} CAGR 2012-2019 (%)"], unit="%",
            formatted=f"{medians[f'{label} CAGR 2012-2019 (%)']}",
            source="growth_rate_robustness")
    return df


# ==================================================================
# 5. SCENARIO PROJECTIONS TO 2030
# ==================================================================

def _activity_growth_rate(cdf, column, method):
    """Estimate annual activity growth under a named projection method."""
    cdf = cdf.sort_values("year")
    series = cdf.set_index("year")[column].astype(float)
    if method == "endpoint_2012_2021":
        start, end = 2012, 2021
        return (series.loc[end] / series.loc[start]) ** (1 / (end - start)) - 1
    if method == "log_linear_2012_2021":
        if (series <= 0).any():
            return np.nan
        slope = np.polyfit(
            series.index.to_numpy(), np.log(series.to_numpy()), 1)[0]
        return np.exp(slope) - 1
    if method == "endpoint_2012_2019":
        start, end = 2012, 2019
        return (series.loc[end] / series.loc[start]) ** (1 / (end - start)) - 1
    raise ValueError(f"Unknown activity projection method: {method}")


def scenario_2030(panel):
    """Project imaging demand and carbon under four grid scenarios.

    The country-level output retains the primary endpoint-CAGR method. A
    separate sensitivity table compares it with a full-period log-linear
    trend and a pre-COVID endpoint CAGR.
    """
    print("\n" + "=" * 70)
    print("2030 SCENARIO PROJECTIONS")
    print("=" * 70)

    scenarios = {
        "BAU": 0.0,
        "NDC-range -30%": 0.3,
        "2°C benchmark -50%": 0.5,
        "Near-zero stress test -90%": 0.9,
    }

    methods = {
        "endpoint_2012_2021": "Endpoint CAGR, 2012-2021 (primary)",
        "log_linear_2012_2021": "Log-linear trend, 2012-2021",
        "endpoint_2012_2019": "Endpoint CAGR, 2012-2019 (pre-COVID)",
    }

    all_projections = []
    for method, method_label in methods.items():
        for iso3, cdf in panel.groupby("country_code"):
            cdf = cdf.sort_values("year")
            ct1 = float(cdf.loc[cdf["year"] == 2021,
                                "ct_exams_per_1000"].iloc[0])
            mri1 = float(cdf.loc[cdf["year"] == 2021,
                                 "mri_exams_per_1000"].iloc[0])
            ct_growth = _activity_growth_rate(
                cdf, "ct_exams_per_1000", method)
            mri_growth = _activity_growth_rate(
                cdf, "mri_exams_per_1000", method)
            fossil_2021 = cdf["fossil_elec_pct"].iloc[-1]
            grid_2021 = cdf["grid_gco2"].iloc[-1]

            ct_2030 = ct1 * (1 + ct_growth) ** 9
            mri_2030 = mri1 * (1 + mri_growth) ** 9
            # Hold per-exam electricity use at the 2021 analytic anchor.
            for scen, reduction in scenarios.items():
                fossil_2030 = fossil_2021 * (1 - reduction)
                grid_2030 = (
                    CLEAN_GRID_FLOOR
                    + (grid_2021 - CLEAN_GRID_FLOOR) * (1 - reduction)
                )
                carbon = (
                    ct_2030 * CT_KWH_2021 + mri_2030 * MRI_KWH_2021
                ) * grid_2030 / 1000
                all_projections.append({
                    "activity_projection_method": method,
                    "activity_projection_label": method_label,
                    "country_code": iso3,
                    "country_name": COUNTRY_NAMES.get(iso3, iso3),
                    "scenario": scen,
                    "ct_growth_annual_pct": ct_growth * 100,
                    "mri_growth_annual_pct": mri_growth * 100,
                    "ct_2030": round(ct_2030),
                    "mri_2030": round(mri_2030),
                    "fossil_2030": round(fossil_2030, 1),
                    "grid_gco2_2030": round(grid_2030),
                    "carbon_2030_kg": round(carbon, 1),
                    "ct_2021": ct1,
                    "fossil_2021": fossil_2021,
                    "grid_gco2_2021": grid_2021,
                })

    all_proj = pd.DataFrame(all_projections)
    proj = (all_proj[
        all_proj["activity_projection_method"] == "endpoint_2012_2021"
    ].drop(columns=[
        "activity_projection_method", "activity_projection_label",
        "ct_growth_annual_pct", "mri_growth_annual_pct",
    ]))
    proj.to_csv(OUTPUT_DATA / "scenario_2030.csv", index=False)

    sensitivity_rows = []
    for method, method_label in methods.items():
        method_proj = all_proj[
            all_proj["activity_projection_method"] == method]
        bau_total = method_proj.loc[
            method_proj["scenario"] == "BAU", "carbon_2030_kg"].sum()
        for scen in scenarios:
            total = method_proj.loc[
                method_proj["scenario"] == scen, "carbon_2030_kg"].sum()
            sensitivity_rows.append({
                "Activity projection": method_label,
                "Grid scenario": scen,
                "Country-sum footprint index, 2030 "
                "(kg CO2 per 1000 population)": round(total, 1),
                "Percent of method-specific BAU": round(
                    total / bau_total * 100, 1),
            })
            if method == "endpoint_2012_2021":
                print(
                    f"  {scen:25s}: {total:8.0f} kg CO2/1000pop total  "
                    f"({total / bau_total * 100:.0f}% of BAU)")

    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity.to_csv(
        OUTPUT_DATA / "scenario_2030_growth_sensitivity.csv", index=False)
    primary_totals = proj.groupby("scenario")["carbon_2030_kg"].sum()
    primary_bau = primary_totals["BAU"]
    record_key_number(
        "bau_2030_index", primary_bau, unit="kg CO2 / 1000 pop",
        formatted=f"{primary_bau:,.1f}", source="scenario_2030")
    for scenario, key in [
        ("NDC-range -30%", "ndc_2030_reduction_pct"),
        ("2°C benchmark -50%", "benchmark_2030_reduction_pct"),
        ("Near-zero stress test -90%", "near_zero_2030_reduction_pct"),
    ]:
        reduction = (1 - primary_totals[scenario] / primary_bau) * 100
        record_key_number(
            key, reduction, unit="%", formatted=f"{reduction:.1f}",
            source="scenario_2030")
    print("  scenario_2030_growth_sensitivity.csv")

    return proj


# ==================================================================
# MAIN
# ==================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the Radiology Carbon Divide analysis."
    )
    return parser.parse_args()


def record_examination_rate_medians(panel):
    """Record the 2021 median and IQR of the examination rates."""
    y21 = panel[panel["year"] == panel["year"].max()]
    for label in ("ct", "mri"):
        rate = y21[f"{label}_exams_per_1000"]
        med, lo, hi = rate.median(), rate.quantile(.25), rate.quantile(.75)
        record_key_number(
            f"{label}_rate_2021_median", med, lo, hi,
            unit="exams per 1000 population", formatted=f"{med:.1f}",
            patterns=[f"{lo:.1f} to {hi:.1f}"],
            source="record_examination_rate_medians")


def main():
    parse_args()
    ensure_output_dirs()

    print("=" * 60)
    print("THE RADIOLOGY CARBON DIVIDE")
    print("=" * 60 + "\n")

    panel = load_panel()
    try:
        density = load_scanner_density(panel["country_code"].dropna().unique())
    except Exception as exc:
        print(f"Scanner-density loading failed: {exc}")
        density = None
    if density is None:
        print("Scanner density unavailable; the utilization-adjusted "
              "sensitivity (Supplementary Table 1) will be skipped.")
    gdf, desc_report = descriptive(panel)
    reg_results = demand_drivers(panel)
    c2021 = carbon_analysis(panel)
    within = within_country_decoupling(panel)
    lmdi_df = lmdi_decomposition(panel)
    energy_sensitivity, _reference_lmdi_df = energy_intensity_scenario_sensitivity(panel)
    boot_cis = bootstrap_headline_cis(panel, lmdi_df)
    growth_df = growth_rate_robustness(panel)
    twopart = two_part_energy_model(panel, density)
    pop = load_population(panel["country_code"].dropna().unique())
    from greenradiology.fleet import scanner_fleet_analysis
    from greenradiology.oecd_devices import load_scanner_density_by_scope
    fleet = scanner_fleet_analysis(panel, load_scanner_density_by_scope(), pop,
                                   OUTPUT_DATA, record=record_key_number)
    from greenradiology.global_fleet import global_fleet_analysis
    global_fleet = global_fleet_analysis(OUTPUT_DATA, record=record_key_number)
    weighting = aggregation_weighting_sensitivity(panel, pop)
    anchor_ratio_sweep(panel)
    proj = scenario_2030(panel)

    record_examination_rate_medians(panel)
    decoupling_statistics(panel, bootstrap_cis=boot_cis, within=within)
    monte_carlo_sensitivity(panel)
    counterfactual_2021(panel)
    emit_key_numbers()

    print(f"\n{'=' * 60}")
    print(f"All outputs: {OUTPUTS}")
    for f in sorted(OUTPUTS.rglob("*")):
        if f.is_file():
            rel = f.relative_to(OUTPUTS)
            print(f"  {rel} ({f.stat().st_size/1024:.0f} KB)")
    print("=" * 60)


if __name__ == "__main__":
    main()
