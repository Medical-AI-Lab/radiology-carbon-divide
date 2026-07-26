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

Output: analysis data, manuscript figures and tables, supplemental displays, and an analysis report.
"""

import argparse
import json
import os
import urllib.parse
import urllib.request
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from pathlib import Path

from greenradiology.oecd_devices import load_scanner_density

warnings.filterwarnings("ignore")
sns.set_theme(style="ticks", font_scale=1.0)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "axes.edgecolor": "#1B1919",
    "axes.linewidth": 0.8,
    "axes.labelcolor": "#1B1919",
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "normal",
    "xtick.color": "#1B1919",
    "ytick.color": "#1B1919",
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "grid.color": "#E6E6E6",
    "grid.linewidth": 0.6,
    "lines.linewidth": 1.6,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
})

ROOT = Path(__file__).resolve().parents[2]
TMP = ROOT / "tmp"
PROCESSED_DATA = ROOT / "data" / "processed"
EXTERNAL_DATA = ROOT / "data" / "external"
OUTPUTS = ROOT / "outputs"
ANALYSIS_OUTPUTS = OUTPUTS / "analysis"
MANUSCRIPT_OUTPUTS = OUTPUTS / "manuscript"
OUTPUT_DATA = ANALYSIS_OUTPUTS / "data"
FIGURES = MANUSCRIPT_OUTPUTS / "figures"
TABLES = MANUSCRIPT_OUTPUTS / "tables"
REPORTS = ANALYSIS_OUTPUTS / "reports"
SUPPLEMENT = MANUSCRIPT_OUTPUTS / "supplement"
SUPPLEMENT_FIGURES = SUPPLEMENT / "figures"
ASSET_FIGURES = ROOT / "manuscript" / "assets" / "figures"
SUPPLEMENT_TABLES = SUPPLEMENT / "tables"


def ensure_output_dirs():
    """Create the output directory tree used by the analysis."""
    for path in [
        PROCESSED_DATA, EXTERNAL_DATA, OUTPUT_DATA, FIGURES, TABLES, REPORTS,
        SUPPLEMENT_FIGURES, SUPPLEMENT_TABLES,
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

# Figure palette: colour-vision-deficiency-safe colours (Okabe-Ito and Tol
# anchors) alongside restrained Lancet-style blues. Clean/dirty grid contrasts
# use bluish green versus vermilion, which remain distinguishable under
# deuteranopia and protanopia (unlike the previous green/red pairing).
CT_COL = "#00468B"
MRI_COL = "#925E9F"
GRID_CLEAN_COL = "#009E73"
GRID_DIRTY_COL = "#D55E00"
GRID_MID_COL = "#ADB6B6"
NEUTRAL_COL = "#1B1919"
LIGHT_LINE_COL = "#D9D9D9"
ALT_BLUE_COL = "#0072B2"
SOFT_RED_COL = "#882255"
CARBON_CMAP = LinearSegmentedColormap.from_list(
    "cvd_carbon", ["#F7F7F7", "#FDB863", "#D55E00", "#882255"]
)
GRID_CMAP = LinearSegmentedColormap.from_list(
    "cvd_grid", ["#009E73", "#F7F7F7", "#FDB863", "#D55E00"]
)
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

# Backward-compatible aliases used in reports and legacy figure code.
CLEAN_COL = GRID_CLEAN_COL
DIRTY_COL = GRID_DIRTY_COL
MID_COL = GRID_MID_COL


def style_axis(ax, grid_axis="y"):
    """Apply consistent Lancet-like axis styling."""
    ax.set_facecolor("white")
    ax.grid(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#E6E6E6", linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(NEUTRAL_COL)
    ax.spines["bottom"].set_color(NEUTRAL_COL)
    ax.tick_params(axis="both", colors=NEUTRAL_COL, width=0.8, length=3)


def panel_label(ax, label):
    """Place a bold panel letter in a journal-style position."""
    ax.text(
        -0.08, 1.04, label, transform=ax.transAxes,
        ha="left", va="bottom", fontsize=12, fontweight="bold",
        color=NEUTRAL_COL
    )


def label_country_points(ax, data, x_col, y_col, text_col="country_code", fontsize=4.9):
    """Place compact labels and iteratively reduce collisions in display space."""
    texts = []
    points = []
    for _, row in data.sort_values(y_col, ascending=False).iterrows():
        x = float(row[x_col])
        y = float(row[y_col])
        txt = ax.text(
            x, y, str(row[text_col]), fontsize=fontsize, color=NEUTRAL_COL,
            ha="center", va="center", clip_on=True, zorder=5,
            path_effects=[pe.withStroke(linewidth=1.7, foreground="white", alpha=0.95)],
        )
        texts.append(txt)
        points.append((x, y))

    fig = ax.figure
    for _ in range(80):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ax_box = ax.get_window_extent(renderer).expanded(0.98, 0.96)
        moved = False

        for i, txt in enumerate(texts):
            bb = txt.get_window_extent(renderer).expanded(1.08, 1.20)
            px, py = ax.transData.transform(points[i])
            if bb.contains(px, py):
                dx = 6 if bb.x1 < ax_box.x1 - 12 else -6
                dy = 5 if bb.y1 < ax_box.y1 - 10 else -5
                cx, cy = ax.transData.transform(txt.get_position())
                txt.set_position(ax.transData.inverted().transform((cx + dx, cy + dy)))
                moved = True

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for i in range(len(texts)):
            bb_i = texts[i].get_window_extent(renderer).expanded(1.06, 1.18)
            for j in range(i + 1, len(texts)):
                bb_j = texts[j].get_window_extent(renderer).expanded(1.06, 1.18)
                if not bb_i.overlaps(bb_j):
                    continue
                ci = np.array([(bb_i.x0 + bb_i.x1) / 2, (bb_i.y0 + bb_i.y1) / 2])
                cj = np.array([(bb_j.x0 + bb_j.x1) / 2, (bb_j.y0 + bb_j.y1) / 2])
                delta = ci - cj
                if np.allclose(delta, 0):
                    delta = np.array([1.0, 1.0])
                delta = delta / np.linalg.norm(delta)
                shift = delta * 2.4
                for txt, direction in [(texts[i], shift), (texts[j], -shift)]:
                    cx, cy = ax.transData.transform(txt.get_position())
                    txt.set_position(ax.transData.inverted().transform((cx + direction[0], cy + direction[1])))
                moved = True

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for txt in texts:
            bb = txt.get_window_extent(renderer)
            dx = min(0, ax_box.x1 - bb.x1) + max(0, ax_box.x0 - bb.x0)
            dy = min(0, ax_box.y1 - bb.y1) + max(0, ax_box.y0 - bb.y0)
            if dx or dy:
                cx, cy = ax.transData.transform(txt.get_position())
                txt.set_position(ax.transData.inverted().transform((cx + dx, cy + dy)))
                moved = True

        if not moved:
            break


def format_p_value(p):
    """Format p values for compact figure and table display."""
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


def save_figure(fig, filename, supplemental=False):
    """Save figures with consistent publication settings."""
    stem = Path(filename).stem
    target = SUPPLEMENT_FIGURES if supplemental else FIGURES
    target.mkdir(parents=True, exist_ok=True)
    ASSET_FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(target / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(ASSET_FIGURES / f"{stem}.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {stem}.pdf")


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


# CT:MRI ratios for the anchor-ratio sweep (Supplementary Table 7). Constant
# per-examination electricity enters the footprint as a uniform multiplier,
# so every relative statistic depends on the anchors only through the CT:MRI
# energy ratio (absolute index values scale proportionally with the level).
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
        SUPPLEMENT_TABLES / "supplementary_table7_anchor_ratio_sweep.csv",
        index=False)
    lines = [
        "# Supplementary Table 7. Robustness of Headline Contrasts to the "
        "CT:MRI Per-Examination Energy Ratio",
        "",
        render_markdown_table(sweep),
        "",
        "Because constant per-examination electricity use enters the "
        "footprint as a uniform multiplier, every relative statistic depends "
        "on the CT and MRI anchors only through their ratio; absolute index "
        "values scale proportionally with the anchor level. Each row "
        "re-computes the headline contrasts with the CT anchor fixed and the "
        "MRI anchor set to the stated ratio. The swept range brackets all "
        "boundary-consistent anchor combinations from the cited "
        "measurements: 1:2 lies below the literature-mean ratio "
        "(5.5:15.6 = 1:2.8) and 1:17 above the active-state-consistent "
        "ratio from the primary source (1.2:19.9 = 1:16.6, productive CT "
        "versus room-time MRI). Confidence intervals use the same estimand "
        "as the headline interval: in each country-level cluster-bootstrap "
        "resample (2000 iterations), the percentage change is recomputed from "
        "that resample's 2012 and 2021 country-sum indices. A dedicated "
        "bootstrap stream is used, so the primary-ratio row can differ "
        "slightly from the headline interval in the Results.",
        "",
    ]
    (SUPPLEMENT_TABLES / "supplementary_table7_anchor_ratio_sweep.md"
     ).write_text("\n".join(lines) + "\n")
    print("  supplementary_table7_anchor_ratio_sweep.csv")
    print("  supplementary_table7_anchor_ratio_sweep.md")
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


def render_markdown_table(df):
    df = df.fillna("")
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def write_simple_markdown_table(path, title, df):
    """Write a publication-friendly single-panel Markdown table."""
    lines = [f"# {title}", "", render_markdown_table(df), ""]
    path.write_text("\n".join(lines))


def write_markdown_table(path, title, panel_a, panel_b, panel_c):
    """Write a publication-friendly Markdown version of the grid-quartile table."""
    lines = [f"# {title}", ""]
    for heading, df in [
        ("Panel A. Activity and carbon by grid emissions quartile", panel_a),
        ("Panel B. Spearman correlations with grid carbon intensity", panel_b),
        ("Panel C. Same-activity grid contrasts and sensitivity analyses", panel_c),
    ]:
        lines.extend([f"## {heading}", "", render_markdown_table(df), ""])
    lines.extend([
        "— indicates that no p value is reported: the footprint-grid "
        "correlation in Panel B is partly definitional because grid intensity "
        "enters the carbon accounting formula; the same-activity quartile "
        "contrasts in Panel C compare groups defined by ranking that same "
        "grid intensity, so they differ from zero by construction and their "
        "HC3 intervals are reported as descriptive country-sampling "
        "uncertainty rather than hypothesis tests; the variance-decomposition "
        "rows are exact accounting shares of the multiplicative identity "
        "(log footprint = log kWh-demand + log grid intensity) with "
        "country-resampling bootstrap intervals; and the Monte Carlo rows in "
        "Panel C report uncertainty intervals rather than hypothesis tests.",
        "",
    ])
    path.write_text("\n".join(lines) + "\n")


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
    bau_sensitivity = sensitivity.loc[
        sensitivity["Grid scenario"] == "BAU",
        "Country-sum footprint index, 2030 (kg CO2 per 1000 population)",
    ]
    record_key_number(
        "bau_2030_growth_sensitivity_low", bau_sensitivity.min(),
        unit="kg CO2 / 1000 pop", formatted=f"{bau_sensitivity.min():,.1f}",
        source="scenario_2030_growth_sensitivity")
    record_key_number(
        "bau_2030_growth_sensitivity_high", bau_sensitivity.max(),
        unit="kg CO2 / 1000 pop", formatted=f"{bau_sensitivity.max():,.1f}",
        source="scenario_2030_growth_sensitivity")
    print("  scenario_2030_growth_sensitivity.csv")

    return proj


# ==================================================================
# 6. FIGURES
# ==================================================================

def fig1_growth_and_carbon(panel):
    """Figure 1: Imaging growth, grid intensity, and empirical carbon divide."""
    fig = plt.figure(figsize=(174/25.4, 155/25.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.85, 1.35], wspace=0.36, hspace=0.58)
    ax_growth_ct = fig.add_subplot(gs[0, 0])
    ax_growth_mri = fig.add_subplot(gs[0, 1])
    ax_grid = fig.add_subplot(gs[1, 0])
    ax_carbon = fig.add_subplot(gs[1, 1])
    c2021 = panel[panel["year"] == 2021].copy()
    demand_ymax = max(
        panel["ct_exams_per_1000"].max(),
        panel["mri_exams_per_1000"].max()
    ) * 1.08

    # Panels A-B: growth trajectories, separated by modality
    for ax, label, value_col, color, title, ylabel, marker in [
        (ax_growth_ct, "A", "ct_exams_per_1000", CT_COL, "CT examinations", "CT examinations per 1000", "o"),
        (ax_growth_mri, "B", "mri_exams_per_1000", MRI_COL, "MRI examinations", "MRI examinations per 1000", "o"),
    ]:
        panel_label(ax, label)
        for i, (_, cd) in enumerate(panel.groupby("country_code")):
            cd = cd.sort_values("year")
            ax.plot(
                cd["year"], cd[value_col], color=LIGHT_LINE_COL, lw=0.7, alpha=0.8,
                label="Individual countries" if i == 0 else None
            )
        median_trend = panel.groupby("year")[value_col].median()
        ax.plot(
            median_trend.index, median_trend.values,
            color=color, lw=2.0, marker=marker, ms=3.5, label="OECD median"
        )
        ax.axvspan(2019.5, 2020.5, alpha=0.16, color=GRID_MID_COL, lw=0)
        ax.set_title(title)
        ax.set_xlabel("Year")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, demand_ymax)
        handles, labels_ = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels_[::-1], loc="upper left", fontsize=7)
        style_axis(ax, grid_axis="y")

    # Panel C: Grid emission factor by country (2021)
    ax = ax_grid
    panel_label(ax, "C")
    c2021_sorted = c2021.sort_values("grid_gco2")
    grid_colors = GRID_CMAP(plt.Normalize(0, 800)(c2021_sorted["grid_gco2"]))
    ax.barh(range(len(c2021_sorted)), c2021_sorted["grid_gco2"],
            color=grid_colors,
            edgecolor=NEUTRAL_COL, linewidth=0.3, alpha=0.9)
    ax.set_yticks(range(len(c2021_sorted)))
    ax.set_yticklabels(c2021_sorted["country_code"], fontsize=5.5)
    ax.set_xlabel("Grid carbon intensity (gCO₂/kWh)")
    ax.set_title("Grid carbon intensity, 2021")
    style_axis(ax, grid_axis="x")

    # Panel D: Carbon per 1000 pop - stacked CT + MRI
    ax = ax_carbon
    panel_label(ax, "D")
    c2021_sorted2 = c2021.sort_values("carbon_total_kg")
    y_pos = range(len(c2021_sorted2))
    ax.barh(y_pos, c2021_sorted2["carbon_ct_kg"],
            color=CT_COL, edgecolor=NEUTRAL_COL, linewidth=0.3, alpha=0.85, label="CT")
    ax.barh(y_pos, c2021_sorted2["carbon_mri_kg"],
            left=c2021_sorted2["carbon_ct_kg"].values,
            color=MRI_COL, edgecolor=NEUTRAL_COL, linewidth=0.3, alpha=0.85, label="MRI")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(c2021_sorted2["country_code"], fontsize=5.5)
    ax.set_xlabel("kg CO₂ per 1000 population")
    ax.set_title("CT/MRI footprint, 2021")
    ax.legend(loc="lower right", fontsize=7)
    style_axis(ax, grid_axis="x")

    fig.tight_layout(rect=[0.08, 0.01, 1, 1])
    save_figure(fig, "figure1_carbon_divide.png")


def fig3_carbon_trend(panel):
    """Figure 3: Carbon footprint trajectories 2012-2021."""
    fig, axes = plt.subplots(1, 2, figsize=(174/25.4, 112/25.4))

    # Panel A: Total carbon trend by country group
    ax = axes[0]
    ax.text(
        -0.10, 1.04, "A", transform=ax.transAxes,
        ha="left", va="bottom", fontsize=12, fontweight="bold",
        color=NEUTRAL_COL
    )
    panel_copy = panel.copy()
    c2021 = panel_copy[panel_copy["year"] == 2021]
    median_grid = c2021["grid_gco2"].median()
    dirty_countries = c2021[c2021["grid_gco2"] >= median_grid]["country_code"].values
    clean_countries = c2021[c2021["grid_gco2"] < median_grid]["country_code"].values

    for label, countries, color in [
        ("High-carbon grid (top 50%)", dirty_countries, DIRTY_COL),
        ("Low-carbon grid (bottom 50%)", clean_countries, CLEAN_COL)]:
        grp = panel_copy[panel_copy["country_code"].isin(countries)]
        trend = grp.groupby("year")["carbon_total_kg"].mean()
        ax.plot(trend.index, trend.values, marker="o", ms=3.8, lw=1.8, color=color, label=label)

    ax.axvspan(2019.5, 2020.5, alpha=0.16, color=GRID_MID_COL, lw=0)
    ax.set_xlabel("Year")
    ax.set_ylabel("Mean kg CO₂ per 1000 population")
    ax.set_title("Carbon trajectory by grid type")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, fontsize=7.2)
    style_axis(ax, grid_axis="y")

    # Panel B: Decomposition — demand growth vs grid decarbonization
    ax = axes[1]
    ax.text(
        -0.10, 1.04, "B", transform=ax.transAxes,
        ha="left", va="bottom", fontsize=12, fontweight="bold",
        color=NEUTRAL_COL
    )
    # For each year, compute what carbon WOULD have been at 2012 grid vs 2012 demand
    base_year = panel_copy[panel_copy["year"] == 2012]
    base_demand = base_year.set_index("country_code")[["ct_exams_per_1000", "mri_exams_per_1000"]]
    base_grid = base_year.set_index("country_code")["grid_gco2"]

    actual_trend = panel_copy.groupby("year")["carbon_total_kg"].mean()

    # Counterfactual 1: 2012 grid, actual demand
    cf_fixgrid = []
    for yr, ydf in panel_copy.groupby("year"):
        vals = []
        for _, r in ydf.iterrows():
            iso3 = r["country_code"]
            if iso3 in base_grid.index:
                c = (r["ct_exams_per_1000"] * r["kwh_ct"] * base_grid[iso3] / 1000 +
                     r["mri_exams_per_1000"] * r["kwh_mri"] * base_grid[iso3] / 1000)
                vals.append(c)
        cf_fixgrid.append({"year": yr, "carbon": np.mean(vals) if vals else np.nan})
    cf_fixgrid = pd.DataFrame(cf_fixgrid).set_index("year")["carbon"]

    # Counterfactual 2: actual grid, 2012 demand
    cf_fixdemand = []
    for yr, ydf in panel_copy.groupby("year"):
        vals = []
        for _, r in ydf.iterrows():
            iso3 = r["country_code"]
            if iso3 in base_demand.index:
                c = (base_demand.loc[iso3, "ct_exams_per_1000"] * r["kwh_ct"] * r["grid_gco2"] / 1000 +
                     base_demand.loc[iso3, "mri_exams_per_1000"] * r["kwh_mri"] * r["grid_gco2"] / 1000)
                vals.append(c)
        cf_fixdemand.append({"year": yr, "carbon": np.mean(vals) if vals else np.nan})
    cf_fixdemand = pd.DataFrame(cf_fixdemand).set_index("year")["carbon"]

    ax.plot(actual_trend.index, actual_trend.values, color=NEUTRAL_COL,
            marker="o", ms=3.8, lw=1.8, label="Actual")
    ax.plot(cf_fixgrid.index, cf_fixgrid.values, "--", color=DIRTY_COL, lw=2,
            label="If grid stayed at 2012 level")
    ax.plot(cf_fixdemand.index, cf_fixdemand.values, "--", color=CLEAN_COL, lw=2,
            label="If demand stayed at 2012 level")

    # Shade the gap
    ax.fill_between(actual_trend.index, actual_trend.values, cf_fixdemand.values,
                    alpha=0.15, color=DIRTY_COL, label="Demand-driven increase")
    ax.fill_between(actual_trend.index, cf_fixdemand.values, cf_fixgrid.values,
                    alpha=0.15, color=CLEAN_COL, label="Grid decarbonisation offset")
    ax.axvspan(2019.5, 2020.5, alpha=0.16, color=GRID_MID_COL, lw=0)

    ax.set_xlabel("Year")
    ax.set_ylabel("")
    ax.set_title("Demand growth vs grid change")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, fontsize=6.8)
    style_axis(ax, grid_axis="y")

    fig.subplots_adjust(left=0.085, right=0.985, top=0.86, bottom=0.30, wspace=0.28)
    save_figure(fig, "supplementary_figure1_carbon_trend.png", supplemental=True)


def growth_grid_dataframe(panel):
    """Country-level imaging growth and grid intensity for planning figures."""
    rows = []
    for iso3, cdf in panel.groupby("country_code"):
        cdf = cdf.sort_values("year")
        ct_cagr = (cdf["ct_exams_per_1000"].iloc[-1] / cdf["ct_exams_per_1000"].iloc[0]) ** (1 / 9) - 1
        mri_cagr = (cdf["mri_exams_per_1000"].iloc[-1] / cdf["mri_exams_per_1000"].iloc[0]) ** (1 / 9) - 1
        rows.append({
            "iso3": iso3,
            "grid": cdf["grid_gco2"].iloc[-1],
            "ct_cagr": ct_cagr * 100,
            "mri_cagr": mri_cagr * 100,
            "ct_level": cdf["ct_exams_per_1000"].iloc[-1],
            "mri_level": cdf["mri_exams_per_1000"].iloc[-1],
            "growth_mean": (ct_cagr + mri_cagr) * 50,
            "carbon_total": cdf["carbon_total_kg"].iloc[-1],
        })
    return pd.DataFrame(rows)


def fig_supplementary_growth_vs_grid(panel):
    """Supplementary figure: modality-specific growth against grid intensity."""
    fig, axes = plt.subplots(1, 2, figsize=(174/25.4, 82/25.4), sharey=True)
    ax_ct, ax_mri = axes
    gdf = growth_grid_dataframe(panel)

    specs = [
        (ax_ct, "A", "ct_cagr", "ct_level", "CT growth vs grid carbon", "CT CAGR, 2012-2021 (%)"),
        (ax_mri, "B", "mri_cagr", "mri_level", "MRI growth vs grid carbon", "MRI CAGR, 2012-2021 (%)"),
    ]
    for ax, label, growth_col, size_col, title, xlabel in specs:
        panel_label(ax, label)
        # Quadrant colours as in Figure 3 (modality-specific growth median).
        growth_cut = gdf[growth_col].median()
        colors = np.where(
            (gdf[growth_col] >= growth_cut) & (gdf["grid"] >= 300),
            GRID_DIRTY_COL,
            np.where(gdf["grid"] >= 300, SOFT_RED_COL,
                     np.where(gdf[growth_col] >= growth_cut,
                              ALT_BLUE_COL, GRID_CLEAN_COL)))
        ax.scatter(gdf[growth_col], gdf["grid"], s=gdf[size_col] * 1.2,
                   color=colors, edgecolors=NEUTRAL_COL, linewidth=0.6,
                   alpha=0.82)
        ax.axhline(300, color=GRID_MID_COL, ls="--", lw=1.0, alpha=0.7)
        ax.axvline(growth_cut, color=GRID_MID_COL, ls="--", lw=1.0, alpha=0.7)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        style_axis(ax, grid_axis="both")
        ax.margins(x=0.10, y=0.12)
        label_country_points(ax, gdf, growth_col, "grid", text_col="iso3", fontsize=5.0)

    ax_ct.set_ylabel("Grid carbon intensity (gCO₂/kWh, 2021)")
    ax_mri.tick_params(labelleft=False)

    fig.tight_layout(w_pad=2.0)
    save_figure(fig, "supplementary_figure2_growth_vs_grid.png", supplemental=True)


def fig_supplementary_lmdi(lmdi_df):
    """Supplementary figure: country-level LMDI decomposition stacked bars."""
    df = lmdi_df.sort_values("delta_total_kg").reset_index(drop=True)
    n = len(df)
    countries = df["country_code"].tolist()
    activity = df["delta_activity_kg"].to_numpy()
    intensity = df["delta_intensity_kg"].to_numpy()
    grid = df["delta_grid_kg"].to_numpy()
    total = df["delta_total_kg"].to_numpy()

    height_mm = max(120.0, 5.0 * n + 30.0)
    fig, ax = plt.subplots(figsize=(174 / 25.4, height_mm / 25.4))
    y = np.arange(n)

    def pos_neg(arr):
        return np.where(arr > 0, arr, 0.0), np.where(arr < 0, arr, 0.0)

    a_p, a_n = pos_neg(activity)
    i_p, i_n = pos_neg(intensity)
    g_p, g_n = pos_neg(grid)
    base_p = np.zeros(n)
    base_n = np.zeros(n)

    intensity_label = (
        "Energy intensity effect (zero by design)"
        if np.allclose(intensity, 0.0) else "Energy intensity effect"
    )
    for vp, vn, color, label in [
        (a_p, a_n, ALT_BLUE_COL, "Activity effect"),
        (i_p, i_n, MRI_COL, intensity_label),
        (g_p, g_n, GRID_DIRTY_COL, "Grid effect"),
    ]:
        ax.barh(y, vp, left=base_p, color=color, edgecolor="white",
                linewidth=0.4, label=label)
        ax.barh(y, vn, left=base_n, color=color, edgecolor="white",
                linewidth=0.4)
        base_p = base_p + vp
        base_n = base_n + vn

    ax.scatter(total, y, marker="D", color=NEUTRAL_COL, s=18, zorder=5,
               label="Net change")
    ax.axvline(0, color=NEUTRAL_COL, linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(countries, fontsize=7)
    ax.set_xlabel("Change in operational CT/MRI footprint, 2012-2021 (kg CO₂ per 1000 population)")
    style_axis(ax, grid_axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.065), ncol=4,
              frameon=False, fontsize=7)
    fig.tight_layout()
    save_figure(fig, "figure2_lmdi_decomposition.png")


def fig4_catch_up_trap(panel):
    """Figure 3: Carbon-aware access planning quadrant."""
    fig, ax = plt.subplots(figsize=(174/25.4, 95/25.4))
    gdf = growth_grid_dataframe(panel)

    growth_cut = gdf["growth_mean"].median()
    grid_cut = 300
    sizes = np.clip(gdf["carbon_total"] * 0.55, 20, 520)
    colors = np.where(
        (gdf["growth_mean"] >= growth_cut) & (gdf["grid"] >= grid_cut),
        GRID_DIRTY_COL,
        np.where(gdf["grid"] >= grid_cut, SOFT_RED_COL,
                 np.where(gdf["growth_mean"] >= growth_cut, ALT_BLUE_COL, GRID_CLEAN_COL))
    )
    ax.scatter(gdf["growth_mean"], gdf["grid"], s=sizes, color=colors,
               edgecolors=NEUTRAL_COL, linewidth=0.45, alpha=0.82)
    ax.axhline(grid_cut, color=GRID_MID_COL, ls="--", lw=1.0)
    ax.axvline(growth_cut, color=GRID_MID_COL, ls="--", lw=1.0)
    ax.margins(x=0.12, y=0.12)
    label_country_points(ax, gdf, "growth_mean", "grid", text_col="iso3", fontsize=5.0)
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    labels = [
        (xlim[0] + 0.12 * (xlim[1] - xlim[0]), ylim[0] + 0.09 * (ylim[1] - ylim[0]),
         "Low-carbon\nsteady access", GRID_CLEAN_COL),
        (xlim[1] - 0.12 * (xlim[1] - xlim[0]), ylim[0] + 0.09 * (ylim[1] - ylim[0]),
         "Low-carbon\nexpansion", ALT_BLUE_COL),
        (xlim[0] + 0.12 * (xlim[1] - xlim[0]), ylim[1] - 0.09 * (ylim[1] - ylim[0]),
         "High-carbon\nlegacy", SOFT_RED_COL),
        (xlim[1] - 0.12 * (xlim[1] - xlim[0]), ylim[1] - 0.09 * (ylim[1] - ylim[0]),
         "Catch-up trap", GRID_DIRTY_COL),
    ]
    for x, y, text, color in labels:
        ax.text(x, y, text, ha="center", va="center", fontsize=8, color=color,
                bbox=dict(boxstyle="square,pad=0.25", facecolor="white",
                          edgecolor=color, linewidth=0.7, alpha=0.94))
    ax.set_xlabel("Mean CT/MRI CAGR, 2012-2021 (%)")
    ax.set_ylabel("Grid carbon intensity (gCO₂/kWh, 2021)")
    style_axis(ax, grid_axis="both")

    fig.tight_layout()
    save_figure(fig, "figure3_planning_quadrants.png")


def fig7_world_map(panel):
    """Figure 7: World maps — carbon footprint and grid intensity for OECD countries."""
    import geopandas as gpd
    import urllib.request, os

    ne_zip = "/tmp/ne_countries.zip"
    if not os.path.exists(ne_zip):
        urllib.request.urlretrieve(
            "https://naciscdn.org/naturalearth/110m/cultural/ne_110m_admin_0_countries.zip",
            ne_zip)
    world = gpd.read_file(f"zip://{ne_zip}")

    # ISO3 mapping for naturalearth
    iso3_map = {
        "AUS": "AUS", "AUT": "AUT", "BEL": "BEL", "CAN": "CAN",
        "CZE": "CZE", "DNK": "DNK", "EST": "EST", "FIN": "FIN",
        "FRA": "FRA", "DEU": "DEU", "GRC": "GRC", "HUN": "HUN",
        "ISL": "ISL", "IRL": "IRL", "ISR": "ISR", "ITA": "ITA",
        "JPN": "JPN", "KOR": "KOR", "LVA": "LVA", "LTU": "LTU",
        "LUX": "LUX", "NLD": "NLD", "NZL": "NZL", "NOR": "NOR",
        "POL": "POL", "PRT": "PRT", "SVK": "SVK", "SVN": "SVN",
        "ESP": "ESP", "SWE": "SWE", "CHE": "CHE", "TUR": "TUR",
        "GBR": "GBR", "USA": "USA",
    }

    c2021 = panel[panel["year"] == 2021].copy()
    c2021["iso_a3"] = c2021["country_code"].map(iso3_map)

    # Fix ISO_A3 mismatches in naturalearth
    world["ISO_A3"] = world["ISO_A3"].replace({"-99": None, "FRA": "FRA"})
    # Norway is sometimes "NOR" or "-99"
    world.loc[world["NAME"] == "Norway", "ISO_A3"] = "NOR"
    world.loc[world["NAME"] == "France", "ISO_A3"] = "FRA"

    # Merge with world geometry
    world_data = world.merge(c2021, left_on="ISO_A3", right_on="iso_a3", how="left")

    fig, axes = plt.subplots(2, 2, figsize=(174/25.4, 112/25.4))

    # Panel A: CT carbon footprint
    ax = axes[0, 0]
    world.plot(ax=ax, color="#F0F0F0", edgecolor="white", linewidth=0.25)
    world_data.dropna(subset=["carbon_ct_kg"]).plot(
        column="carbon_ct_kg", ax=ax, legend=True, cmap=CARBON_CMAP,
        edgecolor=NEUTRAL_COL, linewidth=0.35,
        legend_kwds={"label": "kg CO₂ per 1000 pop", "shrink": 0.55})
    ax.set_xlim(-170, 180); ax.set_ylim(-55, 80)
    ax.set_title("A  CT carbon footprint, 2021", loc="left")
    ax.axis("off")

    # Panel B: MRI carbon footprint
    ax = axes[0, 1]
    world.plot(ax=ax, color="#F0F0F0", edgecolor="white", linewidth=0.25)
    world_data.dropna(subset=["carbon_mri_kg"]).plot(
        column="carbon_mri_kg", ax=ax, legend=True, cmap=CARBON_CMAP,
        edgecolor=NEUTRAL_COL, linewidth=0.35,
        legend_kwds={"label": "kg CO₂ per 1000 pop", "shrink": 0.55})
    ax.set_xlim(-170, 180); ax.set_ylim(-55, 80)
    ax.set_title("B  MRI carbon footprint, 2021", loc="left")
    ax.axis("off")

    # Panel C: Grid emission factor
    ax = axes[1, 0]
    world.plot(ax=ax, color="#F0F0F0", edgecolor="white", linewidth=0.25)
    world_data.dropna(subset=["grid_gco2"]).plot(
        column="grid_gco2", ax=ax, legend=True, cmap=GRID_CMAP,
        edgecolor=NEUTRAL_COL, linewidth=0.35,
        legend_kwds={"label": "gCO₂/kWh", "shrink": 0.55},
        vmin=0, vmax=800)
    ax.set_xlim(-170, 180); ax.set_ylim(-55, 80)
    ax.set_title("C  Grid carbon intensity, 2021", loc="left")
    ax.axis("off")

    # Panel D: Operational CT/MRI footprint (CT+MRI)
    ax = axes[1, 1]
    world.plot(ax=ax, color="#F0F0F0", edgecolor="white", linewidth=0.25)
    world_data.dropna(subset=["carbon_total_kg"]).plot(
        column="carbon_total_kg", ax=ax, legend=True, cmap=CARBON_CMAP,
        edgecolor=NEUTRAL_COL, linewidth=0.35,
        legend_kwds={"label": "kg CO₂ per 1000 pop", "shrink": 0.55})
    ax.set_xlim(-170, 180); ax.set_ylim(-55, 80)
    ax.set_title("D  CT/MRI footprint, 2021", loc="left")
    ax.axis("off")

    fig.tight_layout(w_pad=1.4, h_pad=1.8)
    save_figure(fig, "world_map_reference.png", supplemental=True)


def fig5_scenarios(proj, panel):
    """Figure 4: Carbon-aware imaging strategy to 2030."""
    fig = plt.figure(figsize=(174/25.4, 140/25.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.18, 1.0], height_ratios=[1, 1],
                          wspace=0.62, hspace=0.62)
    ax_country = fig.add_subplot(gs[:, 0])
    ax_total = fig.add_subplot(gs[0, 1])
    ax_levers = fig.add_subplot(gs[1, 1])

    bau = proj[proj["scenario"] == "BAU"].set_index("country_code")["carbon_2030_kg"]
    benchmark50 = proj[proj["scenario"] == "2°C benchmark -50%"].set_index("country_code")["carbon_2030_kg"]
    top_countries = bau.sort_values(ascending=True).tail(10)
    y_pos = range(len(top_countries))
    ax = ax_country
    panel_label(ax, "A")
    bau_vals = np.array([bau[c] for c in top_countries.index])
    benchmark50_vals = np.array([benchmark50[c] for c in top_countries.index])
    for y, x0, x1 in zip(y_pos, bau_vals, benchmark50_vals):
        ax.annotate(
            "", xy=(x1, y), xytext=(x0, y),
            arrowprops=dict(arrowstyle="->", color=LIGHT_LINE_COL, lw=1.2, shrinkA=4, shrinkB=4)
        )
    ax.scatter(bau_vals, y_pos, s=28, color=NEUTRAL_COL, edgecolor="white",
               linewidth=0.45, zorder=3, label="BAU")
    ax.scatter(benchmark50_vals, y_pos, s=32, color=GRID_CLEAN_COL, edgecolor=NEUTRAL_COL,
               linewidth=0.45, zorder=4, label="2°C benchmark (-50%)")
    for y, x0, x1 in zip(y_pos, bau_vals, benchmark50_vals):
        ax.text(x0 + max(bau_vals) * 0.018, y, f"-{(1 - x1 / x0) * 100:.0f}%",
                va="center", ha="left", fontsize=6.7, color=NEUTRAL_COL)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_countries.index, fontsize=7.6)
    ax.set_xlabel("kg CO₂ per 1000 population (2030)")
    ax.set_title("2030 footprint, BAU versus 2°C benchmark", loc="left", pad=8)
    ax.set_xlim(0, max(bau_vals) * 1.22)
    ax.legend(
        loc="upper left", bbox_to_anchor=(0.36, -0.13),
        ncol=2, frameon=False, fontsize=7.6, handletextpad=0.4,
        columnspacing=1.0
    )
    style_axis(ax, grid_axis="x")

    # Panel B: total OECD scenario envelope
    ax = ax_total
    panel_label(ax, "B")
    order = ["BAU", "NDC-range -30%", "2°C benchmark -50%", "Near-zero stress test -90%"]
    totals = proj.groupby("scenario")["carbon_2030_kg"].sum().reindex(order)
    labels = ["BAU", "NDC\n-30%", "2°C\n-50%", "Stress test\n-90%"]
    colors = [LIGHT_LINE_COL, GRID_MID_COL, GRID_CLEAN_COL, ALT_BLUE_COL]
    y_values = totals.values / 1000
    ax.plot(range(len(totals)), y_values, color=LIGHT_LINE_COL, lw=1.2, zorder=1)
    ax.scatter(
        range(len(totals)), y_values, s=42, color=colors,
        edgecolor=NEUTRAL_COL, linewidth=0.45, zorder=2
    )
    ax.set_xticks(range(len(totals)))
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_ylabel("Operational CT/MRI footprint\n(thousand kg CO₂ per 1000)")
    ax.set_title("Scenario envelope", pad=8)
    for x, value in enumerate(y_values):
        ax.text(x, value + y_values.max() * 0.045,
                f"{value/y_values[0]*100:.0f}%", ha="center", va="bottom", fontsize=7)
    ax.set_ylim(0, y_values.max() * 1.22)
    style_axis(ax, grid_axis="y")

    # Panel C: observed-activity clean-grid counterfactuals
    ax = ax_levers
    ax.text(
        -0.08, 1.16, "C", transform=ax.transAxes,
        ha="left", va="bottom", fontsize=12, fontweight="bold",
        color=NEUTRAL_COL
    )
    c2021 = panel[panel["year"] == 2021].copy()
    c2021["energy_weighted_activity"] = (
        c2021["ct_exams_per_1000"] * c2021["kwh_ct"] +
        c2021["mri_exams_per_1000"] * c2021["kwh_mri"]
    )
    c2021["grid_q"] = pd.qcut(
        c2021["grid_gco2"], 4, labels=["Q1", "Q2", "Q3", "Q4"]
    )
    observed = c2021["carbon_total_kg"].sum() / 1000
    median_grid = c2021["grid_gco2"].median()
    clean_grid = c2021.loc[c2021["grid_q"] == "Q1", "grid_gco2"].mean()
    median_counter = (c2021["energy_weighted_activity"] * median_grid / 1000).sum() / 1000
    clean_counter = (c2021["energy_weighted_activity"] * clean_grid / 1000).sum() / 1000
    values = [observed, median_counter, clean_counter]
    labels = ["Observed", "Median\ngrid", "Q1 clean\ngrid"]
    ax.plot(range(3), values, color=LIGHT_LINE_COL, lw=1.1, zorder=1)
    ax.scatter(
        range(3), values, s=[34, 42, 48],
        color=[NEUTRAL_COL, GRID_MID_COL, ALT_BLUE_COL],
        edgecolor=NEUTRAL_COL, linewidth=0.45, zorder=2
    )
    for i, value in enumerate(values):
        label = "100%" if i == 0 else f"{value / values[0] * 100:.0f}%"
        ax.text(i, value + max(values) * 0.045, label, ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Operational CT/MRI footprint\n(thousand kg CO₂ per 1000)")
    ax.set_ylim(0, max(values) * 1.22)
    ax.set_title("Observed activity, cleaner grids", pad=8)
    style_axis(ax, grid_axis="y")

    fig.tight_layout()
    save_figure(fig, "figure4_scenarios.png")


# ==================================================================
# 7. REPORT
# ==================================================================

def write_report(panel, gdf, reg_results, c2021, proj, desc_report,
                 lmdi_df=None, bootstrap_cis=None,
                 energy_sensitivity=None):
    """Write final analysis report."""
    L = []
    L.append("=" * 70)
    L.append("THE RADIOLOGY CARBON DIVIDE")
    L.append("Carbon-aware imaging across OECD health systems")
    L.append("=" * 70)

    L.append(f"\nData: {panel['country_code'].nunique()} OECD countries, "
             f"{int(panel['year'].min())}-{int(panel['year'].max())}, N={len(panel)}")
    L.append("Sources: OECD Health Statistics (national sources for JPN/TUR), "
             "Ember, OECD medical technology, OWID population (UN WPP)")

    L.append("\n\n" + desc_report)

    # Regression
    if reg_results:
        L.append("\n\nEXPLORATORY DEMAND COVARIATES "
                 "(Country + Year FE, Cluster-Robust SE)")
        L.append("-" * 50)
        for mod, res in reg_results.items():
            m = res["model"]
            L.append(f"\n{mod}:  N={res['n']}, R²={res['r2']:.4f}")
            for v in res["xvars"]:
                sig = "***" if m.pvalues[v]<.001 else "**" if m.pvalues[v]<.01 else "*" if m.pvalues[v]<.05 else "." if m.pvalues[v]<.1 else ""
                L.append(f"  {v:22s} β={m.params[v]:7.3f} (p={m.pvalues[v]:.4f}) {sig}")

    if lmdi_df is not None and len(lmdi_df):
        totals = lmdi_df[
            ["delta_total_kg", "delta_activity_kg",
             "delta_intensity_kg", "delta_grid_kg"]
        ].sum()
        L.append("\n\nLMDI DECOMPOSITION (2012-2021, summed across countries)")
        L.append("-" * 50)

        def boot_str(key):
            ci = (bootstrap_cis or {}).get(key)
            if not ci:
                return ""
            return (
                f" [country-resampling 95% interval "
                f"{ci['lo']:+.0f} to {ci['hi']:+.0f}]")

        L.append(f"  Total observed Δ:  {totals['delta_total_kg']:+9.0f} kg CO2 / 1000 pop"
                 f"{boot_str('lmdi_total_net_kg')}")
        L.append(f"  Activity effect:   {totals['delta_activity_kg']:+9.0f}"
                 f"{boot_str('lmdi_total_activity_kg')}")
        L.append(f"  Intensity effect:  {totals['delta_intensity_kg']:+9.0f}"
                 f"{boot_str('lmdi_total_intensity_kg')}")
        L.append(f"  Grid effect:       {totals['delta_grid_kg']:+9.0f}"
                 f"{boot_str('lmdi_total_grid_kg')}")
        share_grid = (
            totals["delta_grid_kg"] / totals[["delta_activity_kg",
            "delta_intensity_kg", "delta_grid_kg"]].abs().sum()
        ) * 100
        L.append(f"  Grid share of |effects|: {share_grid:+.1f}%")

    if energy_sensitivity is not None and len(energy_sensitivity):
        L.append("\n\nENERGY-INTENSITY SCENARIO SENSITIVITY (2012-2021)")
        L.append("-" * 50)
        for _, row in energy_sensitivity.iterrows():
            L.append(
                f"  {row['Scenario']:38s} {row['Net change (kg)']:+9.0f} "
                f"kg CO2 / 1000 pop ({row['Net change (%)']:+.1f}%)"
            )

    if bootstrap_cis:
        L.append("\n\nCOUNTRY-RESAMPLING 95% INTERVALS "
                 "(bootstrap medians [2.5th to 97.5th percentiles], "
                 "2000 resamples)")
        L.append("-" * 50)
        for key, label in [
            ("rho_grid_ct", "Spearman rho, grid vs CT exams"),
            ("rho_grid_mri", "Spearman rho, grid vs MRI exams"),
            ("rho_grid_energy_weighted", "Spearman rho, grid vs CT/MRI kWh-demand estimate"),
            ("rho_grid_carbon", "Spearman rho, grid vs total carbon"),
            ("q1_clean_reduction_pct", "Q1 clean-grid 2021 counterfactual reduction (%)"),
            ("ct_cagr_median_pct", "Median CT CAGR (%)"),
            ("mri_cagr_median_pct", "Median MRI CAGR (%)"),
        ]:
            ci = bootstrap_cis.get(key)
            if not ci:
                continue
            L.append(
                f"  {label:55s} {ci['median']:7.3f}  "
                f"[{ci['lo']:7.3f} to {ci['hi']:7.3f}]"
            )

    # Scenarios
    L.append("\n\n2030 SCENARIO PROJECTIONS")
    L.append("-" * 50)
    for scen in ["BAU", "NDC-range -30%", "2°C benchmark -50%", "Near-zero stress test -90%"]:
        s = proj[proj["scenario"] == scen]
        total = s["carbon_2030_kg"].sum()
        bau_total = proj[proj["scenario"] == "BAU"]["carbon_2030_kg"].sum()
        L.append(f"  {scen:25s}: {total:8.0f} ({total/bau_total*100:.0f}% of BAU)")

    # Key messages
    L.append("\n\nKEY MESSAGES")
    L.append("-" * 50)
    n_countries = panel["country_code"].nunique()
    ct_growing = int((gdf["ct_cagr"] > 0).sum())
    mri_growing = int((gdf["mri_cagr"] > 0).sum())
    L.append(
        f"1. CT activity increased in {ct_growing}/{n_countries} included "
        f"countries and MRI activity in {mri_growing}/{n_countries}.")
    L.append("2. Electricity carbon intensity was not materially associated with")
    L.append("   CT/MRI kWh-demand estimate, but strongly modified the carbon")
    L.append("   consequence of that activity.")
    L.append("3. High activity growth and carbon-intensive grids coexist in some")
    L.append("   countries; examination rates alone do not measure clinical need,")
    L.append("   access, appropriateness, or equity.")
    L.append("4. Holding observed 2021 CT/MRI activity fixed, assigning all countries")
    L.append("   the Q1 clean-grid mean would reduce estimated operational carbon by")
    q1_reduction = (
        (c2021["carbon_total_kg"].sum()
         - c2021["carbon_counterfactual"].sum())
        / c2021["carbon_total_kg"].sum() * 100
    )
    L.append(
        f"   {q1_reduction:.1f}% in the primary accounting contrast.")
    L.append("5. Green radiology therefore needs appropriate use, scanner efficiency,")
    L.append("   and carbon-aware capacity planning alongside low-carbon electricity.")

    L.append("\n\nPOLICY IMPLICATIONS")
    L.append("-" * 50)
    L.append("- Health ministries and radiology leaders should treat grid carbon")
    L.append("  intensity as a system-level multiplier of imaging emissions.")
    L.append("- Capacity-planning applications should pair footprint estimates with")
    L.append("  independent measures of need, access, appropriateness, and equity.")

    L.append("\n" + "=" * 70)

    report = "\n".join(L)
    with open(REPORTS / "report_carbon_divide.txt", "w") as f:
        f.write(report)
    print(f"\n{report}")
    return report


# ==================================================================
# 8. TABLES
# ==================================================================

def generate_tables(
    panel, reg_results, proj, lmdi_df=None, bootstrap_cis=None,
    energy_sensitivity=None, within=None, growth_df=None, twopart=None,
    weighting=None,
):
    """Generate publication-quality tables as CSV."""
    print("\n=== Generating Tables ===")

    c2021 = panel[panel["year"] == 2021].copy()

    # ------------------------------------------------------------------
    # Table 1: Country characteristics (2021 snapshot)
    # ------------------------------------------------------------------
    rows = []
    for iso3, cdf in panel.groupby("country_code"):
        cdf = cdf.sort_values("year")
        ct0, ct1 = cdf["ct_exams_per_1000"].iloc[0], cdf["ct_exams_per_1000"].iloc[-1]
        mri0, mri1 = cdf["mri_exams_per_1000"].iloc[0], cdf["mri_exams_per_1000"].iloc[-1]
        ct_cagr = (ct1 / ct0) ** (1/9) - 1 if ct0 > 0 else 0
        mri_cagr = (mri1 / mri0) ** (1/9) - 1 if mri0 > 0 else 0
        last = cdf.iloc[-1]
        rows.append({
            "Country": COUNTRY_NAMES.get(iso3, iso3),
            "CT/1000 (2021)": int(round(ct1)),
            "CT CAGR (%)": round(ct_cagr * 100, 1),
            "MRI/1000 (2021)": int(round(mri1)),
            "MRI CAGR (%)": round(mri_cagr * 100, 1),
            "Grid (gCO2/kWh)": int(round(last["grid_gco2"])),
            "CT carbon (kg)": round(last["carbon_ct_kg"], 1),
            "MRI carbon (kg)": round(last["carbon_mri_kg"], 1),
            "Total carbon (kg)": round(last["carbon_total_kg"], 1),
        })
    t1 = pd.DataFrame(rows).sort_values("Total carbon (kg)", ascending=False)
    t1.to_csv(TABLES / "table1_country_characteristics.csv", index=False)
    print("  table1_country_characteristics.csv")

    # Summary row: 2021 rate medians/IQRs from unrounded panel values, not
    # the integer display columns, so prose keeps full precision
    y21 = panel[panel["year"] == panel["year"].max()]
    ct_med, ct_lo, ct_hi = (y21["ct_exams_per_1000"].median(),
                            y21["ct_exams_per_1000"].quantile(.25),
                            y21["ct_exams_per_1000"].quantile(.75))
    mri_med, mri_lo, mri_hi = (y21["mri_exams_per_1000"].median(),
                               y21["mri_exams_per_1000"].quantile(.25),
                               y21["mri_exams_per_1000"].quantile(.75))
    summary = {
        "Country": "OECD median (IQR)",
        "CT/1000 (2021)": f"{ct_med:.1f} ({ct_lo:.1f}-{ct_hi:.1f})",
        "CT CAGR (%)": f"{t1['CT CAGR (%)'].median():.1f} ({t1['CT CAGR (%)'].quantile(.25):.1f}-{t1['CT CAGR (%)'].quantile(.75):.1f})",
        "MRI/1000 (2021)": f"{mri_med:.1f} ({mri_lo:.1f}-{mri_hi:.1f})",
        "MRI CAGR (%)": f"{t1['MRI CAGR (%)'].median():.1f} ({t1['MRI CAGR (%)'].quantile(.25):.1f}-{t1['MRI CAGR (%)'].quantile(.75):.1f})",
        "Grid (gCO2/kWh)": f"{t1['Grid (gCO2/kWh)'].median():.0f} ({t1['Grid (gCO2/kWh)'].quantile(.25):.0f}-{t1['Grid (gCO2/kWh)'].quantile(.75):.0f})",
        "Total carbon (kg)": f"{t1['Total carbon (kg)'].median():.0f} ({t1['Total carbon (kg)'].quantile(.25):.0f}-{t1['Total carbon (kg)'].quantile(.75):.0f})",
    }
    print(f"  Table 1 summary: {summary['Total carbon (kg)']}")
    record_key_number(
        "ct_rate_2021_median", ct_med, ct_lo, ct_hi,
        unit="exams per 1000 population", formatted=f"{ct_med:.1f}",
        patterns=[f"{ct_lo:.1f} to {ct_hi:.1f}"],
        source="write_tables: Table 1 summary")
    record_key_number(
        "mri_rate_2021_median", mri_med, mri_lo, mri_hi,
        unit="exams per 1000 population", formatted=f"{mri_med:.1f}",
        patterns=[f"{mri_lo:.1f} to {mri_hi:.1f}"],
        source="write_tables: Table 1 summary")

    # ------------------------------------------------------------------
    # Supplementary Table 4: energy-intensity scenario sensitivity
    # ------------------------------------------------------------------
    t_s1 = pd.DataFrame()
    if energy_sensitivity is not None and len(energy_sensitivity):
        display_cols = [
            "Scenario", "Role", "CT kWh 2012", "CT kWh 2021",
            "MRI kWh 2012", "MRI kWh 2021", "Carbon 2012 (kg)",
            "Carbon 2021 (kg)", "Net change (kg)", "Net change (%)",
            "Activity effect (kg)", "Energy-intensity effect (kg)",
            "Grid effect (kg)",
        ]
        t_s1 = energy_sensitivity[display_cols].copy()
        t_s1.to_csv(
            SUPPLEMENT_TABLES / "supplementary_table5_energy_intensity_scenarios.csv",
            index=False,
        )
        s1_lines = [
            "# Supplementary Table 5. Specification Sensitivity for the "
            "Estimated Operational CT/MRI Carbon Footprint, 2012-2021",
            "",
            "## Panel A. Energy-intensity scenario sensitivity",
            "",
            render_markdown_table(t_s1),
            "",
        ]
        if weighting is not None and len(weighting):
            s1_lines.extend([
                "## Panel B. Aggregation sensitivity (population weighting)",
                "",
                render_markdown_table(weighting),
                "",
                f"The primary country-sum footprint index weights the "
                f"{panel['country_code'].nunique()} countries equally; the population-weighted variant is an "
                "OECD-wide per-capita rate scaled per 1000 population, with "
                "country-year population weights (OWID grapher population "
                "series, UN World Population Prospects compilation) "
                "and the same Q1 "
                "reference grid intensity as the primary counterfactual. "
                "Confidence intervals are from a dedicated country-level "
                "bootstrap (2000 iterations).",
                "",
            ])
        (SUPPLEMENT_TABLES / "supplementary_table5_energy_intensity_scenarios.md"
         ).write_text("\n".join(s1_lines) + "\n")
        print("  supplementary_table5_energy_intensity_scenarios.csv")
        print("  supplementary_table5_energy_intensity_scenarios.md")

    # ------------------------------------------------------------------
    # Supplementary Table 3: activity and carbon footprint by grid quartile
    # ------------------------------------------------------------------
    c2021["grid_q"] = pd.qcut(c2021["grid_gco2"], 4,
                               labels=["Q1 (Cleanest)", "Q2", "Q3", "Q4 (Dirtiest)"])
    c2021["imaging_volume"] = c2021["ct_exams_per_1000"] + c2021["mri_exams_per_1000"]
    c2021["energy_weighted_activity"] = (
        c2021["ct_exams_per_1000"] * c2021["kwh_ct"] +
        c2021["mri_exams_per_1000"] * c2021["kwh_mri"]
    )
    quartile_summaries = {
        str(q): group for q, group in c2021.groupby("grid_q", observed=False)
    }

    def fmt_mean_sd(values: pd.Series) -> str:
        return f"{values.mean():.1f} ({values.std(ddof=1):.1f})"

    def fmt_mean_range(values: pd.Series) -> str:
        return f"{values.mean():.1f} ({values.min():.1f}-{values.max():.1f})"

    q1_carbon = quartile_summaries["Q1 (Cleanest)"]["carbon_total_kg"].mean()
    stats_support = decoupling_statistics(panel, bootstrap_cis=bootstrap_cis,
                                          within=within)
    sensitivity = monte_carlo_sensitivity(panel)
    quartile_cols = ["Q1 (Cleanest)", "Q2", "Q3", "Q4 (Dirtiest)"]
    # Panel A is purely descriptive: the inferential decoupling analyses are
    # the within-country models (Supplementary Table 2) and the Spearman
    # correlations in Panel B, so no quartile hypothesis tests are reported.
    panel_a_rows = [
        {
            "Statistic": "Countries (n)",
            **{q: len(group) for q, group in quartile_summaries.items()},
        },
        {
            "Statistic": "Grid carbon intensity (gCO2/kWh), mean (range)",
            **{q: fmt_mean_range(group["grid_gco2"]) for q, group in quartile_summaries.items()},
        },
        {
            "Statistic": "CT examinations per 1000 population, mean (SD)",
            **{q: fmt_mean_sd(group["ct_exams_per_1000"]) for q, group in quartile_summaries.items()},
        },
        {
            "Statistic": "MRI examinations per 1000 population, mean (SD)",
            **{q: fmt_mean_sd(group["mri_exams_per_1000"]) for q, group in quartile_summaries.items()},
        },
        {
            "Statistic": "CT/MRI kWh-demand estimate, mean (SD)",
            **{q: fmt_mean_sd(group["energy_weighted_activity"]) for q, group in quartile_summaries.items()},
        },
        {
            "Statistic": "Operational CT/MRI carbon footprint, mean (range)",
            **{q: fmt_mean_range(group["carbon_total_kg"]) for q, group in quartile_summaries.items()},
        },
        {
            "Statistic": "Total carbon footprint ratio versus Q1",
            **{
                q: f"{group['carbon_total_kg'].mean() / q1_carbon:.1f}"
                for q, group in quartile_summaries.items()
            },
        },
    ]
    panel_a = pd.DataFrame(panel_a_rows)

    spearman = stats_support[
        stats_support["Analysis"] == "Spearman correlation with grid carbon intensity"
    ].copy()
    panel_b = spearman.rename(columns={
        "Outcome": "Outcome",
        "Estimate": "Spearman rho",
        "P value": "P value",
    })
    panel_b["Spearman rho"] = panel_b["Spearman rho"].map(lambda v: f"{v:.3f}")
    panel_b["Country-resampling 95% interval"] = panel_b.apply(
        lambda r: (f"{r['Lower 95% CI']:.3f} to {r['Upper 95% CI']:.3f}"
                   if r["Lower 95% CI"] != "" else "—"), axis=1)
    panel_b = panel_b[
        ["Outcome", "Spearman rho", "Country-resampling 95% interval",
         "P value"]]

    contrasts = stats_support[
        stats_support["Analysis"] == "Same-activity grid quartile contrast"
    ].copy()
    panel_c_rows = []
    for _, row in contrasts.iterrows():
        panel_c_rows.append({
            "Analysis": row["Outcome"],
            "Estimate": f"{row['Estimate']:.2f}",
            "95% interval": f"{row['Lower 95% CI']:.2f}-{row['Upper 95% CI']:.2f}",
            "P value": row["P value"],
        })
    variance_rows = stats_support[
        stats_support["Analysis"] == "Variance decomposition of 2021 log footprint"
    ]
    for _, row in variance_rows.iterrows():
        interval = (f"{row['Lower 95% CI']} to {row['Upper 95% CI']}"
                    if row["Lower 95% CI"] != "" else "")
        panel_c_rows.append({
            "Analysis": row["Outcome"],
            "Estimate": f"{row['Estimate']:.1f}",
            "95% interval": interval,
            "P value": "—",
        })
    for _, row in sensitivity.iterrows():
        panel_c_rows.append({
            "Analysis": row["Sensitivity outcome"],
            "Estimate": f"{row['Median']:.2f}",
            "95% interval": f"{row['Lower 95% UI']:.2f}-{row['Upper 95% UI']:.2f}",
            "P value": "—",
        })
    panel_c = pd.DataFrame(panel_c_rows)

    t3 = pd.concat([
        panel_a.assign(Panel="A. Activity and carbon by grid emissions quartile"),
        panel_b.assign(Panel="B. Spearman correlations with grid carbon intensity"),
        panel_c.assign(Panel="C. Same-activity grid contrasts and sensitivity analyses"),
    ], ignore_index=True, sort=False)
    ordered_cols = [
        "Panel", "Statistic", *quartile_cols, "Outcome", "Spearman rho",
        "Analysis", "Estimate", "95% interval", "P value",
    ]
    t3 = t3[[c for c in ordered_cols if c in t3.columns]]
    t3.to_csv(SUPPLEMENT_TABLES / "supplementary_table3_grid_quartile.csv", index=False)
    write_markdown_table(
        SUPPLEMENT_TABLES / "supplementary_table3_grid_quartile.md",
        "Supplementary Table 3. Activity, Carbon Footprint, Correlation, and Sensitivity Analyses by Electricity Grid Carbon Intensity Quartile",
        panel_a,
        panel_b,
        panel_c,
    )
    print("  supplementary_table3_grid_quartile.csv")
    print("  supplementary_table3_grid_quartile.md")

    # ------------------------------------------------------------------
    # Supplementary Table 6: 2030 scenario projections by country
    # ------------------------------------------------------------------
    bau = proj[proj["scenario"] == "BAU"].set_index("country_code")
    benchmark50 = proj[proj["scenario"] == "2°C benchmark -50%"].set_index("country_code")
    stress90 = proj[proj["scenario"] == "Near-zero stress test -90%"].set_index("country_code")
    cf2021 = counterfactual_2021(panel)
    cf2021_country = cf2021[~cf2021["Country"].str.startswith("TOTAL")].set_index("Country")

    t4_rows = []
    kwh_ct_efficiency_sensitivity = CT_KWH_2030_EFFICIENCY_SENSITIVITY
    kwh_mri_efficiency_sensitivity = MRI_KWH_2030_EFFICIENCY_SENSITIVITY
    for iso3 in bau.index:
        name = COUNTRY_NAMES.get(iso3, iso3)
        ct_2030 = bau.loc[iso3, "ct_2030"]
        mri_2030 = bau.loc[iso3, "mri_2030"]
        cf_row = cf2021_country.loc[name]

        bau_eff = (
            ct_2030 * kwh_ct_efficiency_sensitivity +
            mri_2030 * kwh_mri_efficiency_sensitivity
        ) * bau.loc[iso3, "grid_gco2_2030"] / 1000

        t4_rows.append({
            "Country": name,
            "CT 2030 (proj)": int(round(ct_2030)),
            "MRI 2030 (proj)": int(round(mri_2030)),
            "Grid 2021 (gCO2/kWh)": round(bau.loc[iso3, "grid_gco2_2021"], 1),
            "Carbon 2021 observed (kg)": cf_row["Observed carbon (kg)"],
            "Carbon 2021 at Q1 clean grid (kg)": cf_row["Carbon at Q1 clean grid (kg)"],
            "Change at Q1 clean grid (%)": cf_row["Change at Q1 clean grid (%)"],
            "Carbon BAU (kg)": round(bau.loc[iso3, "carbon_2030_kg"], 1),
            "Carbon 50% grid cut (kg)": round(benchmark50.loc[iso3, "carbon_2030_kg"], 1),
            "Carbon 90% grid cut (kg)": round(stress90.loc[iso3, "carbon_2030_kg"], 1),
            "Reduction 50% grid cut (%)": round((1 - benchmark50.loc[iso3, "carbon_2030_kg"] / bau.loc[iso3, "carbon_2030_kg"]) * 100, 1),
            "Reduction 90% grid cut (%)": round((1 - stress90.loc[iso3, "carbon_2030_kg"] / bau.loc[iso3, "carbon_2030_kg"]) * 100, 1),
            "Carbon BAU + efficiency sensitivity (kg)": round(bau_eff, 1),
            "Incremental efficiency reduction vs BAU (%)": round((1 - bau_eff / bau.loc[iso3, "carbon_2030_kg"]) * 100, 1),
        })
    t4 = pd.DataFrame(t4_rows).sort_values("Carbon BAU (kg)", ascending=False)

    t4.to_csv(SUPPLEMENT_TABLES / "supplementary_table6_scenario_2030.csv", index=False)
    print("  supplementary_table6_scenario_2030.csv")

    # ------------------------------------------------------------------
    # Supplementary Table 2: robustness analyses (within-country
    # decoupling models; growth-rate estimator summary)
    # ------------------------------------------------------------------
    if within is not None:
        t_s4 = within["table"]
        t_s4.to_csv(
            SUPPLEMENT_TABLES / "supplementary_table2_robustness.csv",
            index=False)
        s4_lines = [
            "# Supplementary Table 2. Robustness Analyses: Within-Country "
            "Activity-Grid Elasticities and Growth-Rate Estimators",
            "",
            "## Panel A. Within-country panel models of the CT/MRI "
            "kWh-demand estimate and grid carbon intensity, 2012-2021",
            "",
            render_markdown_table(t_s4),
            "",
        ]
        if growth_df is not None and len(growth_df):
            growth_summary = growth_df[growth_df["Country"].isin(
                ["OECD median", "Spearman rho vs primary CAGR"])]
            s4_lines.extend([
                "## Panel B. Growth-rate estimator sensitivity "
                "(OECD summary)",
                "",
                render_markdown_table(growth_summary),
                "",
                "Full per-country growth rates for all three estimators are "
                "available in the repository "
                "(outputs/analysis/data/growth_rate_robustness.csv).",
                "",
            ])
        (SUPPLEMENT_TABLES / "supplementary_table2_robustness.md"
         ).write_text("\n".join(s4_lines) + "\n")
        print("  supplementary_table2_robustness.csv")
        print("  supplementary_table2_robustness.md")

    # ------------------------------------------------------------------
    # Supplementary Table 5: utilization-adjusted (two-part) energy model
    # ------------------------------------------------------------------
    if twopart is not None:
        s = twopart["summary"]
        twopart["table"].to_csv(
            SUPPLEMENT_TABLES / "supplementary_table4_two_part_energy.csv",
            index=False)
        summary_df = pd.DataFrame([
            {"Statistic": "Countries included (n)", "Value": s["n_included"]},
            {"Statistic": "Countries excluded",
             "Value": ", ".join(s["excluded"]) if s["excluded"] else "none"},
            {"Statistic": "Rank agreement, base vs adjusted (Spearman rho)",
             "Value": round(s["rank_agreement_rho"], 2)},
            {"Statistic": "Q4/Q1 carbon ratio, base",
             "Value": round(s["q4_q1_ratio_base"], 2)},
            {"Statistic": "Q4/Q1 carbon ratio, utilisation-adjusted",
             "Value": round(s["q4_q1_ratio_adjusted"], 2)},
            {"Statistic": "Q1 clean-grid reduction, base (%)",
             "Value": round(s["q1_reduction_base_pct"], 1)},
            {"Statistic": "Q1 clean-grid reduction, utilisation-adjusted (%)",
             "Value": round(s["q1_reduction_adjusted_pct"], 1)},
            {"Statistic": "Q1 clean-grid reduction, f_fixed -0.15 / +0.15 (%)",
             "Value": (f"{s['f_sensitivity'][-0.15]['q1_reduction_pct']:.1f} / "
                       f"{s['f_sensitivity'][0.15]['q1_reduction_pct']:.1f}")},
            {"Statistic": "Q4/Q1 carbon ratio, f_fixed -0.15 / +0.15",
             "Value": (f"{s['f_sensitivity'][-0.15]['q4_q1_ratio']:.2f} / "
                       f"{s['f_sensitivity'][0.15]['q4_q1_ratio']:.2f}")},
        ])
        lines = [
            "# Supplementary Table 4. Utilisation-Adjusted (Two-Part) "
            "Per-Examination Energy Sensitivity Analysis, 2021",
            "",
            "## Panel A. Country-level utilisation and adjusted footprint",
            "",
            render_markdown_table(twopart["table"]),
            "",
            "## Panel B. Headline contrasts under the two-part model",
            "",
            render_markdown_table(summary_df),
            "",
            "Fixed energy shares from state-level measurements in Heye et "
            "al., Radiology 2020 (CT: idle plus system-off share of total "
            "annual consumption, 0.70; MRI: baseline idle-rate share of "
            "active-state power, 0.65), varied by +/-0.15 as sensitivity. "
            "Reference utilisation "
            "is the 2021 OECD median examinations per scanner "
            f"(CT {twopart['summary']['u_refs']['CT']:.0f}, "
            f"MRI {twopart['summary']['u_refs']['MRI']:.0f}); utilisation "
            "ratios clipped to "
            f"{twopart['summary']['ratio_clip']}.",
            "",
        ]
        (SUPPLEMENT_TABLES / "supplementary_table4_two_part_energy.md"
         ).write_text("\n".join(lines) + "\n")
        print("  supplementary_table4_two_part_energy.csv")
        print("  supplementary_table4_two_part_energy.md")

    # ------------------------------------------------------------------
    # Supplementary Table 1: data provenance and comparability
    # ------------------------------------------------------------------
    grid_sources = panel.groupby("grid_source")["country_code"].count()
    grid_note = "; ".join(f"{k}: {v} country-years" for k, v in grid_sources.items())
    provenance_rows = [
        {
            "Variable": "CT examinations per 1000 population",
            "Source": ("OECD Health Statistics, diagnostic exams "
                       "(DSD_HEALTH_PROC@DF_DIAG_EXAM)"),
            "Coverage": (
                f"{panel['ct_exams_per_1000'].notna().sum()}/{len(panel)} "
                f"country-years; "
                f"{int(panel['ct_imputed'].sum())} imputed cells (flagged)"
                if "ct_imputed" in panel.columns else
                f"{panel['ct_exams_per_1000'].notna().sum()}/{len(panel)} country-years"),
            "Comparability notes": (
                "Total-provider scope preferred; hospital scope used where "
                "no total scope is reported ("
                + (", ".join(sorted(set(panel.loc[panel.get('provider_scope', pd.Series(dtype=str)) == 'Hospitals', 'country_code'].unique()) - {'AUT'})) or "none")
                + ") or where the total scope starts too late to cover the "
                "analysis window (AUT, reported from 2015). "
                "Japan is built from national sources (annual NDB Open "
                "Data claims counts bridged per modality to the OECD 2014 "
                "level, with a 2011 Static Survey anchor; "
                "data/external/jpn_national_exams.csv). Turkey is built from "
                "the Ministry of Health Statistics Yearbooks (annual "
                "hospital-scope examination counts, all ownership sectors; "
                "data/external/tur_national_exams.csv; a teleradiology "
                "duplicate-examination filter operates from September 2019). "
                "Hungary uses the ambulatory scope, which by financing "
                "regulation has covered CT/MRI since 2005 (examinations "
                "during inpatient stays are bundled into case payments and "
                "not counted). Inclusion and imputation rules are documented "
                "in scripts/build_panel.py and "
                "data/processed/panel_coverage.csv; 9 OECD members did not "
                "meet the data-availability criteria. The least-observed "
                "included country has eight in-window observed years against "
                "the six-year threshold, with no candidate at six or seven, "
                "so inclusion is insensitive to the cutoff; the clean-grid "
                "counterfactual restricted to fully observed countries is "
                "reported in the Results."),
        },
        {
            "Variable": "MRI examinations per 1000 population",
            "Source": ("OECD Health Statistics, diagnostic exams "
                       "(DSD_HEALTH_PROC@DF_DIAG_EXAM)"),
            "Coverage": (
                f"{panel['mri_exams_per_1000'].notna().sum()}/{len(panel)} "
                f"country-years; "
                f"{int(panel['mri_imputed'].sum())} imputed cells (flagged)"
                if "mri_imputed" in panel.columns else
                f"{panel['mri_exams_per_1000'].notna().sum()}/{len(panel)} country-years"),
            "Comparability notes": (
                "Same reporting-scope caveats and inclusion rules as CT "
                "examinations."),
        },
        {
            "Variable": "Grid carbon intensity (gCO2/kWh)",
            "Source": "Ember measured country-year electricity carbon intensity",
            "Coverage": grid_note,
            "Comparability notes": (
                "Generation-based (production) intensity; electricity trade "
                "is not reattributed to importing countries."),
        },
        {
            "Variable": "Per-examination electricity use (kWh)",
            "Source": "Literature anchors; primary specification holds the "
                      "2021 anchors constant across study years",
            "Coverage": "Uniform across countries by design",
            "Comparability notes": (
                "The CT anchor corresponds to all-state amortised annual "
                "consumption per examination at the reference site; the MRI "
                "anchor is measured room-time consumption (system-off "
                "cold-head energy excluded, so MRI estimates are "
                "conservative). The system boundary is operational scanner "
                "electricity only; embodied emissions, construction, "
                "whole-facility heating or cooling, contrast media, "
                "consumables, travel, image storage, and downstream care are "
                "outside it. Country variation in scanner utilisation is "
                "examined in the utilisation-adjusted analysis reported "
                "in the Results."),
        },
    ]
    if twopart is not None and twopart.get("coverage") is not None:
        cov = twopart["coverage"]
        for modality in ["CT", "MRI"]:
            sub = cov[cov["modality"] == modality]
            n_inc = int(sub["included"].sum())
            excl = sorted(sub.loc[~sub["included"], "country_code"])
            provenance_rows.append({
                "Variable": f"{modality} scanners per million population",
                "Source": "OECD Health Statistics (medical technology)",
                "Coverage": f"{n_inc}/{panel['country_code'].nunique()} countries with >=2 observed years",
                "Comparability notes": (
                    ("Excluded: " + ", ".join(excl) + ". ") if excl else ""
                ) + ("Interior gaps interpolated; edges filled from the "
                     "nearest observation up to 2 years. 2021 examinations "
                     "per scanner are derivable for both modalities in 24 "
                     "countries (utilisation-adjusted analysis in the "
                     "Results)."),
            })
    t_s7 = pd.DataFrame(provenance_rows)
    t_s7.to_csv(
        SUPPLEMENT_TABLES / "supplementary_table1_data_provenance.csv",
        index=False)
    write_simple_markdown_table(
        SUPPLEMENT_TABLES / "supplementary_table1_data_provenance.md",
        "Supplementary Table 1. Data Sources, Coverage, and Cross-National "
        "Comparability",
        t_s7)
    print("  supplementary_table1_data_provenance.csv")
    print("  supplementary_table1_data_provenance.md")

    return t1, t_s1, t3, t4


# ==================================================================
# MAIN
# ==================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the Radiology Carbon Divide analysis."
    )
    parser.add_argument(
        "--skip-map",
        action="store_true",
        help="Skip the Natural Earth world map figure.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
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
    weighting = aggregation_weighting_sensitivity(panel, pop)
    anchor_ratio_sweep(panel)
    proj = scenario_2030(panel)

    print("\n=== Generating Figures ===")
    fig1_growth_and_carbon(panel)
    fig3_carbon_trend(panel)
    fig_supplementary_growth_vs_grid(panel)
    fig_supplementary_lmdi(lmdi_df)
    fig4_catch_up_trap(panel)
    fig5_scenarios(proj, panel)
    if args.skip_map:
        print("  world_map_reference skipped")
    else:
        fig7_world_map(panel)

    t1, t2, t3, t4 = generate_tables(
        panel, reg_results, proj, lmdi_df=lmdi_df, bootstrap_cis=boot_cis,
        energy_sensitivity=energy_sensitivity, within=within,
        growth_df=growth_df, twopart=twopart, weighting=weighting,
    )

    write_report(
        panel, gdf, reg_results, c2021, proj, desc_report, lmdi_df, boot_cis,
        energy_sensitivity=energy_sensitivity,
    )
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
