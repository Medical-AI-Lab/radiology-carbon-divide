#!/usr/bin/env python3
"""OECD CT/MRI scanner-density loader for the utilization-adjusted analysis.

Provides country-year CT and MRI units per million population, 2012-2021,
used by the two-part (fixed + variable) energy model sensitivity analysis.

Resolution order:
1. Committed cache: data/external/oecd_scanner_density.csv
2. OECD SDMX API (dataflow discovery, then data fetch), writing the cache
3. None -- the caller skips the utilization-adjusted sensitivity analysis

Manual-CSV contract: to supply the data by hand, save a CSV at
data/external/oecd_scanner_density.csv with columns
country_code,year,modality,units_per_million (modality in {CT, MRI}, ISO3
country codes). An optional `source` column is preserved.
"""

import io
import re
import urllib.request

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_DATA = ROOT / "data" / "external"
DENSITY_FILE = EXTERNAL_DATA / "oecd_scanner_density.csv"

SDMX_BASE = "https://sdmx.oecd.org/public/rest"
SDMX_AGENCY = "OECD.ELS.HD"

REQUIRED_COLUMNS = {"country_code", "year", "modality", "units_per_million"}

# Measure-label fragments used to identify the two modalities in the OECD
# medical-technology dataflow (matched case-insensitively on labels).
MEASURE_PATTERNS = {
    "CT": ("computed tomography",),
    "MRI": ("magnetic resonance",),
}
UNIT_PATTERNS = ("per million", "per 1 000 000", "per 1,000,000")


def _http_get(url, timeout=60, accept=None):
    request = urllib.request.Request(url)
    # The OECD gateway rejects requests without a browser-like User-Agent.
    request.add_header("User-Agent",
                       "greenradiology-analysis/1.0 (research; python-urllib)")
    if accept:
        request.add_header("Accept", accept)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _discover_dataflow():
    """Find the medical-technology dataflow id/version in the OECD registry."""
    url = f"{SDMX_BASE}/dataflow/{SDMX_AGENCY}/all"
    payload = _http_get(url).decode("utf-8", errors="replace")
    # Parse the structure XML leniently: id/version from the Dataflow tag,
    # display name from the enclosed english Name element.
    flows = re.findall(
        r"<(?:\w+:)?Dataflow[^>]*\bid=\"([^\"]+)\"[^>]*\bversion=\"([^\"]+)\""
        r"[^>]*>(.*?)</(?:\w+:)?Dataflow>",
        payload, flags=re.S)
    for flow_id, version, body in flows:
        names = re.findall(r"<(?:\w+:)?Name[^>]*>([^<]+)</(?:\w+:)?Name>", body)
        text = " ".join(names).lower()
        if "medical technology" in text or "medtech" in flow_id.lower():
            return flow_id, version
    return None, None


def _fetch_from_oecd(start_year, end_year):
    """Fetch CT/MRI units per million from the OECD SDMX API."""
    flow_id, version = _discover_dataflow()
    if not flow_id:
        print("  OECD SDMX: medical-technology dataflow not found")
        return None
    url = (
        f"{SDMX_BASE}/data/{SDMX_AGENCY},{flow_id},{version}/all"
        f"?startPeriod={start_year}&endPeriod={end_year}"
        f"&dimensionAtObservation=AllDimensions&format=csvfilewithlabels"
    )
    raw = _http_get(url, timeout=180)
    df = pd.read_csv(io.BytesIO(raw), low_memory=False)

    def find_col(*fragments):
        for col in df.columns:
            low = str(col).lower()
            if any(frag in low for frag in fragments):
                return col
        return None

    area_col = "REF_AREA" if "REF_AREA" in df.columns else find_col("ref_area")
    time_col = "TIME_PERIOD" if "TIME_PERIOD" in df.columns else find_col("time_period")
    value_col = "OBS_VALUE" if "OBS_VALUE" in df.columns else find_col("obs_value")
    if not all([area_col, time_col, value_col]):
        print("  OECD SDMX: unexpected CSV layout; cannot locate key columns")
        return None

    label_cols = [c for c in df.select_dtypes(include=["object", "string"]).columns]
    texts = (df[label_cols].astype("string").fillna("")
             .agg(" ".join, axis=1).str.lower())
    unit_mask = texts.apply(lambda t: any(p in t for p in UNIT_PATTERNS))

    # Keep totals across providers/sectors when a provider dimension exists
    # (otherwise hospital-only and ambulatory rows would be mixed in).
    keep = unit_mask
    for dim_col, total_label in [
        ("Healthcare provider", "total"),
        ("Hospital type", "not applicable"),
        ("Healthcare function", "not applicable"),
        ("Care type", "not applicable"),
    ]:
        if dim_col in df.columns:
            keep &= df[dim_col].astype(str).str.lower().isin(
                [total_label, "not applicable", "nan"])

    rows = []
    for modality, patterns in MEASURE_PATTERNS.items():
        m_mask = texts.apply(lambda t: any(p in t for p in patterns))
        sub = df[m_mask & keep]
        for _, row in sub.iterrows():
            code = str(row[area_col]).strip()
            if len(code) != 3 or not code.isalpha():
                continue
            try:
                year = int(str(row[time_col])[:4])
                value = float(row[value_col])
            except (TypeError, ValueError):
                continue
            rows.append({
                "country_code": code.upper(),
                "year": year,
                "modality": modality,
                "units_per_million": value,
                "source": f"OECD SDMX {flow_id}",
            })
    if not rows:
        print("  OECD SDMX: no per-million CT/MRI observations matched")
        return None
    out = (pd.DataFrame(rows)
           .groupby(["country_code", "year", "modality"], as_index=False)
           .agg({"units_per_million": "mean", "source": "first"}))
    return out


def load_scanner_density(country_codes=None, start_year=2012, end_year=2021):
    """Load observed CT/MRI scanner density (units per million population).

    Returns a tidy DataFrame (country_code, year, modality,
    units_per_million, source) restricted to the requested countries and
    years, or None when no data source is available.
    """
    density = None
    if DENSITY_FILE.exists():
        cached = pd.read_csv(DENSITY_FILE)
        if REQUIRED_COLUMNS.issubset(cached.columns):
            density = cached.copy()
        else:
            print(f"  {DENSITY_FILE.name}: missing required columns "
                  f"{sorted(REQUIRED_COLUMNS - set(cached.columns))}; ignoring")
    if density is None:
        try:
            density = _fetch_from_oecd(start_year, end_year)
        except Exception as exc:
            print(f"  OECD scanner-density fetch failed: {exc}")
            density = None
        if density is not None:
            EXTERNAL_DATA.mkdir(parents=True, exist_ok=True)
            density.to_csv(DENSITY_FILE, index=False)
            print(f"  cached {DENSITY_FILE.name}: {len(density)} rows")
    if density is None:
        return None
    if "source" not in density.columns:
        density["source"] = "manual CSV"
    density = density[(density["year"] >= start_year) & (density["year"] <= end_year)]
    if country_codes is not None:
        density = density[density["country_code"].isin(set(country_codes))]
    density = density.dropna(subset=["units_per_million"])
    density = density[density["units_per_million"] > 0]
    return density.reset_index(drop=True) if len(density) else None


def interpolate_density(density, country_codes, years):
    """Complete the density panel per country x modality.

    Interior gaps are linearly interpolated; edges are filled from the
    nearest observation up to 2 years away. Country-modality series with
    fewer than 2 observations are excluded. Returns (panel, coverage) where
    coverage reports observed/interpolated counts and exclusions per
    country-modality.
    """
    years = list(years)
    filled_rows = []
    coverage_rows = []
    for modality in ["CT", "MRI"]:
        sub = density[density["modality"] == modality]
        by_country = {c: g.set_index("year")["units_per_million"]
                      for c, g in sub.groupby("country_code")}
        for code in sorted(country_codes):
            obs = by_country.get(code)
            n_obs = 0 if obs is None else obs.reindex(years).notna().sum()
            if obs is None or n_obs < 2:
                coverage_rows.append({
                    "country_code": code, "modality": modality,
                    "observed_years": int(n_obs), "included": False,
                })
                continue
            series = obs.reindex(years).astype(float)
            interior = series.interpolate(method="linear", limit_area="inside")
            complete = interior.ffill(limit=2).bfill(limit=2)
            for year in years:
                value = complete.loc[year]
                if pd.isna(value):
                    continue
                filled_rows.append({
                    "country_code": code, "year": year, "modality": modality,
                    "units_per_million": float(value),
                    "imputed": bool(pd.isna(series.loc[year])),
                })
            coverage_rows.append({
                "country_code": code, "modality": modality,
                "observed_years": int(n_obs), "included": True,
            })
    panel = pd.DataFrame(filled_rows)
    coverage = pd.DataFrame(coverage_rows)
    return panel, coverage


# ---------------------------------------------------------------------------
# Scanner density by provider scope (primary scanner fleet analysis)
# ---------------------------------------------------------------------------
# The primary analysis pairs each country's examination series with the
# scanner series of the same provider scope: hospital examinations with
# scanners in hospitals, all other series with all scanners. The extract
# keeps the OECD observation status so that series breaks can be excluded in
# a sensitivity analysis. It is separate from oecd_scanner_density.csv, which
# is retained unchanged for the earlier utilisation-adjusted analysis.

SCOPE_FILE = EXTERNAL_DATA / "oecd_scanner_density_by_scope.csv"
MED_TECH_FLOW = "DSD_HEALTH_REAC_HOSP@DF_MED_TECH"
SCOPE_LABELS = {"_T": "Total", "HP1": "Hospitals", "HP34": "Ambulatory"}
TECH_CODES = {"CT_SCAN": "CT", "MRI": "MRI"}
ANCHOR_YEARS = (2005, 2023)   # anchor window, as for examination rates
MAX_SPAN = 3                  # widest bracket (years) for interpolation
EDGE_LIMIT = 1                # longest carry at either end of the window


def fetch_scanner_density_by_scope(start_year=ANCHOR_YEARS[0], end_year=ANCHOR_YEARS[1],
                                   version="1.1"):
    """Fetch CT and MRI units per million by provider scope from the OECD."""
    url = (
        f"{SDMX_BASE}/data/{SDMX_AGENCY},{MED_TECH_FLOW},{version}/all"
        f"?startPeriod={start_year}&endPeriod={end_year}"
        f"&dimensionAtObservation=AllDimensions&format=csvfilewithlabels"
    )
    df = pd.read_csv(io.BytesIO(_http_get(url, timeout=240)), low_memory=False)
    df = df[df["MEDICAL_TECH"].isin(TECH_CODES) & (df["UNIT_MEASURE"] == "10P6HB")
            & df["HEALTH_CARE_PROVIDER"].isin(SCOPE_LABELS) & df["OBS_VALUE"].notna()]
    out = pd.DataFrame({
        "country_code": df["REF_AREA"],
        "year": df["TIME_PERIOD"].astype(int),
        "modality": df["MEDICAL_TECH"].map(TECH_CODES),
        "provider_scope": df["HEALTH_CARE_PROVIDER"].map(SCOPE_LABELS),
        "units_per_million": df["OBS_VALUE"].astype(float),
        "obs_status": df["OBS_STATUS"].fillna("A"),
        "source": f"OECD SDMX {MED_TECH_FLOW}",
    })
    return (out.sort_values(["country_code", "modality", "provider_scope", "year"])
               .reset_index(drop=True))


def load_scanner_density_by_scope(path=SCOPE_FILE):
    """Load the committed scanner density extract by provider scope."""
    if not Path(path).exists():
        return None
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def scanner_scope(exam_scope):
    """Scanner series that matches an examination series' provider scope."""
    return "Hospitals" if str(exam_scope).strip() == "Hospitals" else "Total"


def complete_density(scoped, exam_scope_by_country, years):
    """Scanner density per country-year in the scope of the examination series.

    The rules are those of the examination panel: observed values are used
    as reported, gaps are linearly interpolated between observations at most
    MAX_SPAN years apart (anchors may lie outside the analysis window), and a
    single year is carried at either end. Zero values are treated as missing.
    Returns one row per country, modality, and year with a value, with the
    completion status and whether the OECD flags a series break after the
    first analysis year.
    """
    years = list(years)
    scoped = scoped[scoped["units_per_million"] > 0]
    rows = []
    for code, exam_scope in sorted(exam_scope_by_country.items()):
        scope = scanner_scope(exam_scope)
        for modality in ("CT", "MRI"):
            sub = scoped[(scoped["country_code"] == code) & (scoped["modality"] == modality)
                         & (scoped["provider_scope"] == scope)]
            obs = sub.set_index("year")["units_per_million"].sort_index()
            status = sub.set_index("year")["obs_status"]
            breaks = [int(y) for y in status.index[status == "B"]
                      if years[0] < y <= years[-1]]
            for year in years:
                prev = max((t for t in obs.index if t < year), default=None)
                nxt = min((t for t in obs.index if t > year), default=None)
                if year in obs.index:
                    value, how = float(obs[year]), "observed"
                elif prev is not None and nxt is not None and nxt - prev <= MAX_SPAN:
                    w = (year - prev) / (nxt - prev)
                    value, how = float(obs[prev] * (1 - w) + obs[nxt] * w), "linear_interpolation"
                elif nxt is None and prev is not None and year - prev <= EDGE_LIMIT:
                    value, how = float(obs[prev]), "carry_forward"
                elif prev is None and nxt is not None and nxt - year <= EDGE_LIMIT:
                    value, how = float(obs[nxt]), "carry_backward"
                else:
                    continue
                rows.append({"country_code": code, "year": year, "modality": modality,
                             "scanner_scope": scope, "units_per_million": value,
                             "data_status": how,
                             "series_break": ";".join(map(str, breaks))})
    return pd.DataFrame(rows)
