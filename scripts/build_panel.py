#!/usr/bin/env python3
"""Build the analysis panel from observed source extracts.

Constructs data/processed/panel_carbon_divide.csv from:
- OECD diagnostic-exam rates (data/external/oecd_diagnostic_exams.csv;
  fetched by src/greenradiology/oecd_exams.py) — CT and MRI examinations
  per 1000 population, by provider scope, anchor window 2005-2023.
- Ember country-year electricity carbon intensity
  (data/external/ember_carbon_intensity_yearly.csv), with the OWID
  grapher mirror of the same Ember series as a per-country fallback
  (data/external/owid_carbon_intensity_electricity.csv).

Inclusion and imputation rules (documented in the manuscript Methods):
- Provider scope: the first scope in PROVIDER_PREFERENCE (Total, then
  Hospitals) under which BOTH modalities qualify; hospital-scope
  countries are flagged.
- A modality qualifies when it has >= MIN_OBS observed years inside the
  2012-2021 analysis window AND the window can be completed under the
  imputation rules below.
- Missing window years bracketed by observations (inside or outside the
  window) at most MAX_SPAN years apart are linearly interpolated.
- Edge gaps with a nearest observation at most EDGE_LIMIT years away are
  filled with that observation.
- Every imputed cell is flagged (ct_imputed / mri_imputed).

Outputs:
- data/processed/panel_carbon_divide.csv (balanced country x year panel)
- data/processed/panel_coverage.csv (per country x modality: provider
  scope, observed years in and around the window, imputed years,
  inclusion decision and reason)

Run: PYTHONPATH=src python3 scripts/build_panel.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from greenradiology.oecd_exams import load_exam_rates  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
EXTERNAL = ROOT / "data" / "external"
PANEL_FILE = PROCESSED / "panel_carbon_divide.csv"
COVERAGE_FILE = PROCESSED / "panel_coverage.csv"
EMBER_FILE = EXTERNAL / "ember_carbon_intensity_yearly.csv"
OWID_FILE = EXTERNAL / "owid_carbon_intensity_electricity.csv"

YEARS = list(range(2012, 2022))   # analysis window
MIN_OBS = 6                       # observed years required inside the window
MAX_SPAN = 3                      # max bracket width (years) for interpolation
EDGE_LIMIT = 1                    # max edge-fill distance in years

PROVIDER_PREFERENCE = ["Total", "Hospitals",
                       "Providers of ambulatory healthcare"]

# Japan reports CT/MRI examination volumes to the OECD for a single year
# (2014, derived from the triennial Static Survey of Medical Institutions),
# so Japan is built from national sources committed at
# data/external/jpn_national_exams.csv: annual NDB Open Data claims counts
# (E200/E202, FY2014-FY2021) bridged per modality to the OECD-harmonised
# 2014 level, with a 2011 survey anchor (September counts x 12, adjusted by
# the same-year OECD/survey ratio) so 2012-2013 are interior interpolations.
JPN_NATIONAL_FILE = EXTERNAL / "jpn_national_exams.csv"
TUR_NATIONAL_FILE = EXTERNAL / "tur_national_exams.csv"
POPULATION_FILE = EXTERNAL / "population.csv"
OECD_JPN_2014 = {"CT": 230.8, "MRI": 112.3}  # exams per 1000, OECD datapoint

OECD_MEMBERS = {
    "AUS", "AUT", "BEL", "CAN", "CHL", "COL", "CRI", "CZE", "DNK", "EST",
    "FIN", "FRA", "DEU", "GRC", "HUN", "ISL", "IRL", "ISR", "ITA", "JPN",
    "KOR", "LVA", "LTU", "LUX", "MEX", "NLD", "NZL", "NOR", "POL", "PRT",
    "SVK", "SVN", "ESP", "SWE", "CHE", "TUR", "GBR", "USA",
}


def validate_source_table(
    frame, *, name, required, key, positive=(), nonnegative=(), allowed=None,
):
    """Fail early when a committed source extract violates its data contract."""
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{name}: missing required columns {sorted(missing)}")
    if frame[list(required)].isna().any().any():
        bad = frame[list(required)].columns[
            frame[list(required)].isna().any()].tolist()
        raise ValueError(f"{name}: null values in required columns {bad}")
    duplicated = frame.duplicated(list(key), keep=False)
    if duplicated.any():
        examples = frame.loc[duplicated, list(key)].head(5).to_dict("records")
        raise ValueError(f"{name}: duplicate keys {examples}")
    for column in positive:
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or (values <= 0).any():
            raise ValueError(f"{name}: {column} must be numeric and positive")
    for column in nonnegative:
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or (values < 0).any():
            raise ValueError(
                f"{name}: {column} must be numeric and nonnegative")
    for column, permitted in (allowed or {}).items():
        unexpected = set(frame[column].astype(str)) - set(permitted)
        if unexpected:
            raise ValueError(
                f"{name}: unexpected {column} values {sorted(unexpected)}")
    return frame


def complete_series_with_provenance(obs):
    """Fill the analysis window and retain cell-level completion provenance.

    obs: Series of observed values indexed by year (anchor window).
    Returns (filled, imputed, provenance) over YEARS. ``provenance`` records
    whether each value was observed, linearly interpolated, or edge-carried,
    together with the observed anchor year(s). ``filled`` may contain NaN
    where neither interpolation nor edge fill is permitted.
    """
    obs = obs[~obs.index.duplicated()].sort_index()
    obs_years = list(obs.index)
    filled, imputed, provenance = {}, {}, {}
    for year in YEARS:
        if year in obs.index:
            filled[year], imputed[year] = float(obs[year]), False
            provenance[year] = {
                "data_status": "observed",
                "anchor_year_start": year,
                "anchor_year_end": year,
            }
            continue
        prev = max((t for t in obs_years if t < year), default=None)
        nxt = min((t for t in obs_years if t > year), default=None)
        if prev is not None and nxt is not None and nxt - prev <= MAX_SPAN:
            weight = (year - prev) / (nxt - prev)
            filled[year] = float(obs[prev] * (1 - weight) + obs[nxt] * weight)
            imputed[year] = True
            provenance[year] = {
                "data_status": "linear_interpolation",
                "anchor_year_start": prev,
                "anchor_year_end": nxt,
            }
        elif nxt is None and prev is not None and year - prev <= EDGE_LIMIT:
            filled[year], imputed[year] = float(obs[prev]), True
            provenance[year] = {
                "data_status": "carry_forward",
                "anchor_year_start": prev,
                "anchor_year_end": prev,
            }
        elif prev is None and nxt is not None and nxt - year <= EDGE_LIMIT:
            filled[year], imputed[year] = float(obs[nxt]), True
            provenance[year] = {
                "data_status": "carry_backward",
                "anchor_year_start": nxt,
                "anchor_year_end": nxt,
            }
        else:
            filled[year], imputed[year] = np.nan, False
            provenance[year] = {
                "data_status": "missing",
                "anchor_year_start": prev,
                "anchor_year_end": nxt,
            }
    return (
        pd.Series(filled),
        pd.Series(imputed),
        pd.DataFrame.from_dict(provenance, orient="index"),
    )


def complete_series(obs):
    """Backward-compatible value and imputation-flag interface."""
    filled, imputed, _ = complete_series_with_provenance(obs)
    return filled, imputed


def modality_status(rows, provider, modality):
    """Coverage and filled series for one country x provider x modality."""
    sub = rows[(rows["provider"] == provider) & (rows["modality"] == modality)]
    obs = sub.set_index("year")["exams_per_1000"]
    obs = obs[~obs.index.duplicated()].sort_index()
    n_window = int(obs.index.isin(YEARS).sum())
    filled, imputed, provenance = complete_series_with_provenance(obs)
    qualifies = n_window >= MIN_OBS and not filled.isna().any()
    return {
        "obs": obs, "filled": filled, "imputed": imputed,
        "provenance": provenance,
        "n_window": n_window, "qualifies": qualifies,
        "first_observed": int(obs.index.min()) if len(obs) else None,
        "last_observed": int(obs.index.max()) if len(obs) else None,
    }


def build_japan_series():
    """OECD-level-bridged national series for Japan (see header note).

    Returns {modality: observed-rate Series indexed by year} with index
    {2011, 2014..2021}; rates are exams per 1000 population calibrated to
    the OECD 2014 datapoint. Prints the survey cross-checks.
    """
    nat = pd.read_csv(JPN_NATIONAL_FILE)
    pop = pd.read_csv(POPULATION_FILE)
    validate_source_table(
        nat, name=JPN_NATIONAL_FILE.name,
        required={"series", "year", "modality", "count", "source", "url"},
        key=("series", "year", "modality"), positive=("count",),
        allowed={"series": {"ndb", "survey"}, "modality": {"CT", "MRI"}},
    )
    validate_source_table(
        pop, name=POPULATION_FILE.name,
        required={"country_code", "year", "population", "source"},
        key=("country_code", "year"), positive=("population",),
    )
    pop = (pop[pop["country_code"] == "JPN"]
           .set_index("year")["population"].astype(float))
    series = {}
    for modality in ["CT", "MRI"]:
        ndb = nat[(nat["series"] == "ndb") & (nat["modality"] == modality)]
        ndb_rate = (ndb.set_index("year")["count"] / pop.reindex(ndb["year"]).values
                    * 1000).astype(float)
        survey = nat[(nat["series"] == "survey") & (nat["modality"] == modality)]
        survey_rate = (survey.set_index("year")["count"] * 12
                       / pop.reindex(survey["year"]).values * 1000).astype(float)
        bridge = OECD_JPN_2014[modality] / ndb_rate[2014]
        anchor_adj = OECD_JPN_2014[modality] / survey_rate[2014]
        obs = (ndb_rate * bridge)
        obs.loc[2011] = survey_rate[2011] * anchor_adj
        obs = obs.dropna().sort_index()
        for check_year in (2017, 2020):
            if check_year in survey_rate.index and check_year in obs.index:
                survey_equiv = survey_rate[check_year] * anchor_adj
                gap = (obs[check_year] / survey_equiv - 1) * 100
                print(f"  JPN {modality} {check_year}: NDB-bridged "
                      f"{obs[check_year]:.1f} vs survey-equivalent "
                      f"{survey_equiv:.1f} ({gap:+.1f}%)")
        series[modality] = obs
    return series


def build_turkey_series():
    """National series for Turkey from the MoH Health Statistics Yearbooks.

    Annual CT/MRI examination counts on hospital-located devices (Ministry
    of Health + university + private sectors), 2012-2021, committed with
    per-row source URLs at data/external/tur_national_exams.csv; rates use
    the OWID grapher population series (UN World Population Prospects
    compilation; data/external/population.csv). Hospital-only scope
    (flagged), analogous to the
    OECD hospital-scope reporters.
    """
    nat = pd.read_csv(TUR_NATIONAL_FILE)
    pop = pd.read_csv(POPULATION_FILE)
    validate_source_table(
        nat, name=TUR_NATIONAL_FILE.name,
        required={"year", "modality", "count", "source", "url"},
        key=("year", "modality"), positive=("count",),
        allowed={"modality": {"CT", "MRI"}},
    )
    validate_source_table(
        pop, name=POPULATION_FILE.name,
        required={"country_code", "year", "population", "source"},
        key=("country_code", "year"), positive=("population",),
    )
    pop = (pop[pop["country_code"] == "TUR"]
           .set_index("year")["population"].astype(float))
    series = {}
    for modality in ["CT", "MRI"]:
        sub = nat[nat["modality"] == modality]
        rate = (sub.set_index("year")["count"]
                / pop.reindex(sub["year"]).values * 1000).astype(float)
        series[modality] = rate.dropna().sort_index()
    return series


def load_grid():
    """Ember cache first; OWID grapher mirror of Ember per missing country."""
    frames = []
    if EMBER_FILE.exists():
        ember = pd.read_csv(EMBER_FILE)
        frames.append(ember[["country_code", "year", "grid_gco2_measured",
                             "grid_source"]])
    have = set(frames[0]["country_code"]) if frames else set()
    owid = pd.read_csv(OWID_FILE)
    owid = owid.rename(columns={
        "Code": "country_code", "Year": "year",
        "Carbon intensity of electricity per kWh": "grid_gco2_measured",
    })
    owid = owid.dropna(subset=["country_code", "grid_gco2_measured"])
    owid["year"] = owid["year"].astype(int)
    owid["grid_source"] = "Ember (OWID grapher mirror)"
    frames.append(owid.loc[~owid["country_code"].isin(have),
                           ["country_code", "year", "grid_gco2_measured",
                            "grid_source"]])
    grid = pd.concat(frames, ignore_index=True)
    grid = grid[
        grid["year"].isin(YEARS)
        & grid["country_code"].isin(OECD_MEMBERS)
    ].copy()
    return validate_source_table(
        grid, name="combined grid-intensity extract",
        required={"country_code", "year", "grid_gco2_measured", "grid_source"},
        key=("country_code", "year"), positive=("grid_gco2_measured",),
    )


def main():
    exams = load_exam_rates()
    validate_source_table(
        exams, name="OECD diagnostic-exams extract",
        required={
            "country_code", "year", "modality", "provider",
            "exams_per_1000", "source",
        },
        key=("country_code", "year", "modality", "provider"),
        nonnegative=("exams_per_1000",),
        allowed={"modality": {"CT", "MRI"}},
    )
    exams = exams[exams["country_code"].isin(OECD_MEMBERS)]

    coverage_rows = []
    panel_rows = []
    for code in sorted(OECD_MEMBERS):
        rows = exams[exams["country_code"] == code]
        chosen = None
        best = None
        for provider in PROVIDER_PREFERENCE:
            status = {m: modality_status(rows, provider, m)
                      for m in ["CT", "MRI"]}
            if best is None or (
                    sum(s["n_window"] for s in status.values())
                    > sum(s["n_window"] for s in best[1].values())):
                best = (provider, status)
            if all(s["qualifies"] for s in status.values()):
                chosen = (provider, status)
                break
        provider, status = chosen if chosen else best
        included = chosen is not None
        if included:
            reason = ""
        elif not len(rows):
            reason = "no Total, Hospitals, or ambulatory provider scope"
        else:
            parts = []
            for m, st in status.items():
                if not st["qualifies"]:
                    span = (f"{st['first_observed']}-{st['last_observed']}"
                            if st["first_observed"] else "none")
                    if st["n_window"] < MIN_OBS:
                        parts.append(
                            f"{m}: only {st['n_window']} in-window observed "
                            f"years (threshold {MIN_OBS}; observed {span})")
                    else:
                        parts.append(
                            f"{m}: {st['n_window']} in-window observed years "
                            f"but window not completable (interior gap >3 y "
                            f"or edge fill >1 y; observed {span})")
            reason = "; ".join(parts)
        for m, s in status.items():
            coverage_rows.append({
                "country_code": code,
                "modality": m,
                "provider_scope": provider if len(rows) else "",
                "observed_years_window": s["n_window"],
                "observed_years_total": len(s["obs"]),
                "first_observed": s["first_observed"],
                "last_observed": s["last_observed"],
                "imputed_window_years": ";".join(
                    str(y) for y in YEARS if s["imputed"].get(y, False))
                    if included else "",
                "included": included,
                "exclusion_reason": reason,
            })
        if not included:
            continue
        ct, mri = status["CT"], status["MRI"]
        for year in YEARS:
            panel_rows.append({
                "country_code": code,
                "year": year,
                "ct_exams_per_1000": round(ct["filled"][year], 1),
                "mri_exams_per_1000": round(mri["filled"][year], 1),
                "ct_imputed": bool(ct["imputed"][year]),
                "mri_imputed": bool(mri["imputed"][year]),
                "ct_data_status": ct["provenance"].loc[year, "data_status"],
                "ct_anchor_year_start": int(
                    ct["provenance"].loc[year, "anchor_year_start"]),
                "ct_anchor_year_end": int(
                    ct["provenance"].loc[year, "anchor_year_end"]),
                "mri_data_status": mri["provenance"].loc[year, "data_status"],
                "mri_anchor_year_start": int(
                    mri["provenance"].loc[year, "anchor_year_start"]),
                "mri_anchor_year_end": int(
                    mri["provenance"].loc[year, "anchor_year_end"]),
                "provider_scope": provider,
                "exam_source": "OECD Health Statistics",
            })

    # National-source extension: Japan (OECD has a single harmonised year).
    if not any(r["country_code"] == "JPN" for r in panel_rows):
        jpn = build_japan_series()
        filled_flags = {}
        for modality, obs in jpn.items():
            filled, imputed, provenance = complete_series_with_provenance(obs)
            if filled.isna().any():
                raise RuntimeError("JPN national series incomplete")
            filled_flags[modality] = (filled, imputed, provenance)
        for year in YEARS:
            panel_rows.append({
                "country_code": "JPN",
                "year": year,
                "ct_exams_per_1000": round(filled_flags["CT"][0][year], 1),
                "mri_exams_per_1000": round(filled_flags["MRI"][0][year], 1),
                "ct_imputed": bool(filled_flags["CT"][1][year]),
                "mri_imputed": bool(filled_flags["MRI"][1][year]),
                "ct_data_status": filled_flags["CT"][2].loc[
                    year, "data_status"],
                "ct_anchor_year_start": int(filled_flags["CT"][2].loc[
                    year, "anchor_year_start"]),
                "ct_anchor_year_end": int(filled_flags["CT"][2].loc[
                    year, "anchor_year_end"]),
                "mri_data_status": filled_flags["MRI"][2].loc[
                    year, "data_status"],
                "mri_anchor_year_start": int(filled_flags["MRI"][2].loc[
                    year, "anchor_year_start"]),
                "mri_anchor_year_end": int(filled_flags["MRI"][2].loc[
                    year, "anchor_year_end"]),
                "provider_scope": "National (NDB, survey-anchored)",
                "exam_source": (
                    "Japan NDB Open Data; Static Survey; OECD 2014 bridge"),
            })
        coverage_rows = [r for r in coverage_rows
                         if r["country_code"] != "JPN"]
        for modality, obs in jpn.items():
            coverage_rows.append({
                "country_code": "JPN",
                "modality": modality,
                "provider_scope": "National (NDB, survey-anchored)",
                "observed_years_window": int(obs.index.isin(YEARS).sum()),
                "observed_years_total": len(obs),
                "first_observed": int(obs.index.min()),
                "last_observed": int(obs.index.max()),
                "imputed_window_years": ";".join(
                    str(y) for y in YEARS
                    if filled_flags[modality][1].get(y, False)),
                "included": True,
                "exclusion_reason": "",
            })

    # National-source extension: Turkey (no OECD Total/Hospitals series;
    # MoH yearbooks provide annual hospital-scope counts for 2012-2021).
    if not any(r["country_code"] == "TUR" for r in panel_rows):
        tur = build_turkey_series()
        tur_flags = {}
        for modality, obs in tur.items():
            filled, imputed, provenance = complete_series_with_provenance(obs)
            if filled.isna().any():
                raise RuntimeError("TUR national series incomplete")
            tur_flags[modality] = (filled, imputed, provenance)
        for year in YEARS:
            panel_rows.append({
                "country_code": "TUR",
                "year": year,
                "ct_exams_per_1000": round(tur_flags["CT"][0][year], 1),
                "mri_exams_per_1000": round(tur_flags["MRI"][0][year], 1),
                "ct_imputed": bool(tur_flags["CT"][1][year]),
                "mri_imputed": bool(tur_flags["MRI"][1][year]),
                "ct_data_status": tur_flags["CT"][2].loc[
                    year, "data_status"],
                "ct_anchor_year_start": int(tur_flags["CT"][2].loc[
                    year, "anchor_year_start"]),
                "ct_anchor_year_end": int(tur_flags["CT"][2].loc[
                    year, "anchor_year_end"]),
                "mri_data_status": tur_flags["MRI"][2].loc[
                    year, "data_status"],
                "mri_anchor_year_start": int(tur_flags["MRI"][2].loc[
                    year, "anchor_year_start"]),
                "mri_anchor_year_end": int(tur_flags["MRI"][2].loc[
                    year, "anchor_year_end"]),
                "provider_scope": "National (MoH yearbook, hospitals)",
                "exam_source": "Türkiye Ministry of Health yearbooks",
            })
        coverage_rows = [r for r in coverage_rows
                         if r["country_code"] != "TUR"]
        for modality, obs in tur.items():
            coverage_rows.append({
                "country_code": "TUR",
                "modality": modality,
                "provider_scope": "National (MoH yearbook, hospitals)",
                "observed_years_window": int(obs.index.isin(YEARS).sum()),
                "observed_years_total": len(obs),
                "first_observed": int(obs.index.min()),
                "last_observed": int(obs.index.max()),
                "imputed_window_years": "",
                "included": True,
                "exclusion_reason": "",
            })

    panel = pd.DataFrame(panel_rows)
    coverage = pd.DataFrame(coverage_rows)

    grid = load_grid()
    panel = panel.merge(grid, on=["country_code", "year"], how="left")
    if panel["grid_gco2_measured"].isna().any():
        missing = panel.loc[panel["grid_gco2_measured"].isna(),
                            "country_code"].unique()
        raise RuntimeError(f"grid intensity missing for {sorted(missing)}")

    # Placeholder retained for backward compatibility with the analysis
    # pipeline; the fossil-share proxy is unavailable in this build and the
    # measured Ember series covers every included country-year.
    panel["fossil_elec_pct"] = np.nan

    PROCESSED.mkdir(parents=True, exist_ok=True)
    panel.to_csv(PANEL_FILE, index=False)
    coverage.to_csv(COVERAGE_FILE, index=False)

    included_n = panel["country_code"].nunique()
    imputed = int(panel["ct_imputed"].sum() + panel["mri_imputed"].sum())
    cells = 2 * len(panel)
    hospital_only = sorted(
        panel.loc[panel["provider_scope"] == "Hospitals",
                  "country_code"].unique())
    print(f"Panel: {included_n} countries x {len(YEARS)} years "
          f"({len(panel)} rows)")
    print(f"Imputed exam cells: {imputed}/{cells} "
          f"({100 * imputed / cells:.1f}%)")
    print(f"Hospital-only reporters: {hospital_only}")
    national = sorted(panel.loc[panel["provider_scope"].str.startswith("National"),
                                "country_code"].unique())
    print(f"National-source countries: {national}")
    print("Excluded OECD members:")
    excluded = coverage[~coverage["included"]]
    for code, grp in excluded.groupby("country_code"):
        reasons = sorted(set(grp["exclusion_reason"])) or ["insufficient"]
        print(f"  {code}: {reasons[0]}")


if __name__ == "__main__":
    main()
