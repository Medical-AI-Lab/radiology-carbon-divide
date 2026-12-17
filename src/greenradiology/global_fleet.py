"""Global scanner fleet estimate of CT and MRI operational carbon.

Extends the scanner fleet model to every country with scanner counts in the
IAEA IMAGINE database. Examination numbers are not available outside the
OECD, so each installed scanner is assigned the pooled median electricity per
scanner-year from published metering studies (the primary calibration at its
reference utilisation):

    footprint = (CT scanners * E_CT + MRI scanners * E_MRI) * grid intensity

The MRI base load (9.3 kW in the lowest power state for 8760 hours) is
reported separately: an installed fleet uses this electricity without a
single examination.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from greenradiology.fleet import (HOURS_PER_YEAR, MODALITIES,
                                  MRI_BASE_LOAD_KW, bootstrap_totals,
                                  load_measurements, pooled_totals)

ROOT = Path(__file__).resolve().parents[2]
EXTERNAL = ROOT / "data" / "external"
IMAGINE = EXTERNAL / "iaea_imagine_ct_mri.csv"
POPULATION = EXTERNAL / "owid_global_population.csv"
GRID = EXTERNAL / "owid_carbon_intensity_electricity.csv"
INCOME = EXTERNAL / "world_bank_income_groups.csv"
GLOBAL_CO2 = EXTERNAL / "global_co2_emissions.csv"
NATIONAL_COUNTS = EXTERNAL / "national_scanner_counts.csv"
OECD_FLEET = ROOT / "outputs" / "analysis" / "data" / "fleet_country_2021.csv"

YEAR = 2021
N_ITER = 4000
SEED = 20261206
UNITS = {"CT": "ct_units", "MRI": "mri_units"}
INCOME_ORDER = ("HIC", "UMC", "LMC", "LIC")
LOW_CARBON_GRID = 50.0            # g CO2 per kWh, illustrative decarbonised supply


def load_inputs(year=YEAR):
    """IMAGINE scanner counts joined to population, grid intensity, and income group."""
    d = pd.read_csv(IMAGINE)[["iso3", "country_en", "region", "ct_units", "mri_units"]]
    d = d.rename(columns={"iso3": "country_code", "country_en": "country"})
    pop = pd.read_csv(POPULATION)
    world_pop = float(pop.loc[(pop["country_code"] == "OWID_WRL")
                              & (pop["year"] == year), "population"].iloc[0])
    pop = pop[pop["year"] == year].set_index("country_code")["population"]
    grid = pd.read_csv(GRID)
    grid.columns = ["entity", "country_code", "year", "grid_gco2", "owid_region"]
    world_grid = float(grid.loc[(grid["entity"] == "World")
                                & (grid["year"] == year), "grid_gco2"].iloc[0])
    grid = grid[(grid["year"] == year) & grid["country_code"].notna()]
    grid = grid.set_index("country_code")["grid_gco2"]
    income = pd.read_csv(INCOME).set_index("country_code")["income_group"]
    d["population"] = d["country_code"].map(pop)
    d["grid_gco2"] = d["country_code"].map(grid)
    d["grid_imputed"] = d["grid_gco2"].isna()
    d["grid_gco2"] = d["grid_gco2"].fillna(world_grid)
    d["income_group"] = d["country_code"].map(income)
    d["has_counts"] = d["ct_units"].notna() & d["mri_units"].notna()
    return d, {"world_population": world_pop, "world_grid": world_grid}


def base_load_totals():
    """Only the MRI base load, as in the lower bound of the primary analysis."""
    return {"CT": 0.0, "MRI": MRI_BASE_LOAD_KW * HOURS_PER_YEAR}


def footprint(d, kwh):
    """Electricity (kWh) and footprint (tonnes CO2) per country."""
    out = d.copy()
    out["electricity_kwh"] = sum(out[UNITS[m]] * kwh[m] for m in MODALITIES)
    out["footprint_tonnes"] = out["electricity_kwh"] * out["grid_gco2"] / 1e6
    out["footprint_kg_per_1000"] = out["footprint_tonnes"] * 1e6 / out["population"]
    for m in MODALITIES:
        out[f"{m.lower()}_per_million"] = out[UNITS[m]] / out["population"] * 1e6
    return out


def totals(c, global_co2_mt):
    t = c["footprint_tonnes"].sum() / 1e6
    return {"countries": int(len(c)),
            "population_billion": c["population"].sum() / 1e9,
            "ct_scanners": c["ct_units"].sum(), "mri_scanners": c["mri_units"].sum(),
            "electricity_twh": c["electricity_kwh"].sum() / 1e9,
            "footprint_mt": t,
            "share_of_global_co2_pct": t / global_co2_mt * 100}


def by_income(c):
    g = c.groupby("income_group").agg(
        countries=("country_code", "count"), population=("population", "sum"),
        ct_scanners=("ct_units", "sum"), mri_scanners=("mri_units", "sum"),
        electricity_kwh=("electricity_kwh", "sum"), footprint_tonnes=("footprint_tonnes", "sum"))
    g["ct_per_million"] = g["ct_scanners"] / g["population"] * 1e6
    g["mri_per_million"] = g["mri_scanners"] / g["population"] * 1e6
    g["footprint_kg_per_1000"] = g["footprint_tonnes"] * 1e6 / g["population"]
    g["grid_gco2_fleet_weighted"] = g["footprint_tonnes"] * 1e6 / g["electricity_kwh"]
    g["share_of_population_pct"] = g["population"] / g["population"].sum() * 100
    g["share_of_footprint_pct"] = g["footprint_tonnes"] / g["footprint_tonnes"].sum() * 100
    return g.reindex([i for i in INCOME_ORDER if i in g.index]).reset_index()


def access_expansion(c, kwh):
    """Added electricity and carbon if scanner density below a target rose to it.

    Targets are the lower quartile and the median density across high-income
    countries. Carbon is given at each country's current grid intensity and at
    a low-carbon supply of LOW_CARBON_GRID g CO2 per kWh.
    """
    hic = c[c["income_group"] == "HIC"]
    rows = []
    for label, q in (("HIC lower quartile", 0.25), ("HIC median", 0.50)):
        add_kwh = pd.Series(0.0, index=c.index)
        target = {}
        added = {}
        for m in MODALITIES:
            col = f"{m.lower()}_per_million"
            target[m] = float(hic[col].quantile(q))
            gap = np.maximum(target[m] - c[col], 0.0) * c["population"] / 1e6
            added[m] = float(gap.sum())
            add_kwh += gap * kwh[m]
        rows.append({
            "target": label,
            "ct_per_million_target": target["CT"], "mri_per_million_target": target["MRI"],
            "countries_below_target": int((add_kwh > 0).sum()),
            "added_ct_scanners": added["CT"], "added_mri_scanners": added["MRI"],
            "added_electricity_twh": add_kwh.sum() / 1e9,
            "added_mt_current_grid": (add_kwh * c["grid_gco2"]).sum() / 1e12,
            "added_mt_low_carbon_grid": add_kwh.sum() * LOW_CARBON_GRID / 1e12,
            "added_pct_of_current_footprint":
                (add_kwh * c["grid_gco2"]).sum() / 1e6 / c["footprint_tonnes"].sum() * 100})
    return pd.DataFrame(rows)


def compare_with_oecd(c, oecd=OECD_FLEET):
    """IMAGINE counts beside the OECD counts used in the primary analysis."""
    o = pd.read_csv(oecd)[["country_code", "scanner_scope", "ct_scanners", "mri_scanners"]]
    j = o.merge(c[["country_code", "ct_units", "mri_units"]], on="country_code", how="left")
    j = j.rename(columns={"ct_scanners": "ct_oecd", "mri_scanners": "mri_oecd",
                          "ct_units": "ct_imagine", "mri_units": "mri_imagine"})
    j["ct_ratio"] = j["ct_imagine"] / j["ct_oecd"]
    j["mri_ratio"] = j["mri_imagine"] / j["mri_oecd"]
    return j


def _replace_counts(d, counts):
    out = d.copy()
    for _, r in counts.iterrows():
        out.loc[out["country_code"] == r["country_code"], UNITS[r["modality"]]] = r["units"]
    return out


def global_fleet_analysis(output_dir, year=YEAR, n_iter=N_ITER, seed=SEED, record=None):
    record = record or (lambda *a, **k: None)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    d, world = load_inputs(year)
    co2 = pd.read_csv(GLOBAL_CO2).set_index("year")["fossil_co2_mt"]
    global_co2 = float(co2.loc[year])
    meas = load_measurements()
    kwh = pooled_totals(meas)
    have = d[d["has_counts"] & d["population"].notna()].copy()
    c = footprint(have, kwh)

    # Interval: uncertainty in electricity per scanner-year (resampling studies
    # and scanners within studies). Scanner counts are taken as given.
    rng = np.random.default_rng(seed)
    boot = bootstrap_totals(meas, rng, n_iter)
    ct_kwh_grid = (have["ct_units"] * have["grid_gco2"]).sum()
    mri_kwh_grid = (have["mri_units"] * have["grid_gco2"]).sum()
    draws_mt = (boot["CT"] * ct_kwh_grid + boot["MRI"] * mri_kwh_grid) / 1e12
    draws_twh = (boot["CT"] * have["ct_units"].sum()
                 + boot["MRI"] * have["mri_units"].sum()) / 1e9

    summary = totals(c, global_co2)
    summary.update({
        "footprint_mt_lower_95": float(np.percentile(draws_mt, 2.5)),
        "footprint_mt_upper_95": float(np.percentile(draws_mt, 97.5)),
        "electricity_twh_lower_95": float(np.percentile(draws_twh, 2.5)),
        "electricity_twh_upper_95": float(np.percentile(draws_twh, 97.5)),
        "kwh_per_ct_scanner_year": kwh["CT"], "kwh_per_mri_scanner_year": kwh["MRI"],
        "world_population_billion": world["world_population"] / 1e9,
        "population_coverage_pct": c["population"].sum() / world["world_population"] * 100,
        "global_fossil_co2_mt": global_co2,
        "countries_without_counts": int((~d["has_counts"]).sum()),
        "countries_grid_imputed": int(c["grid_imputed"].sum()),
        "top4_share_pct": c["footprint_tonnes"].nlargest(4).sum()
                          / c["footprint_tonnes"].sum() * 100})
    inc = by_income(c)
    hic = inc.set_index("income_group")["footprint_kg_per_1000"]
    summary["hic_to_lic_ratio_per_1000"] = float(hic["HIC"] / hic["LIC"])
    # Scenario with lower grid carbon intensity: mean grid intensity of the lowest quartile of countries.
    g_q1 = float(have.loc[have["grid_gco2"] <= have["grid_gco2"].quantile(0.25),
                          "grid_gco2"].mean())
    summary["grid_q1_gco2"] = g_q1
    summary["grid_q1_reduction_pct"] = float(
        (1 - c["electricity_kwh"].sum() * g_q1 / 1e12 / summary["footprint_mt"]) * 100)
    summary["grid_fleet_weighted_gco2"] = float(
        summary["footprint_mt"] * 1e12 / c["electricity_kwh"].sum())
    draws_q1 = (1 - draws_twh * g_q1 / 1e3 / draws_mt) * 100
    summary["grid_q1_reduction_pct_lower_95"] = float(np.percentile(draws_q1, 2.5))
    summary["grid_q1_reduction_pct_upper_95"] = float(np.percentile(draws_q1, 97.5))
    base = footprint(have, base_load_totals())["footprint_tonnes"].sum() / 1e6
    summary["mri_base_load_mt"] = float(base)
    summary["mri_base_load_share_pct"] = float(base / summary["footprint_mt"] * 100)
    summary["mri_share_pct"] = float(
        (have["mri_units"] * kwh["MRI"] * have["grid_gco2"]).sum() / 1e12
        / summary["footprint_mt"] * 100)

    # Sensitivity analyses.
    alt = pd.read_csv(NATIONAL_COUNTS)
    oecd = pd.read_csv(OECD_FLEET)
    oecd_counts = pd.concat([
        oecd[["country_code"]].assign(modality=m, units=oecd[f"{m.lower()}_scanners"])
        for m in MODALITIES])
    oecd_total = oecd_counts[oecd_counts["country_code"].isin(
        oecd.loc[oecd["scanner_scope"] == "Total", "country_code"])]
    pop19 = pd.read_csv(POPULATION)
    variants = {
        "Primary (IMAGINE counts, pooled median electricity per scanner)": (have, kwh),
        "MRI base load only (9.3 kW for 8760 hours)": (have, base_load_totals()),
        "China: densities from a 2023 company report": (
            _replace_counts(have, alt[alt["country_code"] == "CHN"]), kwh),
        "India: CT count from the regulator (2023)": (
            _replace_counts(have, alt[alt["country_code"] == "IND"]), kwh),
        "China and India replaced together": (_replace_counts(have, alt), kwh),
        "OECD counts where the OECD series covers all providers": (
            _replace_counts(have, oecd_total), kwh),
        "World mean grid intensity in every country": (
            have.assign(grid_gco2=world["world_grid"]), kwh),
    }
    sens = []
    for label, (frame, k) in variants.items():
        row = {"analysis": label}
        row.update(totals(footprint(frame, k), global_co2))
        sens.append(row)
    # Countries without counts: assign the density of their income group.
    miss = d[~d["has_counts"] & d["population"].notna() & d["income_group"].notna()].copy()
    dens = inc.set_index("income_group")
    for m in MODALITIES:
        miss[UNITS[m]] = (miss["income_group"].map(dens[f"{m.lower()}_per_million"])
                          * miss["population"] / 1e6)
    row = {"analysis": "Countries without counts given their income-group density"}
    row.update(totals(footprint(pd.concat([have, miss]), kwh), global_co2))
    sens.append(row)
    sens = pd.DataFrame(sens)

    access = access_expansion(c, kwh)
    # Intervals for the scenario with higher scanner density and for the
    # replaced scanner numbers, from the same draws of electricity per scanner.
    lo_hi = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
    t = access.set_index("target").loc["HIC lower quartile"]
    gap = {m: np.maximum(t[f"{m.lower()}_per_million_target"] - c[f"{m.lower()}_per_million"],
                         0.0) * c["population"] / 1e6 for m in MODALITIES}
    add_kwh = sum(boot[m] * gap[m].sum() for m in MODALITIES)
    intervals = {
        "access_added_twh": lo_hi(add_kwh / 1e9),
        "access_added_mt_current_grid": lo_hi(
            sum(boot[m] * (gap[m] * c["grid_gco2"]).sum() for m in MODALITIES) / 1e12),
        "access_added_mt_low_carbon_grid": lo_hi(add_kwh * LOW_CARBON_GRID / 1e12),
    }
    both = _replace_counts(have, alt)
    intervals["china_india_replaced_mt"] = lo_hi(
        sum(boot[m] * (both[UNITS[m]] * both["grid_gco2"]).sum() for m in MODALITIES) / 1e12)
    for name, (lo, hi) in intervals.items():
        summary[f"{name}_lower_95"], summary[f"{name}_upper_95"] = lo, hi
    comparison = compare_with_oecd(c)

    cols = ["country_code", "country", "region", "income_group", "population",
            "ct_units", "mri_units", "ct_per_million", "mri_per_million", "grid_gco2",
            "grid_imputed", "electricity_kwh", "footprint_tonnes", "footprint_kg_per_1000"]
    c.sort_values("footprint_tonnes", ascending=False)[cols].to_csv(
        output_dir / "global_fleet_country.csv", index=False)
    pd.DataFrame([summary]).T.rename(columns={0: "value"}).rename_axis("quantity") \
        .to_csv(output_dir / "global_fleet_summary.csv")
    inc.to_csv(output_dir / "global_fleet_income_groups.csv", index=False)
    sens.to_csv(output_dir / "global_fleet_sensitivity.csv", index=False)
    access.to_csv(output_dir / "global_fleet_access_expansion.csv", index=False)
    comparison.to_csv(output_dir / "global_fleet_imagine_vs_oecd.csv", index=False)
    def rec(name, value, digits, unit, lo=None, hi=None):
        text = f"{value:.{digits}f}"
        record(name, value, lo, hi, unit=unit, formatted=text,
               patterns=[text.replace(".", "·")], source="global_fleet_analysis")

    g = inc.set_index("income_group")
    a = access.set_index("target")
    s2 = sens.set_index("analysis")
    rec("global_footprint_mt", summary["footprint_mt"], 2, "Mt CO2",
        summary["footprint_mt_lower_95"], summary["footprint_mt_upper_95"])
    rec("global_electricity_twh", summary["electricity_twh"], 2, "TWh",
        summary["electricity_twh_lower_95"], summary["electricity_twh_upper_95"])
    rec("global_population_coverage_pct", summary["population_coverage_pct"], 1, "%")
    rec("global_mri_base_load_mt", summary["mri_base_load_mt"], 2, "Mt CO2")
    rec("global_mri_base_load_share_pct", summary["mri_base_load_share_pct"], 1, "%")
    rec("global_top4_share_pct", summary["top4_share_pct"], 1, "%")
    rec("global_grid_q1_reduction_pct", summary["grid_q1_reduction_pct"], 1, "%",
        summary["grid_q1_reduction_pct_lower_95"], summary["grid_q1_reduction_pct_upper_95"])
    rec("global_hic_population_share_pct", g.loc["HIC", "share_of_population_pct"], 1, "%")
    rec("global_hic_footprint_share_pct", g.loc["HIC", "share_of_footprint_pct"], 1, "%")
    rec("global_hic_kg_per_1000", g.loc["HIC", "footprint_kg_per_1000"], 0,
        "kg CO2 per 1000 population")
    rec("global_lic_kg_per_1000", g.loc["LIC", "footprint_kg_per_1000"], 0,
        "kg CO2 per 1000 population")
    rec("global_access_lower_quartile_mt", a.loc["HIC lower quartile", "added_mt_current_grid"],
        2, "Mt CO2", *intervals["access_added_mt_current_grid"])
    rec("global_access_lower_quartile_low_carbon_mt",
        a.loc["HIC lower quartile", "added_mt_low_carbon_grid"], 2, "Mt CO2",
        *intervals["access_added_mt_low_carbon_grid"])
    rec("global_access_lower_quartile_twh", a.loc["HIC lower quartile", "added_electricity_twh"],
        2, "TWh", *intervals["access_added_twh"])
    rec("global_china_india_replaced_mt",
        s2.loc["China and India replaced together", "footprint_mt"], 2, "Mt CO2",
        *intervals["china_india_replaced_mt"])

    return {"country": c, "summary": summary, "income": inc, "sensitivity": sens,
            "access": access, "comparison": comparison}
