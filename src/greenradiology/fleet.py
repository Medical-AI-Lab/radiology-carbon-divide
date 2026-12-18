"""Scanner fleet analysis of CT and MRI operational carbon (primary analysis).

Scanner electricity is separated into a component that depends on the number
of installed scanners and a component that depends on the number of
examinations (per modality, country, and year; per 1000 population):

    electricity = S * E_fixed + A * e_var        footprint = electricity * G / 1000

    S        scanners per 1000 population (OECD units per million / 1000)
    A        examinations per 1000 population
    G        grid carbon intensity (g CO2 per kWh)
    E_fixed  kWh per scanner-year that does not depend on examination numbers
    e_var    kWh per additional examination

National totals multiply the footprint per 1000 population by the population
in thousands. Scanner densities are taken in the provider scope of each
country's examination series (hospital examinations with scanners in
hospitals) and completed under the rules of the examination panel.

Calibration. Total electricity per scanner-year is the median of published
metering studies (data/external/scanner_energy_measurements.csv; scanner
mains electricity in all operating states, dedicated cooling excluded) and is
assumed to apply at the median utilisation of the included countries.
Variable electricity per examination comes from Heye et al. (Radiology 2020;
295: 593-605): for CT, 23,797 kWh during patient room time over 23,712
examinations; for MRI, 19.9 kWh per examination during patient room time
multiplied by one minus a fixed share of 0.65. The remainder of the pooled
total is fixed.

Lower bound from measured base load. The primary calibration depends on the
assumed variable electricity per examination. A second calibration avoids that
assumption: only the measured power of an MRI scanner in its lowest power
state, running for 8760 hours, is assigned to the scanner, and all other CT
and MRI electricity is treated as proportional to examinations. Because an
installed superconducting MRI scanner draws this power whether or not it is
used, the result is a lower bound on the share of the footprint that depends
on scanner numbers.

Change over time. An additive LMDI-I decomposition divides the 2012-2021
change in each national footprint into scanner numbers, examination
numbers, and grid carbon intensity.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from greenradiology.oecd_devices import complete_density

ROOT = Path(__file__).resolve().parents[2]
MEASUREMENTS = ROOT / "data" / "external" / "scanner_energy_measurements.csv"
TRADE = ROOT / "data" / "external" / "owid_electricity_trade.csv"

MODALITIES = ("CT", "MRI")
ACT_COL = {"CT": "ct_exams_per_1000", "MRI": "mri_exams_per_1000"}
KWH_PRIMARY = {"CT": 3.3, "MRI": 19.9}
MRI_FIXED_SHARE = 0.65                       # as in the utilisation-adjusted analysis
HEYE_VAR = {"CT": 23_797 / 23_712, "MRI": (1 - MRI_FIXED_SHARE) * KWH_PRIMARY["MRI"]}
# Heye et al.: single-institution fixed electricity per scanner-year.
HEYE_FIXED = {"CT": (78_679 - 23_797) / 3,
              "MRI": 134_037 - HEYE_VAR["MRI"] * 4_140.5}
CT_NET_SCAN_VAR = 10_741 / 23_712            # Heye: net scan energy only
MRI_OFF_KWH = (35_478 + 45_238 + 39_288 + 46_704) / 4   # Heye table 4, system off
HOURS_PER_YEAR = 8760
# Measured MRI power in the lowest power state (kW).
# COCIR, Self-regulatory initiative for medical imaging equipment, status
# report 2018: average off-mode power of the MRI models measured by member
# manufacturers.
MRI_BASE_LOAD_KW = 9.3
# Cauz and Rossier 2020: lower of two metered 3 T systems of the latest generation.
MRI_BASE_LOAD_LOW_KW = 6.3
# Heye table 4: system-off kWh and system-off minutes for the four MRI records.
HEYE_MRI_OFF = ((35_478, 255_629), (45_238, 284_256), (39_288, 268_704), (46_704, 272_462))
# Marks 2025: CT power in the off state.
CT_BASE_LOAD_KW = 1.1
# Japan, Static Survey of Medical Institutions 2020 (hospitals + clinics): MRI
# units of 3.0 T or more, 1.5 T to under 3.0 T, and under 1.5 T. Units under
# 1.5 T include permanent-magnet systems without continuous helium cooling.
JPN_MRI_UNITS = {"3.0T+": 1036 + 167, "1.5T to <3.0T": 3289 + 1060, "<1.5T": 547 + 1141}
JPN_LOW_FIELD_SHARE = JPN_MRI_UNITS["<1.5T"] / sum(JPN_MRI_UNITS.values())
# Raab et al. 2026 (preprint): seven MRI scanners metered continuously, kWh per
# scanner-day in total and outside image acquisition. Not in the calibration
# pool; used as an external comparison.
RAAB_MRI_KWH_PER_DAY = 343.4
RAAB_MRI_NON_ACQUISITION_KWH_PER_DAY = 189.3
VAR_SCALE = (0.7, 1.3)                       # assumed range for variable electricity
EXAM_CUT = 0.20
START, END = 2012, 2021
N_ITER = 4000
SEED = 20261206
# Examination series with an OECD series break flag (observation status B)
# after 2012 in the provider scope used here. OECD diagnostic exams dataflow
# (DSD_HEALTH_PROC@DF_DIAG_EXAM v1.2), read on 6 December 2026.
EXAM_SERIES_BREAKS = {"AUT": (2015,), "BEL": (2013, 2014), "CHL": (2013,),
                      "DNK": (2014, 2015, 2016, 2019, 2020), "FIN": (2018, 2019),
                      "FRA": (2013, 2015), "ISR": (2018,)}
# European panel countries: net electricity imports are assigned the European
# Union generation intensity in a sensitivity analysis.
EUROPE = {"AUT", "BEL", "CHE", "CZE", "DEU", "DNK", "ESP", "FIN", "FRA", "GBR", "GRC",
          "HUN", "ITA", "LTU", "LUX", "LVA", "NLD", "NOR", "PRT", "SVK", "SVN"}


def load_measurements(path=MEASUREMENTS):
    return pd.read_csv(path)


def pooled_totals(meas):
    return {m: float(meas.loc[meas["modality"] == m, "kwh_per_scanner_year"].median())
            for m in MODALITIES}


def bootstrap_totals(meas, rng, n):
    """Median across scanners after resampling studies, then scanners within study."""
    out = {}
    for m in MODALITIES:
        groups = [g["kwh_per_scanner_year"].to_numpy()
                  for _, g in meas[meas["modality"] == m].groupby("study")]
        out[m] = np.array([
            np.median(np.concatenate([
                rng.choice(groups[j], len(groups[j]))
                for j in rng.integers(0, len(groups), len(groups))]))
            for _ in range(n)])
    return out


def utilisation(d, m):
    return d[ACT_COL[m]] * 1000.0 / d[m]


def calibrate(total, u_ref, var=None):
    var = var or HEYE_VAR
    return {m: {"fixed": max(total[m] - var[m] * u_ref[m], 0.0), "var": var[m]}
            for m in MODALITIES}


def calibrate_base_load(total, u_ref, mri_kw, ct_kw=0.0):
    """Fixed electricity is the lowest-state power for a full year; the rest is variable."""
    kw = {"CT": ct_kw, "MRI": mri_kw}
    par = {}
    for m in MODALITIES:
        fixed = min(kw[m] * HOURS_PER_YEAR, total[m])
        par[m] = {"fixed": fixed, "var": (total[m] - fixed) / u_ref[m]}
    return par


def components(d, par):
    """Footprint (kg CO2 per 1000 population) by modality and fixed or variable part.

    An optional column mri_base_load_share gives the share of a country's MRI
    scanners that carry fixed electricity (1 when absent).
    """
    out = pd.DataFrame(index=d.index)
    for m in MODALITIES:
        out[f"{m}_fixed"] = d[m] / 1000.0 * par[m]["fixed"] * d["grid_gco2"] / 1000.0
        if m == "MRI" and "mri_base_load_share" in d.columns:
            out[f"{m}_fixed"] *= d["mri_base_load_share"].fillna(1.0)
        out[f"{m}_var"] = d[ACT_COL[m]] * par[m]["var"] * d["grid_gco2"] / 1000.0
    return out


def scenarios(d, par):
    """Country-level footprints and percentage reductions under each scenario."""
    base = components(d, par)
    total = base.sum(axis=1)
    fixed = base[["CT_fixed", "MRI_fixed"]].sum(axis=1)
    res = pd.DataFrame({"total": total, "fixed_share": fixed / total * 100})
    g_q1 = d.loc[d["grid_gco2"] <= d["grid_gco2"].quantile(0.25), "grid_gco2"].mean()
    res["grid_q1_total"] = total * g_q1 / d["grid_gco2"]
    # Fewer examinations with the fleet unchanged: only variable electricity responds.
    res["exam_cut"] = (1 - fixed / total) * EXAM_CUT * 100
    # Fewer scanners at unchanged examinations: utilisation raised to the upper
    # quartile where it is lower.
    cf = base.copy()
    for m in MODALITIES:
        u = utilisation(d, m)
        cf[f"{m}_fixed"] = base[f"{m}_fixed"] * np.minimum(u / u.quantile(0.75), 1.0)
    res["utilisation_p75"] = (1 - cf.sum(axis=1) / total) * 100
    return res


def fewer_scanners(d):
    """Scanner numbers removed in the scenario with fewer scanners, by modality."""
    rows = []
    for m in MODALITIES:
        u = utilisation(d, m)
        n = d[m] * d["population"] / 1e6
        removed = n * (1 - np.minimum(u / u.quantile(0.75), 1.0))
        rows.append({"modality": m, "scanners": n.sum(), "scanners_removed": removed.sum(),
                     "countries_below_upper_quartile": int((u < u.quantile(0.75)).sum())})
    out = pd.DataFrame(rows)
    both = {"modality": "CT and MRI", "scanners": out["scanners"].sum(),
            "scanners_removed": out["scanners_removed"].sum(),
            "countries_below_upper_quartile": np.nan}
    out = pd.concat([out, pd.DataFrame([both])], ignore_index=True)
    out["removed_pct"] = out["scanners_removed"] / out["scanners"] * 100
    return out


def _weight(d):
    """Population in thousands when present, otherwise equal country weights."""
    return d["weight"] if "weight" in d.columns else pd.Series(1.0, index=d.index)


def aggregate(d, par):
    """Aggregate quantities across the countries in d.

    With a weight column (population in thousands) the totals are national
    sums in kg CO2 and kWh. Without it, countries have equal weight. The
    variance decomposition always compares footprints per 1000 population.
    """
    c = components(d, par)
    sc = scenarios(d, par)
    w = _weight(d)
    wt = sc["total"] * w
    t = wt.sum()
    energy = sc["total"] / d["grid_gco2"] * 1000.0
    le, lg = np.log(energy), np.log(d["grid_gco2"])
    v = np.log(sc["total"]).var()
    return {
        "index_kg": t,
        "electricity_kwh": (energy * w).sum(),
        "fixed_share_pct": (c[["CT_fixed", "MRI_fixed"]].sum(axis=1) * w).sum() / t * 100,
        "mri_share_pct": (c[["MRI_fixed", "MRI_var"]].sum(axis=1) * w).sum() / t * 100,
        "exam_cut_pct": (sc["exam_cut"] * wt).sum() / t,
        "utilisation_p75_pct": (sc["utilisation_p75"] * wt).sum() / t,
        "grid_q1_pct": (1 - (sc["grid_q1_total"] * w).sum() / t) * 100,
        "variance_grid_pct": lg.var() / v * 100,
        "variance_demand_pct": le.var() / v * 100,
        "variance_covariance_pct": 2 * np.cov(le, lg)[0, 1] / v * 100,
    }


def _logmean(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (a - b) / np.log(a / b)
    return np.where(np.isclose(a, b), a, out)


def lmdi(p0, p1, par):
    """Additive LMDI-I: scanner numbers, examination numbers, grid.

    p0 and p1 hold the same countries in the same order. With a weight column
    the footprints are national totals and both counts include population
    change. Without it, the quantities are per 1000 population. Only fixed
    electricity is attributed to scanner numbers.
    """
    w0, w1 = _weight(p0).to_numpy(), _weight(p1).to_numpy()
    c0, c1 = components(p0, par), components(p1, par)
    ln_g = np.log(p1["grid_gco2"].to_numpy() / p0["grid_gco2"].to_numpy())
    num = np.zeros(len(p0))
    use = np.zeros(len(p0))
    grd = np.zeros(len(p0))
    for m in MODALITIES:
        ln_n = np.log(p1[m].to_numpy() * w1 / (p0[m].to_numpy() * w0))
        col = ACT_COL[m]
        ln_a = np.log(p1[col].to_numpy() * w1 / (p0[col].to_numpy() * w0))
        wf = _logmean(c1[f"{m}_fixed"].to_numpy() * w1, c0[f"{m}_fixed"].to_numpy() * w0)
        wv = _logmean(c1[f"{m}_var"].to_numpy() * w1, c0[f"{m}_var"].to_numpy() * w0)
        num += wf * ln_n
        use += wv * ln_a
        grd += (wf + wv) * ln_g
    t0 = c0.sum(axis=1).to_numpy() * w0
    t1 = c1.sum(axis=1).to_numpy() * w1
    return pd.DataFrame({
        "footprint_2012": t0, "footprint_2021": t1, "change": t1 - t0,
        "scanner_numbers": num, "examination_numbers": use, "grid": grd,
        "residual": (t1 - t0) - (num + use + grd)}, index=p0.index)


def lmdi_pct(x):
    """Aggregate change and contributions as percentages of the 2012 total."""
    s = x[["footprint_2012", "change", "scanner_numbers",
           "examination_numbers", "grid"]].sum()
    return {"lmdi_countries": len(x),
            "lmdi_index_2012_kg": s["footprint_2012"],
            "lmdi_net_pct": s["change"] / s["footprint_2012"] * 100,
            "lmdi_scanner_numbers_pct": s["scanner_numbers"] / s["footprint_2012"] * 100,
            "lmdi_examination_numbers_pct":
                s["examination_numbers"] / s["footprint_2012"] * 100,
            # Form the paired contrast before taking uncertainty quantiles.
            "lmdi_scanner_minus_examination_pp":
                (s["scanner_numbers"] - s["examination_numbers"]) / s["footprint_2012"] * 100,
            "lmdi_grid_pct": s["grid"] / s["footprint_2012"] * 100}


def build_fleet_panel(panel, scoped, pop):
    """Country-year panel with scanner densities in the examination scope."""
    scope = panel.groupby("country_code")["provider_scope"].first().to_dict()
    years = sorted(panel["year"].unique())
    dens = complete_density(scoped, scope, years)
    wide = dens.pivot_table(index=["country_code", "year"], columns="modality",
                            values="units_per_million").reset_index()
    status = dens.pivot_table(index=["country_code", "year"], columns="modality",
                              values="data_status", aggfunc="first")
    status.columns = [f"{m}_scanner_status" for m in status.columns]
    meta = dens.groupby("country_code").agg(
        scanner_scope=("scanner_scope", "first"),
        scanner_series_break=("series_break", lambda s: ";".join(sorted({b for b in s if b}))))
    df = (panel.merge(wide, on=["country_code", "year"], how="left")
               .merge(status.reset_index(), on=["country_code", "year"], how="left")
               .merge(meta.reset_index(), on="country_code", how="left")
               .merge(pop[["country_code", "year", "population"]],
                      on=["country_code", "year"], how="left"))
    df["weight"] = df["population"] / 1000.0
    return df


def import_adjusted_grid(df, trade=TRADE):
    """Grid carbon intensity with net imports at the European Union intensity.

    For European countries that were net importers in a year, net imports are
    assigned the generation intensity of the European Union and domestic
    generation keeps the country's own intensity. Other country-years are
    unchanged.
    """
    t = pd.read_csv(trade)
    eu = t[t["country_code"] == "EU27"].set_index("year")["generation_gco2_per_kwh"]
    t = t[t["country_code"] != "EU27"].set_index(["country_code", "year"])
    out = df["grid_gco2"].copy()
    for i, row in df.iterrows():
        key = (row["country_code"], row["year"])
        if row["country_code"] not in EUROPE or key not in t.index:
            continue
        gen, imp = t.loc[key, "generation_twh"], t.loc[key, "net_imports_twh"]
        if imp > 0:
            out.loc[i] = (gen * row["grid_gco2"] + imp * eu[row["year"]]) / (gen + imp)
    return out


def _interval(point, draws):
    draws = pd.DataFrame(draws)
    out = pd.DataFrame({"estimate": pd.Series(point), "lower_95": draws.quantile(0.025),
                        "upper_95": draws.quantile(0.975)})
    out.index.name = "quantity"
    return out


def scanner_fleet_analysis(panel, scoped, pop, output_dir, record=None,
                           n_iter=N_ITER, seed=SEED):
    """Run the scanner fleet analysis and write its tables to output_dir."""
    if scoped is None or pop is None or not len(scoped):
        return None
    output_dir = Path(output_dir)
    record = record or (lambda *a, **k: None)
    rng = np.random.default_rng(seed)
    meas = load_measurements()

    print("\n" + "=" * 70)
    print("SCANNER FLEET ANALYSIS (primary)")
    print("=" * 70)

    df = build_fleet_panel(panel, scoped, pop)
    ok = df.dropna(subset=list(MODALITIES) + ["weight"])
    d = ok[ok["year"] == END].set_index("country_code")
    p0_all = ok[ok["year"] == START].set_index("country_code")
    both = [c for c in d.index if c in p0_all.index]
    names = (d["country_name"] if "country_name" in d.columns
             else pd.Series(d.index, index=d.index)).replace({"Turkey": "Türkiye"})
    ok.drop(columns=["weight"]).to_csv(output_dir / "fleet_panel.csv", index=False)

    total = pooled_totals(meas)
    u_ref = {m: float(utilisation(d, m).median()) for m in MODALITIES}
    par = calibrate(total, u_ref)
    bound_par = calibrate_base_load(total, u_ref, MRI_BASE_LOAD_KW)

    cal = pd.DataFrame([{
        "modality": m,
        "scanners_measured": int((meas["modality"] == m).sum()),
        "sources": int(meas.loc[meas["modality"] == m, "study"].nunique()),
        "median_kwh_per_scanner_year": total[m],
        "q1_kwh_per_scanner_year":
            meas.loc[meas["modality"] == m, "kwh_per_scanner_year"].quantile(0.25),
        "q3_kwh_per_scanner_year":
            meas.loc[meas["modality"] == m, "kwh_per_scanner_year"].quantile(0.75),
        "reference_utilisation": u_ref[m],
        "p75_utilisation": float(utilisation(d, m).quantile(0.75)),
        "fixed_kwh_per_scanner_year": par[m]["fixed"],
        "variable_kwh_per_examination": par[m]["var"],
        "implied_kwh_per_examination_at_reference": total[m] / u_ref[m],
        "base_load_fixed_kwh_per_scanner_year": bound_par[m]["fixed"],
        "base_load_variable_kwh_per_examination": bound_par[m]["var"],
    } for m in MODALITIES])
    cal.to_csv(output_dir / "fleet_calibration.csv", index=False)

    def full(frame, parameters, start=None):
        """2021 aggregate plus the 2012-2021 decomposition for the same countries."""
        start = p0_all if start is None else start
        out = aggregate(frame, parameters)
        end = frame[frame.index.isin(start.index)]
        out.update(lmdi_pct(lmdi(start.loc[end.index], end, parameters)))
        return out

    # ---- country table
    sc = scenarios(d, par)
    comp = components(d, par)
    sc_bound = scenarios(d, bound_par)
    tab = pd.DataFrame({
        "country": names,
        "examination_scope": d["provider_scope"],
        "scanner_scope": d["scanner_scope"],
        "population": d["population"],
        "ct_per_million": d["CT"], "mri_per_million": d["MRI"],
        "ct_scanners": d["CT"] * d["population"] / 1e6,
        "mri_scanners": d["MRI"] * d["population"] / 1e6,
        "ct_exams_per_scanner": utilisation(d, "CT"),
        "mri_exams_per_scanner": utilisation(d, "MRI"),
        "grid_gco2": d["grid_gco2"],
        "electricity_kwh_per_1000": sc["total"] / d["grid_gco2"] * 1000.0,
        "footprint_kg_per_1000": sc["total"],
        "footprint_fixed_kg_per_1000": comp[["CT_fixed", "MRI_fixed"]].sum(axis=1),
        "footprint_variable_kg_per_1000": comp[["CT_var", "MRI_var"]].sum(axis=1),
        "footprint_tonnes": sc["total"] * d["weight"] / 1000.0,
        "fixed_share_pct": sc["fixed_share"],
        "exam_cut_pct": sc["exam_cut"],
        "utilisation_p75_pct": sc["utilisation_p75"],
        "base_load_fixed_share_pct": sc_bound["fixed_share"],
        "base_load_exam_cut_pct": sc_bound["exam_cut"],
        "base_load_utilisation_p75_pct": sc_bound["utilisation_p75"],
        "in_decomposition": d.index.isin(both),
    }).sort_values("footprint_kg_per_1000", ascending=False)
    tab.to_csv(output_dir / "fleet_country_2021.csv")
    fewer = fewer_scanners(d)
    fewer.to_csv(output_dir / "fleet_fewer_scanners_2021.csv", index=False)

    # ---- descriptive quantities
    energy = tab["electricity_kwh_per_1000"]
    q = pd.qcut(d["grid_gco2"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    quart = pd.DataFrame({
        "countries": q.value_counts().sort_index(),
        "grid_mean": d["grid_gco2"].groupby(q, observed=True).mean(),
        "grid_min": d["grid_gco2"].groupby(q, observed=True).min(),
        "grid_max": d["grid_gco2"].groupby(q, observed=True).max(),
        "ct_per_million_mean": d["CT"].groupby(q, observed=True).mean(),
        "mri_per_million_mean": d["MRI"].groupby(q, observed=True).mean(),
        "ct_exams_per_1000_mean": d[ACT_COL["CT"]].groupby(q, observed=True).mean(),
        "mri_exams_per_1000_mean": d[ACT_COL["MRI"]].groupby(q, observed=True).mean(),
        "electricity_kwh_per_1000_mean": energy.reindex(d.index).groupby(q, observed=True).mean(),
        "footprint_kg_per_1000_mean": sc["total"].groupby(q, observed=True).mean(),
    })
    quart.index.name = "grid_quartile"
    quart.to_csv(output_dir / "fleet_quartiles_2021.csv")
    e = energy.reindex(d.index)
    p0, p1 = p0_all.loc[both], d.loc[both]

    def growth(col, weighted=True):
        a = (p1[col] * (p1["weight"] if weighted else 1)).sum()
        b = (p0[col] * (p0["weight"] if weighted else 1)).sum()
        return (a / b - 1) * 100

    desc = pd.Series({
        "countries_2021": len(d),
        "countries_2012_2021": len(both),
        "population_2021_million": d["population"].sum() / 1e6,
        "ct_scanners_2021": tab["ct_scanners"].sum(),
        "mri_scanners_2021": tab["mri_scanners"].sum(),
        "ct_per_million_median": d["CT"].median(),
        "ct_per_million_min": d["CT"].min(), "ct_per_million_max": d["CT"].max(),
        "mri_per_million_median": d["MRI"].median(),
        "mri_per_million_min": d["MRI"].min(), "mri_per_million_max": d["MRI"].max(),
        "ct_exams_per_scanner_median": u_ref["CT"],
        "ct_exams_per_scanner_min": utilisation(d, "CT").min(),
        "ct_exams_per_scanner_max": utilisation(d, "CT").max(),
        "mri_exams_per_scanner_median": u_ref["MRI"],
        "mri_exams_per_scanner_min": utilisation(d, "MRI").min(),
        "mri_exams_per_scanner_max": utilisation(d, "MRI").max(),
        "grid_median": d["grid_gco2"].median(),
        "grid_min": d["grid_gco2"].min(), "grid_max": d["grid_gco2"].max(),
        "footprint_kg_per_1000_median": sc["total"].median(),
        "footprint_kg_per_1000_q1": sc["total"].quantile(0.25),
        "footprint_kg_per_1000_q3": sc["total"].quantile(0.75),
        "footprint_kg_per_1000_min": sc["total"].min(),
        "footprint_kg_per_1000_max": sc["total"].max(),
        "footprint_kg_per_1000_population_weighted":
            (sc["total"] * d["weight"]).sum() / d["weight"].sum(),
        "footprint_q4_q1_ratio":
            quart.loc["Q4", "footprint_kg_per_1000_mean"] / quart.loc["Q1", "footprint_kg_per_1000_mean"],
        "electricity_q4_q1_ratio":
            quart.loc["Q4", "electricity_kwh_per_1000_mean"] / quart.loc["Q1", "electricity_kwh_per_1000_mean"],
        "spearman_electricity_mri_density": e.corr(d["MRI"], method="spearman"),
        "spearman_electricity_ct_density": e.corr(d["CT"], method="spearman"),
        "spearman_electricity_mri_exams": e.corr(d[ACT_COL["MRI"]], method="spearman"),
        "spearman_electricity_ct_exams": e.corr(d[ACT_COL["CT"]], method="spearman"),
        "spearman_electricity_grid": e.corr(d["grid_gco2"], method="spearman"),
        "ct_scanner_numbers_change_pct": growth("CT"),
        "mri_scanner_numbers_change_pct": growth("MRI"),
        "ct_examinations_change_pct": growth(ACT_COL["CT"]),
        "mri_examinations_change_pct": growth(ACT_COL["MRI"]),
        "population_change_pct": (p1["weight"].sum() / p0["weight"].sum() - 1) * 100,
        "ct_scanner_numbers_rose_countries":
            int((p1["CT"] * p1["weight"] > p0["CT"] * p0["weight"]).sum()),
        "mri_scanner_numbers_rose_countries":
            int((p1["MRI"] * p1["weight"] > p0["MRI"] * p0["weight"]).sum()),
        "ct_utilisation_rose_countries":
            int((utilisation(p1, "CT") > utilisation(p0, "CT")).sum()),
        "mri_utilisation_rose_countries":
            int((utilisation(p1, "MRI") > utilisation(p0, "MRI")).sum()),
        "grid_fell_countries": int((p1["grid_gco2"] < p0["grid_gco2"]).sum()),
        "raab_mri_kwh_per_scanner_year": RAAB_MRI_KWH_PER_DAY * 365,
        "raab_vs_pooled_mri_median_pct":
            (RAAB_MRI_KWH_PER_DAY * 365 / total["MRI"] - 1) * 100,
        "raab_non_acquisition_share_pct":
            RAAB_MRI_NON_ACQUISITION_KWH_PER_DAY / RAAB_MRI_KWH_PER_DAY * 100,
        "model_mri_fixed_share_at_reference_pct": par["MRI"]["fixed"] / total["MRI"] * 100,
    }, name="value")
    desc.index.name = "quantity"
    desc.to_csv(output_dir / "fleet_descriptive.csv")

    # ---- primary summary and lower bound, with joint uncertainty
    point, bound_point = full(d, par), full(d, bound_par)
    boot = bootstrap_totals(meas, rng, n_iter)
    draws, bound_draws, par_draws, bound_par_draws = [], [], [], []
    for i in range(n_iter):
        dd = d.iloc[rng.integers(0, len(d), len(d))]
        var = {m: HEYE_VAR[m] * rng.uniform(*VAR_SCALE) for m in MODALITIES}
        drawn = {m: boot[m][i] for m in MODALITIES}
        draws.append(full(dd, calibrate(drawn, u_ref, var)))
        bound_draws.append(full(dd, calibrate_base_load(drawn, u_ref, MRI_BASE_LOAD_KW)))
        # National totals: electricity use values only, all countries retained.
        par_draws.append(aggregate(d, calibrate(drawn, u_ref, var)))
        bound_par_draws.append(aggregate(d, calibrate_base_load(drawn, u_ref, MRI_BASE_LOAD_KW)))
    summary = _interval(point, draws)
    bound = _interval(bound_point, bound_draws)
    for frame, pt, dr in ((summary, point, par_draws),
                          (bound, bound_point, bound_par_draws)):
        tot = _interval(pt, dr)
        for key in ("index_kg", "electricity_kwh"):
            frame.loc[key] = tot.loc[key]
    summary.to_csv(output_dir / "fleet_summary_2021.csv")
    bound.to_csv(output_dir / "fleet_base_load_summary_2021.csv")

    def crossing(gap):
        """MRI lowest-state power (kW) at which gap(aggregate) changes sign."""
        lo, hi = 0.0, total["MRI"] / HOURS_PER_YEAR
        for _ in range(60):
            mid = (lo + hi) / 2
            if gap(aggregate(d, calibrate_base_load(total, u_ref, mid))) < 0:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    heye_off_kw = [kwh / (minutes / 60) for kwh, minutes in HEYE_MRI_OFF]
    base_load_inputs = pd.Series({
        "mri_base_load_kwh_per_scanner_year": MRI_BASE_LOAD_KW * HOURS_PER_YEAR,
        "mri_base_load_share_of_pooled_total_pct":
            MRI_BASE_LOAD_KW * HOURS_PER_YEAR / total["MRI"] * 100,
        "mri_variable_kwh_per_examination": bound_par["MRI"]["var"],
        "ct_variable_kwh_per_examination": bound_par["CT"]["var"],
        "heye_mri_off_kw_min": min(heye_off_kw),
        "heye_mri_off_kw_max": max(heye_off_kw),
        "japan_mri_units": sum(JPN_MRI_UNITS.values()),
        "japan_mri_under_1_5t_pct": JPN_LOW_FIELD_SHARE * 100,
        "kw_fewer_scanners_equals_exam_cut":
            crossing(lambda a: a["utilisation_p75_pct"] - a["exam_cut_pct"]),
        "kw_fixed_share_half": crossing(lambda a: a["fixed_share_pct"] - 50.0),
    }, name="value")
    base_load_inputs.index.name = "quantity"
    base_load_inputs.to_csv(output_dir / "fleet_base_load_inputs.csv")

    # ---- sensitivity analyses
    d_jpn = d.assign(mri_base_load_share=1.0)
    if "JPN" in d_jpn.index:
        d_jpn.loc["JPN", "mri_base_load_share"] = 1 - JPN_LOW_FIELD_SHARE
    p0_jpn = p0_all.assign(mri_base_load_share=d_jpn["mri_base_load_share"].reindex(p0_all.index))
    all_provider = d.index[d["provider_scope"] == "Total"]
    no_break = d.index[(d["scanner_series_break"].fillna("") == "")
                       & ~d.index.isin(EXAM_SERIES_BREAKS)]
    d_imp = d.assign(grid_gco2=import_adjusted_grid(d.reset_index()).to_numpy())
    p0_imp = p0_all.assign(grid_gco2=import_adjusted_grid(p0_all.reset_index()).to_numpy())
    sens = {
        "Primary calibration": point,
        "Lower bound: MRI base load only (9.3 kW)": bound_point,
        "Lower bound: MRI base load (9.3 kW) and CT off-state power (1.1 kW)": full(
            d, calibrate_base_load(total, u_ref, MRI_BASE_LOAD_KW, CT_BASE_LOAD_KW)),
        "Lower bound: MRI base load of 6.3 kW": full(
            d, calibrate_base_load(total, u_ref, MRI_BASE_LOAD_LOW_KW)),
        "Lower bound: no base load for Japanese MRI units under 1.5 T":
            full(d_jpn, bound_par, p0_jpn),
        "Heye and colleagues only": full(d, {
            m: {"fixed": HEYE_FIXED[m], "var": HEYE_VAR[m]} for m in MODALITIES}),
        "MRI system-off electricity excluded": full(d, {
            "CT": par["CT"],
            "MRI": {"fixed": par["MRI"]["fixed"] - MRI_OFF_KWH, "var": par["MRI"]["var"]}}),
        "CT variable electricity from net scan energy": full(d, calibrate(
            total, u_ref, {"CT": CT_NET_SCAN_VAR, "MRI": HEYE_VAR["MRI"]})),
        "All-provider examination and scanner series only": full(d.loc[all_provider], par),
        "Scanner and examination series without a break": full(d.loc[no_break], par),
        "Equal country weights": full(d.drop(columns="weight"),
                                      par, p0_all.drop(columns="weight")),
        "Net imports at European Union intensity": full(d_imp, par, p0_imp),
        "All electricity proportional to examinations": full(
            d, calibrate_base_load(total, u_ref, 0.0)),
    }
    sens = pd.DataFrame(sens).T
    sens.index.name = "analysis"
    sens.to_csv(output_dir / "fleet_sensitivity.csv")

    loo = pd.DataFrame({iso: full(d.drop(index=iso), par) for iso in d.index}).T
    loo.index.name = "excluded_country"
    loo.to_csv(output_dir / "fleet_leave_one_out_2021.csv")
    src_rows = {}
    for study in meas["study"].unique():
        sub = meas[meas["study"] != study]
        if all((sub["modality"] == m).any() for m in MODALITIES):
            src_rows[study] = {**{f"median_{m}": v for m, v in pooled_totals(sub).items()},
                               **full(d, calibrate(pooled_totals(sub), u_ref))}
    src_loo = pd.DataFrame(src_rows).T
    src_loo.index.name = "excluded_source"
    src_loo.to_csv(output_dir / "fleet_leave_one_source_out.csv")

    # ---- LMDI 2012-2021 by country
    dec = lmdi(p0, p1, par)
    dec.insert(0, "country", names.reindex(dec.index))
    dec.to_csv(output_dir / "fleet_lmdi_2012_2021.csv")
    dec_bound = lmdi(p0, p1, bound_par)

    print(f"  countries: {len(d)} in 2021; {len(both)} in the 2012-2021 decomposition")
    for m in MODALITIES:
        print(f"  {m}: pooled {total[m]:.0f} kWh per scanner-year at {u_ref[m]:.0f} "
              f"examinations; fixed {par[m]['fixed']:.0f}, variable {par[m]['var']:.2f}")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary.round(2).to_string())
        print("  Lower bound from measured MRI base load:")
        print(bound.round(2).to_string())
        print(sens.round(1).to_string())
        print(desc.round(2).to_string())
        print(base_load_inputs.round(2).to_string())
        print(quart.round(1).to_string())
    print(f"  LMDI max |residual| / change: "
          f"{(dec['residual'].abs() / dec['footprint_2012']).max():.1e}")

    def rec(name, frame, key, digits=1, unit="%", scale=1.0):
        # The manuscript states the direction in words, so the rendering is unsigned.
        est = frame.loc[key, "estimate"] * scale
        record(name, est, frame.loc[key, "lower_95"] * scale,
               frame.loc[key, "upper_95"] * scale, unit=unit,
               formatted=f"{abs(est):.{digits}f}",
               patterns=[f"{abs(est):.{digits}f}".replace(".", "·")],
               source="scanner_fleet_analysis")

    rec("fleet_total_mt", summary, "index_kg", 2, "Mt CO2", 1e-9)
    rec("fleet_electricity_twh", summary, "electricity_kwh", 2, "TWh", 1e-9)
    rec("fleet_fixed_share_pct", summary, "fixed_share_pct")
    rec("fleet_exam_cut_pct", summary, "exam_cut_pct")
    rec("fleet_utilisation_p75_pct", summary, "utilisation_p75_pct")
    rec("fleet_grid_q1_pct", summary, "grid_q1_pct")
    rec("fleet_variance_grid_pct", summary, "variance_grid_pct")
    rec("fleet_lmdi_net_pct", summary, "lmdi_net_pct")
    rec("fleet_lmdi_scanner_numbers_pct", summary, "lmdi_scanner_numbers_pct")
    rec("fleet_lmdi_examination_numbers_pct", summary, "lmdi_examination_numbers_pct")
    rec("fleet_lmdi_grid_pct", summary, "lmdi_grid_pct")
    rec("fleet_base_load_fixed_share_pct", bound, "fixed_share_pct")
    rec("fleet_base_load_exam_cut_pct", bound, "exam_cut_pct")
    rec("fleet_base_load_utilisation_p75_pct", bound, "utilisation_p75_pct")
    rec("fleet_base_load_lmdi_scanner_numbers_pct", bound, "lmdi_scanner_numbers_pct")
    rec("fleet_base_load_lmdi_examination_numbers_pct", bound,
        "lmdi_examination_numbers_pct")

    for _, r in fewer.iterrows():
        tag = r["modality"].lower().replace(" and ", "_")
        pct = f"{r['removed_pct']:.1f}"
        record(f"fleet_fewer_scanners_{tag}_removed_pct", r["removed_pct"], unit="%",
               formatted=pct, patterns=[pct.replace(".", "·")],
               source="scanner_fleet_analysis")
        if tag != "ct_mri":
            record(f"fleet_fewer_scanners_{tag}_removed", r["scanners_removed"],
                   unit="scanners", formatted=f"{r['scanners_removed']:,.0f}",
                   source="scanner_fleet_analysis")

    return {"calibration": cal, "country": tab, "summary": summary, "sensitivity": sens,
            "leave_one_out": loo, "leave_one_source_out": src_loo,
            "base_load_summary": bound, "base_load_inputs": base_load_inputs,
            "descriptive": desc, "quartiles": quart,
            "fewer_scanners": fewer, "lmdi": dec, "lmdi_base_load": dec_bound,
            "u_ref": u_ref, "par": par, "bound_par": bound_par, "data": d,
            "panel": ok}
