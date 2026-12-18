import numpy as np
import pandas as pd

from greenradiology import fleet


def _frame():
    return pd.DataFrame({
        "ct_exams_per_1000": [100.0, 200.0, 150.0, 300.0],
        "mri_exams_per_1000": [50.0, 80.0, 120.0, 60.0],
        "CT": [20.0, 40.0, 15.0, 30.0],
        "MRI": [10.0, 30.0, 12.0, 8.0],
        "grid_gco2": [50.0, 200.0, 400.0, 600.0],
    }, index=["AAA", "BBB", "CCC", "DDD"])


def test_calibration_reproduces_pooled_total_at_reference_utilisation():
    total = {"CT": 26_000.0, "MRI": 120_000.0}
    u_ref = {"CT": 6_000.0, "MRI": 5_000.0}
    par = fleet.calibrate(total, u_ref)
    for m in fleet.MODALITIES:
        assert np.isclose(par[m]["fixed"] + par[m]["var"] * u_ref[m], total[m])


def test_exam_cut_only_reduces_variable_electricity():
    d = _frame()
    par = fleet.calibrate({"CT": 26_000.0, "MRI": 120_000.0},
                          {"CT": 6_000.0, "MRI": 5_000.0})
    sc = fleet.scenarios(d, par)
    cut = d.copy()
    cut[["ct_exams_per_1000", "mri_exams_per_1000"]] *= 1 - fleet.EXAM_CUT
    expected = (1 - fleet.components(cut, par).sum(axis=1) / sc["total"]) * 100
    assert np.allclose(sc["exam_cut"], expected)
    assert (sc["utilisation_p75"] >= 0).all()


def test_lmdi_components_sum_to_change():
    p1 = _frame()
    p0 = p1.copy()
    p0[["ct_exams_per_1000", "mri_exams_per_1000"]] *= 0.7
    p0[["CT", "MRI"]] *= 0.9
    p0["grid_gco2"] *= 1.2
    par = fleet.calibrate({"CT": 26_000.0, "MRI": 120_000.0},
                          {"CT": 6_000.0, "MRI": 5_000.0})
    dec = fleet.lmdi(p0, p1, par)
    assert dec["residual"].abs().max() < 1e-9


def test_variance_shares_sum_to_100():
    d = _frame()
    par = fleet.calibrate({"CT": 26_000.0, "MRI": 120_000.0},
                          {"CT": 6_000.0, "MRI": 5_000.0})
    a = fleet.aggregate(d, par)
    assert np.isclose(a["variance_grid_pct"] + a["variance_demand_pct"]
                      + a["variance_covariance_pct"], 100.0)


def test_base_load_calibration_reproduces_pooled_total_at_reference_utilisation():
    total = {"CT": 26_000.0, "MRI": 120_000.0}
    u_ref = {"CT": 6_000.0, "MRI": 5_000.0}
    par = fleet.calibrate_base_load(total, u_ref, mri_kw=9.3, ct_kw=1.1)
    assert np.isclose(par["MRI"]["fixed"], 9.3 * 8760)
    assert np.isclose(par["CT"]["fixed"], 1.1 * 8760)
    for m in fleet.MODALITIES:
        assert np.isclose(par[m]["fixed"] + par[m]["var"] * u_ref[m], total[m])


def test_no_base_load_makes_the_footprint_proportional_to_examinations():
    d = _frame()
    par = fleet.calibrate_base_load({"CT": 26_000.0, "MRI": 120_000.0},
                                    {"CT": 6_000.0, "MRI": 5_000.0}, mri_kw=0.0)
    a = fleet.aggregate(d, par)
    assert np.isclose(a["fixed_share_pct"], 0.0)
    assert np.isclose(a["exam_cut_pct"], fleet.EXAM_CUT * 100)
    assert np.isclose(a["utilisation_p75_pct"], 0.0)


def test_fixed_share_rises_with_base_load_and_is_capped_at_the_total():
    d = _frame()
    total = {"CT": 26_000.0, "MRI": 120_000.0}
    u_ref = {"CT": 6_000.0, "MRI": 5_000.0}
    shares = [fleet.aggregate(d, fleet.calibrate_base_load(total, u_ref, kw))["fixed_share_pct"]
              for kw in (3.0, 6.0, 9.0)]
    assert shares == sorted(shares)
    assert fleet.calibrate_base_load(total, u_ref, 99.0)["MRI"]["var"] == 0.0


def test_base_load_share_column_removes_fixed_electricity_only():
    d = _frame()
    par = fleet.calibrate_base_load({"CT": 26_000.0, "MRI": 120_000.0},
                                    {"CT": 6_000.0, "MRI": 5_000.0}, mri_kw=9.3)
    full = fleet.components(d, par)
    part = fleet.components(d.assign(mri_base_load_share=[1.0, 0.5, 1.0, 1.0]), par)
    assert np.isclose(part.loc["BBB", "MRI_fixed"], full.loc["BBB", "MRI_fixed"] / 2)
    assert np.allclose(part.drop(columns="MRI_fixed"), full.drop(columns="MRI_fixed"))


def test_weighted_totals_are_population_sums():
    d = _frame().assign(weight=[1000.0, 2000.0, 500.0, 4000.0])
    par = fleet.calibrate({"CT": 26_000.0, "MRI": 120_000.0},
                          {"CT": 6_000.0, "MRI": 5_000.0})
    per_1000 = fleet.components(d, par).sum(axis=1)
    a = fleet.aggregate(d, par)
    assert np.isclose(a["index_kg"], (per_1000 * d["weight"]).sum())
    fixed = fleet.components(d, par)[["CT_fixed", "MRI_fixed"]].sum(axis=1)
    assert np.isclose(a["fixed_share_pct"],
                      (fixed * d["weight"]).sum() / a["index_kg"] * 100)


def test_weighted_lmdi_sums_to_change_and_separates_the_three_factors():
    p1 = _frame().assign(weight=[1000.0, 2000.0, 500.0, 4000.0])
    par = fleet.calibrate({"CT": 26_000.0, "MRI": 120_000.0},
                          {"CT": 6_000.0, "MRI": 5_000.0})
    # More scanners at unchanged examination numbers and grid.
    p0 = p1.copy()
    p0[["CT", "MRI"]] *= 0.8
    dec = fleet.lmdi(p0, p1, par)
    assert np.allclose(dec["residual"], 0)
    assert np.allclose(dec["examination_numbers"], 0)
    assert np.allclose(dec["grid"], 0)
    assert np.allclose(dec["scanner_numbers"], dec["change"])
    # More examinations only: the fixed component does not respond.
    p0 = p1.copy()
    p0[["ct_exams_per_1000", "mri_exams_per_1000"]] *= 0.8
    dec = fleet.lmdi(p0, p1, par)
    variable = fleet.components(p1, par)[["CT_var", "MRI_var"]].sum(axis=1) * p1["weight"]
    assert np.allclose(dec["scanner_numbers"], 0)
    assert np.allclose(dec["examination_numbers"], variable * 0.2)
    # Higher population at unchanged rates increases both national counts.
    p0 = p1.assign(weight=p1["weight"] * 0.9)
    dec = fleet.lmdi(p0, p1, par)
    fixed = fleet.components(p1, par)[["CT_fixed", "MRI_fixed"]].sum(axis=1) * p1["weight"]
    assert np.allclose(dec["scanner_numbers"], fixed * 0.1)
    assert np.allclose(dec["examination_numbers"], variable * 0.1)
    assert np.allclose(dec["residual"], 0)


def test_lmdi_no_fixed_use_assigns_no_change_to_scanners():
    p1 = _frame()
    p0 = p1.copy()
    p0[["CT", "MRI", "ct_exams_per_1000", "mri_exams_per_1000"]] *= 0.5
    par = fleet.calibrate_base_load({"CT": 26_000.0, "MRI": 120_000.0},
                                    {"CT": 6_000.0, "MRI": 5_000.0}, mri_kw=0.0)
    dec = fleet.lmdi(p0, p1, par)
    assert (dec["scanner_numbers"] == 0).all()
    assert np.allclose(dec["examination_numbers"], dec["change"])


def test_lmdi_pct_reports_the_scanner_minus_examination_contrast():
    p1 = _frame().assign(weight=[1000.0, 2000.0, 500.0, 4000.0])
    p0 = p1.assign(weight=p1["weight"] * 0.9, grid_gco2=p1["grid_gco2"] * 1.3)
    p0["CT"] *= 1.2
    p0["mri_exams_per_1000"] *= 0.6
    par = fleet.calibrate({"CT": 26_000.0, "MRI": 120_000.0},
                          {"CT": 6_000.0, "MRI": 5_000.0})
    dec = fleet.lmdi(p0, p1, par)
    assert np.allclose(dec["residual"], 0)
    pct = fleet.lmdi_pct(dec)
    assert np.isclose(pct["lmdi_scanner_minus_examination_pp"],
                      pct["lmdi_scanner_numbers_pct"] - pct["lmdi_examination_numbers_pct"])


def test_density_is_taken_in_the_examination_scope_and_completed_by_panel_rules():
    from greenradiology.oecd_devices import complete_density

    rows = []
    for year, value in [(2011, 10.0), (2014, 13.0), (2020, 20.0), (2023, 23.0)]:
        rows.append(("AAA", year, "CT", "Total", value, "A"))
        rows.append(("AAA", year, "MRI", "Total", value, "A"))
    for year in range(2012, 2022):
        rows.append(("BBB", year, "CT", "Hospitals", 5.0, "B" if year == 2015 else "A"))
        rows.append(("BBB", year, "CT", "Total", 9.0, "A"))
        rows.append(("BBB", year, "MRI", "Hospitals", 4.0, "A"))
    rows += [("CCC", 2012, "CT", "Total", 7.0, "A"), ("CCC", 2019, "CT", "Total", 8.0, "A")]
    scoped = pd.DataFrame(rows, columns=["country_code", "year", "modality", "provider_scope",
                                         "units_per_million", "obs_status"])
    out = complete_density(scoped, {"AAA": "Total", "BBB": "Hospitals", "CCC": "Total"},
                           range(2012, 2022))
    a = out[(out["country_code"] == "AAA") & (out["modality"] == "CT")].set_index("year")
    assert np.isclose(a.loc[2012, "units_per_million"], 11.0)       # 2011-2014 bracket
    assert np.isclose(a.loc[2021, "units_per_million"], 21.0)       # 2020-2023 bracket
    assert 2016 not in a.index                                      # 2014-2020 is too wide
    b = out[(out["country_code"] == "BBB") & (out["modality"] == "CT")]
    assert (b["units_per_million"] == 5.0).all() and (b["scanner_scope"] == "Hospitals").all()
    assert (b["series_break"] == "2015").all()
    c = out[out["country_code"] == "CCC"].set_index("year")
    assert list(c.index) == [2012, 2019, 2020]                      # one carried year only


def test_import_adjustment_changes_only_european_net_importers(tmp_path):
    trade = pd.DataFrame({
        "country_code": ["AUT", "FRA", "JPN", "EU27"], "year": 2021,
        "generation_twh": [60.0, 500.0, 1000.0, 2800.0],
        "net_imports_twh": [20.0, -40.0, 0.0, 0.0],
        "generation_gco2_per_kwh": [100.0, 60.0, 500.0, 300.0]})
    path = tmp_path / "trade.csv"
    trade.to_csv(path, index=False)
    df = pd.DataFrame({"country_code": ["AUT", "FRA", "JPN"], "year": 2021,
                       "grid_gco2": [100.0, 60.0, 500.0]})
    out = fleet.import_adjusted_grid(df, path)
    assert np.isclose(out[0], (60 * 100 + 20 * 300) / 80)
    assert out[1] == 60.0 and out[2] == 500.0


def test_fewer_scanners_removes_only_below_the_upper_quartile():
    d = _frame()
    if "population" not in d.columns:
        d["population"] = 1e6
    out = fleet.fewer_scanners(d).set_index("modality")
    for m in fleet.MODALITIES:
        u = fleet.utilisation(d, m)
        n = d[m] * d["population"] / 1e6
        kept = (n * np.minimum(u / u.quantile(0.75), 1.0)).sum()
        assert np.isclose(out.loc[m, "scanners"] - out.loc[m, "scanners_removed"], kept)
        assert 0 <= out.loc[m, "removed_pct"] < 100
    assert np.isclose(out.loc["CT and MRI", "scanners_removed"],
                      out.loc[["CT", "MRI"], "scanners_removed"].sum())
