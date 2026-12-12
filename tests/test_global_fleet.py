"""Tests for the global scanner fleet estimate."""
import numpy as np
import pandas as pd
import pytest

from greenradiology.global_fleet import (access_expansion, footprint, global_fleet_analysis,
                                         load_inputs)


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    return global_fleet_analysis(tmp_path_factory.mktemp("global"), n_iter=200)


def test_inputs_cover_almost_all_of_the_world_population():
    d, world = load_inputs()
    assert d["country_code"].is_unique
    have = d[d["has_counts"] & d["population"].notna()]
    assert len(have) == 175
    assert have["population"].sum() / world["world_population"] > 0.98
    assert not have["grid_imputed"].any()


def test_footprint_identity():
    d = pd.DataFrame({"ct_units": [10.0], "mri_units": [2.0], "grid_gco2": [500.0],
                      "population": [1e6]})
    out = footprint(d, {"CT": 1000.0, "MRI": 5000.0})
    assert out["electricity_kwh"].iloc[0] == pytest.approx(20_000)
    assert out["footprint_tonnes"].iloc[0] == pytest.approx(10.0)
    assert out["footprint_kg_per_1000"].iloc[0] == pytest.approx(10.0)


def test_headline_estimates(result):
    s = result["summary"]
    assert s["footprint_mt"] == pytest.approx(3.89, abs=0.01)
    assert s["electricity_twh"] == pytest.approx(8.66, abs=0.01)
    assert s["share_of_global_co2_pct"] == pytest.approx(0.0106, abs=0.0002)
    assert s["footprint_mt_lower_95"] < s["footprint_mt"] < s["footprint_mt_upper_95"]
    inc = result["income"].set_index("income_group")
    # One territory has no World Bank income group.
    assert inc["footprint_tonnes"].sum() == pytest.approx(s["footprint_mt"] * 1e6, rel=1e-3)
    assert inc.loc["HIC", "footprint_kg_per_1000"] > 50 * inc.loc["LIC", "footprint_kg_per_1000"]


def test_sensitivity_analyses_stay_within_the_same_order_of_magnitude(result):
    sens = result["sensitivity"]
    assert sens["footprint_mt"].between(1.5, 5.5).all()
    assert sens["share_of_global_co2_pct"].max() < 0.02


def test_access_expansion_only_adds_scanners(result):
    acc = result["access"]
    assert (acc["added_electricity_twh"] > 0).all()
    assert (acc["added_mt_low_carbon_grid"] < acc["added_mt_current_grid"]).all()
    c = result["country"]
    hic_only = c[c["income_group"] == "HIC"]
    assert access_expansion(hic_only, {"CT": 1.0, "MRI": 1.0})["countries_below_target"].iloc[0] \
        < len(hic_only)


def test_imagine_agrees_with_oecd_counts_for_all_provider_series(result):
    j = result["comparison"]
    total = j[j["scanner_scope"] == "Total"]
    assert total["ct_ratio"].median() == pytest.approx(1.0, abs=0.1)
    assert total["mri_ratio"].median() == pytest.approx(0.92, abs=0.1)
