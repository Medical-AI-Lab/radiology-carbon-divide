#!/usr/bin/env python3
"""Run the global scanner fleet estimate.

Requires outputs/analysis/data/fleet_country_2021.csv from the main analysis.

Usage: PYTHONPATH=src python scripts/run_global_fleet.py
"""
from pathlib import Path

import pandas as pd

from greenradiology.global_fleet import global_fleet_analysis

ROOT = Path(__file__).resolve().parents[1]


def main():
    res = global_fleet_analysis(ROOT / "outputs" / "analysis" / "data")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    for key in ("summary",):
        for k, v in res[key].items():
            print(f"{k:34s} {v:,.4f}" if isinstance(v, float) else f"{k:34s} {v}")
    for key in ("income", "sensitivity", "access"):
        print(f"\n== {key}\n{res[key].round(4).to_string(index=False)}")


if __name__ == "__main__":
    main()
