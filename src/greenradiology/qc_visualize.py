#!/usr/bin/env python3
"""Visual quality-control checks for the processed analysis panel."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data" / "processed" / "panel_carbon_divide.csv"
QC_DIR = ROOT / "outputs" / "qc"

KEY_VARS = [
    "ct_exams_per_1000",
    "mri_exams_per_1000",
    "ct_per_million",
    "gdp_pc_ppp",
    "urban_pct",
    "pop65_pct",
    "health_exp_gdp",
    "fossil_elec_pct",
    "grid_gco2",
    "grid_gco2_measured",
    "grid_gco2_proxy",
    "kwh_ct",
    "kwh_mri",
    "carbon_ct_kg",
    "carbon_mri_kg",
    "carbon_total_kg",
    "annual_mean_temp",
    "summer_mean_temp",
    "extreme_heat_days",
    "heatwave_days",
    "pm25",
]


def load_panel() -> pd.DataFrame:
    if not PANEL.exists():
        raise FileNotFoundError(f"Panel not found: {PANEL}")
    df = pd.read_csv(PANEL)
    df = df.sort_values(["country_code", "year"]).reset_index(drop=True)
    return df


def savefig(fig: plt.Figure, name: str) -> None:
    QC_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(QC_DIR / name, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  outputs/qc/{name}")


def plot_panel_coverage(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 9), gridspec_kw={"width_ratios": [1, 1.2]})

    coverage = (
        df.assign(present=1)
        .pivot_table(index="country_code", columns="year", values="present", aggfunc="max")
        .fillna(0)
    )
    sns.heatmap(
        coverage,
        ax=axes[0],
        cmap=["#f0f0f0", "#2b8cbe"],
        cbar=False,
        linewidths=0.4,
        vmin=0,
        vmax=1,
    )
    axes[0].set_title("Panel coverage: country-year rows")
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("Country")

    missing = df.isna().mean().sort_values(ascending=True) * 100
    colors = np.where(missing.values == 100, "#b2182b", np.where(missing.values > 0, "#ef8a62", "#67a9cf"))
    axes[1].barh(missing.index, missing.values, color=colors)
    axes[1].set_title("Missingness by column")
    axes[1].set_xlabel("Missing values (%)")
    axes[1].set_xlim(0, 100)
    axes[1].grid(axis="x", alpha=0.25)

    savefig(fig, "qc_01_coverage_missingness.png")


def plot_missingness_matrix(df: pd.DataFrame) -> None:
    ordered = df.sort_values(["country_code", "year"])
    labels = ordered["country_code"] + "-" + ordered["year"].astype(str)
    miss = ordered.drop(columns=["country_code", "country_name", "year"]).isna().astype(int)

    fig, ax = plt.subplots(figsize=(18, 8))
    sns.heatmap(miss.T, ax=ax, cmap=["#f7f7f7", "#d73027"], cbar=False)
    tick_positions = np.arange(0, len(labels), 10)
    ax.set_xticks(tick_positions + 0.5)
    ax.set_xticklabels(labels.iloc[tick_positions], rotation=90, fontsize=7)
    ax.set_title("Missingness matrix by country-year")
    ax.set_xlabel("Country-year")
    ax.set_ylabel("Column")

    savefig(fig, "qc_02_missingness_matrix.png")


def plot_distributions(df: pd.DataFrame) -> None:
    vars_present = [v for v in KEY_VARS if v in df.columns]
    ncols = 4
    nrows = int(np.ceil(len(vars_present) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 3.2 * nrows))
    axes = axes.ravel()

    for ax, var in zip(axes, vars_present):
        x = df[var].dropna()
        if x.empty:
            ax.text(0.5, 0.5, "all missing", ha="center", va="center", transform=ax.transAxes)
        else:
            sns.histplot(x, ax=ax, bins=24, color="#4c78a8", edgecolor="white")
            ax.axvline(x.median(), color="#d62728", lw=1.5, label="median")
            ax.legend(fontsize=8)
        ax.set_title(var)
        ax.set_xlabel("")
        ax.grid(axis="y", alpha=0.2)

    for ax in axes[len(vars_present) :]:
        ax.axis("off")

    fig.suptitle("Key variable distributions", fontsize=16, fontweight="bold")
    savefig(fig, "qc_03_key_variable_distributions.png")


def plot_country_year_heatmaps(df: pd.DataFrame) -> None:
    variables = [
        "ct_exams_per_1000",
        "mri_exams_per_1000",
        "ct_per_million",
        "fossil_elec_pct",
        "grid_gco2",
        "carbon_total_kg",
        "gdp_pc_ppp",
        "pop65_pct",
        "health_exp_gdp",
        "annual_mean_temp",
        "summer_mean_temp",
        "pm25",
    ]
    variables = [v for v in variables if v in df.columns]
    fig, axes = plt.subplots(4, 3, figsize=(18, 19))
    axes = axes.ravel()

    for ax, var in zip(axes, variables):
        mat = df.pivot(index="country_code", columns="year", values=var)
        sns.heatmap(mat, ax=ax, cmap="viridis", cbar=True, linewidths=0.25)
        ax.set_title(var)
        ax.set_xlabel("")
        ax.set_ylabel("")

    for ax in axes[len(variables) :]:
        ax.axis("off")

    fig.suptitle("Country-year heatmaps for visual consistency checks", fontsize=16, fontweight="bold")
    savefig(fig, "qc_04_country_year_heatmaps.png")


def plot_time_series_small_multiples(df: pd.DataFrame) -> None:
    variables = [
        "ct_exams_per_1000",
        "mri_exams_per_1000",
        "ct_per_million",
        "fossil_elec_pct",
        "grid_gco2",
        "carbon_total_kg",
        "gdp_pc_ppp",
        "pop65_pct",
        "health_exp_gdp",
        "annual_mean_temp",
        "summer_mean_temp",
        "pm25",
    ]
    variables = [v for v in variables if v in df.columns]
    fig, axes = plt.subplots(4, 3, figsize=(18, 16), sharex=True)
    axes = axes.ravel()

    for ax, var in zip(axes, variables):
        for _, cdf in df.groupby("country_code"):
            ax.plot(cdf["year"], cdf[var], color="#4c78a8", alpha=0.22, lw=1)
        med = df.groupby("year")[var].median()
        ax.plot(med.index, med.values, color="#d62728", lw=2.2, label="median")
        ax.set_title(var)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    for ax in axes[len(variables) :]:
        ax.axis("off")

    fig.suptitle("Country trajectories with OECD median overlay", fontsize=16, fontweight="bold")
    savefig(fig, "qc_05_time_series_small_multiples.png")


def plot_formula_checks(df: pd.DataFrame) -> None:
    calc_grid_proxy = 20 + (df["fossil_elec_pct"] / 100) * 780
    calc_ct = df["ct_exams_per_1000"] * df["kwh_ct"] * df["grid_gco2"] / 1000
    calc_mri = df["mri_exams_per_1000"] * df["kwh_mri"] * df["grid_gco2"] / 1000
    calc_total = df["carbon_ct_kg"] + df["carbon_mri_kg"]
    proxy_recorded = df["grid_gco2_proxy"] if "grid_gco2_proxy" in df.columns else calc_grid_proxy

    checks = pd.DataFrame(
        {
            "country_code": df["country_code"],
            "year": df["year"],
            "grid_proxy_diff": proxy_recorded - calc_grid_proxy,
            "carbon_ct_diff": df["carbon_ct_kg"] - calc_ct,
            "carbon_mri_diff": df["carbon_mri_kg"] - calc_mri,
            "carbon_total_diff": df["carbon_total_kg"] - calc_total,
        }
    )
    checks.to_csv(QC_DIR / "qc_formula_differences.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.ravel()

    axes[0].scatter(df["fossil_elec_pct"], df["grid_gco2_proxy"], s=26, alpha=0.45, label="fossil-share proxy")
    axes[0].scatter(df["fossil_elec_pct"], df["grid_gco2"], s=18, alpha=0.65, label="analysis grid")
    x = np.linspace(df["fossil_elec_pct"].min(), df["fossil_elec_pct"].max(), 100)
    axes[0].plot(x, 20 + (x / 100) * 780, color="#d62728", lw=2)
    axes[0].set_title("Grid factor vs fossil electricity")
    axes[0].set_xlabel("Fossil electricity (%)")
    axes[0].set_ylabel("Grid gCO2/kWh")
    axes[0].legend(fontsize=8)

    axes[1].scatter(calc_total, df["carbon_total_kg"], s=28, alpha=0.75)
    lim = [0, max(calc_total.max(), df["carbon_total_kg"].max()) * 1.02]
    axes[1].plot(lim, lim, color="#d62728", lw=2)
    axes[1].set_xlim(lim)
    axes[1].set_ylim(lim)
    axes[1].set_title("Total carbon formula check")
    axes[1].set_xlabel("CT + MRI carbon")
    axes[1].set_ylabel("Recorded total carbon")

    diff_cols = ["grid_proxy_diff", "carbon_ct_diff", "carbon_mri_diff", "carbon_total_diff"]
    sns.boxplot(data=checks[diff_cols], ax=axes[2], color="#9ecae1")
    axes[2].set_title("Formula residuals")
    axes[2].tick_params(axis="x", rotation=30)
    axes[2].axhline(0, color="#d62728", lw=1)

    axes[3].scatter(df["ct_exams_per_1000"], df["mri_exams_per_1000"], c=df["grid_gco2"], cmap="viridis", s=40)
    axes[3].set_title("CT vs MRI volume, colored by grid factor")
    axes[3].set_xlabel("CT exams per 1,000")
    axes[3].set_ylabel("MRI exams per 1,000")

    for ax in axes:
        ax.grid(alpha=0.25)

    savefig(fig, "qc_06_formula_and_relationship_checks.png")
    print("  outputs/qc/qc_formula_differences.csv")


def write_qc_summary(df: pd.DataFrame) -> None:
    QC_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        x = df[col]
        if x.notna().any():
            min_value = x.min(skipna=True)
            p01 = x.quantile(0.01)
            median = x.median(skipna=True)
            p99 = x.quantile(0.99)
            max_value = x.max(skipna=True)
        else:
            min_value = p01 = median = p99 = max_value = np.nan
        rows.append(
            {
                "column": col,
                "missing_n": int(x.isna().sum()),
                "missing_pct": round(float(x.isna().mean() * 100), 2),
                "min": min_value,
                "p01": p01,
                "median": median,
                "p99": p99,
                "max": max_value,
                "n_negative": int((x < 0).sum(skipna=True)),
                "n_zero": int((x == 0).sum(skipna=True)),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(QC_DIR / "qc_numeric_summary.csv", index=False)

    country_year_counts = (
        df.groupby("country_code")["year"]
        .agg(["count", "min", "max", "nunique"])
        .reset_index()
        .rename(columns={"count": "rows"})
    )
    country_year_counts.to_csv(QC_DIR / "qc_country_year_counts.csv", index=False)

    all_missing = df.columns[df.isna().all()].tolist()
    partial_missing = df.columns[(df.isna().any()) & (~df.isna().all())].tolist()
    duplicate_rows = int(df.duplicated(["country_code", "year"]).sum())

    lines = [
        "# Data QC Summary",
        "",
        f"Panel file: `{PANEL.relative_to(ROOT)}`",
        f"Rows: {len(df)}",
        f"Countries: {df['country_code'].nunique()}",
        f"Years: {int(df['year'].min())}-{int(df['year'].max())}",
        f"Duplicate country-year rows: {duplicate_rows}",
        "",
        "## All-Missing Columns",
        "",
        "\n".join(f"- `{c}`" for c in all_missing) if all_missing else "- None",
        "",
        "## Partially Missing Columns",
        "",
        "\n".join(f"- `{c}`" for c in partial_missing) if partial_missing else "- None",
        "",
        "## Generated QC Files",
        "",
        "- `qc_01_coverage_missingness.png`",
        "- `qc_02_missingness_matrix.png`",
        "- `qc_03_key_variable_distributions.png`",
        "- `qc_04_country_year_heatmaps.png`",
        "- `qc_05_time_series_small_multiples.png`",
        "- `qc_06_formula_and_relationship_checks.png`",
        "- `qc_numeric_summary.csv`",
        "- `qc_country_year_counts.csv`",
        "- `qc_formula_differences.csv`",
    ]
    (QC_DIR / "qc_summary.md").write_text("\n".join(lines) + "\n")

    print("  outputs/qc/qc_numeric_summary.csv")
    print("  outputs/qc/qc_country_year_counts.csv")
    print("  outputs/qc/qc_summary.md")


def main() -> None:
    sns.set_theme(style="whitegrid", font_scale=0.9)
    QC_DIR.mkdir(parents=True, exist_ok=True)
    df = load_panel()

    print(f"Loaded {PANEL.relative_to(ROOT)}: {df.shape[0]} rows, {df.shape[1]} columns")
    plot_panel_coverage(df)
    plot_missingness_matrix(df)
    plot_distributions(df)
    plot_country_year_heatmaps(df)
    plot_time_series_small_multiples(df)
    plot_formula_checks(df)
    write_qc_summary(df)


if __name__ == "__main__":
    main()
