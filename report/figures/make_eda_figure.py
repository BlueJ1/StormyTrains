"""Exploratory data analysis figure for the report (CV set only).

Run from the repository root:

    .venv/bin/python report/figures/make_eda_figure.py

Reads only the cross-validation (CV) files so the hold-out set stays untouched.
Writes report/figures/fig_eda.pdf in the visual style of make_figures.py.
"""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
FM = ROOT / "frankfurt_munich"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(FM / "advanced_modeling"))
from advanced_data import load_advanced_rows  # noqa: E402

# Visual tokens matched to report/figures/make_figures.py
INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
GREY = "#8a8a8a"
LIGHT_GREY = "#b8b8b8"
BLUE, ORANGE = "#257de0", "#f47230"
WIDTH = 7.0

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 7.5,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
    "text.color": INK,
    "pdf.fonttype": 42,
})


def style(ax, grid="y"):
    ax.grid(axis=grid, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2.5, width=0.6)


def main():
    journeys = pd.read_parquet(FM / "data" / "journeys_cv.parquet")
    rows24 = load_advanced_rows(
        "24h",
        weather=True,
        extra_inputs=(
            "service_mean_delay_min_28d",
            "public_holiday_he",
            "public_holiday_bw",
        ),
    )
    outcomes = pd.read_csv(FM / "advanced_modeling" / "results" / "extreme_weather_outcomes.csv")

    dep = pd.to_datetime(journeys["origin_departure_planned_local"])
    journeys = journeys.assign(
        hour=dep.dt.hour,
        weekday=dep.dt.dayofweek,  # 0=Mon .. 6=Sun
        month=dep.dt.month,
    )
    overall_delay = journeys["arrival_delay_min"].mean()

    # Panel A: Railway strata (mean arrival delay of completed CV journeys)
    any_pub = (rows24["public_holiday_he"] > 0) | (rows24["public_holiday_bw"] > 0)
    q25 = rows24["service_mean_delay_min_28d"].quantile(0.25)
    q75 = rows24["service_mean_delay_min_28d"].quantile(0.75)

    strata = [
        (
            "Train 28 d delay",
            "Q1",
            rows24.loc[rows24["service_mean_delay_min_28d"] <= q25, "arrival_delay_min"].mean(),
            "Q4",
            rows24.loc[rows24["service_mean_delay_min_28d"] >= q75, "arrival_delay_min"].mean(),
        ),
        (
            "Departure hour",
            "00–06 h",
            journeys.loc[journeys["hour"] <= 6, "arrival_delay_min"].mean(),
            "17–20 h",
            journeys.loc[journeys["hour"].between(17, 20), "arrival_delay_min"].mean(),
        ),
        (
            "Origin of run",
            "Frankfurt",
            journeys.loc[journeys["starts_at_origin"], "arrival_delay_min"].mean(),
            "Through",
            journeys.loc[~journeys["starts_at_origin"], "arrival_delay_min"].mean(),
        ),
        (
            "Calendar day",
            "Holiday",
            rows24.loc[any_pub, "arrival_delay_min"].mean(),
            "Tue–Fri",
            journeys.loc[journeys["weekday"].isin([1, 2, 3, 4]), "arrival_delay_min"].mean(),
        ),
        (
            "Month",
            "Dec",
            journeys.loc[journeys["month"] == 12, "arrival_delay_min"].mean(),
            "Jun",
            journeys.loc[journeys["month"] == 6, "arrival_delay_min"].mean(),
        ),
    ]

    # Panel B: 24 h max route temperature bins (CV, 24 h cutoff)
    bins = [-20, 0, 10, 20, 25, 30, 50]
    bin_labels = ["≤0", "0–10", "10–20", "20–25", "25–30", ">30"]
    rows24["tmax_bin"] = pd.cut(rows24["route_temp_max_24h_c"], bins, labels=bin_labels)
    temp_agg = rows24.groupby("tmax_bin", observed=False).agg(
        n=("journey_id", "count"),
        sev_can=("severe_or_canceled", "mean"),
    )

    # Panel C: Weather thresholds at 24 h cutoff (severe or cancelled %, with vs without + fold dots)
    conds = [
        ("Heat\n>30 °C", "heat"),
        ("Rain\n>30 mm", "rain"),
        ("Gust\n>22 m/s", "gust"),
    ]
    cond_stats = []
    for label, key in conds:
        sub_all = outcomes[(outcomes["condition"] == key) & (outcomes["prediction_time"] == "24h") & (outcomes["fold"] == "all")].iloc[0]
        sub_folds = outcomes[(outcomes["condition"] == key) & (outcomes["prediction_time"] == "24h") & (outcomes["fold"] != "all")]
        cond_stats.append({
            "label": label,
            "with": sub_all["severe_or_canceled_with"] * 100,
            "without": sub_all["severe_or_canceled_without"] * 100,
            "folds_with": (sub_folds["severe_or_canceled_with"] * 100).to_numpy(),
            "folds_without": (sub_folds["severe_or_canceled_without"] * 100).to_numpy(),
        })
    # Add snow_on_route_24h from rows24
    snow_rows = rows24.dropna(subset=["snow_on_route_24h"])
    snow_with = snow_rows.loc[snow_rows["snow_on_route_24h"] == 1, "severe_or_canceled"].mean() * 100
    snow_without = snow_rows.loc[snow_rows["snow_on_route_24h"] == 0, "severe_or_canceled"].mean() * 100
    snow_folds_with = (
        snow_rows.loc[snow_rows["snow_on_route_24h"] == 1]
        .groupby("fold")["severe_or_canceled"]
        .mean()
        .to_numpy()
        * 100
    )
    snow_folds_without = (
        snow_rows.loc[snow_rows["snow_on_route_24h"] == 0]
        .groupby("fold")["severe_or_canceled"]
        .mean()
        .to_numpy()
        * 100
    )
    cond_stats.append({
        "label": "Snow\n24 h",
        "with": snow_with,
        "without": snow_without,
        "folds_with": snow_folds_with,
        "folds_without": snow_folds_without,
    })

    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.5), gridspec_kw={"width_ratios": [1.18, 1.06, 1.12]})

    # --- Draw Panel A ---
    ax = axes[0]
    ax.axvline(overall_delay, color=MUTED, linestyle="--", linewidth=0.7, zorder=1)
    y_pos = np.arange(len(strata))
    for i, (name, lo_lbl, lo_val, hi_lbl, hi_val) in enumerate(strata):
        ax.plot([lo_val, hi_val], [i, i], color=LIGHT_GREY, linewidth=1.3, zorder=2)
        ax.scatter(lo_val, i, color=BLUE, s=22, marker="o", zorder=3)
        ax.scatter(hi_val, i, color=ORANGE, s=22, marker="D", zorder=3)
        ax.text(lo_val - 0.7, i, lo_lbl, ha="right", va="center", fontsize=6.4, color=INK)
        ax.text(hi_val + 0.7, i, hi_lbl, ha="left", va="center", fontsize=6.4, color=INK)
    ax.set_yticks(y_pos, [s[0] for s in strata])
    ax.set_ylim(len(strata) - 0.5, -0.5)
    ax.set_xlim(-1.0, 32.5)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_xlabel("Mean arrival delay (min)")
    ax.set_title("a) Railway operational strata", fontsize=8, loc="left", fontweight="bold")
    style(ax, grid="x")
    ax.tick_params(axis="y", length=0)

    # --- Draw Panel B ---
    ax = axes[1]
    x = np.arange(len(bin_labels))
    vals = temp_agg["sev_can"].to_numpy() * 100
    ax.axvline(4.5, color=ORANGE, linestyle=":", linewidth=0.9, zorder=1)
    ax.plot(x, vals, color=INK, linewidth=1.2, zorder=2)
    ax.scatter(x[:-1], vals[:-1], color=BLUE, s=22, marker="o", zorder=3)
    ax.scatter(x[-1], vals[-1], color=ORANGE, s=26, marker="D", zorder=4)
    ax.text(4.35, 18.6, "30 °C", color=ORANGE, fontsize=6.6, ha="right", va="center")
    ax.set_xticks(x, bin_labels, fontsize=6.4, rotation=22, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.4, 5.45)
    ax.set_xlabel("24 h max route temp. (°C)", labelpad=2)
    ax.set_ylabel("Severe or cancelled (%)")
    ax.set_ylim(5, 20.5)
    ax.set_title("b) Temperature threshold", fontsize=8, loc="left", fontweight="bold")
    style(ax, grid="y")

    # --- Draw Panel C ---
    ax = axes[2]
    xc = np.arange(len(cond_stats))
    w = 0.34
    rng = np.linspace(-0.07, 0.07, 5)
    for i, st in enumerate(cond_stats):
        ax.bar(i - w / 2, st["without"], width=w, color="#d7e6f7", edgecolor=BLUE, linewidth=0.7, zorder=2)
        ax.bar(i + w / 2, st["with"], width=w, color="#fde0cf", edgecolor=ORANGE, linewidth=0.7, zorder=2)
        ax.scatter(i - w / 2 + rng, st["folds_without"], color=BLUE, s=8, alpha=0.85, zorder=3)
        ax.scatter(i + w / 2 + rng, st["folds_with"], color=ORANGE, s=8, alpha=0.85, zorder=3)
    ax.set_xticks(xc, [c["label"] for c in cond_stats], fontsize=6.4)
    ax.set_ylabel("Severe or cancelled (%)")
    ax.set_ylim(0, 26)
    ax.set_title("c) Extreme weather", fontsize=8, loc="left", fontweight="bold")
    style(ax, grid="y")

    handles = [
        Line2D([], [], color=BLUE, marker="o", linestyle="", markersize=4.5, label="Lower-risk stratum / without condition"),
        Line2D([], [], color=ORANGE, marker="D", linestyle="", markersize=4.5, label="Higher-risk stratum / with condition"),
        Line2D([], [], color=MUTED, linestyle="--", linewidth=0.8, label=f"Overall CV mean ({overall_delay:.1f} min)"),
    ]
    fig.legend(handles=handles, frameon=False, fontsize=7.0, loc="lower center", ncol=3,
               columnspacing=1.3, handletextpad=0.4)
    fig.tight_layout(w_pad=1.4, rect=(0, 0.11, 1, 1))
    fig.savefig(OUT / "fig_eda.pdf")
    plt.close(fig)
    print(f"Wrote {OUT / 'fig_eda.pdf'}")


if __name__ == "__main__":
    main()
