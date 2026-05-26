# Copyright (c) Meta Platforms, Inc. and its affiliates. (original R code)
# Python port by geolift-py contributors.
#
# Mirrors: R/plots.R
# Functions: GeoPlot, plot_GeoLift (Lift / ATT / Incrementality),
#            plot_GeoLiftPower, plot_cumulative_lift

from __future__ import annotations

from datetime import date, timedelta
from typing import List, Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d


# ---------------------------------------------------------------------------
# GeoPlot — exploratory time-series plot
# ---------------------------------------------------------------------------

def GeoPlot(
    data: pd.DataFrame,
    Y_id: str = "Y",
    time_id: str = "time",
    location_id: str = "location",
    treatment_start: int = 0,
    KPI_id: str = "",
    notes: str = "",
    ax=None,
) -> plt.Axes:
    """
    Plot each location's outcome time-series.

    Mirrors R's GeoPlot() using ggplot2.

    Parameters
    ----------
    data : pd.DataFrame
    treatment_start : int
        Time index of treatment start; 0 = no vline.
    KPI_id : str
        Y-axis label.
    notes : str
        Caption text.
    ax : matplotlib Axes, optional

    Returns
    -------
    matplotlib Axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))

    locations = data[location_id].unique()
    max_time = data[time_id].max()

    for loc in sorted(locations):
        sub = data[data[location_id] == loc].sort_values(time_id)
        ax.plot(sub[time_id], sub[Y_id], linewidth=0.9, alpha=0.8)
        # Label at end of line
        if not sub.empty:
            last_row = sub.iloc[-1]
            ax.annotate(
                loc,
                xy=(last_row[time_id], last_row[Y_id]),
                xytext=(last_row[time_id] + 0.5, last_row[Y_id]),
                fontsize=7,
                va="center",
            )

    if treatment_start > 0:
        ax.axvline(x=treatment_start, linestyle="--", color="grey", linewidth=0.8)

    ax.set_xlim(0, 1.15 * max_time)
    ax.set_ylabel(KPI_id)
    if notes:
        ax.set_xlabel(notes, fontsize=8, color="grey")
    ax.set_title("GeoPlot — Location Time Series")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return ax


# ---------------------------------------------------------------------------
# plot_GeoLift — Lift / ATT / Incrementality
# ---------------------------------------------------------------------------

def plot_GeoLift(
    geolift_result,
    type: str = "Lift",
    treatment_end_date: Optional[str] = None,
    frequency: str = "daily",
    title: str = "",
    subtitle: str = "",
    notes: str = "",
    post_treatment_periods: int = 0,
    plot_start_date: Optional[str] = None,
    ax=None,
) -> plt.Axes:
    """
    Plot GeoLift inference results.

    Mirrors R's plot.GeoLift().

    Parameters
    ----------
    geolift_result : GeoLiftResult
    type : str
        "Lift" (default), "ATT", or "Incrementality".
    treatment_end_date : str, optional
        "YYYY-MM-DD" to use date axis.
    frequency : str
        "daily" or "weekly".
    title, subtitle, notes : str
    post_treatment_periods : int
    plot_start_date : str, optional
        Crop x-axis start.
    ax : matplotlib Axes, optional

    Returns
    -------
    matplotlib Axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 5))

    t_start = geolift_result.TreatmentStart
    t_end = geolift_result.TreatmentEnd
    T_total = len(geolift_result.y_obs)

    times = np.arange(1, T_total + 1)

    # Build date axis if requested
    if treatment_end_date:
        end_d = date.fromisoformat(treatment_end_date)
        if frequency == "daily":
            dates = [end_d - timedelta(days=T_total - i - 1) for i in range(T_total)]
        else:
            dates = [end_d - timedelta(weeks=T_total - i - 1) for i in range(T_total)]
        x_axis = dates
        treatment_vline = dates[t_start - 1]
        x_label = "Date"
    else:
        x_axis = times
        treatment_vline = t_start
        x_label = "Time"

    type_lower = type.lower()

    if type_lower == "lift":
        y_obs = geolift_result.y_obs
        y_hat = geolift_result.y_hat

        ax.plot(x_axis, y_obs, color="#4B4196", linewidth=1.5, label="Observed", zorder=3)
        ax.plot(x_axis, y_hat, color="#C70039", linewidth=1.5,
                linestyle="--", label="Counterfactual", zorder=3)
        ax.axvline(x=treatment_vline, linestyle="--", color="grey", linewidth=0.8)
        ax.fill_between(
            x_axis[t_start - 1:t_end],
            y_obs[t_start - 1:t_end],
            y_hat[t_start - 1:t_end],
            alpha=0.2,
            color="#4B4196",
            label="Lift Region",
        )
        ax.set_ylabel(geolift_result.Y_id)
        ax.legend(loc="upper left", fontsize=8)

    elif type_lower == "att":
        att = geolift_result.ATT
        ax.plot(x_axis, att, color="#4B4196", linewidth=1.5, label="ATT")
        ax.axhline(y=0, color="grey", linewidth=0.8, linestyle="--")
        ax.axvline(x=treatment_vline, linestyle="--", color="grey", linewidth=0.8)
        ax.set_ylabel("Average Treatment Effect")
        ax.legend(loc="upper left", fontsize=8)

    elif type_lower == "incrementality":
        # Daily incremental = obs - counterfactual
        incremental = geolift_result.y_obs - geolift_result.y_hat
        ax.bar(
            x_axis[t_start - 1:t_end],
            incremental[t_start - 1:t_end],
            color="#4B4196",
            alpha=0.7,
            label="Incremental",
        )
        ax.axhline(y=0, color="grey", linewidth=0.8)
        ax.set_ylabel(f"Incremental {geolift_result.Y_id}")
        ax.legend(loc="upper left", fontsize=8)

    ax.set_xlabel(x_label)
    ax.set_title(f"{title}\n{subtitle}" if subtitle else title or f"GeoLift — {type}")
    if notes:
        ax.annotate(notes, xy=(0.5, -0.12), xycoords="axes fraction",
                    ha="center", fontsize=8, color="grey")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return ax


# ---------------------------------------------------------------------------
# plot_GeoLiftPower — power curve
# ---------------------------------------------------------------------------

def plot_GeoLiftPower(
    power_df: pd.DataFrame,
    actual_values: bool = True,
    smoothed_values: bool = True,
    show_mde: bool = False,
    notes: str = "",
    ax=None,
) -> plt.Axes:
    """
    Plot power curve from GeoLiftPower output.

    Mirrors R's plot.GeoLiftPower().

    Parameters
    ----------
    power_df : pd.DataFrame
        Output of GeoLiftPower().
    actual_values : bool
    smoothed_values : bool
    show_mde : bool
        Draw vertical lines at MDE thresholds.
    notes : str
    ax : matplotlib Axes, optional

    Returns
    -------
    matplotlib Axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    durations = power_df["duration"].unique()
    if len(durations) > 1:
        raise ValueError("More than 1 test duration detected. Please filter to one duration.")

    duration = durations[0]
    grouped = (
        power_df.groupby("EffectSize")
        .agg(power=("power", "mean"), investment=("Investment", "mean"))
        .reset_index()
    )
    x = grouped["EffectSize"].values
    y = grouped["power"].values

    ax.axhline(y=0.8, linestyle="--", color="lightgrey", linewidth=1, label="80% threshold")

    if actual_values:
        ax.plot(x * 100, y, color="#4B4196", linewidth=1.2, alpha=0.6, label="Actual Values")

    if smoothed_values:
        # Simple moving average (mirrors LOESS spirit)
        if len(y) >= 5:
            smoothed = uniform_filter1d(y, size=max(3, len(y) // 5))
        else:
            smoothed = y
        ax.plot(x * 100, smoothed, color="#52854C", linewidth=1.5,
                linestyle="--", label="Smoothed Values", alpha=0.9)

    if show_mde:
        above_80 = grouped[grouped["power"] > 0.8]
        if not above_80.empty:
            if above_80["EffectSize"].min() > 0:
                ax.axvline(x=above_80["EffectSize"].min() * 100,
                           color="salmon", linestyle="--", alpha=0.6, label="MDE")
            if above_80["EffectSize"].max() < 0:
                ax.axvline(x=above_80["EffectSize"].max() * 100,
                           color="salmon", linestyle="--", alpha=0.6, label="MDE (neg)")

    ax.set_xlim(x.min() * 100 - 2, x.max() * 100 + 2)
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_xlabel("Effect Size (%)")
    ax.set_ylabel("Power")
    ax.set_title(f"GeoLift Power Curve\nTreatment Periods: {duration}")
    ax.legend(loc="lower right", fontsize=8)
    if notes:
        ax.annotate(notes, xy=(0.5, -0.12), xycoords="axes fraction",
                    ha="center", fontsize=8, color="grey")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return ax


# ---------------------------------------------------------------------------
# plot_cumulative_lift
# ---------------------------------------------------------------------------

def plot_cumulative_lift(
    cumulative_df: pd.DataFrame,
    treatment_start: int,
    treatment_end: int,
    Y_id: str = "Y",
    notes: str = "",
    ax=None,
) -> plt.Axes:
    """
    Plot cumulative incremental effect over the treatment period.

    Mirrors R's cumulative_value.plot.

    Parameters
    ----------
    cumulative_df : pd.DataFrame
        Output of cumulative_lift().
    treatment_start : int
    treatment_end : int
    Y_id : str
    notes : str
    ax : matplotlib Axes, optional

    Returns
    -------
    matplotlib Axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))

    df = cumulative_df.copy()

    ax.fill_between(
        df["Time"],
        df["incremental_lb"],
        df["incremental_ub"],
        alpha=0.2,
        color="#4B4196",
        label="CI Band",
    )
    ax.plot(df["Time"], df["incremental"], color="#4B4196", linewidth=1.5, label="Cumulative Incremental")
    ax.axhline(y=0, color="grey", linewidth=0.8, linestyle="--")
    ax.axvline(x=treatment_start, color="grey", linewidth=0.8, linestyle="--", label="Treatment Start")

    ax.set_xlabel("Time")
    ax.set_ylabel(f"Cumulative Incremental {Y_id}")
    ax.set_title(f"Cumulative {Y_id} Lift")
    if notes:
        ax.annotate(notes, xy=(0.5, -0.12), xycoords="axes fraction",
                    ha="center", fontsize=8, color="grey")
    ax.legend(fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return ax
