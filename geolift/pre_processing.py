# Copyright (c) Meta Platforms, Inc. and its affiliates. (original R code)
# Python port by geolift-py contributors.
#
# Mirrors: R/pre_processing_data.R
# Functions: GeoDataRead, TrimControls, SplitTreatmentEstimation, ReplaceTreatmentSplit

from __future__ import annotations

import re
import warnings
from typing import List, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Valid date format constants (mirrors R source)
# ---------------------------------------------------------------------------

# American formats (mm/dd/yyyy) are intentionally excluded to prevent
# ambiguous date parsing — only day-first (dd/mm/yyyy) and ISO (yyyy/mm/dd) are accepted.
_VALID_DAY = [
    "dd/mm/yyyy", "dd-mm-yyyy", "dd.mm.yyyy", "ddmmyyyy",
    "yyyy/mm/dd", "yyyy-mm-dd", "yyyy.mm.dd", "yyyymmdd",
]
_VALID_WEEK = [
    "ww/yyyy", "ww-yyyy", "ww.yyyy", "wwyyyy",
    "yyyy/ww", "yyyy-ww", "yyyy.ww", "yyyyww",
]
_VALID_MONTH = [
    "mm/yyyy", "mm-yyyy", "mm.yyyy", "mmyyyy",
    "yyyy/mm", "yyyy-mm", "yyyy.mm", "yyyymm",
]
_VALID_FORMATS = _VALID_DAY + _VALID_WEEK + _VALID_MONTH


def _detect_sep(fmt: str) -> str:
    if "/" in fmt:
        return "/"
    if "-" in fmt:
        return "-"
    if "." in fmt:
        return "."
    return ""


def _parse_date_to_unix(series: pd.Series, fmt: str) -> pd.Series:
    """
    Parse a string date Series to Unix timestamps (seconds since epoch),
    mirroring the R logic exactly.
    """
    sep = _detect_sep(fmt)

    if fmt in _VALID_DAY:
        # Build strftime format string
        clean = fmt.replace(sep, "")
        clean = clean.replace("yyyy", "%Y").replace("mm", "%m").replace("dd", "%d")
        strfmt = clean if sep == "" else fmt.replace("yyyy", "%Y").replace("mm", "%m").replace("dd", "%d")
        return pd.to_datetime(series, format=strfmt, errors="coerce").astype("int64") // 10**9

    if fmt in _VALID_WEEK:
        # Append day-of-week "0" (Sunday) to create parseable date
        clean_fmt = fmt.replace("ww", "%W").replace("yyyy", "%Y")
        if sep:
            clean_fmt = clean_fmt  # already has sep embedded via replace
        series_aug = series.astype(str) + sep + "0"
        clean_fmt = clean_fmt + sep + "%w"
        return pd.to_datetime(series_aug, format=clean_fmt, errors="coerce").astype("int64") // 10**9

    if fmt in _VALID_MONTH:
        # Append day "1"
        clean_fmt = fmt.replace("yyyy", "%Y").replace("mm", "%m")
        series_aug = series.astype(str) + sep + "1"
        clean_fmt = clean_fmt + sep + "%d"
        return pd.to_datetime(series_aug, format=clean_fmt, errors="coerce").astype("int64") // 10**9

    raise ValueError(f"Unsupported format: {fmt}")


# ---------------------------------------------------------------------------
# GeoDataRead
# ---------------------------------------------------------------------------

def GeoDataRead(
    data: pd.DataFrame,
    date_id: str = "date",
    location_id: str = "location",
    Y_id: str = "units",
    format: str = "yyyy-mm-dd",
    X: List[str] = None,
    summary: bool = False,
    keep_unix_time: bool = False,
) -> Optional[pd.DataFrame]:
    """
    Data reading function for GeoLift.

    Reads a DataFrame and processes it for GeoLift by cleaning data,
    generating a sequential time variable (starting at 1), and aggregating
    by time and location.

    Parameters
    ----------
    data : pd.DataFrame
        Historical conversions by geographic unit. Requires columns for
        date, location, and outcome variable Y.
    date_id : str
        Name of the date column.
    location_id : str
        Name of the location column.
    Y_id : str
        Name of the outcome column.
    format : str
        Date format string. Accepted formats mirror the R package.
    X : list of str, optional
        Names of covariate columns to aggregate.
    summary : bool
        If True, print a summary of the data-reading process.
    keep_unix_time : bool
        If True, retain the unix timestamp column.

    Returns
    -------
    pd.DataFrame or None
        Processed DataFrame ready for GeoLift, or None on error.
    """
    if X is None:
        X = []

    fmt = format.lower()

    if fmt not in _VALID_FORMATS:
        print("Error: Please enter a valid date format.")
        print("Note: American format (mm/dd/yyyy) is not accepted.")
        print("Accepted formats are:")
        print(_VALID_FORMATS)
        return None

    if fmt in ["dd/mm/yyyy", "dd-mm-yyyy", "dd.mm.yyyy", "ddmmyyyy"]:
        _fmt_family = "day-first (dd/mm/yyyy)"
    elif fmt in ["yyyy/mm/dd", "yyyy-mm-dd", "yyyy.mm.dd", "yyyymmdd"]:
        _fmt_family = "ISO (yyyy/mm/dd)"
    elif fmt in _VALID_WEEK:
        _fmt_family = "week-based"
    else:
        _fmt_family = "month-based"
    print(f"Date format detected: {fmt}  [{_fmt_family}]")

    # Rename to standard names
    df = data.copy()
    df = df.rename(columns={date_id: "date", Y_id: "Y", location_id: "location"})

    # Strip whitespace from date, lowercase location
    df["date"] = df["date"].astype(str).str.strip()
    df["location"] = df["location"].astype(str).str.lower()
    initial_locations = df["location"].nunique()

    # Remove commas from location names
    df["location"] = df["location"].str.replace(",", "", regex=False)

    # Validate no-separator formats have correct length
    sep = _detect_sep(fmt)
    if sep == "" and df["date"].str.len().min() != len(fmt):
        print("Error: The length of the date is incorrect.")
        print("Make sure the entries have trailing zeroes (1/1/2012 -> 01/01/2012)")
        return None

    # Parse to unix timestamps
    df["date_unix"] = _parse_date_to_unix(df["date"], fmt)

    # Drop rows with unparseable dates
    n_na = df["date_unix"].isna().sum()
    if n_na > 0:
        print(f"{n_na} rows dropped due to inconsistent time format.")
        df = df[df["date_unix"].notna()].copy()

    # Compute sequential time index (1-based, increment = 1 per period)
    sorted_unix = sorted(df["date_unix"].unique())
    time_increment = sorted_unix[1] - sorted_unix[0]
    df["time"] = ((df["date_unix"] - df["date_unix"].min()) / time_increment + 1).round().astype(int)

    # Recode to avoid gaps (e.g. missing weeks)
    time_periods = sorted(df["time"].unique())
    recode = {v: i + 1 for i, v in enumerate(time_periods)}
    df["time"] = df["time"].map(recode)

    if not keep_unix_time:
        df = df.drop(columns=["date_unix"], errors="ignore")

    # Drop null Y
    df = df[df["Y"].notna()].copy()

    # Remove locations with missing time periods
    total_periods = df["time"].max()
    counts = df.groupby("location")["time"].nunique()
    complete_locs = counts[counts == total_periods].index.tolist()
    incomplete_count = len(counts) - len(complete_locs)
    df = df[df["location"].isin(complete_locs)].copy()

    # Aggregate Y (and covariates) by location + time
    group_cols = ["location", "time"] + (["date_unix"] if keep_unix_time else [])
    df_agg = df.groupby(group_cols, as_index=False)["Y"].sum()
    for var in X:
        df_agg_x = df.groupby(group_cols, as_index=False)[var].sum()
        df_agg = df_agg.merge(df_agg_x, on=group_cols)

    if summary:
        print("##################################")
        print("#####       Summary          #####")
        print("##################################\n")
        print(f"* Raw Number of Locations: {initial_locations}")
        print(f"* Time Periods: {total_periods}")
        print(f"* Final Number of Locations (Complete): {len(complete_locs)}")
        if incomplete_count > 0:
            print(f"* Locations removed due to incomplete data: {incomplete_count}")

    return df_agg.sort_values(["location", "time"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# TrimControls
# ---------------------------------------------------------------------------

def TrimControls(
    data: pd.DataFrame,
    Y_id: str = "Y",
    time_id: str = "time",
    location_id: str = "location",
    max_controls: int = 20,
    test_locations: List[str] = None,
    forced_control_locations: List[str] = None,
) -> Optional[pd.DataFrame]:
    """
    Trim the number of control locations to reduce run-times.

    Uses stratified sampling based on deviation from the average
    time-series to retain diverse controls.

    Parameters
    ----------
    data : pd.DataFrame
        GeoDataRead output.
    max_controls : int
        Maximum number of control locations to keep.
    test_locations : list of str
        Test locations to always keep.
    forced_control_locations : list of str
        Control locations to always include.

    Returns
    -------
    pd.DataFrame or None
    """
    if test_locations is None:
        test_locations = []
    if forced_control_locations is None:
        forced_control_locations = []

    df = data.rename(columns={time_id: "time", Y_id: "Y", location_id: "location"})

    if max_controls > df["location"].nunique():
        print("Error: There can't be more controls than total locations.")
        return None

    # Average Y per time period
    avg_y = df.groupby("time")["Y"].mean().rename("Y_mean").reset_index()
    df_aux = df.merge(avg_y, on="time")
    df_aux["diff"] = df_aux["Y"] - df_aux["Y_mean"]

    # Average difference per location
    mean_diff = df_aux.groupby("location")["diff"].mean().rename("mean_diff").reset_index()

    # Quintile-based stratified sampling
    percentiles = np.percentile(mean_diff["mean_diff"], [0, 20, 40, 60, 80, 100])
    mean_diff["percentile"] = 0
    for loc_idx in range(len(mean_diff)):
        for p_idx in range(len(percentiles) - 1):
            if (mean_diff.loc[loc_idx, "mean_diff"] > percentiles[p_idx] and
                    mean_diff.loc[loc_idx, "mean_diff"] <= percentiles[p_idx + 1]):
                mean_diff.loc[loc_idx, "percentile"] = p_idx + 1

    # Sample per percentile stratum
    n_per_stratum = round(max_controls / (len(percentiles) - 1))
    controls_only = mean_diff[~mean_diff["location"].isin(test_locations)]

    sampled = (
        controls_only
        .groupby("percentile", group_keys=False)
        .apply(lambda g: g.sample(n=min(n_per_stratum, len(g)), replace=True))
        .drop_duplicates(subset=["location"])
    )

    final_locations = list(set(
        sampled["location"].tolist() + list(test_locations) + list(forced_control_locations)
    ))

    return df[df["location"].isin(final_locations)].copy().reset_index(drop=True)
