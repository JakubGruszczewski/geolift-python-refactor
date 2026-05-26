# Copyright (c) Meta Platforms, Inc. and its affiliates. (original R code)
# Python port by geolift-py contributors.
#
# Mirrors: R/auxiliary.R
# Functions: fn_treatment, limit_test_markets, get_date_from_test_periods,
#            AppendAgg, MarketCorrelations, GetWeights

from __future__ import annotations

import warnings
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# fn_treatment
# ---------------------------------------------------------------------------

def fn_treatment(
    df: pd.DataFrame,
    locations: List[str],
    treatment_start_time: int,
    treatment_end_time: int,
) -> pd.DataFrame:
    """
    Generate the treatment indicator variable D.

    D = 1 for test locations during the treatment period, 0 otherwise.
    Rows after treatment_end_time are dropped.

    Parameters
    ----------
    df : pd.DataFrame
    locations : list of str
        Test location names.
    treatment_start_time : int
    treatment_end_time : int

    Returns
    -------
    pd.DataFrame with column D added.
    """
    df = df.copy()
    df["D"] = 0
    mask = (
        df["location"].isin([loc.lower() for loc in locations])
        & (df["time"] >= treatment_start_time)
        & (df["time"] <= treatment_end_time)
    )
    df.loc[mask, "D"] = 1
    df = df[df["time"] <= treatment_end_time].copy()
    return df


# ---------------------------------------------------------------------------
# limit_test_markets
# ---------------------------------------------------------------------------

def limit_test_markets(
    similarity_matrix: np.ndarray,
    treatment_sizes: List[int],
    run_stochastic_process: bool = False,
) -> List[int]:
    """
    Cap treatment sizes to ≤ 50% of total locations when using stochastic process.

    Parameters
    ----------
    similarity_matrix : np.ndarray
        Shape (n_locations, n_locations); columns = ranked similar markets.
    treatment_sizes : list of int
    run_stochastic_process : bool

    Returns
    -------
    list of int (possibly truncated)
    """
    n_locs = similarity_matrix.shape[1]

    if run_stochastic_process and max(treatment_sizes) > 0.5 * n_locs:
        print(
            f"Maximum number of test markets {max(treatment_sizes)} is greater than "
            f"half the total number of test markets {0.5 * n_locs}. "
            f"Limiting number of test markets to less or equal than half total locations."
        )
        treatment_sizes = [s for s in treatment_sizes if s <= 0.5 * n_locs]
        if not treatment_sizes:
            treatment_sizes = [int(0.5 * n_locs)]

    if n_locs < min(treatment_sizes):
        raise ValueError(
            "\nMinimum N param is larger than markets after exclusion. "
            "Consider excluding less markets."
        )
    return treatment_sizes


# ---------------------------------------------------------------------------
# stochastic_market_selector
# ---------------------------------------------------------------------------

def stochastic_market_selector(
    treatment_size: int,
    similarity_matrix: np.ndarray,
    run_stochastic_process: bool = False,
) -> np.ndarray:
    """
    Select test market combinations from the similarity matrix.

    Deterministic (default): first `treatment_size` columns of each row.
    Stochastic: random sampling every 2 columns.

    Returns
    -------
    np.ndarray of shape (n_candidates, treatment_size)
    """
    if not run_stochastic_process:
        print(f"\nDeterministic setup with {treatment_size} locations in treatment.")
        sample_matrix = similarity_matrix[:, :treatment_size].copy()
    else:
        print(f"\nRandom setup with {treatment_size} locations in treatment.")
        if treatment_size > 0.5 * similarity_matrix.shape[1]:
            raise ValueError(
                f"Treatment size ({treatment_size}) should be <= half the amount "
                f"of units: {similarity_matrix.shape[1]}"
            )
        selected_cols = []
        i = 0
        while (i // 2) < treatment_size:
            sampled = np.random.choice([i, i + 1])
            selected_cols.append(similarity_matrix[:, sampled])
            i += 2
        sample_matrix = np.column_stack(selected_cols)

    # Sort each row alphabetically
    for row_idx in range(sample_matrix.shape[0]):
        sample_matrix[row_idx] = sorted(sample_matrix[row_idx])

    # Deduplicate rows — np.unique(axis=0) fails on object arrays (string market names)
    seen = set()
    deduped = []
    for row in sample_matrix:
        key = tuple(row)
        if key not in seen:
            seen.add(key)
            deduped.append(list(row))
    return np.array(deduped, dtype=object).reshape(-1, treatment_size)


# ---------------------------------------------------------------------------
# get_date_from_test_periods
# ---------------------------------------------------------------------------

def get_date_from_test_periods(
    geolift_result,
    treatment_end_date: str,
    post_treatment_periods: int = 0,
    frequency: str = "daily",
) -> Dict:
    """
    Link GeoLift integer time periods to calendar dates.

    Parameters
    ----------
    geolift_result : GeoLiftResult
        Output of GeoLift().
    treatment_end_date : str
        End date of treatment in "YYYY-MM-DD" format.
    post_treatment_periods : int
        Number of post-treatment periods to include.
    frequency : str
        "daily" or "weekly".

    Returns
    -------
    dict with keys: date_vector, treatment_start, treatment_end
    """
    end = date.fromisoformat(treatment_end_date)
    treatment_end_period = geolift_result.TreatmentEnd
    treatment_start_period = geolift_result.TreatmentStart

    freq = frequency.lower()
    if freq == "daily":
        start = end - timedelta(days=treatment_end_period - post_treatment_periods - 1)
        date_vector = [start + timedelta(days=i) for i in range(treatment_end_period + post_treatment_periods)]
    elif freq == "weekly":
        start = end - timedelta(weeks=treatment_end_period - 1)
        date_vector = [start + timedelta(weeks=i) for i in range(treatment_end_period + post_treatment_periods)]
    else:
        raise ValueError("If converting time periods to dates, specify frequency param. Can be 'daily' or 'weekly'.")

    treatment_start_date = date_vector[treatment_start_period - 1]
    return {
        "date_vector": date_vector,
        "treatment_start": treatment_start_date,
        "treatment_end": end,
    }


# ---------------------------------------------------------------------------
# AppendAgg
# ---------------------------------------------------------------------------

def AppendAgg(data: pd.DataFrame, locs: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Append aggregated KPI rows for test/control markets to the data.

    Parameters
    ----------
    data : pd.DataFrame
    locs : list of str, optional
        Test location names. If None, only a 'control_markets' aggregate is added.

    Returns
    -------
    pd.DataFrame
    """
    df = data.copy()

    if locs is None:
        agg = df.groupby("time", as_index=False)["Y"].sum()
        agg["location"] = "control_markets"
        return pd.concat([df, agg], ignore_index=True)

    locs_lower = [loc.lower() for loc in locs]
    if not all(loc in df["location"].str.lower().unique() for loc in locs_lower):
        raise ValueError("Please specify a valid vector of location names.")

    df["_group"] = df["location"].apply(
        lambda x: "test_markets" if x.lower() in locs_lower else "control_markets"
    )

    agg = df.groupby(["time", "_group"], as_index=False)["Y"].sum()
    agg = agg.rename(columns={"_group": "location"})

    return agg


# ---------------------------------------------------------------------------
# MarketCorrelations
# ---------------------------------------------------------------------------

def MarketCorrelations(data: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate pairwise correlations between market time-series and rank them.

    Parameters
    ----------
    data : pd.DataFrame
        GeoDataRead output.

    Returns
    -------
    pd.DataFrame where each row is a market and subsequent columns list
    the most to least correlated other markets (excluding self).
    """
    pivot = data.pivot_table(index="time", columns="location", values="Y")
    corr = pivot.corr()

    result_rows = []
    for loc in corr.index:
        # Sort other locations by correlation descending, excluding self
        ranked = corr[loc].drop(index=loc).sort_values(ascending=False)
        result_rows.append([loc] + ranked.index.tolist())

    n_cols = len(result_rows[0]) - 1
    col_names = ["var1"] + [f"location_{i+2}" for i in range(n_cols)]
    df_out = pd.DataFrame(result_rows, columns=col_names)
    return df_out


# ---------------------------------------------------------------------------
# GetWeights
# ---------------------------------------------------------------------------

def GetWeights(
    data: pd.DataFrame,
    locations: List[str],
    pretreatment_end_time: int,
    Y_id: str = "Y",
    time_id: str = "time",
    location_id: str = "location",
    X: List[str] = None,
    model: str = "none",
    fixed_effects: bool = True,
) -> pd.DataFrame:
    """
    Obtain synthetic control weights for a set of test locations.

    Parameters
    ----------
    data : pd.DataFrame
    locations : list of str
        Test locations.
    pretreatment_end_time : int
        Last pre-treatment time index.

    Returns
    -------
    pd.DataFrame with columns: location, weight
    """
    from geolift.synth_control import AugSynth  # local import to avoid circular deps

    if X is None:
        X = []

    df = data.rename(columns={time_id: "time", Y_id: "Y", location_id: "location"})
    df["location"] = df["location"].str.lower()
    locations = [loc.lower() for loc in locations]

    if pretreatment_end_time == df["time"].max():
        # Add filler row to ensure at least one post-treatment period
        filler = df[df["time"] == df["time"].max()].copy()
        filler["time"] = filler["time"] + 1
        df = pd.concat([df, filler], ignore_index=True)
        treatment_start_time = df["time"].max()
        treatment_end_time = df["time"].max()
    else:
        treatment_start_time = pretreatment_end_time + 1
        treatment_end_time = df["time"].max()

    df_treated = fn_treatment(df, locations, treatment_start_time, treatment_end_time)

    model_obj = AugSynth(
        data=df_treated,
        treatment_start_time=treatment_start_time,
        model=model,
        fixed_effects=fixed_effects,
        X=X,
    )

    weights_df = pd.DataFrame({
        "location": model_obj.weights_.index.tolist(),
        "weight": model_obj.weights_.values.tolist(),
    })
    return weights_df
