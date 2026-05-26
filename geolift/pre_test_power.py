# Copyright (c) Meta Platforms, Inc. and its affiliates. (original R code)
# Python port by geolift-py contributors.
#
# Mirrors: R/pre_test_power.R
# Functions: MarketSelection, pvalueCalc, run_simulations,
#            GeoLiftMarketSelection, GeoLiftPower, GeoLiftPowerFinder

from __future__ import annotations

import warnings
from itertools import product
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from geolift.auxiliary import (
    MarketCorrelations,
    fn_treatment,
    limit_test_markets,
    stochastic_market_selector,
)
from geolift.synth_control import AugSynth
from geolift.post_test_analysis import type_of_test


# ---------------------------------------------------------------------------
# MarketSelection
# ---------------------------------------------------------------------------

def MarketSelection(
    data: pd.DataFrame,
    location_id: str = "location",
    time_id: str = "time",
    Y_id: str = "Y",
    dtw: float = 0,
    exclude_markets: List[str] = None,
) -> np.ndarray:
    """
    Rank markets by similarity using correlations (or DTW if dtw > 0).

    Parameters
    ----------
    data : pd.DataFrame
    dtw : float
        Weight on Dynamic Time Warping (0 = pure correlation, 1 = pure DTW).
    exclude_markets : list of str
        Markets to exclude from test market candidates.

    Returns
    -------
    np.ndarray of shape (n_locations, n_locations - 1)
        Each row = best to worst matches for the market in column 0.
    """
    if exclude_markets is None:
        exclude_markets = []

    df = data.rename(columns={Y_id: "Y", location_id: "location", time_id: "time"}).copy()
    df["location"] = df["location"].str.lower()
    exclude_markets = [m.lower() for m in exclude_markets]

    # Validate excluded markets
    all_locs = set(df["location"].unique())
    invalid = [m for m in exclude_markets if m not in all_locs]
    if invalid:
        print(
            f"Error: One or more markets in exclude_markets were not found in the data. "
            f"Check the provided list and try again."
        )
        return None

    if exclude_markets:
        df = df[~df["location"].isin(exclude_markets)]

    if dtw == 0:
        # Correlation-based similarity
        corr_df = MarketCorrelations(df)
        # Convert to matrix (rows = locations, cols = ranked neighbours)
        locs = corr_df["var1"].tolist()
        neighbour_cols = [c for c in corr_df.columns if c != "var1"]
        matrix = corr_df[["var1"] + neighbour_cols].values
        return matrix
    else:
        # DTW-based similarity using dtaidistance (optional dependency)
        try:
            from dtaidistance import dtw as dtw_lib
        except ImportError:
            warnings.warn(
                "Package `dtaidistance` not found. Falling back to correlation-based similarity. "
                "Install with: pip install dtaidistance"
            )
            return MarketSelection(data, location_id, time_id, Y_id, dtw=0, exclude_markets=exclude_markets)

        pivot = df.pivot_table(index="location", columns="time", values="Y")
        locs = pivot.index.tolist()
        series = [pivot.loc[loc].values.astype(float) for loc in locs]

        rows = []
        for i, loc in enumerate(locs):
            distances = []
            for j, other in enumerate(locs):
                if i == j:
                    distances.append((float("inf"), other))
                    continue
                # Blend: dtw_emphasis * DTW_dist + (1 - dtw_emphasis) * (1 - corr)
                d_dtw = dtw_lib.distance_fast(series[i], series[j])
                corr_val = np.corrcoef(series[i], series[j])[0, 1]
                d_corr = 1 - corr_val
                blended = dtw * d_dtw + (1 - dtw) * d_corr
                distances.append((blended, other))
            distances.sort(key=lambda x: x[0])
            rows.append([loc] + [d[1] for d in distances])

        return np.array(rows)


# ---------------------------------------------------------------------------
# pvalueCalc
# ---------------------------------------------------------------------------

def pvalueCalc(
    data: pd.DataFrame,
    sim: int,
    max_time: int,
    tp: int,
    es: float,
    locations: List[str],
    cpic: float,
    X: List[str],
    type: str = "pValue",
    normalize: bool = False,
    fixed_effects: bool = False,
    stat_func=None,
    model: str = "none",
    conformal_type: str = "iid",
    ns: int = 1000,
) -> dict:
    """
    Calculate p-value for a simulated GeoLift experiment.

    Simulates a treatment effect of size `es` at the given time window
    and tests whether the model can detect it.

    Parameters
    ----------
    data : pd.DataFrame
    sim : int
        Lookback simulation index (1 = most recent).
    max_time : int
        Maximum time index in data.
    tp : int
        Treatment duration (number of periods).
    es : float
        Effect size to simulate (0.1 = 10% lift).
    locations : list of str
        Test locations.
    cpic : float
        Cost per incremental conversion.
    X : list of str
        Covariate names.
    type : str
        "pValue" or "Imbalance".
    normalize : bool
        Standardize Y before fitting.
    fixed_effects : bool
    stat_func : callable
    model : str
    conformal_type : str
    ns : int

    Returns
    -------
    dict with keys: locations, pvalue, treatment_periods, effect_size,
                    treatment_start_time, investment, scaled_l2_imbalance,
                    att_estimator, lift_estimator
    """
    treatment_start_time = max_time - tp - sim + 2
    treatment_end_time = treatment_start_time + tp - 1

    df = data.copy()
    if normalize:
        factor = df["Y"].std()
        if factor > 0:
            df["Y"] = df["Y"] / factor

    locations_lower = [loc.lower() for loc in locations]
    data_aux = fn_treatment(df, locations_lower, treatment_start_time, treatment_end_time)

    # Simulate the effect
    data_aux["Y_inc"] = data_aux["Y"].copy()
    mask = data_aux["D"] == 1
    data_aux.loc[mask, "Y_inc"] = data_aux.loc[mask, "Y_inc"] * (1 + es)

    # Temporarily rename Y -> Y_inc for the model
    data_for_model = data_aux.rename(columns={"Y_inc": "_Y_model"}).copy()
    data_for_model["Y"] = data_aux["Y_inc"]

    try:
        ascm_obj = AugSynth(
            data=data_for_model,
            treatment_start_time=treatment_start_time,
            model=model,
            fixed_effects=fixed_effects,
            X=X,
        )
    except Exception:
        return {
            "locations": ", ".join(locations_lower),
            "pvalue": float("nan"),
            "treatment_periods": tp,
            "effect_size": es,
            "treatment_start_time": treatment_start_time,
            "investment": float("nan"),
            "scaled_l2_imbalance": float("nan"),
            "att_estimator": float("nan"),
            "lift_estimator": float("nan"),
        }

    t0 = ascm_obj.t0_
    treated_idx = ascm_obj.treated_idx_

    # Aggregate treatment outcomes
    y_post_treated = ascm_obj.Y_wide_[treated_idx, t0:]   # (n_treated, T_post)
    if len(treated_idx) == 1:
        ave_treatment_convs = float(y_post_treated.sum())
    else:
        ave_treatment_convs = float(y_post_treated.mean(axis=0).sum())

    pred_post = ascm_obj._synth_post
    ave_pred = float(pred_post.sum())

    ave_incremental = ave_treatment_convs - ave_pred
    att_estimator = ave_incremental / tp if tp > 0 else 0.0

    # Lift denominator must use original-scale prediction (predict adds back unit mean)
    pred_post_orig = ascm_obj.predict(att=False)[t0:]
    ave_pred_orig = float(pred_post_orig.sum())
    lift_estimator = ave_incremental / ave_pred_orig if abs(ave_pred_orig) > 1e-12 else 0.0

    if type == "pValue":
        if stat_func is None:
            stat_func = lambda x: np.sum(np.abs(x))
        pVal = ascm_obj._compute_permutation_pvalue(
            stat_func=stat_func,
            conformal_type=conformal_type,
            ns=ns,
            h0=0.0,
        )
        scaled_l2 = ascm_obj.scaled_l2_imbalance
    elif type == "Imbalance":
        pVal = float("nan")
        scaled_l2 = ascm_obj.scaled_l2_imbalance
    else:
        print(f"ERROR: Please input a valid type: pValue or Imbalance.")
        pVal = float("nan")
        scaled_l2 = float("nan")

    investment = cpic * float(data_aux.loc[data_aux["D"] == 1, "Y"].sum()) * es

    return {
        "locations": ", ".join(locations_lower),
        "pvalue": pVal,
        "treatment_periods": tp,
        "effect_size": es,
        "treatment_start_time": treatment_start_time,
        "investment": investment,
        "scaled_l2_imbalance": scaled_l2,
        "att_estimator": att_estimator,
        "lift_estimator": lift_estimator,
    }


# ---------------------------------------------------------------------------
# run_simulations
# ---------------------------------------------------------------------------

def run_simulations(
    data: pd.DataFrame,
    treatment_combinations: np.ndarray,
    treatment_durations: List[int],
    effect_sizes: List[float] = None,
    side_of_test: str = "two_sided",
    conformal_type: str = "iid",
    ns: int = 1000,
    lookback_window: int = 1,
    parallel: bool = True,
    cpic: float = 0,
    X: List[str] = None,
    normalize: bool = False,
    fixed_effects: bool = True,
    model: str = "none",
    n_jobs: int = -1,
) -> pd.DataFrame:
    """
    Run power simulations over all parameter combinations.

    Parameters
    ----------
    treatment_combinations : np.ndarray
        Each row = one candidate treatment market set.
    treatment_durations : list of int
    effect_sizes : list of float
    side_of_test : str
    lookback_window : int
    parallel : bool
    n_jobs : int
        Number of parallel workers (-1 = all cores).

    Returns
    -------
    pd.DataFrame
    """
    if effect_sizes is None:
        effect_sizes = [0]
    if X is None:
        X = []

    max_time = int(data["time"].max())

    # Build parameter grid
    param_grid = list(product(
        effect_sizes,
        treatment_durations,
        range(1, lookback_window + 1),
        range(len(treatment_combinations)),
    ))

    def _run_one(effect_size, treatment_duration, sim, test_row):
        locations = list(treatment_combinations[test_row])
        stat_func = type_of_test(
            side_of_test=side_of_test,
            alternative_hypothesis="positive" if effect_size > 0 else "negative",
        )
        return pvalueCalc(
            data=data,
            sim=sim,
            max_time=max_time,
            tp=treatment_duration,
            es=effect_size,
            locations=locations,
            cpic=cpic,
            X=X,
            type="pValue",
            normalize=normalize,
            fixed_effects=fixed_effects,
            model=model,
            stat_func=stat_func,
            conformal_type=conformal_type,
            ns=ns,
        )

    if parallel:
        results_list = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_run_one)(es, td, sim, row)
            for es, td, sim, row in param_grid
        )
    else:
        results_list = [_run_one(es, td, sim, row) for es, td, sim, row in param_grid]

    df = pd.DataFrame(results_list)
    df = df.rename(columns={
        "locations": "location",
        "treatment_periods": "duration",
        "effect_size": "EffectSize",
        "treatment_start_time": "treatment_start",
        "investment": "Investment",
        "scaled_l2_imbalance": "ScaledL2Imbalance",
        "lift_estimator": "detected_lift",
    })
    df["cpic"] = cpic
    return df


# ---------------------------------------------------------------------------
# GeoLiftMarketSelection
# ---------------------------------------------------------------------------

def GeoLiftMarketSelection(
    data: pd.DataFrame,
    treatment_periods: List[int],
    N: List[int] = None,
    X: List[str] = None,
    Y_id: str = "Y",
    location_id: str = "location",
    time_id: str = "time",
    effect_size: List[float] = None,
    lookback_window: int = 1,
    include_markets: List[str] = None,
    exclude_markets: List[str] = None,
    holdout: float = 0.5,
    cpic: float = 0,
    top_results: int = 5,
    alpha: float = 0.1,
    model: str = "none",
    fixed_effects: bool = True,
    dtw: float = 0,
    normalize: bool = False,
    parallel: bool = True,
    n_jobs: int = -1,
    run_stochastic_process: bool = False,
    side_of_test: str = "two_sided",
    conformal_type: str = "iid",
    ns: int = 1000,
) -> "GeoLiftMarketSelectionResult":
    """
    Power calculations and market selection for a GeoLift experiment.

    This is the primary pre-test function. It simulates the experiment across
    candidate market combinations, treatment durations, and effect sizes to
    find the best test markets.

    Parameters
    ----------
    data : pd.DataFrame
        GeoDataRead output.
    treatment_periods : list of int
        Candidate treatment durations.
    N : list of int
        Number of test markets to evaluate. Default [1, 2].
    effect_size : list of float
        Effect sizes to test. Default seq(0, 0.25, 0.05).
    lookback_window : int
        How many historical windows to simulate. Default 1.
    include_markets : list of str
        Markets that must appear in test market sets.
    exclude_markets : list of str
        Markets to exclude from test candidates.
    holdout : float
        Fraction of control markets to hold out (0–1). Default 0.5.
    cpic : float
        Cost per incremental conversion.
    top_results : int
        Number of top results to return per duration.
    alpha : float
        Significance level.
    model : str
        ASCM model ("none", "ridge", "gsyn").
    dtw : float
        Dynamic Time Warping emphasis (0 = correlation only).
    normalize : bool
        Standardize Y.
    parallel : bool
        Use parallel computation.
    n_jobs : int
        Parallel workers.
    run_stochastic_process : bool
        Use random market sampling.
    side_of_test : str
        "two_sided", "one_sided".
    conformal_type : str
    ns : int

    Returns
    -------
    GeoLiftMarketSelectionResult
    """
    if N is None:
        N = [1, 2]
    if X is None:
        X = []
    if effect_size is None:
        effect_size = list(np.round(np.arange(0, 0.30, 0.05), 3))
    if include_markets is None:
        include_markets = []
    if exclude_markets is None:
        exclude_markets = []

    df = data.rename(columns={Y_id: "Y", location_id: "location", time_id: "time"}).copy()
    df["location"] = df["location"].str.lower()
    max_time = int(df["time"].max())

    # Warn about small pre-treatment period
    if max_time / max(treatment_periods) < 4:
        print(
            "Caution: Small pre-treatment period!\n"
            "It's recommended to have at least 4x pre-treatment periods for each treatment period."
        )

    # --- Market similarity matrix ---
    BestMarkets = MarketSelection(
        df, location_id="location", time_id="time", Y_id="Y",
        dtw=dtw, exclude_markets=exclude_markets,
    )
    if BestMarkets is None:
        return None

    N = limit_test_markets(BestMarkets, N, run_stochastic_process)

    # --- Aggregated Y per location ---
    agg_y = df.groupby("location")["Y"].sum().rename("Total_Y").reset_index()

    # --- Run simulations for each N ---
    all_results = []
    for n in N:
        combos = stochastic_market_selector(n, BestMarkets, run_stochastic_process)

        # Filter to include mandatory markets
        if include_markets:
            inc_lower = [m.lower() for m in include_markets]
            mask = np.array([all(m in row for m in inc_lower) for row in combos])
            combos = combos[mask]
            if len(combos) == 0:
                print(f"No combinations with N={n} include all required markets.")
                continue

        partial = run_simulations(
            data=df,
            treatment_combinations=combos,
            treatment_durations=treatment_periods,
            effect_sizes=effect_size,
            side_of_test=side_of_test,
            conformal_type=conformal_type,
            ns=ns,
            lookback_window=lookback_window,
            parallel=parallel,
            cpic=cpic,
            X=X,
            normalize=normalize,
            fixed_effects=fixed_effects,
            model=model,
            n_jobs=n_jobs,
        )
        all_results.append(partial)

    if not all_results:
        print("No results found.")
        return None

    results = pd.concat(all_results, ignore_index=True)

    # Sort locations alphabetically within each combination
    results["location"] = results["location"].apply(
        lambda s: ", ".join(sorted(s.split(", ")))
    )

    # Filter to significant results and deduplicate
    results["significant"] = (results["pvalue"] < alpha).astype(int)
    results = results[results["significant"] > 0].drop_duplicates()

    if results.empty:
        print("No significant results found. Consider increasing effect_size range or alpha.")
        return GeoLiftMarketSelectionResult(
            BestMarkets=pd.DataFrame(),
            PowerData=pd.DataFrame(),
            data=df,
            test_details=dict(
                Y_id="Y", location_id="location", time_id="time",
                X=X, model=model, fixed_effects=fixed_effects,
            ),
        )

    # MDE: minimum significant effect size per (location, duration)
    results_mde = (
        results[results["EffectSize"] != 0]
        .groupby(["location", "duration"], group_keys=False)
        .apply(lambda g: g.loc[g["EffectSize"].abs().idxmin()])
        .reset_index(drop=True)
    )

    # Proportion of total Y in test markets
    results_mde["ProportionTotal_Y"] = results_mde["location"].apply(
        lambda locs_str: _proportion_y(locs_str, agg_y)
    )

    # Remove duplicates
    results_mde = (
        results_mde
        .groupby(["location", "duration"], group_keys=False)
        .apply(lambda g: g.loc[g["pvalue"].idxmin()])
        .reset_index(drop=True)
    )

    results_mde["abs_lift_in_zero"] = (
        results_mde["detected_lift"] - results_mde["EffectSize"]
    ).abs().round(3)

    # Composite ranking
    results_mde["rank_mde"] = results_mde["EffectSize"].abs().rank(method="dense")
    results_mde["rank_pvalue"] = results_mde["pvalue"].rank(method="dense")
    results_mde["rank_abszero"] = results_mde["abs_lift_in_zero"].rank(method="dense")
    results_mde["rank"] = results_mde[
        ["rank_mde", "rank_pvalue", "rank_abszero"]
    ].mean(axis=1).rank(method="min").astype(int)

    results_mde = results_mde.drop(
        columns=["rank_mde", "rank_pvalue", "rank_abszero", "treatment_start",
                 "significant"],
        errors="ignore",
    ).sort_values("rank").reset_index(drop=True)

    results_mde = results_mde.rename(columns={"EffectSize": "MinDetectableEffect"})

    print("\nGeoLift Market Selection complete.")
    print(results_mde[["location", "duration", "MinDetectableEffect", "pvalue",
                        "ProportionTotal_Y", "rank"]].head(top_results).to_string(index=False))

    return GeoLiftMarketSelectionResult(
        BestMarkets=results_mde.head(top_results),
        PowerData=results,
        data=df,
        test_details=dict(
            Y_id="Y", location_id="location", time_id="time",
            X=X, model=model, fixed_effects=fixed_effects,
        ),
    )


def _proportion_y(locs_str: str, agg_y: pd.DataFrame) -> float:
    locs = [loc.strip() for loc in locs_str.split(",")]
    sub = agg_y[agg_y["location"].isin(locs)]
    total = agg_y["Total_Y"].sum()
    return float(sub["Total_Y"].sum() / total) if total > 0 else 0.0


class GeoLiftMarketSelectionResult:
    """Return object for GeoLiftMarketSelection."""

    def __init__(self, BestMarkets, PowerData, data, test_details):
        self.BestMarkets = BestMarkets
        self.PowerData = PowerData
        self.data = data
        self.test_details = test_details

    def __repr__(self):
        return f"GeoLiftMarketSelectionResult with {len(self.BestMarkets)} best markets."


# ---------------------------------------------------------------------------
# GeoLiftPower — power for a *known* test market set
# ---------------------------------------------------------------------------

def GeoLiftPower(
    data: pd.DataFrame,
    treatment_periods: List[int],
    locations: List[str],
    effect_size: List[float] = None,
    Y_id: str = "Y",
    location_id: str = "location",
    time_id: str = "time",
    lookback_window: int = 1,
    alpha: float = 0.1,
    model: str = "none",
    fixed_effects: bool = True,
    cpic: float = 0,
    X: List[str] = None,
    normalize: bool = False,
    parallel: bool = True,
    n_jobs: int = -1,
    side_of_test: str = "two_sided",
    conformal_type: str = "iid",
    ns: int = 1000,
) -> pd.DataFrame:
    """
    Power calculations for a known set of test markets.

    Parameters
    ----------
    data : pd.DataFrame
        GeoDataRead output.
    treatment_periods : list of int
    locations : list of str
        Known test market names.
    effect_size : list of float
        Default: np.arange(0, 0.25, 0.05).

    Returns
    -------
    pd.DataFrame with power by effect_size and treatment_period.
    """
    if effect_size is None:
        effect_size = list(np.round(np.arange(0, 0.30, 0.05), 3))
    if X is None:
        X = []

    df = data.rename(columns={Y_id: "Y", location_id: "location", time_id: "time"}).copy()
    df["location"] = df["location"].str.lower()
    max_time = int(df["time"].max())

    locations_lower = np.array([[loc.lower() for loc in locations]])

    results = run_simulations(
        data=df,
        treatment_combinations=locations_lower,
        treatment_durations=treatment_periods,
        effect_sizes=effect_size,
        side_of_test=side_of_test,
        conformal_type=conformal_type,
        ns=ns,
        lookback_window=lookback_window,
        parallel=parallel,
        cpic=cpic,
        X=X,
        normalize=normalize,
        fixed_effects=fixed_effects,
        model=model,
        n_jobs=n_jobs,
    )

    # Compute power = fraction of significant simulations per (EffectSize, duration)
    power_df = (
        results
        .assign(significant=lambda df: (df["pvalue"] < alpha).astype(int))
        .groupby(["EffectSize", "duration"])
        .agg(
            power=("significant", "mean"),
            Investment=("Investment", "mean"),
            pvalue=("pvalue", "mean"),
            ScaledL2Imbalance=("ScaledL2Imbalance", "mean"),
        )
        .reset_index()
    )
    power_df["location"] = ", ".join(sorted(locations_lower[0]))

    result = power_df.copy()
    result.__class__ = _GeoLiftPowerResult
    return result


class _GeoLiftPowerResult(pd.DataFrame):
    """Subclass to tag the result type (mirrors R's GeoLiftPower S3 class)."""
    _metadata = ["_geolift_power"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._geolift_power = True
