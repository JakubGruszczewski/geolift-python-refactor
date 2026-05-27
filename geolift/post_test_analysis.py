# Copyright (c) Meta Platforms, Inc. and its affiliates. (original R code)
# Python port by geolift-py contributors.
#
# Mirrors: R/post_test_analysis.R
# Functions: ASCMExecution, GeoLift (inference), GeoLiftResult,
#            cumulative_lift, ConfIntervals

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from geolift.auxiliary import fn_treatment
from geolift.synth_control import AugSynth


# ---------------------------------------------------------------------------
# Type-of-test helpers (mirrors type_of_test in R)
# ---------------------------------------------------------------------------

def type_of_test(side_of_test: str = "two_sided", alternative_hypothesis: str = None):
    """Return the test statistic function used for conformal inference."""
    if side_of_test == "two_sided":
        return lambda x: np.sum(np.abs(x))
    elif side_of_test == "one_sided":
        if alternative_hypothesis is None:
            raise ValueError(
                "If running a one sided test, please define alternative_hypothesis. "
                "Either 'positive' or 'negative'."
            )
        alt = alternative_hypothesis.lower()
        if alt == "negative":
            return lambda x: -np.sum(x)
        elif alt == "positive":
            return lambda x: np.sum(x)
        else:
            raise ValueError("Please define a valid alternative_hypothesis: 'Negative' or 'Positive'.")
    else:
        raise ValueError("Please define a valid side_of_test: 'one_sided' or 'two_sided'.")


# ---------------------------------------------------------------------------
# ASCMExecution — thin wrapper around AugSynth matching R's return signature
# ---------------------------------------------------------------------------

def ASCMExecution(
    data: pd.DataFrame,
    treatment_locations: List[str],
    treatment_start_time: int,
    treatment_end_time: int,
    Y_id: str = "Y",
    time_id: str = "time",
    location_id: str = "location",
    X: List[str] = None,
    model: str = "none",
    fixed_effects: bool = True,
) -> dict:
    """
    Execute the Augmented Synthetic Control Model.

    Returns
    -------
    dict with keys: augsynth_model, data, treatment_locations
    """
    if X is None:
        X = []

    df = data.rename(columns={time_id: "time", Y_id: "Y", location_id: "location"}).copy()
    df["location"] = df["location"].str.lower()
    df = df[df["time"] <= treatment_end_time]

    treatment_locations = [loc.lower() for loc in treatment_locations]
    geo_data = fn_treatment(df, treatment_locations, treatment_start_time, treatment_end_time)

    augsynth_model = AugSynth(
        data=geo_data,
        treatment_start_time=treatment_start_time,
        model=model,
        fixed_effects=fixed_effects,
        X=X,
    )

    return {
        "augsynth_model": augsynth_model,
        "data": geo_data,
        "treatment_locations": treatment_locations,
    }


# ---------------------------------------------------------------------------
# GeoLiftResult dataclass — mirrors the R GeoLift S3 object
# ---------------------------------------------------------------------------

@dataclass
class GeoLiftResult:
    """Holds all results of a GeoLift inference run."""

    results: AugSynth
    inference: pd.DataFrame          # ATT, Perc.Lift, pvalue, CIs
    data: pd.DataFrame
    y_obs: np.ndarray
    y_hat: np.ndarray
    ATT: np.ndarray
    ATT_se: np.ndarray
    TreatmentStart: int
    TreatmentEnd: int
    test_id: pd.DataFrame            # loc_id, name
    incremental: float
    Y_id: str
    summary: dict
    ConfidenceIntervals: bool
    lower_bound: float
    upper_bound: float
    df_weights: pd.DataFrame
    stat_test: str

    def __repr__(self):
        return self._format_print()

    def _format_print(self):
        pval = self.inference["pvalue"].iloc[0]
        if pval < 0.05:
            sig = "The results are significant at a 95% level."
        elif pval < 0.10:
            sig = "The results are significant at a 90% level."
        elif pval < 0.20:
            sig = "The results are significant at a 80% level."
        else:
            sig = "The results are not statistically significant."

        stat = self.stat_test.upper()
        if stat == "TOTAL":
            test_type = "TWO-SIDED LIFT TEST"
        elif stat == "POSITIVE":
            test_type = "ONE-SIDED POSITIVE LIFT TEST"
        else:
            test_type = "ONE-SIDED NEGATIVE LIFT TEST"

        n_periods = self.TreatmentEnd - self.TreatmentStart + 1
        lines = [
            "\nGeoLift Output\n",
            f"Test results for {n_periods} treatment periods, "
            f"from time-stamp {self.TreatmentStart} to {self.TreatmentEnd} for test markets:",
        ]
        for i, name in enumerate(self.test_id["name"].tolist()):
            lines.append(f"{i+1} {name.upper()}")

        lines += [
            "##################################",
            "#####     Test Statistics    #####",
            "##################################\n",
            f"Percent Lift: {round(self.inference['Perc.Lift'].iloc[0], 3)}%\n",
            f"Incremental {self.Y_id}: {round(self.incremental, 0)}\n",
        ]
        if self.ConfidenceIntervals:
            alpha = self.summary.get("alpha", 0.1)
            lines.append(
                f"{round((1-alpha)*100)}% Confidence Interval: "
                f"({round(self.lower_bound, 3)}, {round(self.upper_bound, 3)})\n"
            )
        lines += [
            f"Average Estimated Treatment Effect (ATT): {round(self.inference['ATT'].iloc[0], 3)}\n",
            f"{sig} ({test_type})\n",
            f"There is a {round(100*pval, 2)}% chance of observing an effect this large "
            "or larger assuming treatment effect is zero.",
        ]
        return "\n".join(lines)

    def summary_print(self):
        """Print the full summary (mirrors R's summary.GeoLift / print.summary.GeoLift)."""
        att_est = self.inference["ATT"].iloc[0]
        perc_lift = self.inference["Perc.Lift"].iloc[0]
        pvalue = self.inference["pvalue"].iloc[0]
        l2 = self.results.l2_imbalance
        sl2 = self.results.scaled_l2_imbalance
        bias = float(np.mean(self.summary.get("bias_est", [0])))
        alpha = self.summary.get("alpha", 0.1)

        print("\nGeoLift Results Summary\n")
        print("##################################")
        print("#####     Test Statistics    #####")
        print("##################################\n")
        print(f"* Average ATT: {round(att_est, 3)}")
        print(f"* Percent Lift: {round(perc_lift, 2)}%")
        print(f"* Incremental {self.Y_id}: {round(self.incremental, 0)}")
        print(f"* P-value: {round(pvalue, 2)}")
        if self.ConfidenceIntervals:
            print(
                f"* {round((1-alpha)*100)}% Confidence Interval: "
                f"({round(self.lower_bound, 3)}, {round(self.upper_bound, 3)})"
            )
        print("\n##################################")
        print("#####   Balance Statistics   #####")
        print("##################################\n")
        print(f"* L2 Imbalance: {round(l2, 3)}")
        print(f"* Scaled L2 Imbalance: {round(sl2, 4)}")
        print(f"* Percent improvement from naive model: {round((1 - sl2)*100, 2)}%")
        print(f"* Average Estimated Bias: {round(bias, 3)}")
        print("\n##################################")
        print("#####     Model Weights      #####")
        print("##################################\n")
        print(f"* Prognostic Function: {self.results.model.upper()}")
        print("\n* Model Weights:")
        sorted_w = self.df_weights.reindex(
            self.df_weights["weight"].abs().sort_values(ascending=False).index
        )
        for _, row in sorted_w.iterrows():
            if abs(round(row["weight"], 4)) >= 0.0001:
                print(f" * {row['location']}: {round(row['weight'], 4)}")


# ---------------------------------------------------------------------------
# ConfIntervals — mirrors R's ConfIntervals()
# ---------------------------------------------------------------------------

def ConfIntervals(
    augsynth: AugSynth,
    treatment_start_time: int,
    treatment_end_time: int,
    alpha: float,
    stat_func,
    method: str = "conformal",
    grid_size: int = 250,
    conformal_type: str = "iid",
    ns: int = 1000,
) -> Tuple[float, float]:
    """
    Compute confidence intervals for the aggregate ATT.

    Methods:
      - "conformal" : grid inversion of conformal p-value
      - "jackknife+" : jackknife SE-based CI
    """
    if method == "jackknife+":
        se = augsynth._jackknife_se()
        avg_att = float(np.mean(augsynth.att_))
        z = _z_from_alpha(alpha)
        return avg_att - z * se, avg_att + z * se

    # Conformal CI via grid inversion
    att_post = augsynth.att_
    post_sd = float(np.sqrt(np.mean(att_post ** 2)))
    avg_att = float(np.mean(att_post))

    grid = np.linspace(avg_att - 6 * post_sd, avg_att + 6 * post_sd, grid_size)
    grid = np.concatenate([[0.0], grid])

    pvalues = np.array([
        augsynth._compute_permutation_pvalue(
            stat_func=stat_func,
            conformal_type=conformal_type,
            ns=ns,
            h0=null,
        )
        for null in grid
    ])

    accepted = grid[pvalues >= alpha]
    if len(accepted) == 0:
        # Fall back to jackknife+
        se = augsynth._jackknife_se()
        z = _z_from_alpha(alpha)
        print("Conformal method of Confidence Interval calculation unsuccessful. "
              "Changing CI calculation method to jackknife+.")
        return avg_att - z * se, avg_att + z * se

    return float(accepted.min()), float(accepted.max())


def _z_from_alpha(alpha: float) -> float:
    from scipy.stats import norm
    return float(norm.ppf(1 - alpha / 2))


# ---------------------------------------------------------------------------
# GeoLift — main inference function (mirrors R's GeoLift())
# ---------------------------------------------------------------------------

def GeoLift(
    data: pd.DataFrame,
    locations: List[str],
    treatment_start_time: int,
    treatment_end_time: int,
    Y_id: str = "Y",
    time_id: str = "time",
    location_id: str = "location",
    X: List[str] = None,
    alpha: float = 0.1,
    model: str = "none",
    fixed_effects: bool = True,
    ConfidenceIntervals: bool = False,
    method: str = "conformal",
    grid_size: int = 250,
    stat_test: str = "Total",
    conformal_type: str = "iid",
    ns: int = 1000,
) -> GeoLiftResult:
    """
    GeoLift inference calculation.

    Runs the Augmented Synthetic Control Method on panel data to estimate
    the causal effect (lift) of an advertising campaign.

    Parameters
    ----------
    data : pd.DataFrame
        Output of GeoDataRead().
    locations : list of str
        Test location names.
    treatment_start_time : int
        Time index of treatment start (inclusive).
    treatment_end_time : int
        Time index of treatment end (inclusive).
    Y_id : str
        Outcome column name.
    time_id : str
        Time column name.
    location_id : str
        Location column name.
    X : list of str
        Covariate column names.
    alpha : float
        Significance level (default 0.1).
    model : str
        "none", "ridge", "gsyn", or "best".
    fixed_effects : bool
        Include unit fixed effects.
    ConfidenceIntervals : bool
        Compute confidence intervals.
    method : str
        "conformal" or "jackknife+".
    grid_size : int
        Grid points for conformal CI inversion.
    stat_test : str
        "Total" (two-sided), "Positive", or "Negative".
    conformal_type : str
        "iid" or "block".
    ns : int
        Number of permutation resamples.

    Returns
    -------
    GeoLiftResult
    """
    if X is None:
        X = []

    # ---- Model selection mode ----
    if model.lower() == "best":
        model = _select_best_model(
            data, locations, treatment_start_time, treatment_end_time,
            Y_id, time_id, location_id, X, fixed_effects
        )

    # ---- Fit ASCM ----
    ascm_result = ASCMExecution(
        data=data,
        treatment_locations=locations,
        treatment_start_time=treatment_start_time,
        treatment_end_time=treatment_end_time,
        Y_id=Y_id,
        time_id=time_id,
        location_id=location_id,
        X=X,
        model=model,
        fixed_effects=fixed_effects,
    )

    augsyn: AugSynth = ascm_result["augsynth_model"]
    data_aux: pd.DataFrame = ascm_result["data"]
    locations = ascm_result["treatment_locations"]

    # ---- Determine test statistic ----
    stat_test_lower = stat_test.lower()
    if stat_test_lower == "total":
        side = "two_sided"
        alt = None
    elif stat_test_lower in ("negative", "positive"):
        side = "one_sided"
        alt = stat_test_lower
    else:
        raise ValueError("stat_test must be one of {'total', 'negative', 'positive'}.")

    stat_func = type_of_test(side_of_test=side, alternative_hypothesis=alt)

    # ---- Summary ----
    sum_augsyn = augsyn.summary(
        alpha=alpha,
        stat_func=stat_func,
        conformal_type=conformal_type,
        ns=ns,
    )

    # ---- Confidence Intervals ----
    if not ConfidenceIntervals:
        ci = (float("nan"), float("nan"))
    else:
        if stat_test_lower != "total":
            method = "conformal"
        ci = ConfIntervals(
            augsynth=augsyn,
            treatment_start_time=treatment_start_time,
            treatment_end_time=treatment_end_time,
            alpha=alpha,
            stat_func=stat_func,
            method=method.lower(),
            grid_size=grid_size,
            conformal_type=conformal_type,
            ns=ns,
        )

    # ---- Extract predictions ----
    treated_idx = augsyn.treated_idx_
    y_hat = augsyn.predict(att=False)
    ATT = augsyn.predict(att=True)

    # Observed outcome for treated units — add back unit mean to match original scale
    # (Y_wide_ is demeaned when fixed_effects=True; predict() already adds mean back)
    Y_wide = augsyn.Y_wide_
    times = augsyn.times_
    t0 = augsyn.t0_
    mean_treated = float(augsyn._unit_means[treated_idx].mean())

    if len(treated_idx) == 1:
        y_obs_arr = np.concatenate([
            Y_wide[treated_idx[0], :t0],
            Y_wide[treated_idx[0], t0:]
        ]) + mean_treated
    else:
        y_obs_arr = np.concatenate([
            Y_wide[treated_idx, :t0].mean(axis=0),
            Y_wide[treated_idx, t0:].mean(axis=0),
        ]) + mean_treated

    # ATT standard error (per period)
    ATT_se = sum_augsyn["att"]["Std.Error"].values if "Std.Error" in sum_augsyn["att"] else np.array([0.0])

    # Lift calculation — use original-scale predictions (predict adds back unit mean)
    T_post_len = len(augsyn._synth_post)
    pred_conversions_orig = augsyn.predict(att=False)[t0:]   # original scale
    synth_post_orig = float(pred_conversions_orig.sum())

    if len(treated_idx) == 1:
        obs_post_orig = float(Y_wide[treated_idx[0], t0:].sum()) + mean_treated * T_post_len
    else:
        obs_post_orig = float(Y_wide[treated_idx, t0:].mean(axis=0).sum()) + mean_treated * T_post_len

    if abs(synth_post_orig) < 1e-12:
        lift = 0.0
    else:
        lift = (obs_post_orig - synth_post_orig) / abs(synth_post_orig)

    # Incremental uses demeaned values (ATT differences are scale-invariant,
    # so demeaning cancels out in the subtraction)
    synth_post_demeaned = float(augsyn._synth_post.sum())
    n_treated = len(treated_idx)
    n_periods = treatment_end_time - treatment_start_time + 1
    incremental = float(Y_wide[treated_idx, t0:].sum() - synth_post_demeaned * n_treated)

    # ---- Inference DataFrame ----
    mean_att = float(sum_augsyn["average_att"]["Estimate"])
    se = float(sum_augsyn["average_att"]["Std.Error"])
    pvalue = float(sum_augsyn["average_att"]["p_val"])

    inference_df = pd.DataFrame([{
        "ATT": mean_att,
        "Perc.Lift": 100 * round(lift, 3),
        "pvalue": pvalue,
        "Lower.Conf.Int": ci[0],
        "Upper.Conf.Int": ci[1],
    }])

    # ---- Test location metadata ----
    locs_id = pd.DataFrame({
        "loc_id": list(range(len(treated_idx))),
        "name": [augsyn.units_[i] for i in treated_idx],
    })

    # ---- Weights DataFrame ----
    df_weights = pd.DataFrame({
        "location": augsyn.weights_.index.tolist(),
        "weight": augsyn.weights_.values.tolist(),
    })

    # ---- Confidence bounds on incremental scale ----
    n_factor = n_periods * n_treated
    lower_bound = ci[0] * n_factor if not np.isnan(ci[0]) else float("nan")
    upper_bound = ci[1] * n_factor if not np.isnan(ci[1]) else float("nan")

    return GeoLiftResult(
        results=augsyn,
        inference=inference_df,
        data=data_aux,
        y_obs=y_obs_arr,
        y_hat=y_hat,
        ATT=ATT,
        ATT_se=ATT_se,
        TreatmentStart=treatment_start_time,
        TreatmentEnd=treatment_end_time,
        test_id=locs_id,
        incremental=incremental,
        Y_id=Y_id,
        summary=sum_augsyn,
        ConfidenceIntervals=ConfidenceIntervals,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        df_weights=df_weights,
        stat_test=stat_test,
    )


def _select_best_model(
    data, locations, treatment_start_time, treatment_end_time,
    Y_id, time_id, location_id, X, fixed_effects
) -> str:
    """Select model with lowest scaled L2 imbalance."""
    candidates = ["none", "ridge"]
    if len(locations) > 1:
        candidates.append("gsyn")

    best_model = "none"
    best_score = float("inf")

    for prog in candidates:
        try:
            res = ASCMExecution(
                data=data,
                treatment_locations=locations,
                treatment_start_time=treatment_start_time,
                treatment_end_time=treatment_end_time,
                Y_id=Y_id,
                time_id=time_id,
                location_id=location_id,
                X=X,
                model=prog,
                fixed_effects=fixed_effects,
            )
            score = res["augsynth_model"].scaled_l2_imbalance
            if score < best_score:
                best_score = score
                best_model = prog
        except Exception:
            pass

    print(f"Selected {best_model.upper()} as best model.")
    return best_model


# ---------------------------------------------------------------------------
# cumulative_lift — mirrors R's cumulative_lift()
# ---------------------------------------------------------------------------

def cumulative_lift(
    data: pd.DataFrame,
    locations: List[str],
    treatment_start_time: int,
    treatment_end_time: int,
    location_id: str = "location",
    time_id: str = "time",
    Y_id: str = "Y",
    X: List[str] = None,
    alpha: float = 0.1,
    model: str = "none",
    fixed_effects: bool = True,
    method: str = "conformal",
    grid_size: int = 250,
    stat_test: str = "Total",
    conformal_type: str = "iid",
    ns: int = 1000,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """
    Calculate cumulative lift with each passing treatment period.

    Parameters
    ----------
    n_jobs : int
        Number of parallel workers. -1 = all CPU cores. 1 = sequential.

    Returns
    -------
    pd.DataFrame with columns:
        Time, att, att_lb, att_ub, incremental, incremental_lb, incremental_ub
    """
    import joblib
    import threading

    if X is None:
        X = []

    periods = list(range(treatment_start_time + 1, treatment_end_time + 1))
    total = len(periods)
    print(f"Starting cumulative lift ({total} iterations, n_jobs={n_jobs}).")

    _counter = {"done": 0}
    _lock = threading.Lock()

    def _run_one(end_period):
        gl = GeoLift(
            data=data,
            locations=locations,
            treatment_start_time=treatment_start_time,
            treatment_end_time=end_period,
            location_id=location_id,
            time_id=time_id,
            Y_id=Y_id,
            ConfidenceIntervals=True,
            X=X,
            alpha=alpha,
            model=model,
            fixed_effects=fixed_effects,
            method=method,
            grid_size=grid_size,
            stat_test=stat_test,
            conformal_type=conformal_type,
            ns=ns,
        )
        row = {
            "Time": end_period,
            "att": gl.inference["ATT"].iloc[0],
            "att_lb": gl.inference["Lower.Conf.Int"].iloc[0],
            "att_ub": gl.inference["Upper.Conf.Int"].iloc[0],
            "incremental": gl.incremental,
            "incremental_lb": gl.lower_bound,
            "incremental_ub": gl.upper_bound,
        }
        with _lock:
            _counter["done"] += 1
            done = _counter["done"]
            bar = "#" * done + "-" * (total - done)
            print(f"  [{bar}] {done}/{total}  (period {end_period})", flush=True)
        return row

    results = joblib.Parallel(n_jobs=n_jobs, backend="threading")(
        joblib.delayed(_run_one)(p) for p in periods
    )
    rows = sorted(results, key=lambda r: r["Time"])
    cumdf = pd.DataFrame(rows)

    # Prepend zeros for pre-treatment periods
    pre_rows = pd.DataFrame({
        "Time": list(range(1, treatment_start_time + 1)),
        "att": 0.0,
        "att_lb": 0.0,
        "att_ub": 0.0,
        "incremental": 0.0,
        "incremental_lb": 0.0,
        "incremental_ub": 0.0,
    })

    return pd.concat([pre_rows, cumdf], ignore_index=True)
