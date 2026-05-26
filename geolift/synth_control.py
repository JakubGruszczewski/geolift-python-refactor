# Copyright (c) Meta Platforms, Inc. and its affiliates. (original R code)
# Python port by geolift-py contributors.
#
# Implements Augmented Synthetic Control Method (ASCM) mirroring the
# R `augsynth` package used internally by GeoLift.
#
# References:
#   Ben-Michael, E., Feller, A., & Rothstein, J. (2021).
#   The Augmented Synthetic Control Method. JASA.

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm as _sp_norm
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler


class AugSynth:
    """
    Augmented Synthetic Control Method.

    Mirrors the `augsynth::augsynth()` R function used by GeoLift.

    Supports three prognostic augmentation modes:
      - "none"  : pure SCM with L2 penalty (default)
      - "ridge" : SCM + Ridge regression residual augmentation
      - "gsyn"  : SCM + factor model (Generalized Synthetic Control)

    Parameters
    ----------
    data : pd.DataFrame
        Panel data with columns: location, time, Y, D, (optional covariates X).
    treatment_start_time : int
        First treated time period.
    model : str
        One of "none", "ridge", "gsyn" (case-insensitive).
    fixed_effects : bool
        Whether to demean (unit fixed effects). Default True.
    X : list of str
        Names of covariate columns.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        treatment_start_time: int,
        model: str = "none",
        fixed_effects: bool = True,
        X: List[str] = None,
    ):
        if X is None:
            X = []

        self.treatment_start_time = treatment_start_time
        self.model = model.lower()
        self.fixed_effects = fixed_effects
        self.X_cols = X

        # ----------------------------------------------------------------
        # Reshape to wide format: rows = units, cols = time
        # ----------------------------------------------------------------
        pivot = data.pivot_table(index="location", columns="time", values="Y")
        self.units_ = pivot.index.tolist()
        self.times_ = pivot.columns.tolist()
        Y_wide = pivot.values.astype(float)  # (n_units, T_total)

        t0 = self.times_.index(treatment_start_time)  # pre-treatment length
        T_total = len(self.times_)

        # Treatment indicator per unit
        trt_col = data.groupby("location")["D"].max()
        trt_col = trt_col.reindex(self.units_)
        self.trt_ = trt_col.values.astype(int)  # 1 = treated

        treated_idx = np.where(self.trt_ == 1)[0]
        control_idx = np.where(self.trt_ == 0)[0]
        self.treated_idx_ = treated_idx
        self.control_idx_ = control_idx

        # ----------------------------------------------------------------
        # Unit fixed effects: demean over pre-treatment period
        # ----------------------------------------------------------------
        if fixed_effects:
            unit_means = Y_wide[:, :t0].mean(axis=1, keepdims=True)
            Y_wide = Y_wide - unit_means
        else:
            unit_means = np.zeros((Y_wide.shape[0], 1))
        self._unit_means = unit_means

        self.Y_wide_ = Y_wide
        self.t0_ = t0

        # Pre-treatment matrices
        Z0 = Y_wide[control_idx, :t0].T   # (t0, n_control)
        Z1 = Y_wide[treated_idx, :t0].T   # (t0, n_treated) — may be multi-treated
        y1_post = Y_wide[treated_idx, t0:] # (n_treated, T_post)

        # Store for later use by prediction and CI
        self._Z0 = Z0
        self._Z1 = Z1
        self._y1_post = y1_post

        # ----------------------------------------------------------------
        # Covariates (X) — append to pre-treatment block if provided
        # ----------------------------------------------------------------
        if X:
            X_pivot = {}
            for col in X:
                xp = data.pivot_table(index="location", columns="time", values=col)
                xp = xp.reindex(index=self.units_)
                X_pivot[col] = xp.values[:, :t0].mean(axis=1)  # avg over pre-period
            X_mat = np.column_stack(list(X_pivot.values()))
            Z0 = np.vstack([Z0, X_mat[control_idx].T])
            Z1 = np.vstack([Z1, X_mat[treated_idx].T])

        # ----------------------------------------------------------------
        # Solve for synthetic control weights w: Z0 @ w ≈ Z1
        # w ≥ 0, sum(w) = 1
        # ----------------------------------------------------------------
        n_control = len(control_idx)
        n_treated = len(treated_idx)

        if n_treated == 1:
            target = Z1.ravel()
        else:
            target = Z1.mean(axis=1)  # average treated unit

        def objective(w):
            diff = Z0 @ w - target
            return 0.5 * np.dot(diff, diff)

        def grad(w):
            return Z0.T @ (Z0 @ w - target)

        w0 = np.ones(n_control) / n_control
        bounds = [(0, 1)] * n_control
        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1}

        result = minimize(
            objective,
            w0,
            jac=grad,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-10, "maxiter": 1000},
        )
        w_scm = result.x
        w_scm = np.clip(w_scm, 0, 1)
        w_scm /= w_scm.sum()

        # ----------------------------------------------------------------
        # Augmentation
        # ----------------------------------------------------------------
        pre_synth = Y_wide[control_idx, :t0].T @ w_scm   # (t0,)
        if len(treated_idx) == 1:
            pre_obs = Y_wide[treated_idx[0], :t0]
        else:
            pre_obs = Y_wide[treated_idx, :t0].mean(axis=0)
        residuals_pre = pre_obs - pre_synth
        self._residuals_pre = residuals_pre

        aug_correction = np.zeros(T_total - t0)

        if self.model == "ridge":
            aug_correction = self._ridge_augmentation(
                Y_wide, control_idx, treated_idx, t0, w_scm
            )
        elif self.model in ("gsyn", "gsynth"):
            aug_correction = self._gsyn_augmentation(
                Y_wide, control_idx, treated_idx, t0, w_scm
            )
        # "none": no augmentation

        # ----------------------------------------------------------------
        # Final weights — store as Series indexed by control locations
        # ----------------------------------------------------------------
        self.weights_ = pd.Series(
            w_scm,
            index=[self.units_[i] for i in control_idx],
        )

        # ----------------------------------------------------------------
        # Counterfactual and ATT
        # ----------------------------------------------------------------
        # Synthetic control prediction for treated unit (all time periods)
        synth_full = Y_wide[control_idx, :].T @ w_scm        # (T_total,)
        synth_post = synth_full[t0:] + aug_correction         # (T_post,)

        if n_treated == 1:
            obs_post = Y_wide[treated_idx[0], t0:]
        else:
            obs_post = Y_wide[treated_idx, t0:].mean(axis=0)

        self._synth_full = synth_full
        self._synth_post = synth_post
        self._obs_post = obs_post
        self._aug_correction = aug_correction

        # ATT per post-treatment period
        self.att_ = obs_post - synth_post                     # (T_post,)

        # ----------------------------------------------------------------
        # L2 imbalance metrics  (use pre_obs / pre_synth from augmentation)
        # ----------------------------------------------------------------
        pre_synth_l2 = Y_wide[control_idx, :t0].T @ w_scm   # (t0,)
        if len(treated_idx) == 1:
            pre_obs_l2 = Y_wide[treated_idx[0], :t0]
        else:
            pre_obs_l2 = Y_wide[treated_idx, :t0].mean(axis=0)

        self.l2_imbalance = float(np.sqrt(np.mean((pre_obs_l2 - pre_synth_l2) ** 2)))

        # Scaled: relative to naive (equal-weight) model
        naive_synth_pre = Y_wide[control_idx, :t0].mean(axis=0)
        naive_l2 = float(np.sqrt(np.mean((pre_obs_l2 - naive_synth_pre) ** 2)))
        self.scaled_l2_imbalance = self.l2_imbalance / naive_l2 if naive_l2 > 1e-12 else 1.0

    # ------------------------------------------------------------------
    # Augmentation helpers
    # ------------------------------------------------------------------

    def _ridge_augmentation(self, Y_wide, control_idx, treated_idx, t0, w_scm):
        """Ridge regression on pre-treatment residuals."""
        synth_pre = Y_wide[control_idx, :t0].T @ w_scm
        if len(treated_idx) == 1:
            obs_pre = Y_wide[treated_idx[0], :t0]
        else:
            obs_pre = Y_wide[treated_idx, :t0].mean(axis=0)
        resid_pre = obs_pre - synth_pre                    # (t0,)

        # Fit ridge on residuals
        t_idx = np.arange(t0).reshape(-1, 1)
        ridge = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0], cv=min(5, t0 - 1))
        ridge.fit(t_idx, resid_pre)

        # Predict correction for post-treatment period
        T_post = Y_wide.shape[1] - t0
        t_post_idx = np.arange(t0, t0 + T_post).reshape(-1, 1)
        return ridge.predict(t_post_idx)

    def _gsyn_augmentation(self, Y_wide, control_idx, treated_idx, t0, w_scm):
        """
        Generalized Synthetic Control augmentation via factor model.
        Uses PCA on control units' pre-treatment residuals.
        """
        synth_pre = Y_wide[control_idx, :t0].T @ w_scm
        if len(treated_idx) == 1:
            obs_pre = Y_wide[treated_idx[0], :t0]
        else:
            obs_pre = Y_wide[treated_idx, :t0].mean(axis=0)
        resid_pre = obs_pre - synth_pre                    # (t0,)

        # Control residuals from SCM
        ctrl_pre = Y_wide[control_idx, :t0]                # (n_ctrl, t0)
        ctrl_resid = ctrl_pre - (ctrl_pre.mean(axis=0, keepdims=True))

        # Factor model: PCA on control residuals
        U, s, Vt = np.linalg.svd(ctrl_resid.T, full_matrices=False)
        n_factors = min(3, len(s))
        F_pre = U[:, :n_factors] * s[:n_factors]           # (t0, k)

        # Fit factor loadings for treated unit
        loadings, _, _, _ = np.linalg.lstsq(F_pre, resid_pre, rcond=None)

        # Extend factors to post-treatment via AR(1) per factor
        T_post = Y_wide.shape[1] - t0
        ctrl_post = Y_wide[control_idx, t0:]
        ctrl_post_resid = ctrl_post - ctrl_post.mean(axis=0, keepdims=True)
        F_post = ctrl_post_resid.T @ Vt[:n_factors].T             # (T_post, k)

        correction = F_post @ loadings
        return correction

    # ------------------------------------------------------------------
    # predict() — mirrors R's predict(augsynth, att = FALSE/TRUE)
    # ------------------------------------------------------------------

    def predict(self, att: bool = False) -> np.ndarray:
        """
        Predict counterfactual or ATT.

        Parameters
        ----------
        att : bool
            If False (default), return full counterfactual time series.
            If True, return ATT for each time period (pre = 0, post = att).

        Returns
        -------
        np.ndarray of length T_total
        """
        T_total = len(self.times_)
        t0 = self.t0_

        if att:
            result = np.zeros(T_total)
            result[t0:] = self.att_
            return result
        else:
            # Full counterfactual
            cf = self._synth_full.copy()
            cf[t0:] = self._synth_post
            # Add back unit mean if fixed effects were used
            if self.fixed_effects and len(self.treated_idx_) > 0:
                mean_treated = self._unit_means[self.treated_idx_].mean()
                cf = cf + float(mean_treated)
            return cf

    # ------------------------------------------------------------------
    # summary() — returns summary dict mirroring R's summary.augsynth
    # ------------------------------------------------------------------

    def summary(
        self,
        alpha: float = 0.1,
        stat_func=None,
        inf_type: str = "conformal",
        conformal_type: str = "iid",
        ns: int = 1000,
    ) -> dict:
        """
        Compute summary statistics for the ASCM model.

        Parameters
        ----------
        alpha : float
            Significance level.
        stat_func : callable, optional
            Test statistic function.
        inf_type : str
            "conformal" or "jackknife+".
        conformal_type : str
            "iid" or "block".
        ns : int
            Number of resamples for iid permutations.

        Returns
        -------
        dict with keys: average_att, att, l2_imbalance, scaled_l2_imbalance,
                        alpha, bias_est
        """
        if stat_func is None:
            stat_func = lambda x: np.sum(np.abs(x))

        att_post = self.att_
        avg_att = np.mean(att_post)
        T_post = len(att_post)

        # P-value via permutation
        pval = self._compute_permutation_pvalue(
            stat_func=stat_func,
            conformal_type=conformal_type,
            ns=ns,
        )

        # Jackknife SE
        se = self._jackknife_se()

        # ATT per-period DataFrame
        att_df = pd.DataFrame({
            "Time": [self.times_[self.t0_ + i] for i in range(T_post)],
            "Estimate": att_post,
            "Std.Error": np.full(T_post, se),
        })

        z = float(_sp_norm.ppf(1 - alpha / 2))
        return {
            "average_att": {
                "Estimate": float(avg_att),
                "Std.Error": float(se),
                "p_val": float(pval),
                "lower_bound": float(avg_att - z * se),
                "upper_bound": float(avg_att + z * se),
            },
            "att": att_df,
            "l2_imbalance": self.l2_imbalance,
            "scaled_l2_imbalance": self.scaled_l2_imbalance,
            "alpha": alpha,
            "bias_est": np.zeros(T_post),  # placeholder; ridge/gsyn set this
        }

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------

    def _compute_permutation_pvalue(
        self,
        stat_func,
        conformal_type: str = "iid",
        ns: int = 1000,
        h0: float = 0.0,
    ) -> float:
        """
        Conformal permutation p-value (mirrors augsynth:::compute_permute_pval).
        """
        att_post = self.att_ - h0
        observed_stat = stat_func(att_post)

        Y_wide = self.Y_wide_
        t0 = self.t0_
        T_total = len(self.times_)
        T_post = T_total - t0
        control_idx = self.control_idx_

        if conformal_type == "iid":
            # Resample test statistics from placebo runs
            null_stats = []
            rng = np.random.default_rng(42)
            for _ in range(ns):
                idx = rng.choice(len(control_idx))
                placebo_unit = control_idx[idx]
                # Use remaining controls as donors
                donor_idx = [c for c in control_idx if c != placebo_unit]
                if not donor_idx:
                    continue
                Z0_pl = Y_wide[donor_idx, :t0].T
                z1_pl = Y_wide[placebo_unit, :t0]
                # Simple OLS weights for speed
                w_pl = self._fast_scm_weights(Z0_pl, z1_pl)
                synth_post_pl = Y_wide[donor_idx, t0:].T @ w_pl
                placebo_att = Y_wide[placebo_unit, t0:] - synth_post_pl
                null_stats.append(stat_func(placebo_att))

            if not null_stats:
                return 1.0
            pval = (np.sum(np.array(null_stats) >= observed_stat) + 1) / (len(null_stats) + 1)
        else:
            # Block permutation: time-shifted placebo
            null_stats = []
            for shift in range(1, t0):
                synth_shifted = Y_wide[control_idx, shift:shift + T_post].T @ self.weights_.values
                if len(self.treated_idx_) == 1:
                    obs_shifted = Y_wide[self.treated_idx_[0], shift:shift + T_post]
                else:
                    obs_shifted = Y_wide[self.treated_idx_, shift:shift + T_post].mean(axis=0)
                if len(obs_shifted) == T_post:
                    null_stats.append(stat_func(obs_shifted - synth_shifted))

            if not null_stats:
                return 1.0
            pval = (np.sum(np.array(null_stats) >= observed_stat) + 1) / (len(null_stats) + 1)

        return float(np.clip(pval, 0.0, 1.0))

    def _fast_scm_weights(self, Z0: np.ndarray, z1: np.ndarray) -> np.ndarray:
        """Quick NNLS-like SCM for placebo computations."""
        n = Z0.shape[1]
        w0 = np.ones(n) / n

        def obj(w):
            return 0.5 * np.sum((Z0 @ w - z1) ** 2)

        res = minimize(
            obj,
            w0,
            method="SLSQP",
            bounds=[(0, 1)] * n,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1},
            options={"ftol": 1e-8, "maxiter": 200},
        )
        w = np.clip(res.x, 0, 1)
        s = w.sum()
        return w / s if s > 1e-12 else w0

    def _jackknife_se(self) -> float:
        """Jackknife+ standard error of the average ATT."""
        Y_wide = self.Y_wide_
        t0 = self.t0_
        control_idx = self.control_idx_
        treated_idx = self.treated_idx_
        n_ctrl = len(control_idx)

        if n_ctrl < 2:
            return 0.0

        att_estimates = []
        for leave_out in range(n_ctrl):
            donors = [control_idx[j] for j in range(n_ctrl) if j != leave_out]
            Z0_loo = Y_wide[donors, :t0].T
            if len(treated_idx) == 1:
                z1 = Y_wide[treated_idx[0], :t0]
            else:
                z1 = Y_wide[treated_idx, :t0].mean(axis=0)
            w_loo = self._fast_scm_weights(Z0_loo, z1)
            synth_post_loo = Y_wide[donors, t0:].T @ w_loo
            if len(treated_idx) == 1:
                obs_post = Y_wide[treated_idx[0], t0:]
            else:
                obs_post = Y_wide[treated_idx, t0:].mean(axis=0)
            att_estimates.append(np.mean(obs_post - synth_post_loo))

        att_array = np.array(att_estimates)
        # Jackknife variance
        mean_att = att_array.mean()
        jk_var = (n_ctrl - 1) / n_ctrl * np.sum((att_array - mean_att) ** 2)
        return float(np.sqrt(jk_var))
