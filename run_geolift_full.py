"""
Run GeoLift on geolift_full.csv — edit the CONFIG block below, then run.

R equivalent:
    GeoTestData <- GeoDataRead(data, date_id, location_id, Y_id, X, format, summary)
    GeoTest     <- GeoLift(data, locations, treatment_start_time, treatment_end_time, X, ...)
"""
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── CONFIG — edit these ───────────────────────────────────────────────────────

HERE                 = os.path.dirname(os.path.abspath(__file__))
DATA_PATH            = os.path.join(HERE, "geolift_full.csv")
TEST_LOCS            = ["loc_01"]
TREATMENT_START_DATE = "2025-03-14"   # first day of treatment
TREATMENT_END_DATE   = "2025-03-28"   # last day of treatment (or None = last date in data)

# Covariates (X) — R equivalent: X = c("col1", "col2")
# Must be column names present in the CSV. Use [] if no covariates are available.
# In R, covariates are passed to the augsynth prognostic function (ridge/gsyn);
# in this Python port they are appended to the SCM matching matrix — at model="none"
# they improve the synthetic control weights; at "ridge"/"gsyn" they also enter
# the augmentation step.
# IMPORTANT: the same X columns must be passed to both GeoDataRead and GeoLift.
X_COVARIATES         = []   # e.g. ["impressions", "spend"] if those columns exist in the CSV

# ─────────────────────────────────────────────────────────────────────────────

from geolift.pre_processing import GeoDataRead

raw = pd.read_csv(DATA_PATH)
print(f"Loaded {len(raw)} rows, columns: {list(raw.columns)}")

# ── 1. GeoDataRead ────────────────────────────────────────────────────────────
# R: GeoTestData <- GeoDataRead(
#       data          = GeoLift_PreTest,   # raw data frame
#       date_id       = "date",            # name of the date column
#       location_id   = "location",        # name of the geo-unit column
#       Y_id          = "Y",              # name of the KPI / outcome column
#       X             = c(),               # vector of covariate column names (empty = none)
#       format        = "yyyy-mm-dd",      # date format — only dd/mm/yyyy or yyyy/mm/dd
#       summary       = TRUE               # whether to print a data summary
#    )
geo = GeoDataRead(
    data        = raw,
    date_id     = "date",        # date column (string)
    location_id = "location",    # geo-unit column
    Y_id        = "Y",           # KPI column (e.g. sales, conversions)
    X           = X_COVARIATES,  # list of covariate column names; [] = no covariates
    format      = "yyyy-mm-dd",  # date format in the CSV; American format mm/dd/yyyy is rejected
    summary     = True,          # prints: number of locations, time periods, dropped rows
)

# Auto-map dates to integer periods
date_map = (
    raw[["date"]].drop_duplicates()
    .sort_values("date").reset_index(drop=True)
    .assign(time=lambda df: range(1, len(df) + 1))
)
all_dates = date_map["date"].tolist()

def _date_to_period(date_str, label):
    matches = date_map.loc[date_map["date"] == date_str, "time"]
    if matches.empty:
        raise ValueError(
            f"{label} '{date_str}' not found in data.\n"
            f"Available dates: {all_dates[0]} ... {all_dates[-1]}"
        )
    return int(matches.values[0])

t_start = _date_to_period(TREATMENT_START_DATE, "TREATMENT_START_DATE")
t_end   = _date_to_period(
    TREATMENT_END_DATE if TREATMENT_END_DATE else all_dates[-1],
    "TREATMENT_END_DATE"
)
print(f"\nTreatment: {TREATMENT_START_DATE} -- {TREATMENT_END_DATE}  "
      f"(periods {t_start}--{t_end}, {t_end - t_start + 1} periods)")

# ── 2. GeoLift inference ──────────────────────────────────────────────────────
# R: GeoTest <- GeoLift(
#       data                 = GeoTestData,     # output of GeoDataRead
#       treatment_start_time = 91,              # first treatment period (int)
#       treatment_end_time   = 105,             # last treatment period (int)
#       locations            = c("chicago"),    # vector of test location names
#       Y_id                 = "Y",             # KPI column name
#       time_id              = "time",          # time column name
#       location_id          = "location",      # geo-unit column name
#       X                    = c(),             # same covariates as in GeoDataRead!
#       model                = "none",          # "none" | "ridge" | "gsyn" | "best"
#                                               #   "none"  = pure SCM, no augmentation
#                                               #   "ridge" = SCM + Ridge bias correction
#                                               #   "gsyn"  = SCM + Generalized Synth Control
#                                               #   "best"  = auto-select model by L2 imbalance
#       fixed_effects        = TRUE,            # unit-level demeaning (recommended)
#       alpha                = 0.1,             # significance level (0.1 = 90% CI)
#       ConfidenceIntervals  = FALSE,           # whether to compute CIs (slow!)
#       conformal_type       = "iid",           # "iid" (random) | "block" (time-block)
#       ns                   = 1000             # number of permutations; more = more precise p-value
#    )

from geolift.post_test_analysis import GeoLift, cumulative_lift as compute_cum_lift

print("\nRunning GeoLift inference...")
result = GeoLift(
    data                 = geo,          # output of GeoDataRead
    locations            = TEST_LOCS,    # list of test locations (must exist in data)
    treatment_start_time = t_start,      # first treatment period (integer)
    treatment_end_time   = t_end,        # last treatment period (integer)
    Y_id                 = "Y",          # KPI column
    time_id              = "time",       # time column (integers 1, 2, 3, ...)
    location_id          = "location",   # geo-unit column
    X                    = X_COVARIATES, # same covariates as in GeoDataRead!
    model                = "none",       # "none" / "ridge" / "gsyn" / "best"
    fixed_effects        = True,         # unit fixed effects (subtracts unit mean)
    alpha                = 0.05,         # significance level — 0.05 = 95% CI
    ConfidenceIntervals  = False,        # True = compute CIs (significantly slower)
    conformal_type       = "iid",        # permutation type: "iid" or "block"
    ns                   = 200,          # number of permutations (more = slower, more precise)
)

att       = result.inference["ATT"].iloc[0]
perc_lift = result.inference["Perc.Lift"].iloc[0]
pvalue    = result.inference["pvalue"].iloc[0]
lb        = result.inference["Lower.Conf.Int"].iloc[0]
ub        = result.inference["Upper.Conf.Int"].iloc[0]

print(f"\n{'='*50}")
print(f"  ATT         : {att:.4f}")
print(f"  Perc.Lift   : {perc_lift:.1f}%")
print(f"  p-value     : {pvalue:.4f}")
print(f"  Incremental : {result.incremental:.2f}")
print(f"  95% CI      : [{lb:.4f}, {ub:.4f}]")
print(f"{'='*50}\n")

# ── 3. Cumulative lift ────────────────────────────────────────────────────────
# R: cumulative_lift(
#       data                 = GeoTestData,
#       locations            = c("chicago"),
#       treatment_start_time = 91,
#       treatment_end_time   = 105,
#       X                    = c(),        # same covariates as above
#       model                = "none",
#       fixed_effects        = TRUE,
#       alpha                = 0.1,
#       ns                   = 40          # ns can be lower here for speed
#    )

print("Running cumulative lift...")
cum_df = compute_cum_lift(
    data                 = geo,          # output of GeoDataRead
    locations            = TEST_LOCS,    # list of test locations
    treatment_start_time = t_start,      # first treatment period
    treatment_end_time   = t_end,        # last treatment period
    Y_id                 = "Y",
    time_id              = "time",
    location_id          = "location",
    X                    = X_COVARIATES, # same covariates as above
    model                = "none",       # must match the model used in GeoLift above
    fixed_effects        = True,
    alpha                = 0.05,
    ns                   = 20,           # lower ns = faster; CI bands less precise but curve shape is correct
)

# ── 4. Plots ──────────────────────────────────────────────────────────────────

from geolift.plots import GeoPlot, plot_GeoLift, plot_cumulative_lift

fig = plt.figure(figsize=(18, 20))
gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

# Panel 1 — all markets time series
ax1 = fig.add_subplot(gs[0, :])
GeoPlot(geo, treatment_start=t_start, KPI_id="Y", ax=ax1)
ax1.set_title(f"All Markets — Time Series  (dashed = treatment start {TREATMENT_START_DATE})")

# Panel 2 — Lift
ax2 = fig.add_subplot(gs[1, 0])
plot_GeoLift(result, type="Lift",
             treatment_end_date=TREATMENT_END_DATE,
             title=f"Lift  |  {perc_lift:.1f}%  |  p = {pvalue:.4f}",
             ax=ax2)

# Panel 3 — ATT per period
ax3 = fig.add_subplot(gs[1, 1])
plot_GeoLift(result, type="ATT",
             treatment_end_date=TREATMENT_END_DATE,
             title="ATT per Period", ax=ax3)

# Panel 4 — Incrementality bars
ax4 = fig.add_subplot(gs[2, 0])
plot_GeoLift(result, type="Incrementality",
             treatment_end_date=TREATMENT_END_DATE,
             title="Daily Incrementality", ax=ax4)

# Panel 5 — Cumulative lift
ax5 = fig.add_subplot(gs[2, 1])
plot_cumulative_lift(cum_df, treatment_start=t_start,
                     treatment_end=t_end, Y_id="Y", ax=ax5)

sig = "significant (p<0.05)" if pvalue < 0.05 else ("significant (p<0.10)" if pvalue < 0.10 else "not significant")
fig.suptitle(
    f"GeoLift — geolift_full.csv  |  Test: {', '.join(TEST_LOCS)}  |  "
    f"Lift: {perc_lift:.1f}%  |  {sig}",
    fontsize=13, fontweight="bold", y=0.98,
)

out = os.path.join(HERE, "geolift_full_results.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved: {out}")
print("Done.")


# =============================================================================
# EXAMPLE WITH COVARIATES — how to run with X when extra columns exist in the CSV
# =============================================================================
#
# Assume the CSV has columns: date, location, Y, impressions, spend
#
# STEP 1 — set CONFIG:
#   X_COVARIATES = ["impressions", "spend"]
#
# STEP 2 — GeoDataRead aggregates covariates by sum per (location, time):
#   geo = GeoDataRead(
#       data        = raw,
#       date_id     = "date",
#       location_id = "location",
#       Y_id        = "Y",
#       X           = ["impressions", "spend"],   # R: X = c("impressions", "spend")
#       format      = "yyyy-mm-dd",
#       summary     = True,
#   )
#   # Output: DataFrame with columns [location, time, Y, impressions, spend]
#
# STEP 3 — GeoLift receives the same covariates:
#   result = GeoLift(
#       data                 = geo,
#       locations            = ["warsaw"],
#       treatment_start_time = t_start,
#       treatment_end_time   = t_end,
#       X                    = ["impressions", "spend"],   # R: X = c("impressions", "spend")
#       model                = "ridge",   # with covariates, "ridge" or "gsyn" is recommended
#       fixed_effects        = True,
#       alpha                = 0.05,
#       ns                   = 500,
#   )
#
# BEHAVIOUR vs R:
#   In the original R package (augsynth): X enters the prognostic formula:
#     augsynth(Y ~ impressions + spend, location, time, t_int, data, progfunc="Ridge")
#   In this Python port: X is appended to the SCM matching matrix (Z0/Z1),
#   which forces the synthetic control weights to also match on X values —
#   methodologically equivalent at model="none". At model="ridge"/"gsyn",
#   X also enters the augmentation step.
#
# RULE: X must be present in the CSV, passed to GeoDataRead AND to GeoLift — same names.
# =============================================================================
