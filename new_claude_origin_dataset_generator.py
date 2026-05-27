import numpy as np
import pandas as pd

# =============================================================================
# DATASET GENERATOR FOR GEOLIFT
# =============================================================================
# Generates a synthetic panel dataset that simulates a geo-based ad campaign.
# Produces two CSV files:
#   geolift_full.csv — full dataset (pre + post campaign) → use with GeoLift()
#   geolift_pre.csv  — pre-campaign only                  → use with GeoLiftMarketSelection()
#
# HOW IT WORKS:
#   All markets share a common trend + seasonality + weekends.
#   Each market has its own baseline level and sensitivity to the global trend.
#   During the campaign period, test markets get an artificial lift applied.
#   The goal: GeoLift should recover LIFT_EFFECT from the data.
# =============================================================================

# ── CONFIG ────────────────────────────────────────────────────────────────────

# Total number of markets (locations) in the dataset.
# More markets = better synthetic control fit.
N_LOCATIONS = 10

# Number of days BEFORE the campaign starts.
# Rule of thumb: at least 4-6x longer than the campaign itself.
# Longer pre-period = more accurate counterfactual.
N_DAYS_PRE = 72

# Number of days the campaign runs (post-period).
# This is the window GeoLift will evaluate.
N_DAYS_POST = 15

# Which markets received the campaign (treatment group).
# These are the markets where lift will be injected.
# All other markets act as the control group (no campaign).
TREATMENT_LOCATIONS = ["loc_01"]

# True lift injected into test markets during the campaign.
# 0.15 = 15% sales uplift caused by the campaign.
# After running GeoLift, Perc.Lift should be close to this number.
LIFT_EFFECT = 0.15

# First date of the dataset (day 1 of pre-period).
START_DATE = "2025-01-01"

# ── DATA GENERATION ───────────────────────────────────────────────────────────

np.random.seed(42)

dates = pd.date_range(START_DATE, periods=N_DAYS_PRE + N_DAYS_POST)
t = np.arange(len(dates))

# Shared signals across all markets:
#   global_trend  — slow upward drift in KPI over time (e.g. organic growth)
#   weekend_effect — sales bump on Sat/Sun
#   seasonality   — ~30-day sine wave (e.g. monthly pay cycle)
global_trend   = 100 + 0.15 * t
weekend_effect = np.where(dates.dayofweek >= 5, 8, 0)
seasonality    = 5 * np.sin(2 * np.pi * t / 30)

rows = []
for i in range(N_LOCATIONS):
    loc = f"loc_{i:02d}"

    # sensitivity: how strongly this market reacts to the global trend
    #   < 1.0 = sluggish market,  > 1.0 = reactive market
    sensitivity = np.random.uniform(0.7, 1.4)

    # base_level: average KPI for this market at the start
    base_level = np.random.uniform(80, 140)

    for j, date in enumerate(dates):
        y = (base_level
             + sensitivity * (global_trend[j] - 100)
             + weekend_effect[j]
             + seasonality[j]
             + np.random.normal(0, 5))   # daily noise

        # Apply campaign lift only in test markets, only during campaign period
        if j >= N_DAYS_PRE and loc in TREATMENT_LOCATIONS:
            y *= (1 + LIFT_EFFECT)

        rows.append({
            "location": loc,
            "date":     date.strftime("%Y-%m-%d"),
            "Y":        round(max(0, y), 4),
        })

df = pd.DataFrame(rows)

# Split into pre-campaign and full dataset
campaign_start = pd.Timestamp(START_DATE) + pd.Timedelta(days=N_DAYS_PRE)
df["_date"] = pd.to_datetime(df["date"])
df_pre = df[df["_date"] < campaign_start].drop(columns="_date")
df     = df.drop(columns="_date")

df.to_csv("geolift_full.csv", index=False)
df_pre.to_csv("geolift_pre.csv", index=False)

# ── SUMMARY ───────────────────────────────────────────────────────────────────

campaign_start_str = campaign_start.strftime("%Y-%m-%d")
campaign_end_str   = dates[-1].strftime("%Y-%m-%d")

print("=" * 55)
print("DATASET GENERATED")
print("=" * 55)
print(f"  Markets total       : {N_LOCATIONS}")
print(f"  Test markets        : {TREATMENT_LOCATIONS}")
print(f"  Pre-campaign        : {N_DAYS_PRE} days  ({START_DATE} to {(campaign_start - pd.Timedelta(days=1)).strftime('%Y-%m-%d')})")
print(f"  Campaign active     : {N_DAYS_POST} days  ({campaign_start_str} to {campaign_end_str})  <-- kampania tu")
print(f"  True lift injected  : {LIFT_EFFECT * 100:.0f}%")
print()
print(f"  geolift_full.csv    : {len(df)} rows  (pre + campaign)")
print(f"  geolift_pre.csv     : {len(df_pre)} rows  (pre only)")
print()
print("HOW TO USE:")
print(f"  run_geolift_full.py -> set TREATMENT_START_DATE = '{campaign_start_str}'")
print(f"                         set TREATMENT_END_DATE   = '{campaign_end_str}'")
print(f"                         set TEST_LOCS            = {TREATMENT_LOCATIONS}")
print()
print("R equivalent:")
print(f"  treatment_start_period = {N_DAYS_PRE + 1}")
print(f'  treatment_locations    = c({", ".join(repr(l) for l in TREATMENT_LOCATIONS)})')
