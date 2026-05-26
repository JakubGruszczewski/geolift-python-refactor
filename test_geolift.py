"""
End-to-end smoke test for geolift_py.

Generates a synthetic panel dataset with a known 10% lift in 2 test markets,
then runs:
  1. GeoDataRead
  2. GeoLift (post-test analysis)
  3. GeoLiftMarketSelection (pre-test power analysis, quick version)

Assertions validate the key bug fixes:
  - B1: y_obs on original scale (not demeaned)
  - B2: Perc.Lift close to ~10%
  - B3: cumulative_lift has no missing periods
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# ── 1. Generate synthetic panel ──────────────────────────────────────────────

np.random.seed(42)

N_LOCS = 10          # total markets
N_PRE  = 40          # pre-treatment periods
N_POST = 10          # treatment periods
TRUE_LIFT_PCT = 0.10  # 10% lift

locations = [f"loc_{i:02d}" for i in range(N_LOCS)]
test_locs = ["loc_00", "loc_01"]

dates = pd.date_range("2023-01-01", periods=N_PRE + N_POST, freq="D")

rows = []
for loc in locations:
    baseline = np.random.uniform(80, 120)
    trend    = np.random.uniform(-0.1, 0.1)
    for t, d in enumerate(dates):
        y = baseline + trend * t + np.random.normal(0, 5)
        if loc in test_locs and t >= N_PRE:
            y *= (1 + TRUE_LIFT_PCT)
        rows.append({"location": loc, "Y": max(0, y), "date": d.strftime("%Y-%m-%d")})

raw_df = pd.DataFrame(rows)

print("=" * 60)
print("SYNTHETIC DATA GENERATED")
print(f"  Locations: {N_LOCS}  |  Periods: {N_PRE + N_POST}")
print(f"  Test markets: {test_locs}")
print(f"  True lift: {TRUE_LIFT_PCT * 100:.0f}%")
print("=" * 60)


# ── 2. GeoDataRead ────────────────────────────────────────────────────────────

from geolift.pre_processing import GeoDataRead

geo_data = GeoDataRead(
    data=raw_df,
    date_id="date",
    location_id="location",
    Y_id="Y",
    format="yyyy-mm-dd",
    summary=True,
)
assert geo_data is not None, "GeoDataRead returned None"
assert geo_data["time"].nunique() == N_PRE + N_POST
assert set(test_locs).issubset(geo_data["location"].unique())
print("\nGeoDataRead OK\n")


# ── 3. GeoLift (post-test analysis) ──────────────────────────────────────────

from geolift.post_test_analysis import GeoLift

treatment_start = N_PRE + 1
treatment_end   = N_PRE + N_POST

result = GeoLift(
    data=geo_data,
    locations=test_locs,
    treatment_start_time=treatment_start,
    treatment_end_time=treatment_end,
    model="none",
    fixed_effects=True,
    alpha=0.05,
    conformal_type="iid",
    ns=100,
)

assert result is not None, "GeoLift returned None"

# ── B2 check: Perc.Lift should be within ±15 pp of true 10% ──────────────────
perc_lift = result.inference["Perc.Lift"].iloc[0]
print(f"\nPerc.Lift = {perc_lift:.2f}%  (true = {TRUE_LIFT_PCT * 100:.1f}%)")
assert abs(perc_lift - TRUE_LIFT_PCT * 100) < 15, (
    f"Perc.Lift {perc_lift:.2f}% is too far from true {TRUE_LIFT_PCT * 100}%"
)

# ── B1 check: y_obs should be on original scale (~80–140 range) ───────────────
y_obs_mean = np.mean(result.y_obs)
print(f"y_obs mean = {y_obs_mean:.2f}  (expected ~80–130)")
assert 50 < y_obs_mean < 200, (
    f"y_obs mean {y_obs_mean:.2f} suggests demeaned space (expected original scale)"
)

# ── B3 check: cumulative_lift has no missing periods ─────────────────────────
# Use a tiny 3-period treatment to keep runtime short
from geolift.post_test_analysis import cumulative_lift as compute_cumulative_lift
short_end = treatment_start + 2   # 3 post-treatment periods
cum_lift = compute_cumulative_lift(
    data=geo_data,
    locations=test_locs,
    treatment_start_time=treatment_start,
    treatment_end_time=short_end,
    model="none",
    fixed_effects=True,
    alpha=0.05,
    ns=50,
)
expected_periods = list(range(1, short_end + 1))
actual_periods = sorted(cum_lift["Time"].tolist())
assert actual_periods == expected_periods, (
    f"cumulative_lift missing periods. Expected {expected_periods}, got {actual_periods}"
)
print(f"cumulative_lift periods: {actual_periods[0]}..{actual_periods[-1]}  (no gaps) OK")

print("\nGeoLift OK\n")
print(result.inference.to_string(index=False))


# ── 4. GeoLiftMarketSelection (pre-test power, quick) ────────────────────────

print("\n" + "=" * 60)
print("Running GeoLiftMarketSelection (quick, N=[2], durations=[10])…")
print("=" * 60)

from geolift.pre_test_power import GeoLiftMarketSelection

# Use only pre-treatment data for the power analysis
pre_data = geo_data[geo_data["time"] <= N_PRE].copy()

ms_result = GeoLiftMarketSelection(
    data=pre_data,
    treatment_periods=[10],
    N=[2],
    X=[],
    model="none",
    fixed_effects=True,
    effect_size=[0.0, 0.05, 0.10, 0.15],
    alpha=0.05,
    conformal_type="iid",
    ns=50,
    run_stochastic_process=False,
    top_results=3,
)

assert ms_result is not None, "GeoLiftMarketSelection returned None"
print("\nGeoLiftMarketSelection OK")
print(ms_result.BestMarkets.head(5).to_string(index=False))


print("\n" + "=" * 60)
print("ALL CHECKS PASSED")
print("=" * 60)
