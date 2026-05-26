"""
Full GeoLift pipeline — generate data, run inference, plot all results.
Saves a multi-panel figure to geolift_results.png.
"""

import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — save to file without displaying

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── 1. Synthetic dataset ──────────────────────────────────────────────────────

np.random.seed(42)

N_LOCS   = 10
N_PRE    = 40
N_POST   = 10
TRUE_PCT = 0.10

locations = [f"loc_{i:02d}" for i in range(N_LOCS)]
test_locs = ["loc_00", "loc_01"]
dates     = pd.date_range("2023-01-01", periods=N_PRE + N_POST, freq="D")

rows = []
for loc in locations:
    baseline = np.random.uniform(80, 120)
    trend    = np.random.uniform(-0.1, 0.1)
    for t, d in enumerate(dates):
        y = baseline + trend * t + np.random.normal(0, 5)
        if loc in test_locs and t >= N_PRE:
            y *= (1 + TRUE_PCT)
        rows.append({"location": loc, "Y": max(0, y), "date": d.strftime("%Y-%m-%d")})

raw_df = pd.DataFrame(rows)
print("Data generated.")

# ── 2. GeoDataRead ────────────────────────────────────────────────────────────

from geolift.pre_processing import GeoDataRead

geo_data = GeoDataRead(raw_df, date_id="date", location_id="location",
                       Y_id="Y", format="yyyy-mm-dd", summary=True)

treatment_start = N_PRE + 1
treatment_end   = N_PRE + N_POST
treatment_end_date = dates[-1].strftime("%Y-%m-%d")

# ── 3. GeoLift inference ──────────────────────────────────────────────────────

from geolift.post_test_analysis import GeoLift, cumulative_lift as compute_cumulative_lift

print("\nRunning GeoLift inference...")
result = GeoLift(
    data=geo_data,
    locations=test_locs,
    treatment_start_time=treatment_start,
    treatment_end_time=treatment_end,
    model="none",
    fixed_effects=True,
    alpha=0.05,
    conformal_type="iid",
    ns=200,
)

perc_lift = result.inference["Perc.Lift"].iloc[0]
pvalue    = result.inference["pvalue"].iloc[0]
att       = result.inference["ATT"].iloc[0]
print(f"  ATT={att:.2f}  Perc.Lift={perc_lift:.1f}%  p={pvalue:.4f}")

# ── 4. Cumulative lift ────────────────────────────────────────────────────────

print("\nRunning cumulative lift (treatment period only)...")
cum_df = compute_cumulative_lift(
    data=geo_data,
    locations=test_locs,
    treatment_start_time=treatment_start,
    treatment_end_time=treatment_end,
    model="none",
    fixed_effects=True,
    alpha=0.05,
    ns=100,
)

# ── 5. Power curve ────────────────────────────────────────────────────────────

from geolift.pre_test_power import GeoLiftPower

pre_data = geo_data[geo_data["time"] <= N_PRE].copy()
print("\nRunning power analysis for test markets...")
power_df = GeoLiftPower(
    data=pre_data,
    treatment_periods=[N_POST],
    locations=test_locs,
    effect_size=[-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20],
    model="none",
    fixed_effects=True,
    alpha=0.05,
    ns=100,
    conformal_type="iid",
    parallel=False,
)

# ── 6. Plots ──────────────────────────────────────────────────────────────────

from geolift.plots import GeoPlot, plot_GeoLift, plot_GeoLiftPower, plot_cumulative_lift

fig = plt.figure(figsize=(18, 20))
gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

# Panel 1 — location time-series
ax1 = fig.add_subplot(gs[0, :])
GeoPlot(geo_data, treatment_start=treatment_start, KPI_id="Units", ax=ax1)
ax1.set_title("All Markets — Time Series  (dashed line = treatment start)")

# Panel 2 — Lift (observed vs counterfactual)
ax2 = fig.add_subplot(gs[1, 0])
plot_GeoLift(
    result, type="Lift",
    treatment_end_date=treatment_end_date,
    title=f"Lift  |  Perc.Lift = {perc_lift:.1f}%  |  p = {pvalue:.4f}",
    ax=ax2,
)

# Panel 3 — ATT per period
ax3 = fig.add_subplot(gs[1, 1])
plot_GeoLift(result, type="ATT", treatment_end_date=treatment_end_date,
             title="ATT per Period", ax=ax3)

# Panel 4 — Incrementality bars
ax4 = fig.add_subplot(gs[2, 0])
plot_GeoLift(result, type="Incrementality", treatment_end_date=treatment_end_date,
             title="Daily Incrementality", ax=ax4)

# Panel 5 — Cumulative lift
ax5 = fig.add_subplot(gs[2, 1])
plot_cumulative_lift(cum_df, treatment_start=treatment_start,
                     treatment_end=treatment_end, Y_id="Units", ax=ax5)

fig.suptitle(
    f"GeoLift Results  |  Test markets: {', '.join(test_locs)}  |  True lift: {TRUE_PCT*100:.0f}%",
    fontsize=14, fontweight="bold", y=0.98,
)

import os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
out_path = _os.path.join(_here, "geolift_results.png")
fig.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")

# Power curve — separate figure
fig2, ax_pw = plt.subplots(figsize=(10, 6))
plot_GeoLiftPower(power_df, actual_values=True, smoothed_values=True,
                  show_mde=True, ax=ax_pw)
ax_pw.set_title(f"Power Curve  |  Test markets: {', '.join(test_locs)}  |  {N_POST} treatment periods")
out_path2 = _os.path.join(_here, "geolift_power.png")
fig2.savefig(out_path2, dpi=150, bbox_inches="tight")
print("Saved: geolift_power.png")

print("\nDone.")
