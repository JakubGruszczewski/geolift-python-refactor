"""
Run GeoLift on geolift_full.csv — edit the CONFIG block below, then run.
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

# ─────────────────────────────────────────────────────────────────────────────

from geolift.pre_processing import GeoDataRead

raw = pd.read_csv(DATA_PATH)
print(f"Loaded {len(raw)} rows, columns: {list(raw.columns)}")

geo = GeoDataRead(raw, date_id="date", location_id="location",
                  Y_id="Y", format="yyyy-mm-dd", summary=True)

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

from geolift.post_test_analysis import GeoLift, cumulative_lift as compute_cum_lift

print("\nRunning GeoLift inference...")
result = GeoLift(
    data=geo,
    locations=TEST_LOCS,
    treatment_start_time=t_start,
    treatment_end_time=t_end,
    model="none",
    fixed_effects=True,
    alpha=0.05,
    conformal_type="iid",
    ns=200,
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

print("Running cumulative lift...")
cum_df = compute_cum_lift(
    data=geo,
    locations=TEST_LOCS,
    treatment_start_time=t_start,
    treatment_end_time=t_end,
    model="none",
    fixed_effects=True,
    alpha=0.05,
    ns=20,   # lower ns = faster; CI bands less precise but shape is correct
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
