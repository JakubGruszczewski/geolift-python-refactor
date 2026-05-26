# GeoLift — Python Refactor

Python port of Meta's [GeoLift R package](https://github.com/facebookincubator/GeoLift) (v2.7.4), with bug fixes applied after line-by-line comparison with the original R source.

## Bug fixes vs. original port

| # | File | Issue | Fix |
|---|------|-------|-----|
| B1 | `post_test_analysis.py` | `y_obs` was in demeaned space, `y_hat` in original scale → Lift plot broken | Add `_unit_means` back to `y_obs` |
| B2 | `post_test_analysis.py` | `Perc.Lift` divided by demeaned counterfactual ≈ 0 → inflated % | Use `predict(att=False)` (original scale) as denominator |
| B2b | `pre_test_power.py` | Same issue in `pvalueCalc` → wrong MDE ranking | Same fix |
| B3 | `post_test_analysis.py` | `cumulative_lift` missing `treatment_start_time` period | `range(1, treatment_start_time + 1)` |
| B4 | `synth_control.py` | Hardcoded `z=1.645` ignoring `alpha` param | `scipy.stats.norm.ppf(1 - alpha/2)` |
| B5 | `auxiliary.py` | `AppendAgg(locs)` returned originals + aggregates instead of only aggregates | Return only `agg` |
| B6 | `auxiliary.py` | Weekly `get_date_from_test_periods`: start date shifted with `post_treatment_periods` | Remove erroneous `+ timedelta(weeks=post_treatment_periods)` |
| B7 | `synth_control.py` | Dead code: unnecessary post-treatment SVD and unused `F_post_raw` | Removed |
| B8 | `pre_processing.py` | Dead code: unused `parts = list(clean)` | Removed |
| B9 | `pre_test_power.py` | `effect_size == 0` gave wrong one-sided test direction vs R | `>= 0` → `> 0` |
| B10 | `auxiliary.py` | `np.unique(axis=0)` crashes on object-dtype arrays (string market names) | Replaced with Python-side dedup |

## Installation

```bash
pip install -e .
```

## Quick start

```python
from geolift.pre_processing import GeoDataRead
from geolift.post_test_analysis import GeoLift
from geolift.plots import plot_GeoLift

import pandas as pd

df = pd.read_csv("your_data.csv")  # columns: location, Y, date

geo = GeoDataRead(df, date_id="date", location_id="location",
                  Y_id="Y", format="yyyy-mm-dd")

result = GeoLift(
    data=geo,
    locations=["market_a", "market_b"],
    treatment_start_time=41,
    treatment_end_time=50,
)

print(result)
plot_GeoLift(result, type="Lift")
```

## Input data format

| Column | Type | Description |
|--------|------|-------------|
| `location` | str | Market / geo name |
| `Y` | float | KPI (sales, conversions, …) |
| `date` | str | Date string matching `format` param |

## Modules

| Module | Mirrors R file | Key functions |
|--------|---------------|---------------|
| `pre_processing.py` | `pre_processing_data.R` | `GeoDataRead`, `TrimControls` |
| `synth_control.py` | — | `AugSynth` (augmented synthetic control) |
| `post_test_analysis.py` | `post_test_analysis.R` | `GeoLift`, `cumulative_lift`, `ConfIntervals` |
| `pre_test_power.py` | `market_selection.R` | `GeoLiftMarketSelection`, `GeoLiftPower` |
| `auxiliary.py` | `auxiliary.R` | `MarketCorrelations`, `GetWeights`, `AppendAgg` |
| `plots.py` | `plots.R` | `GeoPlot`, `plot_GeoLift`, `plot_GeoLiftPower` |

## Test data

Synthetic panel: 10 markets × 50 daily periods, 10% true lift in `loc_00` and `loc_01` from period 41.

```bash
python save_test_data.py   # generates test_data_raw.csv
python run_and_plot.py     # full pipeline + plots
```

## License

Original R code © Meta Platforms, Inc. and its affiliates (MIT).  
Python port: see LICENSE.
