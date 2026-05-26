# GeoLift — Python Port

Python port of Meta's [GeoLift R package](https://github.com/facebookincubator/GeoLift) (v2.7.4).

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

## Example

```bash
python save_test_data.py   # generates test_data_raw.csv
python run_and_plot.py     # full pipeline + plots
```

## License

Original R code © Meta Platforms, Inc. and its affiliates (MIT).  
Python port by Jakub Gruszczewski.
