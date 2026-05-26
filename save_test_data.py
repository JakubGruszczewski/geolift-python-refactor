"""
Save synthetic test data to CSV for comparison with R GeoLift.
  - test_data_raw.csv  : date / location / units  (input to GeoDataRead)
  - test_data_geo.csv  : time / location / Y       (output of GeoDataRead)
"""
import os
import numpy as np
import pandas as pd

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

from geolift.pre_processing import GeoDataRead
geo_data = GeoDataRead(raw_df, date_id="date", location_id="location",
                       Y_id="Y", format="yyyy-mm-dd")

here = os.path.dirname(os.path.abspath(__file__))
raw_path = os.path.join(here, "test_data_raw.csv")
geo_path = os.path.join(here, "test_data_geo.csv")

raw_df.to_csv(raw_path, index=False)
geo_data.to_csv(geo_path, index=False)

print(f"Saved {len(raw_df)} rows  -> {raw_path}")
print(f"Saved {len(geo_data)} rows -> {geo_path}")
print(f"\nTreatment start period : {N_PRE + 1}")
print(f"Treatment end period   : {N_PRE + N_POST}")
print(f"Test locations         : {test_locs}")
print(f"True lift              : {TRUE_PCT * 100:.0f}%")
