# geolift — pure Python port of the R GeoLift package by Meta
# Mirrors the public API of R GeoLift v2.7.4

from geolift.pre_processing import GeoDataRead, TrimControls
from geolift.auxiliary import (
    fn_treatment,
    limit_test_markets,
    stochastic_market_selector,
    get_date_from_test_periods,
    AppendAgg,
    MarketCorrelations,
    GetWeights,
)
from geolift.synth_control import AugSynth
from geolift.post_test_analysis import (
    ASCMExecution,
    GeoLift,
    GeoLiftResult,
    ConfIntervals,
    cumulative_lift,
    type_of_test,
)
from geolift.pre_test_power import (
    MarketSelection,
    pvalueCalc,
    run_simulations,
    GeoLiftMarketSelection,
    GeoLiftPower,
    GeoLiftMarketSelectionResult,
)
from geolift.plots import (
    GeoPlot,
    plot_GeoLift,
    plot_GeoLiftPower,
    plot_cumulative_lift,
)

__version__ = "1.0.0"
__all__ = [
    "GeoDataRead", "TrimControls",
    "fn_treatment", "limit_test_markets", "stochastic_market_selector",
    "get_date_from_test_periods", "AppendAgg", "MarketCorrelations", "GetWeights",
    "AugSynth",
    "ASCMExecution", "GeoLift", "GeoLiftResult", "ConfIntervals",
    "cumulative_lift", "type_of_test",
    "MarketSelection", "pvalueCalc", "run_simulations",
    "GeoLiftMarketSelection", "GeoLiftPower", "GeoLiftMarketSelectionResult",
    "GeoPlot", "plot_GeoLift", "plot_GeoLiftPower", "plot_cumulative_lift",
]
