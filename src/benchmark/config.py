"""Benchmark settings: test period, input sets and tuning. Edit this file to change the experiment.

Time steps are written 'd' (daily) and 'h' (hourly).
"""
import pandas as pd

# ---------------------------------------------------------------- train / test split
# The test year is never seen during training or tuning. Training uses every other year where the
# inputs of a given set exist (Pont ar Bled flow stops on 18/06/2024, the other inputs go to 2026).
TEST_YEAR = 2024

# ---------------------------------------------------------------- input variables (see features.py)
FLOW = {
    "d": ["logQ", "logQmax", "logQ_lag1", "logQ_lag2", "dlogQ", "rising", "logQ_mean7d", "logQ_mean30d",
          "logQ_max7d", "logQ_ewm10d", "peak_to_mean"],
    "h": ["logQ", "logQmax", "logQ_lag1h", "logQ_lag3h", "logQ_lag6h", "logQ_lag24h", "dlogQ", "dlogQ_3h",
          "rising", "logQ_mean24h", "logQ_mean7d", "logQ_mean30d", "logQ_max72h", "after_peak", "logQ_ewm10d"],
}
RAIN = {
    "d": ["logP", "logP_lag1", "P_sum3d", "P_sum7d", "P_sum14d", "P_sum30d", "P_max3d", "API",
          "dry_time", "rain_x_dry"],
    "h": ["logP", "P_sum3h", "P_sum6h", "P_sum24h", "P_sum72h", "P_sum7d", "P_sum30d", "P_max6h", "API",
          "dry_time", "rain_x_dry"],
}
SEASON = ["season_sin", "season_cos"]
DRENNEC = {
    "d": ["logQD", "logQDmax", "logQD_lag1", "dlogQD", "logQD_mean7d", "logQD_mean30d"],
    "h": ["logQD", "logQD_lag1h", "logQD_lag3h", "logQD_lag6h", "logQD_lag24h", "dlogQD", "dlogQD_3h",
          "logQD_mean24h", "logQD_mean7d", "logQD_mean30d"],
}
INTERMEDIATE = ["logQinter", "drennec_share"]       # flow from the basin between the dam and Pont ar Bled


def input_sets(step: str) -> dict[str, list[str]]:
    """Input sets compared in the benchmark."""
    return {
        "A": FLOW[step],                                          # flow
        "B": RAIN[step],                                          # rain
        "C": FLOW[step] + RAIN[step],                             # flow + rain
        "D": FLOW[step] + RAIN[step] + SEASON,                    # flow + rain + season
        "E": RAIN[step] + SEASON,                                 # rain + season
        "F": DRENNEC[step] + RAIN[step] + SEASON,                 # Drennec + rain + season
        "G": FLOW[step] + RAIN[step] + SEASON + DRENNEC[step] + INTERMEDIATE,   # everything
    }


SET_NAMES = {"A": "A · flow", "B": "B · rain", "C": "C · flow + rain", "D": "D · flow + rain + season",
             "E": "E · rain + season", "F": "F · Drennec + rain + season",
             "G": "G · flow + Drennec + rain + season", "REF": "Reference"}

# ---------------------------------------------------------------- tuning
# Random search of hyperparameters with blocked time-series cross-validation inside the training period.
CV_FOLDS = {"d": 4, "h": 3}
CV_GAP = {"d": pd.Timedelta(days=7), "h": pd.Timedelta(hours=72)}   # removed around each validation block
TRIALS = {"d": 8, "h": 3}                  # configurations tried per method
TRIALS_DEEP = {"d": 3, "h": 2}             # fewer for deep networks (slow)
ENSEMBLE_SIZE = 5                          # ENS = mean of the best methods of a set (by CV score)
