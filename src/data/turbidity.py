"""Read and clean the 5-minute turbidity of the EB probe (Pont ar Bled).

Cleaning rules, applied before any aggregation:
  1. values <= 0 are removed;
  2. isolated spikes are removed: a value above 5 x the centred 1-hour median, with no high neighbour
     (a single point is not a flood);
  3. artefact blocks are removed: a run of values >= BLOCK_NTU with clear water (< 10 % of the block median)
     in the 2 hours before AND after. A jump with no rise and no fall looks like maintenance or a probe
     out of the water;
  4. other high values are kept as probable floods.

The logger runs on local time with daylight saving (the 2-3 am hour is missing every spring),
so the series is converted from Europe/Paris to UTC.
"""
import numpy as np
import pandas as pd

from src import paths

BLOCK_NTU = 500.0
MIN_VALID_PER_HOUR = 9          # out of 12 five-minute values


def read_5min() -> pd.Series:
    """Raw 5-minute turbidity (NTU), local time."""
    raw = pd.read_excel(paths.TURBIDITY_5MIN, header=None, usecols=[0, 1], engine="openpyxl").iloc[2:]
    raw.columns = ["time", "ntu"]
    raw["time"] = pd.to_datetime(raw["time"], errors="coerce")
    raw["ntu"] = pd.to_numeric(raw["ntu"], errors="coerce")
    s = raw.dropna().set_index("time")["ntu"].sort_index()
    return s[~s.index.duplicated()]


def clean(s: pd.Series) -> tuple[pd.Series, dict]:
    """Apply the cleaning rules. Returns the cleaned series and a count of what was removed."""
    report = {"raw values": len(s)}
    s = s.copy()

    non_positive = s <= 0
    s[non_positive] = np.nan
    report["values <= 0"] = int(non_positive.sum())

    median_1h = s.rolling("1h", center=True, min_periods=3).median()
    high = s > 5 * median_1h
    high_neighbour = high.shift(1, fill_value=False) | high.shift(-1, fill_value=False)
    spike = high & ~high_neighbour & (s > 20)
    s[spike] = np.nan
    report["isolated spikes"] = int(spike.sum())

    strong = (s >= BLOCK_NTU).fillna(False)
    block_id = (strong != strong.shift()).cumsum()[strong]
    removed, kept = 0, 0
    for _, idx in s[strong].groupby(block_id).groups.items():
        start, end = idx.min(), idx.max()
        block_median = s.loc[start:end].median()
        before = s.loc[start - pd.Timedelta("2h"): start - pd.Timedelta("5min")].median()
        after = s.loc[end + pd.Timedelta("5min"): end + pd.Timedelta("2h")].median()
        if pd.notna(before) and pd.notna(after) and before < 0.1 * block_median and after < 0.1 * block_median:
            s.loc[start:end] = np.nan
            removed += len(idx)
        else:
            kept += len(idx)
    report[f"artefact blocks >= {BLOCK_NTU:.0f} NTU"] = removed
    report[f"values >= {BLOCK_NTU:.0f} NTU kept (floods)"] = kept
    report["valid values"] = int(s.notna().sum())
    return s, report


def hourly() -> pd.Series:
    """Cleaned hourly mean turbidity (NTU), UTC, stamped at the start of the hour."""
    s, _ = clean(read_5min())
    utc = s.index.tz_localize("Europe/Paris", ambiguous="NaT", nonexistent="NaT")
    s = pd.Series(s.to_numpy(), index=utc)
    s = s[s.index.notna()]
    s.index = s.index.tz_convert("UTC").tz_localize(None)
    h = s.resample("h").agg(["mean", "count"])
    return h["mean"].where(h["count"] >= MIN_VALID_PER_HOUR).rename("NTU")
