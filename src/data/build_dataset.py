"""Build the hourly and daily tables used by every model.

Columns (all times in UTC, stamped at the start of the hour or day):
    Q, Qmax    flow at Pont ar Bled (m³/s), Cerema 15-min archive, ends on 18/06/2024
    QD, QDmax  flow released by the Drennec dam (m³/s), HydroPortail, already cleaned by the team
    P          basin rainfall (mm), mean of Landivisiau and Sizun (src.data.rainfall)
    NTU        cleaned turbidity of the EB probe (src.data.turbidity)
    SSC        suspended sediment concentration (mg/L), Cerema curve (src.ssc)

The table runs until the end of the turbidity record (03/2026). After 18/06/2024 the Pont ar Bled flow is
empty, so only models without it (rain, rain + season, Drennec) can use those years.

Daily values: Q, QD = mean; Qmax, QDmax = max; P = sum; NTU = mean if at least 18 valid hours.

Usage: python -m src.data.build_dataset
"""
import numpy as np
import pandas as pd

from src import paths
from src.data import turbidity
from src.ssc import turbidity_to_ssc

MIN_FLOW_PER_HOUR = 3       # out of 4 fifteen-minute values
MIN_HOURS_PER_DAY = 18      # for daily turbidity
MIN_HOURS_FLOW_RAIN = 20    # for daily flow and rainfall


def flow_pont_ar_bled() -> pd.DataFrame:
    """Hourly mean and max of the 15-min flow at Pont ar Bled."""
    q = pd.read_csv(paths.FLOW_PAB_15MIN, parse_dates=[0], index_col=0).iloc[:, 0]
    q = q[~q.index.duplicated()].sort_index()
    h = q.resample("h").agg(["mean", "max", "count"])
    h.columns = ["Q", "Qmax", "n"]
    h.loc[h["n"] < MIN_FLOW_PER_HOUR, ["Q", "Qmax"]] = np.nan
    return h[["Q", "Qmax"]]


def flow_drennec() -> pd.Series:
    """Hourly flow released by the Drennec dam (m³/s)."""
    q = pd.read_excel(paths.FLOW_DRENNEC, sheet_name="horaire", parse_dates=["date_utc"], index_col="date_utc")
    return q["debit_traite_m3s"].rename("QD")


def rainfall() -> pd.Series:
    """Basin rainfall (mm/h), moved from end-of-hour to start-of-hour stamps."""
    p = pd.read_csv(paths.RAINFALL_HOURLY, parse_dates=["time_utc"], index_col="time_utc")["basin_mean"]
    p.index = p.index - pd.Timedelta(hours=1)
    return p.rename("P")


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    ntu = turbidity.hourly()
    start, end = ntu.first_valid_index().floor("D"), ntu.last_valid_index().ceil("D")
    index = pd.date_range(start, end, freq="h", inclusive="left")

    hourly = pd.concat([flow_pont_ar_bled(), flow_drennec(), rainfall(), ntu], axis=1, sort=True).reindex(index)
    hourly[["Q", "Qmax"]] = hourly[["Q", "Qmax"]].interpolate(limit=3, limit_area="inside")
    hourly["SSC"] = turbidity_to_ssc(hourly["NTU"])
    hourly.index.name = "time_utc"

    daily = pd.DataFrame({
        "Q": hourly["Q"].resample("D").mean(),
        "Qmax": hourly["Qmax"].resample("D").max(),
        "QD": hourly["QD"].resample("D").mean(),
        "QDmax": hourly["QD"].resample("D").max(),
        "P": hourly["P"].resample("D").sum(min_count=MIN_HOURS_FLOW_RAIN),
        "NTU": hourly["NTU"].resample("D").mean(),
        "n_hours": hourly["NTU"].resample("D").count(),
    })
    daily.loc[hourly["Q"].resample("D").count() < MIN_HOURS_FLOW_RAIN, ["Q", "Qmax"]] = np.nan
    daily.loc[hourly["QD"].resample("D").count() < MIN_HOURS_FLOW_RAIN, ["QD", "QDmax"]] = np.nan
    daily.loc[daily["n_hours"] < MIN_HOURS_PER_DAY, "NTU"] = np.nan
    daily["SSC"] = turbidity_to_ssc(daily["NTU"])
    daily.index.name = "date"
    return hourly, daily


def main():
    hourly, daily = build()
    paths.CLEAN.mkdir(parents=True, exist_ok=True)
    hourly.to_csv(paths.HOURLY)
    daily.to_csv(paths.DAILY)
    for name, df in (("hourly", hourly), ("daily", daily)):
        print(f"{name:7s} {df.index.min()} -> {df.index.max()}")
        for label, cols in (("flow + rain + SSC", ["Q", "P", "SSC"]), ("rain + SSC", ["P", "SSC"]),
                            ("Drennec + rain + SSC", ["QD", "P", "SSC"])):
            complete = df[cols].notna().all(axis=1)
            print(f"   {label:22s}", complete.groupby(df.index.year).sum().to_dict())


if __name__ == "__main__":
    main()
