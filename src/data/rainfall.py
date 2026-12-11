"""Hourly rainfall around the Elorn basin, from Météo-France open data.

Download the hourly files of département 29 ("Données climatologiques de base - horaires", data.gouv.fr)
and list them in METEOFRANCE_FILES (src/paths.py).
RR1 is the rain of the past hour (mm), time in UTC, stamped at the END of the hour.

The basin rainfall used everywhere is the mean of Landivisiau and Sizun, the two gauges in or at the edge
of the basin. Ploudaniel and Brest-Guipavas are kept as backups.

Usage: python -m src.data.rainfall
"""
import pandas as pd

from src import paths

STATIONS = {
    "29264001": "Landivisiau",      # ~8 km from Pont ar Bled
    "29179001": "Ploudaniel",       # ~9 km
    "29075001": "Brest-Guipavas",   # ~13 km
    "29277001": "Sizun",            # ~17 km, upper basin
}
BASIN_GAUGES = ["Landivisiau", "Sizun"]


def read_stations() -> pd.DataFrame:
    """One column per station (mm/h), continuous hourly index in UTC."""
    parts = []
    for path in paths.METEOFRANCE_FILES:
        df = pd.read_csv(path, sep=";", usecols=["NUM_POSTE", "AAAAMMJJHH", "RR1"],
                         dtype={"NUM_POSTE": str, "AAAAMMJJHH": str})
        parts.append(df[df["NUM_POSTE"].isin(STATIONS)])
    df = pd.concat(parts)
    df["time"] = pd.to_datetime(df["AAAAMMJJHH"], format="%Y%m%d%H")
    rain = df.pivot_table(index="time", columns="NUM_POSTE", values="RR1", aggfunc="first")
    rain = rain.rename(columns=STATIONS)[list(STATIONS.values())]
    rain = rain.reindex(pd.date_range(rain.index.min(), rain.index.max(), freq="h"))
    rain.index.name = "time_utc"
    rain["basin_mean"] = rain[BASIN_GAUGES].mean(axis=1)
    return rain


def main():
    rain = read_stations()
    paths.RAINFALL_HOURLY.parent.mkdir(parents=True, exist_ok=True)
    rain.to_csv(paths.RAINFALL_HOURLY)
    print(f"Wrote {paths.RAINFALL_HOURLY}: {len(rain)} hours, {rain.index.min()} -> {rain.index.max()}")
    print(rain.groupby(rain.index.year).sum(min_count=1).round(0).to_string())


if __name__ == "__main__":
    main()
