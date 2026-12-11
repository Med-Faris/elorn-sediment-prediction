"""Scenario inputs for HEC-HMS and RUSLE, over the evaluated year (01/09/2049 -> 31/08/2050), hourly, UTC.

  HEC-HMS: results/scenarios/export/hec/<S>_hec_r<k>.xlsx               Date | Rain (mm) | Drennec flow (m3/s)
  RUSLE:   results/scenarios/export/rusle/<S>_hourly_rain_r<k>.xlsx     Date | Rain (mm)

Rain is uniform over the basin. Run src.scenarios.generate first.

Usage:
    python -m src.scenarios.export
    python -m src.scenarios.export --realisations 3
"""
import argparse
from pathlib import Path

import pandas as pd

from src import paths
from src.scenarios.definitions import END, EVALUATION_START, SCENARIOS

OUT = paths.RESULTS / "scenarios" / "export"
DATE_FORMAT = "dd/mm/yyyy h:mm"


def read(code: str, k: int) -> pd.DataFrame:
    f = paths.SCENARIO_DATA / code / f"r{k}_hourly.csv"
    if not f.exists():
        raise SystemExit(f"{f} not found: run python -m src.scenarios.generate first")
    d = pd.read_csv(f, usecols=["time_utc", "P", "QD"], parse_dates=["time_utc"], index_col="time_utc")
    return d.loc[pd.Timestamp(EVALUATION_START):pd.Timestamp(END)]


def write_xlsx(path: Path, table: pd.DataFrame):
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        table.to_excel(writer, sheet_name="Sheet1", index=False)
        sheet = writer.sheets["Sheet1"]
        sheet.column_dimensions["A"].width = 18
        for col in sheet.iter_cols(min_col=2, max_col=sheet.max_column, max_row=1):
            sheet.column_dimensions[col[0].column_letter].width = 22
        for (cell,) in sheet.iter_rows(min_row=2, max_col=1):
            cell.number_format = DATE_FORMAT


def main():
    parser = argparse.ArgumentParser(description="Export scenario rain (and Drennec flow) for HEC-HMS and RUSLE.")
    parser.add_argument("--realisations", type=int, default=1, help="number of realisations exported (r0, r1...)")
    args = parser.parse_args()

    for scenario in SCENARIOS:
        for k in range(args.realisations):
            d = read(scenario.code, k)
            rain = d["P"].round(2).to_numpy()
            write_xlsx(OUT / "hec" / f"{scenario.code}_hec_r{k}.xlsx", pd.DataFrame(
                {"Date": d.index, "Rain (mm)": rain, "Drennec flow (m3/s)": d["QD"].round(3).to_numpy()}))
            write_xlsx(OUT / "rusle" / f"{scenario.code}_hourly_rain_r{k}.xlsx",
                       pd.DataFrame({"Date": d.index, "Rain (mm)": rain}))
            print(f"{scenario.code} r{k}: {len(d)} h, rain {d['P'].sum():.0f} mm, "
                  f"mean Drennec flow {d['QD'].mean():.2f} m3/s")
    print(f"Written to {OUT.relative_to(paths.ROOT)}")


if __name__ == "__main__":
    main()
