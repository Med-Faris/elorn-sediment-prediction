"""Generate the virtual data of every scenario.

  1. calibrate the generator on the real data (or read results/scenarios/calibration.json);
  2. design-storm totals (results/scenarios/design_storms.json);
  3. for each scenario and realisation: rain -> flow -> turbidity -> SSC, hourly and daily.

Realisation k uses the same rain draw in every scenario, so scenarios differ only by their edits.

Output: data/scenarios/<S>/r<k>_hourly.csv and r<k>_daily.csv

Usage:
    python -m src.scenarios.generate
    python -m src.scenarios.generate --realisations 20 --scenarios S0 S1 --recalibrate
"""
import argparse
import json

import numpy as np
import pandas as pd

from src import paths
from src.scenarios.calibration import Calibration, calibrate, load_real
from src.scenarios.definitions import BY_CODE, EVALUATION_START, INDEX, SCENARIOS, design_storm_totals, scenario_table
from src.scenarios.rainfall import monthly_bootstrap
from src.scenarios.simulate import simulate, to_daily

OUT = paths.RESULTS / "scenarios"
CALIBRATION = OUT / "calibration.json"
EVENT_TAIL = pd.Timedelta(days=7)                      # the event = storm + 7 days of recession


def main():
    parser = argparse.ArgumentParser(description="Generate the scenario datasets.")
    parser.add_argument("--realisations", type=int, default=10, help="rain draws per scenario")
    parser.add_argument("--scenarios", nargs="*", default=[s.code for s in SCENARIOS])
    parser.add_argument("--recalibrate", action="store_true", help="redo the calibration")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    real = load_real()
    OUT.mkdir(parents=True, exist_ok=True)
    if CALIBRATION.exists() and not args.recalibrate:
        cal = Calibration.read(CALIBRATION)
    else:
        cal = calibrate(real)
        cal.write(CALIBRATION)

    storms = design_storm_totals(real["P"])
    (OUT / "design_storms.json").write_text(json.dumps(storms, indent=2))
    totals = {k: v["used_mm"] for k, v in storms.items()}
    print("Design storms (mm):", {k: round(v, 1) for k, v in totals.items()})
    scenario_table().to_csv(OUT / "scenarios.csv", index=False)

    evaluation = INDEX >= pd.Timestamp(EVALUATION_START)
    for code in args.scenarios:
        scenario = BY_CODE[code]
        folder = paths.SCENARIO_DATA / code
        folder.mkdir(parents=True, exist_ok=True)
        for k in range(args.realisations):
            rain_rng = np.random.default_rng(args.seed * 1000 + k)
            noise_rng = np.random.default_rng(args.seed * 1000 + k + 500)
            rain = scenario.edit(monthly_bootstrap(real["P"], INDEX, rain_rng), totals).clip(lower=0)

            h = simulate(rain, cal, noise_rng)
            h["evaluation"] = evaluation
            h["event"] = False
            if scenario.event:
                start = pd.Timestamp(scenario.event[0])
                h.loc[start:start + EVENT_TAIL, "event"] = True
            h.to_csv(folder / f"r{k}_hourly.csv")
            to_daily(h).to_csv(folder / f"r{k}_daily.csv")
        print(f"   {code}: {args.realisations} realisations in {folder.relative_to(paths.ROOT)}")


if __name__ == "__main__":
    main()
