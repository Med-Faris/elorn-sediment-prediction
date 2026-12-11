# Scenarios

Only the rain is random. Everything else follows from it through fixed functions calibrated on the real data:

```
rain (monthly bootstrap of real rain + design storms)
  -> soil store + linear reservoirs        -> flow at Pont ar Bled, Drennec outflow
  -> build-up / wash-off sediment store    -> turbidity -> SSC
```

| Code | Scenario |
|---|---|
| S0 | reference (current climate) |
| S1 | 100-year winter flood on saturated soils |
| S2 | 100-year summer storm after a dry month |
| S3 | very wet winter |
| S4 | future climate |
| S5 | long drought then a 10-year autumn flood |

Fictitious calendar 01/03/2049 -> 31/08/2050; the evaluated year starts on 01/09/2049.
Scenarios are defined in [definitions.py](definitions.py).

| Method | Gets |
|---|---|
| ML | hourly and daily series: rain, flows, SSC (`data/scenarios/`) |
| HEC-HMS | hourly basin rain + hourly Drennec outflow (xlsx) |
| RUSLE | hourly rain (xlsx) |

```bash
python -m src.scenarios.generate              # data/scenarios/<S>/r<k>_hourly.csv, r<k>_daily.csv
python -m src.scenarios.export                # results/scenarios/export/hec, rusle
python -m src.scenarios.train --step d        # ML models trained on all real data -> models/
python -m src.scenarios.evaluate --step d     # ML tests on the scenarios -> results/scenarios/daily/
```
