# Data

Nothing here is versioned. Put your raw files anywhere (for example in `data/raw/`), then set their paths
in [src/paths.py](../src/paths.py): every `TO_COMPLETE` must be replaced.

| Variable in `paths.py` | Content | Source |
|---|---|---|
| `TURBIDITY_5MIN` | turbidity, 5 min (NTU) | Cerema, EB probe at Pont ar Bled |
| `FLOW_PAB_15MIN` | flow at Pont ar Bled, 15 min | Cerema archive |
| `FLOW_PAB_HOURLY_2026` | flow at Pont ar Bled, hourly (Drennec analysis only) | HydroPortail export |
| `FLOW_DRENNEC` | Drennec outflow, hourly | HydroPortail |
| `METEOFRANCE_FILES` | hourly data, département 29 (one or more files) | data.gouv.fr, "Données climatologiques de base - horaires" |

Written by the code:

- `data/raw/flow_pab_hydroportail_daily.csv` daily flow at Pont ar Bled (`src.data.hubeau`)
- `data/clean/` hourly rain, hourly and daily tables, flow scale
- `data/scenarios/` virtual scenario series
