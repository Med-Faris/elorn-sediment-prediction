# Data preparation

| Script | Does | Writes |
|---|---|---|
| `rainfall.py` | Météo-France hourly rain, basin mean of Landivisiau and Sizun, UTC | `data/clean/rainfall_hourly.csv` |
| `turbidity.py` | cleans the 5-min turbidity (spikes, artefact blocks), local time -> UTC | (used by `build_dataset`) |
| `build_dataset.py` | joins flow, Drennec flow, rain, turbidity and SSC | `data/clean/hourly.csv`, `data/clean/daily.csv` |
| `hubeau.py` | downloads the HydroPortail daily flow at Pont ar Bled | `data/raw/pontarbled/...QmnJ...csv` |
| `flow_scale.py` | fits Q_HydroPortail = a · Q_archive^b (the archive is ~3.7× lower) | `data/clean/flow_scale.json` |

All times are UTC, stamped at the start of the hour or day. SSC = 2.5019 · NTU + 18.79 (Cerema).

```bash
python -m src.data.rainfall
python -m src.data.build_dataset
python -m src.data.hubeau
python -m src.data.flow_scale
```
