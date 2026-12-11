# Suspended sediment prediction on the Elorn (Pont ar Bled)

Machine-learning prediction of suspended sediment concentration (SSC) at Pont ar Bled, and extreme
scenario data for the ML, HEC-HMS and RUSLE approaches.

The data belong to Cerema and are not in this repository: see [data/README.md](data/README.md).

```
elorn-sediment-prediction/
├── src/
│   ├── paths.py            file locations
│   ├── ssc.py              turbidity -> SSC (Cerema curve)
│   ├── metrics.py          NSE, KGE, loads
│   ├── data/               1. data preparation and cleaning
│   ├── benchmark/          2. training and test of the ML methods
│   └── scenarios/          3. scenario generation (ML, HEC-HMS, RUSLE) and ML tests on it
├── data/                   raw and clean data (not versioned)
├── models/                 trained models (not versioned)
└── results/                tables and figures (not versioned)
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Then set the paths of your raw data files in [src/paths.py](src/paths.py) (every `TO_COMPLETE`).

## 1. Data ([details](src/data/README.md))

```bash
python -m src.data.rainfall
python -m src.data.build_dataset
python -m src.data.hubeau
python -m src.data.flow_scale
```

## 2. Benchmark ([details](src/benchmark/README.md))

```bash
python -m src.benchmark.run --step d
python -m src.benchmark.run --step h
python -m src.benchmark.drennec
```

## 3. Scenarios ([details](src/scenarios/README.md))

```bash
python -m src.scenarios.generate
python -m src.scenarios.export
python -m src.scenarios.train --step d
python -m src.scenarios.evaluate --step d
```
