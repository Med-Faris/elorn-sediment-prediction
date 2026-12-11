# Benchmark

Each ML method is trained on every input set, then tested on a year it never saw.

- **Test**: `TEST_YEAR` (2024). Training uses all other years where the inputs exist.
- **Tuning**: random search with blocked time-series cross-validation, criterion KGE.
- **Target**: log SSC with a Duan bias correction.
- **ENS**: mean of the 5 best methods of a set, ranked by cross-validation.

## Changing the train / test split or the inputs

Everything is in [config.py](config.py):

| Setting | Meaning |
|---|---|
| `TEST_YEAR` | held-out year |
| `FLOW`, `RAIN`, `DRENNEC`, `SEASON`, `INTERMEDIATE` | variable groups, per step (`d` / `h`) |
| `input_sets()` | sets A-G built from those groups |
| `CV_FOLDS`, `CV_GAP` | cross-validation blocks and the gap around them |
| `TRIALS`, `TRIALS_DEEP` | configurations tried per method |
| `ENSEMBLE_SIZE` | members of ENS |

The split itself is `train_test_split()` in [run.py](run.py). Variables are built in
[features.py](features.py), methods are listed in [methods.py](methods.py).

| Set | Inputs |
|---|---|
| A | flow |
| B | rain |
| C | flow + rain |
| D | flow + rain + season |
| E | rain + season |
| F | Drennec + rain + season |
| G | all (+ intermediate-basin flow) |

## Run

```bash
python -m src.benchmark.run --step d                          # daily, all methods
python -m src.benchmark.run --step h --methods RF XGB --sets C D
python -m src.benchmark.drennec                               # value of the Drennec flow (after d and h)
```

Results go to `results/benchmark/<daily|hourly>/`: `scores.csv`, `predictions.csv`, `figures/`, and a
`cache/` that lets an interrupted run resume (`--redo` to recompute).
