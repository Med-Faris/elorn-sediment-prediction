"""Benchmark: train every (method, input set) pair and test it on a year never seen.

Protocol (settings in config.py):
  * Target: SSC (mg/L), daily ('d') or hourly ('h').
  * Test: TEST_YEAR (2024). With Pont ar Bled flow, the test runs from 01/01 to 17/06/2024 (end of the flow
    record); this "flow window" is used for ranking and loads. Sets without that flow are also scored on the
    whole year.
  * Training: every other year where the inputs of the set exist.
  * Tuning: random search, blocked time-series cross-validation inside the training period, criterion = KGE.
  * ENS: mean of the best methods of a set according to cross-validation.

Each pair is saved as soon as it is done (results/benchmark/<step>/cache/), so an interrupted run resumes.

Usage:
    python -m src.benchmark.run --step d
    python -m src.benchmark.run --step h --methods RF XGB LSTM --sets A C --trials 8
"""
import argparse
import pickle
import time
import warnings

import numpy as np
import pandas as pd

from src import paths
from src.benchmark import config
from src.benchmark.features import build_features, wavelet_columns
from src.benchmark.methods import BY_CODE, METHODS, Method
from src.benchmark.model import Model
from src.metrics import kge, scores

STEP_NAMES = {"d": "daily", "h": "hourly"}
ALL_SETS = ["A", "B", "C", "D", "E", "F", "G"]


# --------------------------------------------------------------------------- data
def load(step: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns the data table (Q, QD, P, SSC...) and the input variables, on the same index."""
    d = pd.read_csv(paths.DAILY if step == "d" else paths.HOURLY, parse_dates=[0], index_col=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        F = build_features(d, step)
    return d, F


def columns_for(method: Method, input_set: str, F: pd.DataFrame, step: str) -> list[str]:
    if method.columns:
        return method.columns[step]
    columns = config.input_sets(step)[input_set]
    if method.inputs == "wavelets":
        return wavelet_columns(columns, F) + [c for c in columns if c.startswith("season")]
    return columns


def train_test_split(d: pd.DataFrame, F: pd.DataFrame, columns: list[str]):
    """Training rows (all years but the test year) and test rows, where inputs and SSC exist."""
    ok = F[columns].notna().all(axis=1) & d["SSC"].notna()
    year = d.index.year
    return d.index[ok & (year != config.TEST_YEAR)], d.index[ok & (year == config.TEST_YEAR)]


def cv_folds(index: pd.DatetimeIndex, step: str):
    """Contiguous time blocks; a gap around the validation block is removed from training."""
    folds = []
    for block in np.array_split(np.arange(len(index)), config.CV_FOLDS[step]):
        start, end = index[block[0]], index[block[-1]]
        train = index[(index < start - config.CV_GAP[step]) | (index > end + config.CV_GAP[step])]
        folds.append((train, index[block]))
    return folds


def number_of_trials(method: Method, step: str, trials: int | None) -> int:
    n = trials or (config.TRIALS_DEEP[step] if method.sequence else config.TRIALS[step])
    return min(n, config.TRIALS_DEEP[step]) if method.sequence else n


def tune(method: Method, columns, F, index, ssc, step, trials=None, seed=0, verbose=True) -> list[dict]:
    """Cross-validated score of each tried configuration."""
    tried = []
    for params in method.configurations(number_of_trials(method, step, trials), step, seed):
        out_of_fold = pd.Series(np.nan, index=index)
        try:
            for train, val in cv_folds(index, step):
                model = Model(method, columns, params, step, seed, cv=True).fit(F, train, ssc)
                out_of_fold.loc[val] = model.predict(F, val)
        except Exception as e:                          # a failing configuration does not stop the others
            if verbose:
                print(f"      {params}: failed ({type(e).__name__}: {e})")
            continue
        ok = out_of_fold.notna()
        tried.append({"params": params, "KGE cv": kge(ssc[index][ok], out_of_fold[ok]),
                      "NSE log cv": scores(ssc[index][ok], out_of_fold[ok])["NSE log"]})
    return tried


# --------------------------------------------------------------------------- one pair
def evaluate(method: Method, input_set: str, d, F, step, trials=None, seed=0, verbose=True) -> dict | None:
    columns = columns_for(method, input_set, F, step)
    if not columns:
        return None
    train, test = train_test_split(d, F, columns)
    if len(train) < 50 or len(test) == 0:
        return None
    ssc = d["SSC"]
    t0 = time.perf_counter()
    tried = tune(method, columns, F, train, ssc, step, trials, seed, verbose)
    if not tried:
        return None
    best = max(tried, key=lambda t: t["KGE cv"])
    model = Model(method, columns, best["params"], step, seed).fit(F, train, ssc)
    prediction = pd.Series(model.predict(F, test), index=test)
    seconds = time.perf_counter() - t0
    if verbose:
        print(f"   {method.code:8s} {input_set:3s} KGE cv {best['KGE cv']:+.2f}  "
              f"({len(tried)} configs, {len(train)} training rows, {seconds:.0f} s)")
    return {"code": method.code, "set": input_set, "params": best["params"], "KGE cv": best["KGE cv"],
            "NSE log cv": best["NSE log cv"], "trials": tried, "n train": len(train),
            "train period": f"{train.min():%m/%Y} -> {train.max():%m/%Y}", "prediction": prediction,
            "seconds": seconds}


# --------------------------------------------------------------------------- all pairs
def output_dir(step: str):
    return paths.RESULTS / "benchmark" / STEP_NAMES[step]


def run(step: str, methods=None, sets=ALL_SETS, trials=None, redo=False, seed=0) -> pd.DataFrame:
    d, F = load(step)
    cache = output_dir(step) / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    selected = [BY_CODE[c] for c in methods] if methods else METHODS
    print(f"=== {STEP_NAMES[step]}: {len(selected)} methods, sets {', '.join(sets)}")
    for method in selected:
        if not method.available():
            print(f"   {method.code:8s} skipped: package '{method.package}' missing")
            continue
        for input_set in (["REF"] if method.columns else sets):
            f = cache / f"{method.code}__{input_set}.pkl"
            if f.exists() and not redo:
                continue
            try:
                result = evaluate(method, input_set, d, F, step, trials, seed)
            except Exception as e:
                print(f"   {method.code:8s} {input_set:3s} FAILED: {type(e).__name__}: {e}")
                continue
            if result is not None:
                f.write_bytes(pickle.dumps(result))
    return summarise(step)


def read_cache(step: str) -> list[dict]:
    return [pickle.loads(f.read_bytes()) for f in sorted((output_dir(step) / "cache").glob("*.pkl"))]


def add_ensembles(results: list[dict]) -> list[dict]:
    """ENS: mean prediction of the best methods of each set (by cross-validated KGE)."""
    for input_set in sorted({r["set"] for r in results} - {"REF"}):
        best = sorted([r for r in results if r["set"] == input_set], key=lambda r: -r["KGE cv"])
        best = best[:config.ENSEMBLE_SIZE]
        if len(best) < 2:
            continue
        common = best[0]["prediction"].index
        for r in best[1:]:
            common = common.intersection(r["prediction"].index)
        mean = pd.concat([r["prediction"].loc[common] for r in best], axis=1).mean(axis=1)
        results.append({"code": "ENS", "set": input_set, "params": {"members": [r["code"] for r in best]},
                        "KGE cv": np.nan, "NSE log cv": np.nan, "n train": best[0]["n train"],
                        "train period": best[0]["train period"], "prediction": mean, "seconds": 0.0})
    return results


def summarise(step: str) -> pd.DataFrame:
    """Scores on the test year for every pair; writes scores.csv and predictions.csv."""
    d, _ = load(step)
    results = add_ensembles(read_cache(step))
    flow_end = d["Q"].last_valid_index()
    rows, predictions = [], {}
    for r in results:
        p = r["prediction"]
        obs = d.loc[p.index, "SSC"]
        window = p.index[(p.index <= flow_end) & d.loc[p.index, "Q"].notna()]
        name = BY_CODE[r["code"]].name if r["code"] in BY_CODE else f"Ensemble ({config.ENSEMBLE_SIZE} best)"
        row = {"Method": name, "Code": r["code"], "Set": r["set"], "Set name": config.SET_NAMES[r["set"]],
               "KGE cv": r["KGE cv"], "NSE log cv": r["NSE log cv"], "n train": r["n train"],
               "Training": r["train period"], "Seconds": r["seconds"], "Parameters": r["params"]}
        if len(window) > 10:
            row.update(scores(obs.loc[window], p.loc[window], d.loc[window, "Q"], step))
        if step == "h" and len(window) > 10:            # daily means of hourly predictions
            daily = pd.DataFrame({"o": obs.loc[window], "s": p.loc[window]}).resample("D").agg(["mean", "count"])
            daily = daily[daily[("o", "count")] >= 18]
            s = scores(daily[("o", "mean")], daily[("s", "mean")])
            row.update({"NSE (daily mean)": s["NSE"], "KGE (daily mean)": s["KGE"]})
        if len(p) > len(window) + 10:                   # sets without flow: whole test year
            s = scores(obs, p)
            row.update({"NSE full year": s["NSE"], "KGE full year": s["KGE"], "PBIAS full year (%)": s["PBIAS (%)"]})
        rows.append(row)
        predictions[f"{r['code']}|{r['set']}"] = p

    table = pd.DataFrame(rows).sort_values("KGE", ascending=False).reset_index(drop=True)
    out = output_dir(step)
    table.to_csv(out / "scores.csv", index=False)
    pred = pd.DataFrame(predictions)
    pred.insert(0, "SSC observed", d.loc[pred.index, "SSC"])
    pred.insert(1, "Q", d.loc[pred.index, "Q"])
    pred.to_csv(out / "predictions.csv")
    return table


def selected_model(table: pd.DataFrame) -> pd.Series:
    """Best pair according to cross-validation (chosen without looking at the test year)."""
    return table.dropna(subset=["KGE cv"]).sort_values("KGE cv", ascending=False).iloc[0]


def main():
    parser = argparse.ArgumentParser(description="Train and test all methods on the test year.")
    parser.add_argument("--step", choices=["d", "h"], default="d", help="d = daily, h = hourly")
    parser.add_argument("--methods", nargs="*", help="method codes (default: all)")
    parser.add_argument("--sets", nargs="*", default=ALL_SETS, help="input sets (default: A to G)")
    parser.add_argument("--trials", type=int, help="hyperparameter configurations per method")
    parser.add_argument("--redo", action="store_true", help="recompute pairs already in the cache")
    args = parser.parse_args()

    table = run(args.step, args.methods, args.sets, args.trials, args.redo)
    from src.benchmark.figures import make_figures
    make_figures(args.step, table)
    columns = ["Method", "Set", "KGE cv", "NSE", "KGE", "NSE log", "PBIAS (%)", "Load error (%)"]
    print(table[[c for c in columns if c in table]].round(2).to_string())
    best = selected_model(table)
    print(f"\nSelected by cross-validation: {best['Method']} [{best['Set']}] -> "
          f"KGE {config.TEST_YEAR} {best['KGE']:.2f}, load error {best['Load error (%)']:+.0f} %")


if __name__ == "__main__":
    main()
