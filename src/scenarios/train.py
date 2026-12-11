"""Train the ML models on ALL the real data, before testing them on the scenarios.

Unlike the benchmark, no year is held out: each (method, input set) learns on every time step where its
inputs and SSC exist (sets with Pont ar Bled flow stop in 06/2024). The scenarios play the role of the test.

Hyperparameters: same random search + blocked cross-validation as the benchmark, or, with
--benchmark-params, the ones the benchmark already chose (much faster).

Each model is saved with its input columns and the range of each input seen in training, to measure
extrapolation in the scenarios.

Output: models/<daily|hourly>/<code>__<set>.pkl and summary.csv

Usage:
    python -m src.scenarios.train --step d
    python -m src.scenarios.train --step h --methods CART RF XGB LSTM --sets E F G --benchmark-params
"""
import argparse
import pickle
import time
import warnings

import cloudpickle             # the PyTorch networks are classes defined inside functions: plain pickle fails
import numpy as np
import pandas as pd

from src import paths
from src.benchmark.estimators import torch_device
from src.benchmark.methods import BY_CODE, METHODS
from src.benchmark.model import Model
from src.benchmark.run import ALL_SETS, STEP_NAMES, columns_for, load, output_dir, tune
from src.metrics import scores

warnings.filterwarnings("ignore")


def model_dir(step: str):
    return paths.MODELS / STEP_NAMES[step]


# --------------------------------------------------------------------------- PyTorch: CPU <-> GPU
def _networks(estimator) -> list:
    if hasattr(estimator, "nets"):
        return list(estimator.nets)
    if hasattr(estimator, "net"):
        return [estimator.net]
    return []


def to_cpu(model: Model) -> Model:
    """A model trained on GPU must load on a machine without one."""
    for net in _networks(model.estimator):
        net.cpu()
    return model


def read_model(f) -> dict:
    """Load a saved model and move its networks to the GPU if there is one."""
    r = pickle.loads(f.read_bytes())
    networks = _networks(r["model"].estimator)
    if networks:
        device = torch_device()
        for net in networks:
            net.to(device)
    return r


# --------------------------------------------------------------------------- one pair
def benchmark_params(code: str, input_set: str, step: str) -> dict | None:
    f = output_dir(step) / "cache" / f"{code}__{input_set}.pkl"
    return pickle.loads(f.read_bytes())["params"] if f.exists() else None


def train(method, input_set, d, F, step, trials=None, seed=0, reuse=False) -> dict | None:
    columns = columns_for(method, input_set, F, step)
    if not columns:
        return None
    rows = d.index[F[columns].notna().all(axis=1) & d["SSC"].notna()]
    if len(rows) < 50:
        return None
    ssc = d["SSC"]
    t0 = time.perf_counter()

    params = benchmark_params(method.code, input_set, step) if reuse else None
    kge_cv = np.nan
    if params is None:
        tried = tune(method, columns, F, rows, ssc, step, trials, seed)
        if not tried:
            return None
        best = max(tried, key=lambda t: t["KGE cv"])
        params, kge_cv = best["params"], best["KGE cv"]

    model = Model(method, columns, params, step, seed).fit(F, rows, ssc)
    fit = scores(ssc[rows], model.predict(F, rows))
    seconds = time.perf_counter() - t0
    print(f"   {method.code:8s} {input_set:3s} KGE cv {kge_cv:+.2f}  KGE fit {fit['KGE']:+.2f}  "
          f"({len(rows)} rows, {rows.min():%m/%Y} -> {rows.max():%m/%Y}, {seconds:.0f} s)")
    return {"code": method.code, "set": input_set, "step": step, "columns": columns, "params": params,
            "KGE cv": kge_cv, "KGE fit": fit["KGE"], "NSE fit": fit["NSE"], "n train": len(rows),
            "train period": f"{rows.min():%m/%Y} -> {rows.max():%m/%Y}",
            "input range": F.loc[rows, columns].agg(["min", "max"]), "max SSC train": float(ssc[rows].max()),
            "seconds": seconds, "model": to_cpu(model)}


def run(step, methods=None, sets=ALL_SETS, trials=None, redo=False, reuse=False, seed=0) -> pd.DataFrame:
    d, F = load(step)
    folder = model_dir(step)
    folder.mkdir(parents=True, exist_ok=True)
    selected = [BY_CODE[c] for c in methods] if methods else METHODS
    print(f"=== Training on all data, {STEP_NAMES[step]}: {len(selected)} methods, sets {', '.join(sets)}")
    for method in selected:
        if not method.available():
            print(f"   {method.code:8s} skipped: package '{method.package}' missing")
            continue
        for input_set in (["REF"] if method.columns else sets):
            f = folder / f"{method.code}__{input_set}.pkl"
            if f.exists() and not redo:
                continue
            try:
                result = train(method, input_set, d, F, step, trials, seed, reuse)
            except Exception as e:
                print(f"   {method.code:8s} {input_set:3s} FAILED: {type(e).__name__}: {e}")
                continue
            if result is not None:
                f.write_bytes(cloudpickle.dumps(result))
    return summary(step)


def summary(step: str) -> pd.DataFrame:
    folder = model_dir(step)
    keys = ("code", "set", "KGE cv", "KGE fit", "NSE fit", "n train", "train period", "max SSC train", "seconds")
    rows = []
    for f in sorted(folder.glob("*.pkl")):
        r = pickle.loads(f.read_bytes())
        rows.append({k: r[k] for k in keys} | {"params": r["params"]})
    table = pd.DataFrame(rows)
    if len(table):
        table.to_csv(folder / "summary.csv", index=False)
    return table


def main():
    parser = argparse.ArgumentParser(description="Train the models on all real data.")
    parser.add_argument("--step", choices=["d", "h"], default="d", help="d = daily, h = hourly")
    parser.add_argument("--methods", nargs="*", help="method codes (default: all)")
    parser.add_argument("--sets", nargs="*", default=ALL_SETS)
    parser.add_argument("--trials", type=int, help="hyperparameter configurations per method")
    parser.add_argument("--redo", action="store_true", help="retrain models that already exist")
    parser.add_argument("--benchmark-params", action="store_true",
                        help="reuse the hyperparameters chosen by the benchmark (no cross-validation)")
    args = parser.parse_args()
    table = run(args.step, args.methods, args.sets, args.trials, args.redo, args.benchmark_params)
    print(f"\n{len(table)} models in {model_dir(args.step).relative_to(paths.ROOT)}")


if __name__ == "__main__":
    main()
