"""Test the models trained on all real data (src.scenarios.train) on the virtual scenarios.

For every scenario, realisation and model:
  * predict SSC over the evaluated year from the model inputs only (rain, flows, season), as on real data;
  * compare with the generator's "truth": NSE, KGE, NSE log, PBIAS, annual load error;
  * during the extreme event (storm + 7 days): load error and predicted / true peak;
  * extrapolation: share of time steps with an input outside the training range, and share of predictions
    capped by the model's safety bound (max training log SSC + 1).
Results are then summarised per (scenario, model) by the median and the 10-90 % range over realisations.

Output: results/scenarios/<daily|hourly>/
        scores_detail.csv, scores_summary.csv, annual_loads.csv, predictions_r0/<S>.csv, figures/

Usage:
    python -m src.scenarios.evaluate --step d
    python -m src.scenarios.evaluate --step h --scenarios S1 S2 --models CART__E RF__F
"""
import argparse
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import paths  # noqa: E402
from src.benchmark.config import ENSEMBLE_SIZE  # noqa: E402
from src.benchmark.features import build_features  # noqa: E402
from src.benchmark.run import STEP_NAMES  # noqa: E402
from src.metrics import load_tonnes, scores  # noqa: E402
from src.scenarios.definitions import BY_CODE, SCENARIOS  # noqa: E402
from src.scenarios.train import model_dir, read_model  # noqa: E402

warnings.filterwarnings("ignore")
FILE_SUFFIX = {"d": "daily", "h": "hourly"}


def output_dir(step: str):
    return paths.RESULTS / "scenarios" / STEP_NAMES[step]


def load_scenario(code: str, k: int, step: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.read_csv(paths.SCENARIO_DATA / code / f"r{k}_{FILE_SUFFIX[step]}.csv", parse_dates=[0], index_col=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        F = build_features(d, step)
    return d, F


def realisations(code: str, step: str) -> list[int]:
    files = (paths.SCENARIO_DATA / code).glob(f"r*_{FILE_SUFFIX[step]}.csv")
    return sorted(int(f.name[1:].split("_")[0]) for f in files)


def event_scores(true, pred, flow, step) -> dict:
    observed, predicted = load_tonnes(true, flow, step), load_tonnes(pred, flow, step)
    return {"event load error (%)": 100 * (predicted - observed) / observed,
            "event peak predicted / true": pred.max() / true.max()}


def evaluate(r: dict, d: pd.DataFrame, F: pd.DataFrame, step: str) -> tuple[dict, pd.Series]:
    """Scores of one model on one scenario realisation."""
    model, columns = r["model"], r["columns"]
    index = d.index[d["evaluation"].astype(bool)]
    pred = pd.Series(model.predict(F, index), index=index)
    true, flow = d.loc[index, "SSC"], d.loc[index, "Q"]
    s = scores(true, pred, flow, step)

    lo, hi = r["input range"].loc["min"], r["input range"].loc["max"]
    X = F.loc[index, columns]
    outside = ((X < lo) | (X > hi)).any(axis=1)
    cap = np.exp(model.log_range[1]) * model.duan
    s.update({"outside training range (%)": 100 * outside.mean(),
              "capped predictions (%)": 100 * (pred >= 0.999 * cap).mean(),
              "max SSC true": true.max(), "max SSC predicted": pred.max(), "max SSC train": r["max SSC train"]})

    event = index[d.loc[index, "event"].astype(bool)]
    if len(event):
        s.update(event_scores(true[event], pred[event], flow[event], step))
        s["outside training range, event (%)"] = 100 * outside[event].mean()
    return s, pred


def run(step: str, scenarios=None, models=None) -> pd.DataFrame:
    files = sorted(model_dir(step).glob("*.pkl"))
    if models:
        files = [f for f in files if f.stem in models]
    if not files:
        raise SystemExit(f"no model in {model_dir(step)}: run python -m src.scenarios.train --step {step}")
    print(f"Loading {len(files)} models ({STEP_NAMES[step]})")
    loaded = {f.stem: read_model(f) for f in files}

    def rank(name):                                    # by CV score, or by fit when params were reused
        r = loaded[name]
        return r["KGE cv"] if np.isfinite(r["KGE cv"]) else r["KGE fit"]

    members = sorted((n for n in loaded if not n.endswith("__REF")), key=rank, reverse=True)[:ENSEMBLE_SIZE]

    out = output_dir(step)
    (out / "predictions_r0").mkdir(parents=True, exist_ok=True)
    rows = []
    for code in scenarios or [s.code for s in SCENARIOS]:
        ks = realisations(code, step)
        if not ks:
            print(f"   {code}: no data (run python -m src.scenarios.generate)")
            continue
        for k in ks:
            d, F = load_scenario(code, k, step)
            preds = {}
            for name, r in loaded.items():
                try:
                    s, p = evaluate(r, d, F, step)
                except Exception as e:
                    print(f"   {code} r{k} {name}: failed ({type(e).__name__}: {e})")
                    continue
                preds[name] = p
                rows.append({"scenario": code, "realisation": k, "model": name, "method": r["code"],
                             "set": r["set"], **s})

            if len(members) >= 2 and all(n in preds for n in members):
                ens = pd.concat([preds[n] for n in members], axis=1).mean(axis=1)
                idx = ens.index
                s = scores(d.loc[idx, "SSC"], ens, d.loc[idx, "Q"], step)
                event = idx[d.loc[idx, "event"].astype(bool)]
                if len(event):
                    s.update(event_scores(d.loc[event, "SSC"], ens[event], d.loc[event, "Q"], step))
                rows.append({"scenario": code, "realisation": k, "model": "ENS", "method": "ENS",
                             "set": "+".join(members), **s})
                preds["ENS"] = ens

            if k == ks[0]:
                p = pd.DataFrame(preds)
                for i, c in enumerate(("SSC", "Q", "P", "event")):
                    p.insert(i, "SSC true" if c == "SSC" else c, d.loc[p.index, c])
                p.to_csv(out / "predictions_r0" / f"{code}.csv")
        print(f"   {code}: {len(ks)} realisations evaluated")

    detail = pd.DataFrame(rows)
    detail.to_csv(out / "scores_detail.csv", index=False)
    table = summarise(detail)
    table.to_csv(out / "scores_summary.csv", index=False)
    annual_loads(detail).to_csv(out / "annual_loads.csv")
    figures(detail, step)
    return table


def summarise(detail: pd.DataFrame) -> pd.DataFrame:
    """Median and 10-90 % range over realisations, per (scenario, model)."""
    metrics = [c for c in ("NSE", "KGE", "NSE log", "PBIAS (%)", "Load error (%)", "event load error (%)",
                           "event peak predicted / true", "outside training range (%)", "capped predictions (%)")
               if c in detail]
    g = detail.groupby(["scenario", "model"])[metrics]
    table = pd.concat([g.median().add_suffix(" median"), g.quantile(0.1).add_suffix(" q10"),
                       g.quantile(0.9).add_suffix(" q90")], axis=1)
    order = sorted(table.columns, key=lambda c: (metrics.index(c.rsplit(" ", 1)[0]), c))
    return table[order].reset_index()


def annual_loads(detail: pd.DataFrame) -> pd.DataFrame:
    """True and predicted annual load (median over realisations) and the spread between models."""
    m = detail[detail["model"] != "ENS"]
    per_model = m.groupby(["scenario", "model"])["Predicted load (t)"].median().unstack()
    return pd.DataFrame({
        "true load (t, median)": m.groupby("scenario")["Observed load (t)"].median(),
        "predicted, median of models (t)": per_model.median(axis=1),
        "predicted, min of models (t)": per_model.min(axis=1),
        "predicted, max of models (t)": per_model.max(axis=1),
        "spread between models (CV %)": 100 * per_model.std(axis=1) / per_model.mean(axis=1)})


def figures(detail: pd.DataFrame, step: str):
    folder = output_dir(step) / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    codes = [s.code for s in SCENARIOS if s.code in set(detail["scenario"])]
    m = detail[detail["model"] != "ENS"]

    # 1. annual load error per scenario (all models, all realisations)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.boxplot([m.loc[m["scenario"] == c, "Load error (%)"].dropna() for c in codes], showfliers=False)
    ax.set_xticks(range(1, len(codes) + 1), codes)
    ax.axhline(0, color="k", lw=.7)
    ax.set_ylabel("Annual load error (%)")
    ax.set_title(f"Annual SSC load error of the models, per scenario ({STEP_NAMES[step]})", fontsize=9)
    fig.tight_layout()
    fig.savefig(folder / "1_load_error_per_scenario.png", dpi=150)
    plt.close(fig)

    # 2. extreme event peak: predicted / true
    peak = "event peak predicted / true"
    events = m.dropna(subset=[peak]) if peak in m else m.iloc[:0]
    if len(events):
        with_event = [c for c in codes if c in set(events["scenario"])]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.boxplot([events.loc[events["scenario"] == c, peak] for c in with_event], showfliers=False)
        ax.set_xticks(range(1, len(with_event) + 1), with_event)
        ax.axhline(1, color="k", lw=.7)
        ax.set_yscale("log")
        ax.set_ylabel("Predicted / true SSC peak")
        ax.set_title("Extreme events: do the models reach the peak?", fontsize=9)
        fig.tight_layout()
        fig.savefig(folder / "2_event_peak.png", dpi=150)
        plt.close(fig)

    # 3. time series of realisation 0: truth, ensemble and the 3 best models of the scenario
    for c in codes:
        scenario = BY_CODE[c]
        f = output_dir(step) / "predictions_r0" / f"{c}.csv"
        if not f.exists():
            continue
        p = pd.read_csv(f, parse_dates=[0], index_col=0)
        if scenario.event:
            start = pd.Timestamp(scenario.event[0])
            p = p.loc[start - pd.Timedelta(days=10):start + pd.Timedelta(days=15)]
        best = (m[(m["scenario"] == c) & (m["realisation"] == 0)].sort_values("KGE", ascending=False)["model"]
                .head(3).tolist())
        fig, ax = plt.subplots(figsize=(11, 3.2))
        ax.plot(p.index, p["SSC true"], color="k", lw=1, label="truth (generator)")
        for name in best + ["ENS"]:
            if name in p:
                ax.plot(p.index, p[name], lw=.8, label=name)
        ax.set_yscale("log")
        ax.set_ylabel("SSC (mg/L)")
        rain = ax.twinx()
        rain.bar(p.index, p["P"], width=1 / 24 if step == "h" else 1, color="tab:blue", alpha=.3)
        rain.invert_yaxis()
        rain.set_ylabel("Rain (mm)")
        ax.legend(fontsize=7, loc="upper left")
        ax.set_title(f"{c} · {scenario.name} (realisation 0, {STEP_NAMES[step]})", fontsize=9)
        fig.tight_layout()
        fig.savefig(folder / f"3_time_series_{c}.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Test the trained models on the scenarios.")
    parser.add_argument("--step", choices=["d", "h"], default="d", help="d = daily, h = hourly")
    parser.add_argument("--scenarios", nargs="*", help="scenario codes (default: all)")
    parser.add_argument("--models", nargs="*", help="model names, e.g. CART__E RF__F (default: all)")
    args = parser.parse_args()
    table = run(args.step, args.scenarios, args.models)
    pd.set_option("display.width", 220)
    columns = [c for c in table.columns if c.endswith(" median")][:6]
    print(table[["scenario", "model"] + columns].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
