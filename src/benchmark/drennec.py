"""Does the Drennec flow help predict SSC at Pont ar Bled?

Four angles:
  1. Hydrology: share of the Drennec in the Pont ar Bled flow, monthly regime, response to rain.
  2. Correlations with log(SSC), simple and partial (given rain and season).
  3. Paired comparison of the methods: set E (rain + season) vs F (+ Drennec), D vs G (+ Drennec),
     from the benchmark scores (run src.benchmark.run first, daily and hourly).
  4. Permutation importance of variable groups (gradient boosting, sets G and F).

Outputs: results/drennec/
Usage: python -m src.benchmark.drennec
"""
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

from src import paths  # noqa: E402
from src.benchmark.config import input_sets  # noqa: E402
from src.benchmark.run import cv_folds, load, output_dir, train_test_split  # noqa: E402

warnings.filterwarnings("ignore")
OUT = paths.RESULTS / "drennec"
MONTHS = "J F M A M J J A S O N D".split()


# --------------------------------------------------------------------------- 1. hydrology
def hydrology(daily: pd.DataFrame, hourly: pd.DataFrame) -> dict:
    q = pd.read_csv(paths.FLOW_PAB_HOURLY_2026)
    q.index = pd.to_datetime(q["Date"] + " " + q["Time"], format="%m/%d/%Y %I:%M:%S %p")
    both = pd.concat([q["Debit"].rename("Q_HP"), hourly["QD"]], axis=1, sort=True).dropna()
    result = {"drennec_share_2026_median": (both.QD / both.Q_HP).median(),
              "mean_flow_PAB_hydroportail_2026": both.Q_HP.mean(), "mean_flow_drennec_2026": both.QD.mean(),
              "corr_QD_Q_hydroportail_2026": both.corr().iloc[0, 1]}

    # response to rain: correlation between hourly rain and the flow change k hours later
    response = pd.DataFrame({v: [hourly["P"].corr(hourly[v].diff().shift(-k)) for k in range(25)]
                             for v in ("Q", "QD")})

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ax[0].plot(both.index, both.Q_HP, lw=.8, label="Pont ar Bled (HydroPortail)")
    ax[0].plot(both.index, both.QD, lw=.8, label="Drennec (below the dam)")
    ax[0].set_ylabel("Flow (m³/s)")
    ax[0].legend(fontsize=7)
    ax[0].set_title(f"Winter 2026: Drennec = {100 * result['drennec_share_2026_median']:.0f} % of the flow",
                    fontsize=9)
    monthly = daily[["QD", "P"]].groupby(daily.index.month).mean()
    ax[1].bar(range(12), monthly.QD, color="tab:orange")
    ax[1].set_xticks(range(12), MONTHS)
    ax[1].set_ylabel("Mean Drennec flow (m³/s)")
    twin = ax[1].twinx()
    twin.plot(range(12), monthly.P, "k.-")
    twin.set_ylabel("Rain (mm/day)")
    ax[1].set_title("Regime 2020-2026: low-flow support in summer", fontsize=9)
    ax[2].plot(response.index, response.Q, label="Pont ar Bled (archive)")
    ax[2].plot(response.index, response.QD, label="Drennec")
    ax[2].set_xlabel("Delay after rain (h)")
    ax[2].set_ylabel("corr(rain, flow change)")
    ax[2].set_title("Response to rain", fontsize=9)
    ax[2].legend(fontsize=7)
    plt.tight_layout()
    fig.savefig(OUT / "1_hydrology.png", dpi=150)
    plt.close(fig)
    result["max_rain_response_PAB"] = response.Q.max()
    result["max_rain_response_drennec"] = response.QD.max()
    return result


# --------------------------------------------------------------------------- 2. correlations
def _residual(y: pd.Series, X: pd.DataFrame) -> pd.Series:
    A = np.column_stack([X.values, np.ones(len(X))])
    return y - A @ np.linalg.lstsq(A, y.values, rcond=None)[0]


def correlations(daily: pd.DataFrame) -> pd.DataFrame:
    """Correlation of daily log(SSC) with each flow, then partial correlation given rain (d, d-1, d-2) + season."""
    d = daily.copy()
    d["logSSC"] = np.log(d.SSC)
    d["logQ"], d["logQD"] = np.log(d.Q), np.log(d.QD)
    d["logQinter"] = np.log((d.Q - d.QD).where(d.Q > d.QD))
    angle = 2 * np.pi * d.index.dayofyear / 365.25
    controls = pd.DataFrame({"p0": np.log1p(d.P), "p1": np.log1p(d.P.shift(1)), "p2": np.log1p(d.P.shift(2)),
                             "sin": np.sin(angle), "cos": np.cos(angle)}, index=d.index)
    rows = []
    for var, name in (("logQD", "Drennec"), ("logQ", "Pont ar Bled (archive)"), ("logQinter", "Q - QD (archive)")):
        for period, mask in (("2022-2026 (Drennec only)", d.index.year >= 2022), ("2022 - 06/2024", d.Q.notna())):
            if var != "logQD" and period.startswith("2022-2026"):
                continue
            ok = mask & controls.notna().all(axis=1) & d[["logSSC", var]].notna().all(axis=1)
            y, x, C = d.logSSC[ok], d[var][ok], controls[ok]
            r2_controls = 1 - _residual(y, C).var() / y.var()
            r2_all = 1 - _residual(y, C.assign(x=x)).var() / y.var()
            rows.append({"Flow": name, "Period": period, "n days": int(ok.sum()), "simple corr": y.corr(x),
                         "partial corr (given rain + season)": _residual(y, C).corr(_residual(x, C)),
                         "R² rain + season": r2_controls, "R² + this flow": r2_all,
                         "R² gain": r2_all - r2_controls})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "correlations.csv", index=False)
    return table


# --------------------------------------------------------------------------- 3. paired benchmark
def paired_comparison() -> pd.DataFrame:
    rows, plotted = [], {}
    for step in ("d", "h"):
        f = output_dir(step) / "scores.csv"
        if not f.exists():
            continue
        t = pd.read_csv(f)
        t = t[~t.Code.isin(["ENS", "CLIM", "SRC", "SRC+P"])]
        for without, with_ in (("E", "F"), ("D", "G")):
            p = t[t.Set == without].set_index("Code").join(t[t.Set == with_].set_index("Code"),
                                                           lsuffix="_without", rsuffix="_with", how="inner")
            for criterion in ("KGE cv", "KGE", "NSE", "NSE log"):
                delta = p[f"{criterion}_with"] - p[f"{criterion}_without"]
                rows.append({"Step": step, "Comparison": f"{without} -> {with_}", "Criterion": criterion,
                             "n methods": len(delta), "median gain": delta.median(),
                             "methods improved": int((delta > 0).sum()),
                             "p (Wilcoxon)": stats.wilcoxon(delta).pvalue if len(delta) > 5 else np.nan})
            load_err = p["Load error (%)_with"].abs() - p["Load error (%)_without"].abs()
            rows.append({"Step": step, "Comparison": f"{without} -> {with_}",
                         "Criterion": "|load error| (%) (negative = better)", "n methods": len(load_err),
                         "median gain": load_err.median(), "methods improved": int((load_err < 0).sum()),
                         "p (Wilcoxon)": stats.wilcoxon(load_err).pvalue if len(load_err) > 5 else np.nan})
            plotted[(step, without, with_)] = p
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "benchmark_with_without_drennec.csv", index=False)
    if not plotted:
        return table

    fig, axes = plt.subplots(1, len(plotted), figsize=(4 * len(plotted), 4), squeeze=False)
    for ax, ((step, without, with_), p) in zip(axes[0], plotted.items()):
        ax.scatter(p["KGE_without"], p["KGE_with"], s=14)
        for code, r in p.iterrows():
            ax.annotate(code, (r["KGE_without"], r["KGE_with"]), fontsize=5)
        lo = np.nanmin(p[["KGE_without", "KGE_with"]].values)
        hi = np.nanmax(p[["KGE_without", "KGE_with"]].values)
        ax.plot([lo, hi], [lo, hi], "k--", lw=.7)
        ax.set_xlabel(f"KGE, set {without} (without Drennec)")
        ax.set_ylabel(f"KGE, set {with_} (with Drennec)")
        ax.set_title("daily" if step == "d" else "hourly", fontsize=9)
    plt.tight_layout()
    fig.savefig(OUT / "2_benchmark_with_without_drennec.png", dpi=150)
    plt.close(fig)
    return table


# --------------------------------------------------------------------------- 4. permutation importance
def _groups(columns: list[str], step: str) -> dict[str, list[str]]:
    sets = input_sets(step)
    drennec_vars = set(sets["G"]) - set(sets["D"])
    groups = {"Drennec": [c for c in columns if c in drennec_vars],
              "Season": [c for c in columns if c.startswith("season")],
              "Rain": [c for c in columns if c in sets["B"]]}
    groups["Pont ar Bled"] = [c for c in columns if c not in sum(groups.values(), [])]
    return {k: v for k, v in groups.items() if v}


def _permuted_error(model, X, y, columns, rng, n=20):
    """Increase of the squared error when a group is shuffled, as a share of the variance of y."""
    base = np.mean((model.predict(X) - y) ** 2)
    increases = []
    for _ in range(n):
        Xp = X.copy()
        Xp[columns] = Xp[columns].values[rng.permutation(len(Xp))]     # same permutation for the whole group
        increases.append(np.mean((model.predict(Xp) - y) ** 2) - base)
    return np.mean(increases) / np.var(y)


def importance(step: str) -> pd.DataFrame:
    d, F = load(step)
    y = np.log(d["SSC"])
    rows = []
    for input_set in ("G", "F"):
        columns = input_sets(step)[input_set]
        train, test = train_test_split(d, F, columns)
        groups = _groups(columns, step)
        rng = np.random.default_rng(0)

        def new_model():
            return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                 min_samples_leaf=20, l2_regularization=1.0, random_state=0)

        cv = {g: [] for g in groups}
        for fold_train, fold_val in cv_folds(train, step):
            m = new_model().fit(F.loc[fold_train, columns], y[fold_train])
            for g, cols in groups.items():
                cv[g].append(_permuted_error(m, F.loc[fold_val, columns], y[fold_val].values, cols, rng))
        m = new_model().fit(F.loc[train, columns], y[train])
        for g, cols in groups.items():
            rows.append({"Step": step, "Set": input_set, "Group": g, "n variables": len(cols),
                         "importance cv": np.mean(cv[g]),
                         "importance test": _permuted_error(m, F.loc[test, columns], y[test].values, cols, rng)})
    return pd.DataFrame(rows)


def importance_figure(table: pd.DataFrame):
    sets = table.Set.unique()
    fig, axes = plt.subplots(1, len(sets), figsize=(5 * len(sets), 3.2), squeeze=False)
    for ax, input_set in zip(axes[0], sets):
        s = table[table.Set == input_set].set_index("Group")[["importance cv", "importance test"]]
        s.plot.barh(ax=ax, color=["tab:blue", "tab:orange"])
        ax.set_xlabel("Error increase when the group is shuffled\n(share of the variance of log SSC)")
        ax.set_title(f"Set {input_set}", fontsize=9)
        ax.set_ylabel("")
    plt.tight_layout()
    fig.savefig(OUT / "3_permutation_importance.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    daily, _ = load("d")
    hourly = pd.read_csv(paths.HOURLY, parse_dates=[0], index_col=0)

    print("== 1. Hydrology")
    for k, v in hydrology(daily, hourly).items():
        print(f"   {k:40s} {v:.3f}")
    print("\n== 2. Correlations with log(SSC), daily")
    print(correlations(daily).round(3).to_string(index=False))
    print("\n== 3. Benchmark with / without Drennec")
    print(paired_comparison().round(3).to_string(index=False))
    print("\n== 4. Permutation importance")
    imp = pd.concat([importance("d"), importance("h")])
    imp.to_csv(OUT / "permutation_importance.csv", index=False)
    importance_figure(imp[imp.Step == "d"])
    print(imp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
