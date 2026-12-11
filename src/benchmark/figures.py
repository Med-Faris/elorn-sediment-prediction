"""Benchmark figures, written to results/benchmark/<step>/figures/."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.benchmark import config  # noqa: E402
from src.benchmark.run import STEP_NAMES, output_dir  # noqa: E402
from src.metrics import SECONDS  # noqa: E402

plt.rcParams.update({"axes.grid": True, "grid.color": "#e6e5e0", "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def kge_heatmap(table, step, folder):
    """KGE of every method x input set."""
    h = table.pivot_table(index="Code", columns="Set", values="KGE", aggfunc="first")
    h = h.loc[h.max(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(1.2 * h.shape[1] + 3, 0.32 * h.shape[0] + 1.5))
    im = ax.imshow(h.to_numpy(), cmap="RdYlGn", vmin=-0.5, vmax=1, aspect="auto")
    ax.set_xticks(range(h.shape[1]), [config.SET_NAMES[c] for c in h.columns], rotation=20, ha="right")
    ax.set_yticks(range(h.shape[0]), h.index)
    for i in range(h.shape[0]):
        for j in range(h.shape[1]):
            if pd.notna(h.iat[i, j]):
                ax.text(j, i, f"{h.iat[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="KGE (1 = perfect)")
    ax.set_title(f"SSC KGE on {config.TEST_YEAR}, {STEP_NAMES[step]}")
    return _save(fig, folder / "1_kge_methods_sets.png")


def best_set_per_method(table, step, folder):
    """NSE, KGE and load error of the best input set of each method."""
    b = table.dropna(subset=["KGE"]).sort_values("KGE", ascending=False).drop_duplicates("Code")
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.3 * len(b) + 1.5), sharey=True)
    y = np.arange(len(b))
    for ax, col in zip(axes, ["NSE", "KGE", "Load error (%)"]):
        ax.barh(y, b[col].clip(lower=-1 if col != "Load error (%)" else None), color="#2a78d6")
        ax.axvline(0, color="#52514e", lw=0.8)
        ax.set_title(col)
    axes[0].set_yticks(y, [f"{c} [{s}]" for c, s in zip(b["Code"], b["Set"])])
    axes[0].invert_yaxis()
    fig.suptitle(f"Best input set of each method, test {config.TEST_YEAR}, {STEP_NAMES[step]}")
    return _save(fig, folder / "2_best_set_per_method.png")


def time_series(pred, keys, step, folder):
    """Observed SSC and the best models (by cross-validation) over the test year."""
    window = pred.index[pred["Q"].notna()]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(window, pred.loc[window, "SSC observed"], color="black", lw=1, label="observed")
    for k in keys:
        ax.plot(window, pred.loc[window, k], lw=0.9, label=k.replace("|", " [") + "]")
    ax.set_yscale("log")
    ax.set_ylabel("SSC (mg/L)")
    ax.legend(fontsize=7, ncol=3)
    ax.set_title(f"SSC {config.TEST_YEAR}, observed and predicted ({STEP_NAMES[step]})")
    return _save(fig, folder / "3_time_series.png")


def monthly_loads(pred, keys, step, folder):
    window = pred.index[pred["Q"].notna()]
    to_tonnes = SECONDS[step] / 1e6
    loads = pd.DataFrame({"Observed": pred.loc[window, "SSC observed"] * pred.loc[window, "Q"] * to_tonnes})
    for k in keys:
        loads[k.replace("|", " [") + "]"] = pred.loc[window, k] * pred.loc[window, "Q"] * to_tonnes
    loads = loads.resample("MS").sum()
    fig, ax = plt.subplots(figsize=(10, 4))
    width = 0.8 / loads.shape[1]
    for i, c in enumerate(loads.columns):
        ax.bar(np.arange(len(loads)) + i * width, loads[c], width, label=c,
               color="black" if c == "Observed" else None)
    ax.set_xticks(np.arange(len(loads)) + 0.4 - width / 2, loads.index.strftime("%m/%Y"))
    ax.set_ylabel("SSC load (t/month)")
    ax.legend(fontsize=7)
    ax.set_title(f"Monthly SSC loads {config.TEST_YEAR} ({STEP_NAMES[step]})")
    return _save(fig, folder / "4_monthly_loads.png")


def without_flow(table, pred, step, folder):
    """Best model without Pont ar Bled flow, over the whole test year."""
    candidates = table[table["Set"].isin(["B", "E", "F"])].dropna(subset=["KGE cv"])
    if candidates.empty:
        return None
    best = candidates.sort_values("KGE cv", ascending=False).iloc[0]
    key = f"{best['Code']}|{best['Set']}"
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(pred.index, pred["SSC observed"], color="black", lw=1, label="observed")
    ax.plot(pred.index, pred[key], color="#eb6834", lw=0.9, label=key.replace("|", " [") + "]")
    flow_end = pred["Q"].last_valid_index()
    ax.axvline(flow_end, color="#52514e", ls="--", lw=0.8)
    ax.text(flow_end, ax.get_ylim()[1], " end of flow record", fontsize=7, va="top")
    ax.set_yscale("log")
    ax.set_ylabel("SSC (mg/L)")
    ax.legend(fontsize=7)
    ax.set_title(f"Model without flow over {config.TEST_YEAR} ({STEP_NAMES[step]})")
    return _save(fig, folder / "5_without_flow.png")


def make_figures(step: str, table: pd.DataFrame | None = None, n_curves: int = 3) -> list:
    out = output_dir(step)
    if table is None:
        table = pd.read_csv(out / "scores.csv")
    pred = pd.read_csv(out / "predictions.csv", parse_dates=[0], index_col=0)
    folder = out / "figures"
    folder.mkdir(parents=True, exist_ok=True)

    best_cv = table.dropna(subset=["KGE cv"]).sort_values("KGE cv", ascending=False).drop_duplicates("Code")
    keys = [f"{c}|{s}" for c, s in zip(best_cv["Code"], best_cv["Set"])][:n_curves]
    if "SRC|REF" in pred and "SRC|REF" not in keys:
        keys.append("SRC|REF")

    return [kge_heatmap(table, step, folder), best_set_per_method(table, step, folder),
            time_series(pred, keys, step, folder), monthly_loads(pred, keys, step, folder),
            without_flow(table, pred, step, folder)]
