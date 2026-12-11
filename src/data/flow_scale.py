"""Conversion between the two flow records at Pont ar Bled.

- Cerema archive (15 min): used by the ML models and the scenario generator.
- HydroPortail J341303001: used by HEC-HMS.

Both follow the same river (log correlation ~0.98) but the archive is about 3.7 times lower in volume.
We fit, on common days, a power law
    Q_hydroportail = a * Q_archive ** b
and save a and b to data/clean/flow_scale.json.

Usage: python -m src.data.flow_scale   (after python -m src.data.hubeau)
"""
import json

import numpy as np
import pandas as pd

from src import paths

MIN_VALUES_PER_DAY = 90     # out of 96 fifteen-minute values


def to_hydroportail(q_archive, a: float, b: float):
    """Archive flow -> HydroPortail scale (m³/s)."""
    return a * np.power(q_archive, b)


def to_archive(q_hydroportail, a: float, b: float):
    """HydroPortail flow -> archive scale (m³/s). Exact inverse of to_hydroportail."""
    return np.power(np.asarray(q_hydroportail) / a, 1.0 / b)


def load() -> tuple[float, float]:
    """Read (a, b) from data/clean/flow_scale.json."""
    fit = json.loads(paths.FLOW_SCALE.read_text())
    return fit["a"], fit["b"]


def fit() -> dict:
    q = pd.read_csv(paths.FLOW_PAB_15MIN, parse_dates=[0], index_col=0).iloc[:, 0]
    archive = q.resample("D").mean()[q.resample("D").count() >= MIN_VALUES_PER_DAY]
    hydroportail = pd.read_csv(paths.FLOW_PAB_HYDROPORTAIL, parse_dates=["date"], index_col="date")["debit_m3s"]
    both = pd.concat({"archive": archive, "hp": hydroportail}, axis=1, sort=True).dropna()
    both = both[(both > 0).all(axis=1)]

    b, log_a = np.polyfit(np.log(both["archive"]), np.log(both["hp"]), 1)
    a = float(np.exp(log_a))
    predicted = to_hydroportail(both["archive"], a, b)
    return {
        "a": round(a, 4), "b": round(float(b), 4),
        "days": len(both), "start": str(both.index.min().date()), "end": str(both.index.max().date()),
        "log_correlation": round(float(np.log(both).corr().iloc[0, 1]), 4),
        "volume_ratio_hp_over_archive": round(float(both["hp"].sum() / both["archive"].sum()), 3),
        "volume_error_after_conversion_pct": round(float(100 * (predicted.sum() / both["hp"].sum() - 1)), 2),
    }


def main():
    result = fit()
    paths.CLEAN.mkdir(parents=True, exist_ok=True)
    paths.FLOW_SCALE.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
