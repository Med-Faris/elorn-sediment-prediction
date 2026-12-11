"""Input variables built from flow (Q, Qmax), Drennec flow (QD) and rainfall (P).

Every variable uses only the current time step and the past: no information from the future.
No variable contains past turbidity or SSC, so a model cannot simply copy the measurement.
"""
import numpy as np
import pandas as pd


def _season(index: pd.DatetimeIndex, f: pd.DataFrame):
    day = index.dayofyear
    f["season_sin"] = np.sin(2 * np.pi * day / 365.25)
    f["season_cos"] = np.cos(2 * np.pi * day / 365.25)


def _dry_time(p: pd.Series, wet_threshold: float) -> pd.Series:
    """Log of the number of dry steps before the current one."""
    wet = p > wet_threshold
    dry = wet.groupby(wet.cumsum()).cumcount().astype(float)
    return np.log1p(dry.shift(1))


def daily_features(d: pd.DataFrame) -> pd.DataFrame:
    q, qmax, p = d["Q"], d["Qmax"], d["P"].clip(lower=0)
    f = pd.DataFrame(index=d.index)
    # flow
    f["logQ"] = np.log(q)
    f["logQmax"] = np.log(qmax)
    f["logQ_lag1"] = f["logQ"].shift(1)
    f["logQ_lag2"] = f["logQ"].shift(2)
    f["dlogQ"] = f["logQ"] - f["logQ_lag1"]                    # > 0 rising, < 0 falling
    f["rising"] = (f["dlogQ"] > 0).astype(float)
    f["logQ_mean7d"] = np.log(q.rolling(7, min_periods=1).mean())
    f["logQ_mean30d"] = np.log(q.rolling(30, min_periods=1).mean())
    f["logQ_max7d"] = np.log(qmax.rolling(7, min_periods=1).max())
    f["logQ_ewm10d"] = np.log(q.ewm(halflife=10).mean())       # proxy for the sediment store
    f["peak_to_mean"] = np.log(qmax / q)                       # fast flood within the day
    # rain
    f["logP"] = np.log1p(p)
    f["logP_lag1"] = np.log1p(p.shift(1))
    for n in (3, 7, 14, 30):
        f[f"P_sum{n}d"] = np.log1p(p.rolling(n, min_periods=1).sum())
    f["P_max3d"] = np.log1p(p.rolling(3, min_periods=1).max())
    f["API"] = np.log1p(p.ewm(halflife=3).mean())               # antecedent precipitation index
    f["dry_time"] = _dry_time(p, wet_threshold=1.0)
    f["rain_x_dry"] = f["logP"] * f["dry_time"]                 # "first flush" after a dry spell
    _season(d.index, f)
    return f


def hourly_features(d: pd.DataFrame) -> pd.DataFrame:
    q, qmax, p = d["Q"], d["Qmax"], d["P"].clip(lower=0)
    lq = np.log(q)
    f = pd.DataFrame(index=d.index)
    # flow
    f["logQ"] = lq
    f["logQmax"] = np.log(qmax)
    for k in (1, 3, 6, 24):
        f[f"logQ_lag{k}h"] = lq.shift(k)
    f["dlogQ"] = lq - lq.shift(1)
    f["dlogQ_3h"] = lq - lq.shift(3)
    f["rising"] = (f["dlogQ_3h"] > 0).astype(float)
    f["logQ_mean24h"] = np.log(q.rolling(24, min_periods=1).mean())
    f["logQ_mean7d"] = np.log(q.rolling(168, min_periods=1).mean())
    f["logQ_mean30d"] = np.log(q.rolling(720, min_periods=1).mean())
    f["logQ_max72h"] = np.log(qmax.rolling(72, min_periods=1).max())
    f["after_peak"] = lq - f["logQ_max72h"]                     # very negative on the falling limb (hysteresis)
    f["logQ_ewm10d"] = np.log(q.ewm(halflife=240).mean())
    # rain
    f["logP"] = np.log1p(p)
    for n, name in ((3, "3h"), (6, "6h"), (24, "24h"), (72, "72h"), (168, "7d"), (720, "30d")):
        f[f"P_sum{name}"] = np.log1p(p.rolling(n, min_periods=1).sum())
    f["P_max6h"] = np.log1p(p.rolling(6, min_periods=1).max())
    f["API"] = np.log1p(p.ewm(halflife=72).mean())
    f["dry_time"] = _dry_time(p, wet_threshold=0.5)
    f["rain_x_dry"] = f["P_sum6h"] * f["dry_time"]
    _season(d.index, f)
    return f


def drennec_features(d: pd.DataFrame, step: str) -> pd.DataFrame:
    """Drennec flow and the intermediate flow Q - QD.

    The Drennec gauge measures water released by the dam, almost free of sediment (it settles in the lake).
    Q - QD is the water coming from the basin between the dam and Pont ar Bled, which carries eroded soil.
    """
    qd, q = d["QD"], d["Q"]
    lqd = np.log(qd)
    f = pd.DataFrame(index=d.index)
    f["logQD"] = lqd
    if step == "d":
        f["logQDmax"] = np.log(d["QDmax"])
        f["logQD_lag1"] = lqd.shift(1)
        f["dlogQD"] = lqd - lqd.shift(1)
        f["logQD_mean7d"] = np.log(qd.rolling(7, min_periods=1).mean())
        f["logQD_mean30d"] = np.log(qd.rolling(30, min_periods=1).mean())
    else:
        for k in (1, 3, 6, 24):
            f[f"logQD_lag{k}h"] = lqd.shift(k)
        f["dlogQD"] = lqd - lqd.shift(1)
        f["dlogQD_3h"] = lqd - lqd.shift(3)
        f["logQD_mean24h"] = np.log(qd.rolling(24, min_periods=1).mean())
        f["logQD_mean7d"] = np.log(qd.rolling(168, min_periods=1).mean())
        f["logQD_mean30d"] = np.log(qd.rolling(720, min_periods=1).mean())
    f["logQinter"] = np.log((q - qd).clip(lower=0.05))
    f["drennec_share"] = (qd / q).clip(upper=1.5)
    return f


def wavelets(x: pd.Series, levels: int, name: str) -> pd.DataFrame:
    """Causal "à trous" Haar wavelet decomposition (uses only the past).

    c_j(t) = (c_{j-1}(t) + c_{j-1}(t - 2^(j-1))) / 2,   d_j = c_{j-1} - c_j
    Returns details d1..dJ (fast to slow variations) and the approximation aJ (trend).
    """
    out = pd.DataFrame(index=x.index)
    c = x.astype(float)
    for j in range(1, levels + 1):
        smoother = 0.5 * (c + c.shift(2 ** (j - 1)))
        out[f"W{name}_d{j}"] = c - smoother
        c = smoother
    out[f"W{name}_a{levels}"] = c
    return out


def build_features(d: pd.DataFrame, step: str) -> pd.DataFrame:
    """All input variables for a daily ('d') or hourly ('h') table."""
    f = daily_features(d) if step == "d" else hourly_features(d)
    levels = 5 if step == "d" else 8                    # up to 32 days / 256 hours
    f = f.join(drennec_features(d, step))
    f = f.join(wavelets(np.log(d["Q"]), levels, "Q"))
    f = f.join(wavelets(np.log(d["QD"]), levels, "QD"))
    f = f.join(wavelets(np.log1p(d["P"].clip(lower=0)), levels, "P"))
    f["month"] = d.index.month.astype(float)
    return f


def wavelet_columns(columns: list[str], f: pd.DataFrame) -> list[str]:
    """Wavelet components of the signals present in an input set."""
    out = []
    for base, prefix in (("logQ", "WQ_"), ("logQD", "WQD_"), ("logP", "WP_")):
        if base in columns:
            out += [c for c in f.columns if c.startswith(prefix)]
    return out
