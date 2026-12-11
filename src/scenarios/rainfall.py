"""Rainfall: the only random part of the scenarios.

* Base climate: monthly block bootstrap of the real hourly rain. Each virtual month is a copy of the same
  month of a real year drawn at random.
* Design storms: a total from a return-level estimate, spread over the storm duration with a beta-shaped
  hyetograph.
* Scenario edits: monthly factors, dry spells, heavier intense hours.
"""
import numpy as np
import pandas as pd
from scipy import stats


def monthly_bootstrap(rain: pd.Series, index: pd.DatetimeIndex, rng: np.random.Generator) -> pd.Series:
    """Hourly rain on `index`, built from complete real months (no missing hour) drawn at random."""
    pool = {m: [] for m in range(1, 13)}
    for (_, month), s in rain.groupby([rain.index.year, rain.index.month]):
        if len(s) == 24 * s.index.days_in_month[0] and s.notna().all():
            pool[month].append(s.to_numpy())

    out = pd.Series(np.nan, index=index, name="P")
    for (_, month), block in out.groupby([index.year, index.month]):
        if not pool[month]:
            raise ValueError(f"no complete month {month} in the real rain")
        source = pool[month][rng.integers(len(pool[month]))]
        n = len(block)
        if len(source) < n:                              # leap-year February: repeat the last day
            source = np.concatenate([source, np.tile(source[-24:], (n - len(source)) // 24 + 1)])
        out.loc[block.index] = source[:n]
    return out


def return_level(rain: pd.Series, hours: int, return_period: float, threshold_quantile: float = 0.90,
                 separation: int = 72, exponential_tail: bool = True) -> dict:
    """Rain total over `hours` with a given return period (years), peaks-over-threshold method.

    Independent peaks of the moving totals (at least `separation` hours apart) above the threshold u.
    With λ the number of exceedances per year:
        exponential tail (default): x_T = u + σ ln(λT), σ = mean exceedance   (Gradex assumption)
        fitted GPD:                 x_T = u + σ/ξ ((λT)^ξ - 1)
    With only a few years of data the fitted ξ is very uncertain, so the exponential tail is used. The GPD
    value is kept in the output for comparison.
    """
    totals = rain.rolling(hours, min_periods=hours).sum().dropna()
    years = len(totals) / (24 * 365.25)

    peaks = []                                           # declustering: keep the largest, drop neighbours
    for t, v in totals.sort_values(ascending=False).items():
        if all(abs((t - p).total_seconds()) / 3600 >= separation for p, _ in peaks):
            peaks.append((t, v))
        if len(peaks) >= 400:
            break
    values = np.array([v for _, v in peaks])
    u = float(np.quantile(values, threshold_quantile))
    excess = values[values > u] - u
    rate = len(excess) / years
    lt = rate * return_period

    xi, _, sigma = stats.genpareto.fit(excess, floc=0)
    x_gpd = u + sigma * np.log(lt) if abs(xi) < 1e-6 else u + sigma / xi * (lt ** xi - 1)
    x_exp = u + excess.mean() * np.log(lt)
    return {"hours": hours, "return_period": return_period,
            "total_mm": float(x_exp if exponential_tail else x_gpd),
            "method": "exponential tail" if exponential_tail else "fitted GPD",
            "threshold_mm": u, "total_exponential_mm": float(x_exp), "total_gpd_mm": float(x_gpd),
            "xi_gpd": float(xi), "exceedances_per_year": float(rate), "years_of_data": float(years),
            "max_observed_mm": float(totals.max())}


def hyetograph(total_mm: float, hours: int, peak: float = 0.35, concentration: float = 6.0) -> np.ndarray:
    """Design storm: `total_mm` spread over `hours` with a beta(1 + c·peak, 1 + c·(1 - peak)) shape."""
    a, b = 1 + concentration * peak, 1 + concentration * (1 - peak)
    weights = np.diff(stats.beta.cdf(np.linspace(0, 1, hours + 1), a, b))
    return total_mm * weights / weights.sum()


def insert_storm(rain: pd.Series, start: str, total_mm: float, hours: int, **shape) -> pd.Series:
    """Replace the rain of [start, start + hours) by a design storm."""
    out = rain.copy()
    out.loc[pd.date_range(pd.Timestamp(start), periods=hours, freq="h")] = hyetograph(total_mm, hours, **shape)
    return out


def scale_months(rain: pd.Series, factors: dict[int, float]) -> pd.Series:
    """Multiply the rain of each listed month by its factor, e.g. {12: 1.5}."""
    f = pd.Series(rain.index.month, index=rain.index).map(factors).fillna(1.0).to_numpy()
    return rain * f


def dry_spell(rain: pd.Series, start: str, end: str) -> pd.Series:
    out = rain.copy()
    out.loc[pd.Timestamp(start):pd.Timestamp(end)] = 0.0
    return out


def intensify(rain: pd.Series, gain: float, quantile: float = 0.95) -> pd.Series:
    """Multiply by (1 + gain) the hours above the `quantile` of wet hours (Clausius-Clapeyron, ~7 %/°C)."""
    out = rain.copy()
    threshold = out[out > 0.1].quantile(quantile)
    out[out > threshold] *= 1 + gain
    return out
