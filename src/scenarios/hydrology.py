"""Rain -> flow, hourly. Deterministic: same rain, same flow.

Pont ar Bled:
  * soil store S (capacity smax): runoff = P·(S/smax)^beta, actual ET = ET·S/smax, percolation = k_perc·S;
  * quick flow: two linear reservoirs in series (k_fast / 2 each); slow flow: one linear reservoir (k_slow);
  * Q (m³/s) = (quick + slow) (mm/h) × area (km²) / 3.6.
Drennec: the same runoff depth per km², routed through the lake (linear reservoir k_lake), with a monthly
minimum flow (low-flow support from the dam).
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import signal


@dataclass
class FlowParams:
    smax: float = 200.0        # soil capacity (mm)
    beta: float = 2.0          # runoff non-linearity
    k_perc: float = 2e-3       # percolation (fraction of S per hour)
    k_fast: float = 12.0       # quick flow residence time (h)
    k_slow: float = 1500.0     # slow flow residence time (h)
    area: float = 60.0         # effective area (km²)
    s0: float = 0.6            # initial soil filling (fraction of smax)


@dataclass
class DrennecParams:
    area: float = 25.0                                            # effective area (km²)
    k_lake: float = 300.0                                         # lake residence time (h)
    floor: list = field(default_factory=lambda: [0.3] * 12)       # minimum flow per month (m³/s)


def season(index: pd.DatetimeIndex, peak_day: float = 15.0) -> np.ndarray:
    """cos(2π (day - peak_day) / 365.25): +1 mid-January, -1 mid-July."""
    return np.cos(2 * np.pi * (index.dayofyear.to_numpy() - peak_day) / 365.25)


def potential_et(index: pd.DatetimeIndex, mean_mm_day: float = 1.7, amplitude_mm_day: float = 1.5) -> np.ndarray:
    """Potential evapotranspiration (mm/h): about 0.2 mm/day in January, 3.2 mm/day in July."""
    return np.clip(mean_mm_day - amplitude_mm_day * season(index), 0.05, None) / 24.0


def linear_reservoir(inflow: np.ndarray, k: float, state0: float = 0.0) -> np.ndarray:
    """q_t = q_{t-1} + (x_t - q_{t-1}) / k, written as a recursive filter."""
    a = 1.0 / max(k, 1.0)
    zi = signal.lfilter_zi([a], [1.0, -(1 - a)]) * state0
    return signal.lfilter([a], [1.0, -(1 - a)], np.nan_to_num(inflow), zi=zi)[0]


def soil(P: np.ndarray, ET: np.ndarray, p: FlowParams):
    """Soil store. Returns quick runoff (mm/h), percolation (mm/h) and soil filling (0-1)."""
    n = len(P)
    runoff, perc, filling = np.empty(n), np.empty(n), np.empty(n)
    s = p.s0 * p.smax
    P, ET = np.nan_to_num(P).tolist(), ET.tolist()
    for t in range(n):
        x = s / p.smax
        r = P[t] * x ** p.beta
        s += P[t] - r
        s -= ET[t] * x
        pc = p.k_perc * s
        s -= pc
        if s > p.smax:                                   # saturated: the excess runs off
            r += s - p.smax
            s = p.smax
        s = max(s, 0.0)
        runoff[t], perc[t], filling[t] = r, pc, s / p.smax
    return runoff, perc, filling


def runoff_depth(P: np.ndarray, ET: np.ndarray, p: FlowParams):
    """Runoff depth at the outlet (mm/h) and soil filling."""
    quick, perc, filling = soil(P, ET, p)
    fast = linear_reservoir(linear_reservoir(quick, p.k_fast / 2), p.k_fast / 2)
    slow = linear_reservoir(perc, p.k_slow, state0=np.mean(perc))
    return fast + slow, filling


def simulate_flow(P: np.ndarray, ET: np.ndarray, p: FlowParams):
    """Pont ar Bled flow (m³/s), runoff depth (mm/h) and soil filling."""
    depth, filling = runoff_depth(P, ET, p)
    return depth * p.area / 3.6, depth, filling


def simulate_drennec(depth: np.ndarray, index: pd.DatetimeIndex, p: DrennecParams) -> np.ndarray:
    """Drennec outflow (m³/s): runoff routed through the lake, never below the monthly floor."""
    inflow = depth * p.area / 3.6
    lake = linear_reservoir(inflow, p.k_lake, state0=float(np.mean(inflow)))
    return np.maximum(lake, np.asarray(p.floor)[index.month.to_numpy() - 1])
