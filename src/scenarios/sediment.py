"""Flow and rain -> turbidity, with a build-up / wash-off sediment store.

  * store M (0-1) refills between floods:     + r (1 - M)
  * flow and recent rain wash it out:         - (w_q fq + w_p fp) M,  fq = (Q/q_ref)^b_q,  fp = P6h^g_p
  * turbidity = seasonal background + (k_q fq + k_p fp) · M · seasonal factor
Then an AR(1) log-normal noise (spread and autocorrelation of the calibration residuals).
The store gives hysteresis (it empties during a flood) and a first flush after a dry spell.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import signal

from src.scenarios.hydrology import season


@dataclass
class SedimentParams:
    t_base: float = 4.0        # mean background turbidity (NTU)
    a_base: float = 0.2        # seasonal amplitude of the background
    a_flood: float = 0.3       # seasonal amplitude of the flood term (bare soils in winter)
    k_q: float = 3.0           # turbidity from flow, full store (NTU)
    b_q: float = 1.5           # exponent of Q / q_ref
    k_p: float = 2.0           # turbidity from recent rain (NTU per mm^g_p)
    g_p: float = 1.0           # exponent of the 6-hour rain
    r: float = 2e-3            # store refill rate (per hour)
    w_q: float = 5e-3          # wash-out by flow (per hour at Q = q_ref)
    w_p: float = 5e-3          # wash-out by rain (per hour and per mm^g_p)
    q_ref: float = 1.0         # reference flow (m³/s): median of the real flow
    sigma: float = 0.3         # noise standard deviation (log)
    phi: float = 0.9           # noise autocorrelation (1 h)


def drivers(Q: np.ndarray, P: np.ndarray, p: SedimentParams):
    fq = (np.clip(Q, 1e-3, None) / p.q_ref) ** p.b_q
    rain_6h = pd.Series(np.nan_to_num(P)).rolling(6, min_periods=1).sum().to_numpy()
    return fq, rain_6h ** p.g_p


def store(fq: np.ndarray, fp: np.ndarray, p: SedimentParams, m0: float = 1.0) -> np.ndarray:
    """M_{t+1} = M_t + r (1 - M_t) - (w_q fq_t + w_p fp_t) M_t, kept in [0, 1]."""
    m = np.empty(len(fq))
    x = m0
    loss = np.minimum(p.w_q * fq + p.w_p * fp, 1.0).tolist()
    for t in range(len(fq)):
        m[t] = x
        x = min(max(x + p.r * (1 - x) - loss[t] * x, 0.0), 1.0)
    return m


def turbidity(Q, P, index: pd.DatetimeIndex, p: SedimentParams, m0: float = 1.0):
    """Noise-free turbidity (NTU) and the sediment store."""
    fq, fp = drivers(Q, P, p)
    m = store(fq, fp, p, m0)
    s = season(index)
    ntu = p.t_base * (1 + p.a_base * s) + (p.k_q * fq + p.k_p * fp) * m * (1 + p.a_flood * s)
    return np.clip(ntu, 0.05, None), m


def ar1_noise(n: int, sigma: float, phi: float, rng: np.random.Generator) -> np.ndarray:
    """Gaussian AR(1) noise with stationary variance sigma²."""
    z = rng.standard_normal(n) * sigma * np.sqrt(1 - phi ** 2)
    e = signal.lfilter([1.0], [1.0, -phi], z)
    e[0] = rng.standard_normal() * sigma
    return e
