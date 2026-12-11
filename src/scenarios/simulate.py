"""Full chain: hourly rain -> flow, Drennec flow, turbidity, SSC."""
import numpy as np
import pandas as pd

from src.scenarios.calibration import Calibration
from src.scenarios.hydrology import potential_et, simulate_drennec, simulate_flow
from src.scenarios.sediment import ar1_noise, turbidity
from src.ssc import turbidity_to_ssc


def simulate(rain: pd.Series, cal: Calibration, rng: np.random.Generator, noise: bool = True) -> pd.DataFrame:
    """Hourly virtual series with the same columns as data/clean/hourly.csv, plus the hidden states.

    Only the turbidity noise uses `rng`; everything else is a fixed function of the rain.
    """
    index = rain.index
    P = rain.fillna(0).to_numpy()
    Q, depth, soil = simulate_flow(P, potential_et(index), cal.flow)
    QD = simulate_drennec(depth, index, cal.drennec)
    ntu_clean, store = turbidity(Q, P, index, cal.sediment)
    ntu = ntu_clean * np.exp(ar1_noise(len(index), cal.sediment.sigma, cal.sediment.phi, rng)) if noise else ntu_clean

    h = pd.DataFrame({"Q": Q, "Qmax": Q, "QD": QD, "P": P, "NTU": ntu, "NTU_noise_free": ntu_clean,
                      "sediment_store": store, "soil": soil}, index=index)
    h["SSC"] = turbidity_to_ssc(h["NTU"])
    h.index.name = "time_utc"
    return h


def to_daily(h: pd.DataFrame) -> pd.DataFrame:
    """Daily table built like data/clean/daily.csv."""
    r = h.resample("D")
    d = pd.DataFrame({"Q": r["Q"].mean(), "Qmax": r["Q"].max(), "QD": r["QD"].mean(), "QDmax": r["QD"].max(),
                      "P": r["P"].sum(), "NTU": r["NTU"].mean(), "n_hours": r["NTU"].count()})
    d["SSC"] = turbidity_to_ssc(d["NTU"])
    for c in ("evaluation", "event"):
        if c in h:
            d[c] = h[c].resample("D").max().astype(bool)
    d.index.name = "date"
    return d
