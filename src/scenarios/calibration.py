"""Calibration of the generator on the real hourly data (data/clean/hourly.csv).

Each stage is fitted with Powell's method on the log of its parameters, within physical bounds.
The first 60 days of each run are ignored (initial states).
"""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize

from src import paths
from src.metrics import kge
from src.scenarios.hydrology import (DrennecParams, FlowParams, potential_et, runoff_depth, simulate_drennec,
                                       simulate_flow)
from src.scenarios.sediment import SedimentParams, ar1_noise, turbidity

WARM_UP = 24 * 60
QUANTILES = (0.5, 0.9, 0.99, 0.999)
NOISE_PHI = 0.92               # noise autocorrelation used inside the sediment criterion


def load_real() -> pd.DataFrame:
    """Real hourly data (UTC): Q, QD, P, NTU... Built by src.data.build_dataset."""
    if not paths.HOURLY.exists():
        raise SystemExit(f"{paths.HOURLY} not found: run python -m src.data.build_dataset first")
    return pd.read_csv(paths.HOURLY, parse_dates=[0], index_col=0).asfreq("h")


def _log_bounds(bounds):
    return [(np.log(a), np.log(b)) for a, b in bounds]


def _valid(values: np.ndarray) -> np.ndarray:
    ok = ~np.isnan(values)
    ok[:WARM_UP] = False
    return ok


def wavelet_spread(q: np.ndarray, ok: np.ndarray, index: pd.DatetimeIndex) -> np.ndarray:
    """Std of the Haar details (levels 1-5, 1 to 32 days) of log(daily mean flow)."""
    c = np.log(pd.Series(np.where(ok, q, np.nan), index=index).groupby(index.floor("D")).mean().clip(lower=1e-3))
    spread = []
    for level in range(1, 6):
        smooth = 0.5 * (c + c.shift(2 ** (level - 1)))
        spread.append(float((c - smooth).std()))
        c = smooth
    return np.array(spread)


def calibrate_flow(real: pd.DataFrame) -> tuple[FlowParams, dict]:
    """Fit on Pont ar Bled flow.

    Criterion: 1 - (KGE(Q) + KGE(log Q)) / 2 + mean |wavelet spread sim / obs - 1|.
    The wavelet term keeps the recessions realistic between floods (without it the simulated flow drops too
    fast and its 2-16 day variability is about twice too large).
    """
    d = real.loc[:real["Q"].last_valid_index()]
    P, ET = d["P"].fillna(0).to_numpy(), potential_et(d.index)
    q_obs = d["Q"].to_numpy()
    ok = _valid(q_obs)
    names = ["smax", "beta", "k_perc", "k_fast", "k_slow", "area"]
    bounds = [(30, 800), (0.3, 8), (1e-4, 5e-2), (1, 200), (100, 2e4), (5, 600)]
    spread_obs = wavelet_spread(q_obs, ok, d.index)

    def cost(x):
        q = simulate_flow(P, ET, FlowParams(**dict(zip(names, np.exp(x)))))[0]
        fit = 0.5 * (kge(q_obs[ok], q[ok]) + kge(np.log(q_obs[ok]), np.log(np.clip(q[ok], 1e-3, None))))
        return 1 - fit + float(np.mean(np.abs(wavelet_spread(q, ok, d.index) / spread_obs - 1)))

    x0 = np.log([asdict(FlowParams())[n] for n in names])
    res = optimize.minimize(cost, x0, method="Powell", bounds=_log_bounds(bounds),
                            options={"maxfev": 3000, "xtol": 1e-3, "ftol": 1e-4})
    p = FlowParams(**dict(zip(names, np.exp(res.x))))
    q = simulate_flow(P, ET, p)[0]
    score = {"KGE_Q": kge(q_obs[ok], q[ok]), "KGE_logQ": kge(np.log(q_obs[ok]), np.log(q[ok])),
             "wavelet_spread_sim": wavelet_spread(q, ok, d.index).round(3).tolist(),
             "wavelet_spread_obs": spread_obs.round(3).tolist()}
    return p, score


def calibrate_drennec(real: pd.DataFrame, flow: FlowParams) -> tuple[DrennecParams, dict]:
    """Floor = 10 % quantile of the real Drennec flow of each month; area and k_lake fitted on KGE."""
    P, ET = real["P"].fillna(0).to_numpy(), potential_et(real.index)
    depth = runoff_depth(P, ET, flow)[0]
    qd = real["QD"].to_numpy()
    ok = _valid(qd)
    floor = real["QD"].groupby(real.index.month).quantile(0.10).reindex(range(1, 13)).ffill().bfill().tolist()

    def cost(x):
        p = DrennecParams(area=np.exp(x[0]), k_lake=np.exp(x[1]), floor=floor)
        return 1 - kge(qd[ok], simulate_drennec(depth, real.index, p)[ok])

    res = optimize.minimize(cost, np.log([25.0, 300.0]), method="Powell",
                            bounds=_log_bounds([(1, 200), (5, 5000)]), options={"maxfev": 500})
    p = DrennecParams(area=float(np.exp(res.x[0])), k_lake=float(np.exp(res.x[1])), floor=floor)
    return p, {"KGE_QD": kge(qd[ok], simulate_drennec(depth, real.index, p)[ok])}


def calibrate_sediment(real: pd.DataFrame) -> tuple[SedimentParams, dict]:
    """Fit on the real hourly turbidity (period with flow).

    Criterion: [MSE(log NTU) + Σ_q (log quantile_q sim - log quantile_q obs)²] / Var(log NTU).
    The first term sets the timing; the second makes the 50 / 90 / 99 / 99.9 % quantiles of the simulated
    turbidity (noise included) match the measured ones, so flood peaks are not flattened. The noise in the
    criterion is a fixed AR(1) series (seed 0) scaled by the residual spread, so the criterion is deterministic.
    Fitted in two passes: log error only, then the full criterion starting from there.
    sigma and phi are then estimated from the residuals.
    """
    d = real.loc[:real["Q"].last_valid_index()]
    Q = d["Q"].interpolate(limit_area="inside").bfill().to_numpy()
    P = d["P"].fillna(0).to_numpy()
    obs = np.log(d["NTU"].clip(lower=0.05)).to_numpy()
    ok = _valid(obs) & ~np.isnan(d["Q"].to_numpy())
    q_ref = float(np.nanmedian(d["Q"]))
    names = ["t_base", "a_base", "a_flood", "k_q", "b_q", "k_p", "g_p", "r", "w_q", "w_p"]
    bounds = [(0.5, 30), (1e-3, 0.95), (1e-3, 0.95), (1e-2, 500), (0.2, 4), (1e-3, 200), (0.2, 3),
              (1e-5, 5e-2), (1e-5, 0.5), (1e-5, 0.5)]
    levels = np.array(QUANTILES)
    var_obs = float(np.var(obs[ok]))
    quantiles_obs = np.quantile(obs[ok], levels)
    z = ar1_noise(int(ok.sum()), 1.0, NOISE_PHI, np.random.default_rng(0))

    def cost(x, with_quantiles=True):
        p = SedimentParams(**dict(zip(names, np.exp(x))), q_ref=q_ref)
        sim = np.log(turbidity(Q, P, d.index, p)[0][ok])
        e = obs[ok] - sim
        j = np.mean(e ** 2)
        if with_quantiles:
            j += np.sum((np.quantile(sim + e.std() * z, levels) - quantiles_obs) ** 2)
        return float(j / var_obs)

    options = {"maxfev": 6000, "xtol": 1e-3, "ftol": 1e-5}
    x0 = np.log([asdict(SedimentParams())[n] for n in names])
    first = optimize.minimize(cost, x0, args=(False,), method="Powell", bounds=_log_bounds(bounds), options=options)
    res = optimize.minimize(cost, first.x, method="Powell", bounds=_log_bounds(bounds), options=options)

    p = SedimentParams(**dict(zip(names, np.exp(res.x))), q_ref=q_ref)
    ntu = turbidity(Q, P, d.index, p)[0]
    residuals = pd.Series(np.where(ok, obs - np.log(ntu), np.nan), index=d.index)
    p.sigma = float(residuals.std())
    p.phi = float(np.clip(residuals.autocorr(lag=1), 0.0, 0.999))
    quantiles_sim = np.quantile(np.log(ntu[ok]) + p.sigma * z, levels)
    score = {"R2_logNTU": float(1 - np.nanvar(residuals) / np.nanvar(obs[ok])),
             "NTU_quantiles_observed": dict(zip(map(str, levels), np.exp(quantiles_obs).round(1).tolist())),
             "NTU_quantiles_simulated": dict(zip(map(str, levels), np.exp(quantiles_sim).round(1).tolist()))}
    return p, score


@dataclass
class Calibration:
    flow: FlowParams
    drennec: DrennecParams
    sediment: SedimentParams
    scores: dict

    def write(self, f: Path):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"flow": asdict(self.flow), "drennec": asdict(self.drennec),
                                 "sediment": asdict(self.sediment), "scores": self.scores}, indent=2))

    @classmethod
    def read(cls, f: Path) -> "Calibration":
        j = json.loads(f.read_text())
        return cls(FlowParams(**j["flow"]), DrennecParams(**j["drennec"]), SedimentParams(**j["sediment"]),
                   j["scores"])


def calibrate(real: pd.DataFrame | None = None) -> Calibration:
    real = load_real() if real is None else real
    print("Calibrating the generator on the real data")
    flow, s_flow = calibrate_flow(real)
    print(f"   flow:     {s_flow['KGE_Q']:.2f} KGE")
    drennec, s_drennec = calibrate_drennec(real, flow)
    print(f"   Drennec:  {s_drennec['KGE_QD']:.2f} KGE")
    sediment, s_sediment = calibrate_sediment(real)
    print(f"   sediment: {s_sediment['R2_logNTU']:.2f} R² on log NTU")
    return Calibration(flow, drennec, sediment, {"flow": s_flow, "drennec": s_drennec, "sediment": s_sediment})
