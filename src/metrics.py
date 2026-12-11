"""Scores used everywhere: NSE, KGE, bias and sediment load."""
import numpy as np

SECONDS = {"d": 86400, "h": 3600}


def kge(obs, sim) -> float:
    """Kling-Gupta efficiency (1 = perfect)."""
    obs, sim = np.asarray(obs, float), np.asarray(sim, float)
    r = np.corrcoef(obs, sim)[0, 1]
    return float(1 - np.sqrt((r - 1) ** 2 + (sim.std() / obs.std() - 1) ** 2 + (sim.mean() / obs.mean() - 1) ** 2))


def load_tonnes(ssc, flow, step: str) -> float:
    """Sediment load (t) from SSC (mg/L) and flow (m³/s) at a daily ('d') or hourly ('h') step."""
    return float(np.sum(np.asarray(ssc, float) * np.asarray(flow, float)) * SECONDS[step] / 1e6)


def scores(obs, sim, flow=None, step: str = "d") -> dict:
    """NSE, KGE, NSE on logs, R², RMSE, MAE, PBIAS and, if `flow` is given, the error on the sediment load."""
    obs, sim = np.asarray(obs, float), np.asarray(sim, float)
    err = sim - obs
    lo, ls = np.log(obs), np.log(np.clip(sim, 1e-6, None))
    out = {
        "n": len(obs),
        "NSE": 1 - np.sum(err ** 2) / np.sum((obs - obs.mean()) ** 2),
        "KGE": kge(obs, sim),
        "NSE log": 1 - np.sum((ls - lo) ** 2) / np.sum((lo - lo.mean()) ** 2),
        "R2": np.corrcoef(obs, sim)[0, 1] ** 2,
        "RMSE (mg/L)": np.sqrt(np.mean(err ** 2)),
        "MAE (mg/L)": np.mean(np.abs(err)),
        "PBIAS (%)": 100 * err.sum() / obs.sum(),
    }
    if flow is not None:
        lo_t, ls_t = load_tonnes(obs, flow, step), load_tonnes(sim, flow, step)
        out.update({"Observed load (t)": lo_t, "Predicted load (t)": ls_t,
                    "Load error (%)": 100 * (ls_t - lo_t) / lo_t})
    return out
