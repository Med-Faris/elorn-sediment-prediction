"""Common wrapper: learn log(SSC) with any method and predict SSC in mg/L."""
import numpy as np
import pandas as pd

from src.benchmark.methods import Method


class Model:
    """Learns log(SSC) from a list of input columns; predicts in mg/L with Duan's bias correction.

    Inputs are standardised on the training rows. For sequence methods, the input at time t is the window
    t-L+1 ... t (gaps filled with the last known value). Predictions are clipped to the training range
    of log(SSC) widened by 1 on each side.
    """

    def __init__(self, method: Method, columns: list[str], params: dict, step: str, seed: int = 0,
                 cv: bool = False):
        self.method, self.columns, self.params = method, columns, dict(params)
        self.step, self.seed, self.cv = step, seed, cv
        self.window = self.params.pop("L", None)

    def _inputs(self, F: pd.DataFrame, index: pd.DatetimeIndex) -> np.ndarray:
        Z = (F[self.columns].to_numpy(float) - self.mean) / self.std
        rows = F.index.get_indexer(index)
        if not self.method.sequence:
            return np.nan_to_num(Z[rows])
        Z = pd.DataFrame(Z).ffill().bfill().fillna(0).to_numpy()
        windows = np.clip(rows[:, None] + np.arange(-self.window + 1, 1)[None], 0, None)
        return Z[windows]

    def fit(self, F: pd.DataFrame, index: pd.DatetimeIndex, ssc: pd.Series):
        A = F.loc[index, self.columns].to_numpy(float)
        self.mean, self.std = np.nanmean(A, 0), np.nanstd(A, 0) + 1e-9
        if self.method.code == "CLIM":                  # the month number must stay as it is
            self.mean, self.std = np.zeros(1), np.ones(1)
        fit_index = index
        n_max = self.method.max_rows.get(self.step)
        if n_max and len(index) > n_max:
            keep = np.sort(np.random.default_rng(self.seed).choice(len(index), n_max, replace=False))
            fit_index = index[keep]
        self.estimator = self.method.make(self.params, {"step": self.step, "seed": self.seed, "cv": self.cv})
        self.estimator.fit(self._inputs(F, fit_index), np.log(ssc.loc[fit_index].to_numpy(float)))

        y = np.log(ssc.loc[index].to_numpy(float))
        residuals = y - self._predict_log(F, index)
        self.duan = float(np.mean(np.exp(residuals)))
        self.log_range = (y.min() - 1.0, y.max() + 1.0)
        return self

    def _predict_log(self, F, index):
        X = self._inputs(F, index)
        return np.concatenate([np.ravel(self.estimator.predict(X[i:i + 20000])) for i in range(0, len(X), 20000)])

    def predict(self, F: pd.DataFrame, index: pd.DatetimeIndex) -> np.ndarray:
        return np.exp(np.clip(self._predict_log(F, index), *self.log_range)) * self.duan
