"""Catalogue of the methods compared in the benchmark.

Methods from the literature on suspended sediment prediction (review by Nda et al., 2023, Eng. Proc. 56, 204):
physical references (sediment rating curve), kernel and neighbour methods, trees and tree ensembles,
neural networks, fuzzy logic, genetic programming, wavelet hybrids and deep learning.

Each method has a default configuration (first value of each list in `space`) and a search space for the
random search. Optional packages (xgboost, lightgbm, catboost, gplearn, torch) are skipped when missing.
"""
import importlib.util
import itertools
import os
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from src.benchmark.estimators import ANFIS, ELM, GRNN, Climatology, ModelTree, RBFNetwork, SequenceNetwork

N_JOBS = int(os.environ.get("N_JOBS", -1))


@dataclass
class Method:
    code: str
    name: str
    family: str
    reference: str
    make: Callable[[dict, dict], object]            # (hyperparameters, context) -> estimator
    space: dict = field(default_factory=dict)       # hyperparameter search space
    sequence: bool = False                          # input is a window of shape (n, L, k)
    package: str | None = None                      # optional package needed
    max_rows: dict = field(default_factory=dict)    # {'d': n, 'h': n}: subsample for costly methods
    columns: dict | None = None                     # fixed inputs (reference methods), per step
    inputs: str = "set"                             # 'set' or 'wavelets'

    def available(self) -> bool:
        return self.package is None or importlib.util.find_spec(self.package) is not None

    def configurations(self, n: int, step: str, seed: int = 0) -> list[dict]:
        """The default configuration, then n - 1 random draws from the search space.
        A space entry may depend on the time step: {'d': [...], 'h': [...]}."""
        if not self.space:
            return [{}]
        space = {k: (v[step] if isinstance(v, dict) else v) for k, v in self.space.items()}
        grid = [dict(zip(space, values)) for values in itertools.product(*space.values())]
        if len(grid) <= n:
            return grid
        rng = np.random.default_rng(seed)
        others = rng.choice(np.arange(1, len(grid)), n - 1, replace=False)
        return [grid[0]] + [grid[i] for i in others]


# --------------------------------------------------------------------------- factories
def _xgboost(p, ctx):
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=p["trees"], learning_rate=p["lr"], max_depth=p["depth"], subsample=0.8,
                        colsample_bytree=0.8, min_child_weight=p["min_leaf"], reg_lambda=1.0,
                        random_state=ctx["seed"], n_jobs=N_JOBS, verbosity=0)


def _lightgbm(p, ctx):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(n_estimators=p["trees"], learning_rate=p["lr"], num_leaves=p["leaves"],
                         min_child_samples=p["min_leaf"], subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                         random_state=ctx["seed"], n_jobs=N_JOBS, verbose=-1)


def _catboost(p, ctx):
    from catboost import CatBoostRegressor
    return CatBoostRegressor(iterations=p["trees"], learning_rate=p["lr"], depth=p["depth"],
                             random_seed=ctx["seed"], verbose=0, thread_count=N_JOBS, allow_writing_files=False)


def _gaussian_process(p, ctx):
    kernel = ConstantKernel(1.0) * RBF(length_scale=p["length_scale"]) + WhiteKernel(0.1)
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=0,
                                    random_state=ctx["seed"])


def _genetic_programming(p, ctx):
    import sklearn.base
    from sklearn.utils.validation import validate_data
    if not hasattr(sklearn.base.BaseEstimator, "_validate_data"):    # gplearn 0.4 with scikit-learn >= 1.6
        sklearn.base.BaseEstimator._validate_data = lambda self, *a, **k: validate_data(self, *a, **k)
    from gplearn.genetic import SymbolicRegressor
    return SymbolicRegressor(population_size=p["population"], generations=p["generations"],
                             parsimony_coefficient=p["parsimony"],
                             function_set=("add", "sub", "mul", "div", "log", "sqrt", "max", "min"),
                             max_samples=0.9, n_jobs=1, random_state=ctx["seed"])


def _anfis(p, ctx):
    daily = ctx["step"] == "d"
    return ANFIS(p["rules"], epochs=400 if daily else 80, patience=40 if daily else 10, lr=p["lr"], seed=ctx["seed"])


def _sequence(arch):
    def make(p, ctx):
        daily = ctx["step"] == "d"
        epochs, patience = (300, 30) if daily else (60, 8)
        n = 1 if ctx.get("cv") else 3                   # a single network during cross-validation
        return SequenceNetwork(arch, hidden=p["hidden"], dropout=p["dropout"], n=n, epochs=epochs,
                               patience=patience, batch=64 if daily else 256, lr=p["lr"], seed=ctx["seed"])
    return make


def _mlp(p, ctx):
    return MLPRegressor(hidden_layer_sizes=p["layers"], alpha=p["alpha"], max_iter=2000, early_stopping=True,
                        validation_fraction=0.15, random_state=ctx["seed"])


SEQUENCE_SPACE = {"L": {"d": [14, 30, 7], "h": [48, 24, 96]}, "hidden": [32, 16, 64], "dropout": [0.2, 0.4],
                  "lr": [3e-3, 1e-3]}

# --------------------------------------------------------------------------- catalogue
METHODS: list[Method] = [
    # references
    Method("CLIM", "Climatology (monthly mean)", "Reference", "-",
           lambda p, c: Climatology(), columns={"d": ["month"], "h": ["month"]}),
    Method("SRC", "Sediment rating curve", "Reference", "Asselman (2000), J. Hydrol. 234",
           lambda p, c: LinearRegression(), columns={"d": ["logQ"], "h": ["logQ"]}),
    Method("SRC+P", "Rating curve + rain", "Reference", "-",
           lambda p, c: LinearRegression(),
           columns={"d": ["logQ", "logP", "rain_x_dry", "P_sum3d", "dlogQ"],
                    "h": ["logQ", "P_sum6h", "rain_x_dry", "P_sum72h", "dlogQ"]}),
    Method("MLR", "Multiple linear regression", "Regression", "Nda et al. (2023)",
           lambda p, c: Ridge(alpha=p["alpha"]), {"alpha": [1.0, 0.01, 10.0, 100.0]}),
    # kernels and neighbours
    Method("KNN", "k-nearest neighbours", "Neighbours", "Altman (1992), Am. Stat. 46",
           lambda p, c: KNeighborsRegressor(p["k"], weights=p["weights"]),
           {"k": [10, 5, 20, 40], "weights": ["distance", "uniform"]}),
    Method("SVR", "Support vector regression", "Kernel", "Vapnik (1995); Drucker et al. (1997)",
           lambda p, c: SVR(C=p["C"], epsilon=p["epsilon"], gamma=p["gamma"]),
           {"C": [3.0, 1.0, 10.0, 30.0], "epsilon": [0.05, 0.1, 0.2], "gamma": ["scale", 0.01, 0.05]},
           max_rows={"d": None, "h": 8000}),
    Method("GPR", "Gaussian process regression", "Kernel", "Rasmussen & Williams (2006)",
           _gaussian_process, {"length_scale": [3.0, 1.0, 10.0]}, max_rows={"d": 3000, "h": 2500}),
    # trees
    Method("CART", "Regression tree", "Trees", "Breiman et al. (1984)",
           lambda p, c: DecisionTreeRegressor(max_depth=p["depth"], min_samples_leaf=p["min_leaf"],
                                              random_state=c["seed"]),
           {"depth": [6, 4, 8, 12], "min_leaf": [10, 5, 20, 50]}),
    Method("M5", "Model tree (M5-like)", "Trees", "Quinlan (1992)",
           lambda p, c: ModelTree(p["depth"], p["min_leaf"], p["alpha"], c["seed"]),
           {"depth": [3, 2, 4, 5], "min_leaf": [40, 20, 80, 200], "alpha": [1.0, 10.0]}),
    Method("RF", "Random forest", "Tree ensembles", "Breiman (2001), Mach. Learn. 45",
           lambda p, c: RandomForestRegressor(n_estimators=p["trees"], min_samples_leaf=p["min_leaf"],
                                              max_features=p["max_features"], n_jobs=N_JOBS, random_state=c["seed"]),
           {"trees": [300], "min_leaf": [3, 1, 10, 30], "max_features": [0.5, 0.33, 1.0]}),
    Method("ET", "Extra trees", "Tree ensembles", "Geurts et al. (2006), Mach. Learn. 63",
           lambda p, c: ExtraTreesRegressor(n_estimators=p["trees"], min_samples_leaf=p["min_leaf"],
                                            max_features=p["max_features"], n_jobs=N_JOBS, random_state=c["seed"]),
           {"trees": [300], "min_leaf": [3, 1, 10, 30], "max_features": [0.5, 0.33, 1.0]}),
    Method("GBM", "Gradient boosting", "Tree ensembles", "Friedman (2001), Ann. Stat. 29",
           lambda p, c: GradientBoostingRegressor(n_estimators=p["trees"], learning_rate=p["lr"], max_depth=p["depth"],
                                                  subsample=0.8, min_samples_leaf=p["min_leaf"], random_state=c["seed"]),
           {"trees": [300, 600], "lr": [0.03, 0.01, 0.1], "depth": [3, 2, 5], "min_leaf": [10, 30]}),
    Method("XGB", "XGBoost", "Tree ensembles", "Chen & Guestrin (2016), KDD", _xgboost,
           {"trees": [400, 800], "lr": [0.03, 0.01, 0.1], "depth": [4, 3, 6], "min_leaf": [5, 1, 20]},
           package="xgboost"),
    Method("LGBM", "LightGBM", "Tree ensembles", "Ke et al. (2017), NeurIPS", _lightgbm,
           {"trees": [400, 800], "lr": [0.03, 0.01, 0.1], "leaves": [15, 7, 31], "min_leaf": [20, 5, 50]},
           package="lightgbm"),
    Method("CAT", "CatBoost", "Tree ensembles", "Prokhorenkova et al. (2018), NeurIPS", _catboost,
           {"trees": [600], "lr": [0.03, 0.01, 0.1], "depth": [6, 4, 8]}, package="catboost"),
    # neural networks
    Method("MLP", "Multilayer perceptron", "Neural networks", "Rumelhart et al. (1986)", _mlp,
           {"layers": [(32, 16), (16,), (64, 32), (32,)], "alpha": [1e-2, 1e-3, 1e-1, 1.0]}),
    Method("RBFNN", "Radial basis function network", "Neural networks", "Broomhead & Lowe (1988)",
           lambda p, c: RBFNetwork(p["centers"], p["gamma"], p["alpha"], c["seed"]),
           {"centers": [30, 10, 60, 120], "gamma": [0.05, 0.01, 0.2], "alpha": [1e-2, 1.0]},
           max_rows={"d": None, "h": 10000}),
    Method("ELM", "Extreme learning machine", "Neural networks", "Huang et al. (2006), Neurocomputing 70",
           lambda p, c: ELM(p["neurons"], p["alpha"], 10, c["seed"]),
           {"neurons": [100, 50, 200, 400], "alpha": [1.0, 0.1, 10.0]}),
    Method("GRNN", "General regression neural network", "Neural networks", "Specht (1991), IEEE TNN 2",
           lambda p, c: GRNN(p["sigma"]), {"sigma": [1.0, 0.5, 2.0, 3.0]}, max_rows={"d": None, "h": 6000}),
    # fuzzy logic and evolutionary
    Method("ANFIS", "Adaptive neuro-fuzzy inference system", "Fuzzy logic", "Jang (1993), IEEE SMC 23", _anfis,
           {"rules": [8, 4, 16], "lr": [1e-2, 3e-3]}, package="torch"),
    Method("GP", "Genetic programming", "Evolutionary", "Koza (1992)", _genetic_programming,
           {"population": [1000], "generations": [20], "parsimony": [0.001, 0.01]}, package="gplearn",
           max_rows={"d": None, "h": 3000}),
    # wavelet hybrids
    Method("WANN", "Wavelet + neural network", "Hybrid", "Partal & Cigizoglu (2008), J. Hydrol. 358", _mlp,
           {"layers": [(32, 16), (16,), (64, 32)], "alpha": [1e-2, 1e-1, 1.0]}, inputs="wavelets"),
    Method("WXGB", "Wavelet + gradient boosting", "Hybrid", "Nourani et al. (2014), J. Hydrol. 514",
           lambda p, c: HistGradientBoostingRegressor(max_iter=p["trees"], learning_rate=p["lr"],
                                                      max_depth=p["depth"], min_samples_leaf=20,
                                                      l2_regularization=1.0, random_state=c["seed"]),
           {"trees": [300, 600], "lr": [0.03, 0.1], "depth": [3, 5]}, inputs="wavelets"),
    # deep learning
    Method("LSTM", "LSTM", "Deep learning", "Hochreiter & Schmidhuber (1997)", _sequence("lstm"),
           SEQUENCE_SPACE, sequence=True, package="torch"),
    Method("GRU", "GRU", "Deep learning", "Cho et al. (2014)", _sequence("gru"),
           SEQUENCE_SPACE, sequence=True, package="torch"),
    Method("CNN", "1D convolutional network", "Deep learning", "LeCun et al. (1998)", _sequence("cnn"),
           SEQUENCE_SPACE, sequence=True, package="torch"),
    Method("CNNLSTM", "CNN-LSTM", "Deep learning", "Shi et al. (2015)", _sequence("cnn_lstm"),
           SEQUENCE_SPACE, sequence=True, package="torch"),
]
BY_CODE = {m.code: m for m in METHODS}


def methods_table() -> pd.DataFrame:
    return pd.DataFrame([{"Code": m.code, "Method": m.name, "Family": m.family, "Reference": m.reference,
                          "Available": m.available()} for m in METHODS])
