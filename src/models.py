"""F8–F10 — chronological split, model training, selection, forecasting."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config

log = logging.getLogger(__name__)


def chrono_split(X: pd.DataFrame, y: pd.Series):
    """70/15/15 chronological split — NO shuffle (leakage-free)."""
    n = len(X)
    i_tr = int(n * config.TRAIN_FRAC)
    i_val = int(n * (config.TRAIN_FRAC + config.VAL_FRAC))
    parts = {
        "train": (X.iloc[:i_tr], y.iloc[:i_tr]),
        "val": (X.iloc[i_tr:i_val], y.iloc[i_tr:i_val]),
        "test": (X.iloc[i_val:], y.iloc[i_val:]),
    }
    log.info("Split: train=%d val=%d test=%d", i_tr, i_val - i_tr, n - i_val)
    return parts


class Persistence:
    """Naive baseline: predict y[t+H] = y[t]. The lag-1 (=current) column is the
    most recent observed target value, so we read it straight from the features."""

    def __init__(self, target: str):
        self.col = f"{target}_lag1"

    def fit(self, X, y):  # noqa: D401 - no-op
        return self

    def predict(self, X):
        return X[self.col].to_numpy()


def build_models(target: str) -> dict:
    seed = config.RANDOM_SEED
    return {
        "persistence": Persistence(target),
        "ridge": Pipeline([
            ("scale", StandardScaler()),
            ("reg", Ridge(alpha=1.0, random_state=seed)),
        ]),
        "random_forest": RandomForestRegressor(
            n_estimators=300, max_depth=None, min_samples_leaf=2,
            n_jobs=-1, random_state=seed,
        ),
        "hist_gbr": HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.06, max_depth=None,
            l2_regularization=1.0, random_state=seed,
        ),
    }


def _rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def train_and_select(parts: dict, target: str):
    """Fit every model on train, score on val RMSE, return (name, model, table)."""
    (Xtr, ytr), (Xval, yval) = parts["train"], parts["val"]
    models = build_models(target)
    table = {}
    for name, model in models.items():
        model.fit(Xtr, ytr)
        rmse = _rmse(yval, model.predict(Xval))
        table[name] = rmse
        log.info("  val RMSE  %-15s = %.4f", name, rmse)

    best = min(table, key=table.get)
    log.info("Selected best model on validation: %s (RMSE=%.4f)", best, table[best])
    return best, models[best], table
