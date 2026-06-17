"""F7 — feature engineering for direct H-step forecasting.

Features per row t (all known at or before t, no leakage):
  * target lags           : y[t-l] for l in LAGS
  * target rolling stats   : mean/std over ROLLING_WINDOWS
  * target first difference : y[t] - y[t-1]
  * sensor lags            : every other channel at t-1 (cheap exogenous signal)
  * calendar (cyclic)      : hour, day-of-week, month encoded as sin/cos
Label is y[t + HORIZON]  (the future value we predict).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

import config

log = logging.getLogger(__name__)


def _cyclic(values: pd.Series, period: int, name: str) -> pd.DataFrame:
    radians = 2 * np.pi * values / period
    return pd.DataFrame(
        {f"{name}_sin": np.sin(radians), f"{name}_cos": np.cos(radians)},
        index=values.index,
    )


def build(df: pd.DataFrame, target: str = config.TARGET) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) aligned and free of NaN warm-up rows."""
    y = df[target]
    feats: dict[str, pd.Series] = {}

    # Target lags.
    for lag in config.LAGS:
        feats[f"{target}_lag{lag}"] = y.shift(lag)

    # Target rolling statistics (shifted by 1 so window ends at t-1, no leakage).
    for w in config.ROLLING_WINDOWS:
        feats[f"{target}_rollmean{w}"] = y.shift(1).rolling(w).mean()
        feats[f"{target}_rollstd{w}"] = y.shift(1).rolling(w).std()

    # First difference.
    feats[f"{target}_diff1"] = y.diff(1)

    X = pd.DataFrame(feats, index=df.index)

    # Exogenous sensor channels at t-1.
    for col in df.columns:
        if col == target:
            continue
        X[f"{col}_lag1"] = df[col].shift(1)

    # Cyclic calendar features.
    idx = df.index
    X = pd.concat([
        X,
        _cyclic(pd.Series(idx.hour, index=idx), 24, "hour"),
        _cyclic(pd.Series(idx.dayofweek, index=idx), 7, "dow"),
        _cyclic(pd.Series(idx.month, index=idx), 12, "month"),
    ], axis=1)

    # Label: value HORIZON steps ahead.
    label = y.shift(-config.HORIZON).rename("target")

    # Drop warm-up (leading NaN from lags) and tail (trailing NaN from shift -H).
    data = pd.concat([X, label], axis=1).dropna()
    X_out, y_out = data.drop(columns="target"), data["target"]
    log.info("Features: %d rows x %d cols (target=%s, horizon=%dh)",
             len(X_out), X_out.shape[1], target, config.HORIZON)
    return X_out, y_out
