"""F12 — figures: data-quality QA, forecast vs ground truth, residuals, importance."""
from __future__ import annotations

import logging

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

log = logging.getLogger(__name__)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})


def _save(fig, name: str):
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    log.info("Wrote %s", path)


def data_quality(raw: pd.Series, clean: pd.Series, target: str):
    """Before/after panel for the target channel showing dropouts + despike effect."""
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    raw_plot = raw.replace(config.MISSING_SENTINEL, np.nan)
    a0.plot(raw_plot.index, raw_plot.values, lw=0.6, color="crimson")
    a0.set_title(f"RAW {target} — sensor dropouts (-200) shown as gaps")
    a0.set_ylabel("raw")
    a1.plot(clean.index, clean.values, lw=0.6, color="seagreen")
    a1.set_title(f"CLEANED {target} — gap-free, despiked, imputed")
    a1.set_ylabel("clean")
    a1.set_xlabel("time")
    _save(fig, "01_data_quality_before_after.png")


def forecast_full(idx, y_true, y_pred, target: str, best_name: str):
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(idx, y_true, lw=0.8, label="ground truth", color="black")
    ax.plot(idx, y_pred, lw=0.8, label=f"forecast ({best_name})", color="tab:orange", alpha=0.8)
    ax.set_title(f"{target} — test-set forecast vs ground truth (+{config.HORIZON}h)")
    ax.set_xlabel("time"); ax.set_ylabel(target); ax.legend()
    _save(fig, "02_forecast_vs_truth_full.png")


def forecast_zoom(idx, y_true, y_pred, target: str, best_name: str, window: int = 168):
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(idx[:window], y_true[:window], marker=".", ms=3, lw=1, label="ground truth", color="black")
    ax.plot(idx[:window], y_pred[:window], marker=".", ms=3, lw=1, label=f"forecast ({best_name})", color="tab:red")
    ax.set_title(f"{target} — first {window}h of test set (zoom)")
    ax.set_xlabel("time"); ax.set_ylabel(target); ax.legend()
    _save(fig, "03_forecast_zoom.png")


def residuals(y_true, y_pred, target: str):
    resid = np.asarray(y_pred) - np.asarray(y_true)
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(13, 4))
    a0.hist(resid, bins=60, color="slateblue", alpha=0.8)
    a0.set_title("Residual distribution"); a0.set_xlabel("pred - true")
    a1.scatter(y_true, y_pred, s=4, alpha=0.3, color="teal")
    lim = [min(np.min(y_true), np.min(y_pred)), max(np.max(y_true), np.max(y_pred))]
    a1.plot(lim, lim, "r--", lw=1)
    a1.set_title("Predicted vs actual"); a1.set_xlabel("actual"); a1.set_ylabel("predicted")
    _save(fig, "04_residuals.png")


def feature_importance(model, feature_names, best_name: str, Xval=None, yval=None):
    importances = getattr(model, "feature_importances_", None)
    label = "impurity importance"
    if importances is None:
        # Models without native importances (e.g. HistGBR) -> permutation importance.
        if Xval is None or yval is None:
            log.info("No importances for %s and no val data; skipping plot", best_name)
            return
        from sklearn.inspection import permutation_importance
        r = permutation_importance(model, Xval, yval, n_repeats=5,
                                   random_state=config.RANDOM_SEED, n_jobs=-1)
        importances = r.importances_mean
        label = "permutation importance"
    order = np.argsort(importances)[::-1][:20]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh([feature_names[i] for i in order][::-1],
            [importances[i] for i in order][::-1], color="darkcyan")
    ax.set_title(f"Top-20 feature importances ({best_name})")
    ax.set_xlabel(label)
    _save(fig, "05_feature_importance.png")


def model_comparison(val_table: dict):
    fig, ax = plt.subplots(figsize=(8, 4))
    names = list(val_table.keys())
    ax.bar(names, [val_table[n] for n in names], color="indianred")
    ax.set_title("Validation RMSE by model (lower = better)")
    ax.set_ylabel("RMSE")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    _save(fig, "06_model_comparison.png")
