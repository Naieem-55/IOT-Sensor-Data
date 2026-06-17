"""F11 — forecasting metrics and skill vs the persistence baseline."""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)


def metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true

    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    # MAPE guarded against near-zero denominators.
    denom = np.clip(np.abs(y_true), 1e-3, None)
    mape = float(np.mean(np.abs(err) / denom) * 100)
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {"RMSE": rmse, "MAE": mae, "MAPE_pct": mape, "R2": r2}


def report(y_true, y_pred_best, y_pred_baseline, best_name: str) -> dict:
    best = metrics(y_true, y_pred_best)
    base = metrics(y_true, y_pred_baseline)
    skill = 1 - best["RMSE"] / base["RMSE"] if base["RMSE"] > 0 else float("nan")

    log.info("TEST  %-15s RMSE=%.4f MAE=%.4f MAPE=%.1f%% R2=%.3f",
             best_name, best["RMSE"], best["MAE"], best["MAPE_pct"], best["R2"])
    log.info("TEST  %-15s RMSE=%.4f MAE=%.4f MAPE=%.1f%% R2=%.3f",
             "persistence", base["RMSE"], base["MAE"], base["MAPE_pct"], base["R2"])
    log.info("Skill score vs baseline (RMSE reduction): %.1f%%", skill * 100)

    return {
        "best_model": best_name,
        "test_best": best,
        "test_baseline": base,
        "skill_vs_baseline_rmse": skill,
    }
