"""End-to-end IoT sensor trend-prediction pipeline.

    python main.py

Stages: ingest -> clean -> featurize -> split -> train/select -> evaluate -> visualize.
Artifacts land in data/processed/ and outputs/.
"""
from __future__ import annotations

import json
import logging

import joblib

import config
from src import data_engineering, data_loader, evaluate, features, models, visualize

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)-18s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("pipeline")


def main() -> None:
    for d in (config.DATA_PROCESSED, config.OUTPUTS, config.FIGURES):
        d.mkdir(parents=True, exist_ok=True)

    # ---- 1. Ingest --------------------------------------------------------
    log.info("=== STAGE 1: ingest ===")
    raw = data_loader.load_raw()
    raw_target = raw[config.TARGET].copy()  # keep raw target for QA plot

    # ---- 2. Clean ---------------------------------------------------------
    log.info("=== STAGE 2: data engineering ===")
    clean = data_engineering.clean(raw)
    clean.to_csv(config.PROCESSED_CSV)
    log.info("Saved cleaned dataset -> %s", config.PROCESSED_CSV)

    # ---- 3. Featurize -----------------------------------------------------
    log.info("=== STAGE 3: feature engineering ===")
    X, y = features.build(clean, config.TARGET)

    # ---- 4. Split ---------------------------------------------------------
    log.info("=== STAGE 4: chronological split ===")
    parts = models.chrono_split(X, y)

    # ---- 5. Train + select ------------------------------------------------
    log.info("=== STAGE 5: train & select ===")
    best_name, best_model, val_table = models.train_and_select(parts, config.TARGET)

    # ---- 6. Evaluate on held-out test ------------------------------------
    log.info("=== STAGE 6: evaluate ===")
    Xte, yte = parts["test"]
    y_pred = best_model.predict(Xte)
    baseline = models.Persistence(config.TARGET)
    y_base = baseline.predict(Xte)
    summary = evaluate.report(yte.to_numpy(), y_pred, y_base, best_name)
    summary["val_rmse_by_model"] = val_table
    summary["target"] = config.TARGET
    summary["horizon_hours"] = config.HORIZON
    summary["n_train"] = len(parts["train"][0])
    summary["n_test"] = len(Xte)
    with open(config.METRICS_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    log.info("Saved metrics -> %s", config.METRICS_JSON)

    joblib.dump(best_model, config.MODEL_PATH)
    log.info("Saved model -> %s", config.MODEL_PATH)

    # ---- 7. Visualize -----------------------------------------------------
    log.info("=== STAGE 7: visualize ===")
    visualize.data_quality(raw_target, clean[config.TARGET], config.TARGET)
    visualize.forecast_full(yte.index, yte.to_numpy(), y_pred, config.TARGET, best_name)
    visualize.forecast_zoom(yte.index, yte.to_numpy(), y_pred, config.TARGET, best_name)
    visualize.residuals(yte.to_numpy(), y_pred, config.TARGET)
    visualize.feature_importance(best_model, list(X.columns), best_name,
                                 parts["val"][0], parts["val"][1])
    visualize.model_comparison(val_table)

    log.info("=== DONE === best=%s  test RMSE=%.4f  skill vs baseline=%.1f%%",
             best_name, summary["test_best"]["RMSE"],
             summary["skill_vs_baseline_rmse"] * 100)


if __name__ == "__main__":
    main()
