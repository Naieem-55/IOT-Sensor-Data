# IoT Sensor Data Trend Prediction

End-to-end ML pipeline forecasting noisy, real-world IoT time-series sensor readings.
Full investigation + requirements in [`implementation.md`](implementation.md).

## Dataset
UCI **Air Quality** (gas multisensor IoT device, hourly, ~1 year). Real connected-hardware
data with sensor dropouts (`-200`), hardware noise, drift, and out-of-bounds spikes.
Auto-downloaded on first run.

## Quick start
```bash
pip install -r requirements.txt
python main.py
```
Runs: ingest → clean → featurize → chronological split → train/select → evaluate → visualize.

## What it does
- **Data engineering:** `-200` sentinel → NaN, drops dead `NMHC` channel, strict hourly
  reindex, physical-bound clip, Hampel/MAD despike, bounded time-interpolation. ~7.7% of the
  data was missing/noisy; output is gap-free.
- **Modeling:** direct H-step forecasting of `C6H6(GT)` (benzene) with lag/rolling/cyclic
  features. Compares persistence baseline, Ridge, RandomForest, HistGradientBoosting; picks
  best on validation RMSE (no shuffling — leakage-free).
- **Evaluation:** RMSE, MAE, MAPE, R² + skill vs naive baseline.
- **Visualization:** data-quality before/after, forecast-vs-truth, residuals, importance.

## Results (test set, +1h horizon)
| Model | RMSE | MAE | MAPE | R² |
|---|---|---|---|---|
| **HistGradientBoosting (best)** | **2.54** | 1.81 | 33.5% | **0.82** |
| Persistence baseline | 5.45 | 3.46 | 52.4% | 0.17 |

**53.4% RMSE reduction vs baseline.**

## Outputs
- `data/processed/air_quality_clean.csv` — cleaned dataset
- `outputs/metrics.json` — all metrics
- `outputs/model.joblib` — trained model
- `outputs/figures/*.png` — 6 figures

## Config
Tune target, horizon, lags, split, despike params in [`config.py`](config.py).
