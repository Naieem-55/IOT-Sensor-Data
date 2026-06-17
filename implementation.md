# IoT Sensor Data Trend Prediction — Implementation Specification

**Assessment 2** — End-to-end ML pipeline on real-world, noisy IoT time-series data.

---

## 1. Deep Investigation

### 1.1 Dataset selection

**Chosen dataset:** UCI **Air Quality** dataset (ID 360).

- **Source:** https://archive.ics.uci.edu/static/public/360/air+quality.zip
- **Domain:** Field/industrial environmental monitoring. A **real IoT device** — a gas
  multisensor array deployed at road level in an Italian city — recording **hourly** for
  ~1 year (Mar 2004 → Apr 2005).
- **Why this one:** It is genuine connected-hardware data (metal-oxide chemical sensors),
  not a clean synthetic set. It exhibits **every IoT anomaly the assessment calls for**:
  intermittent sensor dropouts, hardware noise, drift, and out-of-bounds spikes. It is open,
  permissively licensed, and citable.

### 1.2 Schema (as delivered)

CSV is **`;`-separated**, **comma decimal** (European locale), **CRLF** line endings, with
**two trailing empty columns** and **~114 trailing all-empty rows**.

| Column | Meaning | Type |
|---|---|---|
| `Date` | `DD/MM/YYYY` | date |
| `Time` | `HH.MM.SS` | time |
| `CO(GT)` | CO ground truth (reference analyzer), mg/m³ | float |
| `PT08.S1(CO)` | Tin-oxide sensor response (CO-targeted) | int |
| `NMHC(GT)` | Non-methane hydrocarbons ground truth | int |
| `C6H6(GT)` | Benzene ground truth, µg/m³ | float |
| `PT08.S2(NMHC)` | Titania sensor response | int |
| `NOx(GT)` | NOx ground truth, ppb | int |
| `PT08.S3(NOx)` | Tungsten-oxide sensor response | int |
| `NO2(GT)` | NO2 ground truth, µg/m³ | int |
| `PT08.S4(NO2)` | Tungsten-oxide sensor response | int |
| `PT08.S5(O3)` | Indium-oxide sensor response | int |
| `T` | Temperature, °C | float |
| `RH` | Relative humidity, % | float |
| `AH` | Absolute humidity | float |

- **Rows:** 9357 valid hourly records + trailing empties (file = 9471 data lines).
- `PT08.S*` are the **on-board IoT sensor readings**; `*(GT)` are co-located reference-grade
  ground truth used for calibration. We forecast a sensor/derived signal from its own past.

### 1.3 Data-quality findings (the "noisy IoT" reality)

1. **Missing-value sentinel = `-200`.** Dropouts are encoded as `-200`, not blank.
   There are **16,701** `-200` cells across the file — these are sensor dropouts / device
   offline, NOT real measurements. Must be converted to `NaN` before anything else.
2. **`NMHC(GT)` is ~90% `-200`** — that hardware channel failed early. Drop the column.
3. **Irregular gaps:** although nominally hourly, individual channels drop out for
   minutes-to-days. After parsing timestamps we must **reindex to a strict hourly grid** so
   gaps become explicit `NaN` rows.
4. **Out-of-bounds spikes / hardware noise:** metal-oxide sensors drift and throw transient
   spikes. Physical bounds (e.g. negative concentrations) and statistical outliers exist on
   top of the `-200` sentinel.
5. **Locale traps:** decimal comma (`13,6`) and `;` separator — naive `read_csv` mangles it.
6. **Trailing junk:** empty rows/columns at end of file.

### 1.4 Modeling target

- **Primary forecast target:** `C6H6(GT)` (benzene). Strongly correlated with the
  `PT08.S*` sensors, low missing rate, clean diurnal (24h) seasonality — a good, honest
  forecasting target. Configurable in `config.py`.
- **Task framing:** **multi-step-ahead univariate-with-exogenous forecasting** — predict the
  target `H` hours ahead using lagged target + sensor features + calendar features.

### 1.5 Environment (verified available)

`python 3.13`, `pandas 2.3`, `numpy`, `scikit-learn 1.7`, `matplotlib 3.10`, `statsmodels`.
**Not** available: `xgboost`, `tensorflow` → pipeline must rely only on the stack above
(scikit-learn `RandomForest`/`HistGradientBoosting` cover the gradient-boosting need).

---

## 2. Requirements

### 2.1 Functional

| # | Requirement |
|---|---|
| F1 | Download (if absent) and load the raw UCI CSV honoring `;` + comma-decimal locale. |
| F2 | Parse `Date`+`Time` into a single `DatetimeIndex`; drop trailing empty rows/cols. |
| F3 | Replace `-200` sentinel with `NaN`; drop channels with > 40% missing (e.g. `NMHC`). |
| F4 | Reindex to a strict 1-hour grid so dropouts become explicit `NaN`. |
| F5 | Detect & neutralize out-of-bounds spikes via physical bounds + rolling Hampel/MAD filter. |
| F6 | Impute gaps: time interpolation for short gaps, bounded; report imputation coverage. |
| F7 | Engineer features: lags, rolling stats, diffs, calendar (hour/dow/month, cyclic encode). |
| F8 | Chronological train/val/test split (NO shuffling — leakage-free time series). |
| F9 | Train ≥3 models: persistence baseline, linear, tree-ensemble; pick best on validation. |
| F10 | Forecast the test horizon and produce future trend prediction. |
| F11 | Evaluate with RMSE, MAE, MAPE, R² vs the persistence baseline. |
| F12 | Visualizations: historical ground truth vs prediction, residuals, feature importance, data-quality before/after. |
| F13 | Persist artifacts: cleaned dataset, metrics JSON, trained model, all PNG figures. |

### 2.2 Non-functional

- **No leakage:** all scaling/feature stats fit on train only; split is chronological.
- **Reproducible:** fixed seeds, deterministic; single `python main.py` entrypoint.
- **Robust:** runs offline if data already downloaded; clear logging at each stage.
- **Honest baseline:** report skill relative to naive persistence (last-value) forecast.

---

## 3. Architecture

```
IOT-Sensor-Data/
├── implementation.md          # this file
├── requirements.txt
├── README.md
├── config.py                  # paths, target, horizon, hyperparams, seed
├── main.py                    # orchestrator: ingest → clean → feature → train → eval → viz
├── src/
│   ├── data_loader.py         # F1, F2  download + locale-aware parse
│   ├── data_engineering.py    # F3–F6  sentinel, reindex, despike, impute
│   ├── features.py            # F7      lags/rolling/calendar
│   ├── models.py              # F8–F10  split, train, select, forecast
│   ├── evaluate.py            # F11     metrics + baseline skill
│   └── visualize.py           # F12     figures
├── data/
│   ├── raw/                   # AirQualityUCI.csv (downloaded)
│   └── processed/             # cleaned parquet/csv
└── outputs/
    ├── figures/               # *.png
    ├── metrics.json
    └── model.joblib
```

### 3.1 Pipeline stages

1. **Ingest** (`data_loader`): fetch zip if missing → parse → tidy `DatetimeIndex` frame.
2. **Engineer** (`data_engineering`): `-200`→NaN → drop dead channels → hourly reindex →
   physical-bound clip → Hampel/MAD despike → time-interpolate (bounded) → processed frame.
3. **Featurize** (`features`): target lags `[1,2,3,24,168]`, rolling mean/std, hourly/weekly
   cyclic features, sensor lags. Drop warm-up rows with NaN features.
4. **Model** (`models`): chronological 70/15/15 split. Train persistence, Ridge,
   RandomForest (+ HistGradientBoosting). Direct H-step forecasting. Select best on val RMSE.
5. **Evaluate** (`evaluate`): RMSE/MAE/MAPE/R² on test; skill vs baseline; write `metrics.json`.
6. **Visualize** (`visualize`): ground-truth-vs-pred line, zoomed window, residual hist/ACF,
   feature importance, raw-vs-clean QA panel.

---

## 4. Acceptance criteria

- `python main.py` runs clean end-to-end on a fresh checkout.
- Best model **beats the persistence baseline** on test RMSE.
- `outputs/metrics.json` and ≥4 figures produced.
- Cleaned dataset written; missing/`-200` fully removed from modeling data.
- All steps logged with row counts and imputation/outlier coverage.
