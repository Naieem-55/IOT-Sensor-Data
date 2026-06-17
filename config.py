"""Central configuration for the IoT sensor forecasting pipeline."""
from pathlib import Path

# ----------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"

RAW_CSV = DATA_RAW / "AirQualityUCI.csv"
DATASET_URL = "https://archive.ics.uci.edu/static/public/360/air+quality.zip"

PROCESSED_CSV = DATA_PROCESSED / "air_quality_clean.csv"
METRICS_JSON = OUTPUTS / "metrics.json"
MODEL_PATH = OUTPUTS / "model.joblib"

# ----------------------------------------------------------------------------- data semantics
MISSING_SENTINEL = -200          # UCI encodes sensor dropouts as -200
MAX_MISSING_FRAC = 0.40          # drop a channel if more than this fraction is missing

# Physical lower bounds (concentrations / sensor responses cannot be negative).
# Columns not listed are clipped only by the statistical despike step.
PHYSICAL_LOWER = 0.0

# ----------------------------------------------------------------------------- modeling
TARGET = "C6H6(GT)"              # benzene — clean diurnal signal, low missingness
HORIZON = 1                      # forecast H hours ahead (direct strategy)
LAGS = [1, 2, 3, 6, 12, 24, 168] # hours: recent + daily + weekly
ROLLING_WINDOWS = [3, 24]        # rolling mean/std windows (hours)

# Chronological split fractions (NO shuffling — time series)
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
# remainder -> test

RANDOM_SEED = 42

# Despike (Hampel / rolling-MAD) parameters
HAMPEL_WINDOW = 12               # hours, half-window for rolling median
HAMPEL_NSIGMA = 5.0              # MAD multiples beyond which a point is a spike
