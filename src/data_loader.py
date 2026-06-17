"""F1, F2 — download (if absent) and locale-aware parse of the UCI Air Quality CSV."""
from __future__ import annotations

import io
import logging
import urllib.request
import zipfile

import pandas as pd

import config

log = logging.getLogger(__name__)


def _download() -> None:
    """Fetch + unzip the dataset into data/raw if the CSV is missing."""
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    log.info("Downloading dataset from %s", config.DATASET_URL)
    with urllib.request.urlopen(config.DATASET_URL, timeout=120) as resp:
        blob = resp.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        zf.extractall(config.DATA_RAW)
    log.info("Extracted to %s", config.DATA_RAW)


def load_raw() -> pd.DataFrame:
    """Return the raw frame with a proper hourly DatetimeIndex.

    Handles the European locale (``;`` separator, comma decimals), strips the two
    trailing empty columns and the ~114 trailing all-empty rows, and combines
    Date+Time into a single timestamp index. Sentinels (-200) are left untouched
    here — that is the data-engineering step's job.
    """
    if not config.RAW_CSV.exists():
        _download()

    df = pd.read_csv(
        config.RAW_CSV,
        sep=";",
        decimal=",",
        na_values=[],          # keep -200 as-is for explicit handling downstream
    )

    # Drop the two unnamed trailing empty columns produced by the trailing ';;'.
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]

    # Drop trailing all-empty rows (Date is NaN there).
    df = df.dropna(subset=["Date", "Time"]).reset_index(drop=True)

    # Build the timestamp index. Time uses '.' separators: HH.MM.SS.
    ts = pd.to_datetime(
        df["Date"] + " " + df["Time"].str.replace(".", ":", regex=False),
        format="%d/%m/%Y %H:%M:%S",
    )
    df = df.drop(columns=["Date", "Time"])
    df.index = pd.DatetimeIndex(ts, name="timestamp")

    # Coerce every measurement column to numeric (locale parse can leave objects).
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    log.info("Loaded raw frame: %d rows x %d cols, %s -> %s",
             len(df), df.shape[1], df.index.min(), df.index.max())
    return df
