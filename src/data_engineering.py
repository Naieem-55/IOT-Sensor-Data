"""F3–F6 — turn raw noisy IoT data into a clean, gap-free hourly frame.

Stages, in order:
  1. sentinel  : -200 -> NaN
  2. prune      : drop channels exceeding MAX_MISSING_FRAC (e.g. NMHC ~90% dead)
  3. reindex    : strict 1-hour grid so dropouts become explicit NaN rows
  4. clip       : physical lower bound (no negative concentrations / responses)
  5. despike    : rolling-median + MAD (Hampel) removes hardware spikes -> NaN
  6. impute     : bounded time-interpolation fills short gaps; report coverage
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

import config

log = logging.getLogger(__name__)


def _to_nan_sentinel(df: pd.DataFrame) -> pd.DataFrame:
    n = int((df == config.MISSING_SENTINEL).sum().sum())
    out = df.replace(config.MISSING_SENTINEL, np.nan)
    log.info("Sentinel %s -> NaN: %d cells", config.MISSING_SENTINEL, n)
    return out


def _prune_dead_channels(df: pd.DataFrame) -> pd.DataFrame:
    frac = df.isna().mean()
    dead = frac[frac > config.MAX_MISSING_FRAC].index.tolist()
    if dead:
        log.info("Dropping channels > %.0f%% missing: %s",
                 config.MAX_MISSING_FRAC * 100, dead)
    return df.drop(columns=dead)


def _reindex_hourly(df: pd.DataFrame) -> pd.DataFrame:
    full = pd.date_range(df.index.min(), df.index.max(), freq="h")
    out = df.reindex(full)
    out.index.name = "timestamp"
    added = len(full) - len(df)
    log.info("Reindexed to strict hourly grid: %d -> %d rows (+%d gap rows)",
             len(df), len(full), added)
    return out


def _clip_physical(df: pd.DataFrame) -> pd.DataFrame:
    # Temperature can legitimately be negative; everything else is a non-negative
    # concentration or sensor resistance.
    cols = [c for c in df.columns if c != "T"]
    below = int((df[cols] < config.PHYSICAL_LOWER).sum().sum())
    df[cols] = df[cols].where(df[cols] >= config.PHYSICAL_LOWER, np.nan)
    log.info("Physical-bound clip (< %.1f) -> NaN: %d cells", config.PHYSICAL_LOWER, below)
    return df


def _hampel_despike(df: pd.DataFrame) -> pd.DataFrame:
    """Flag points > N MAD from a rolling median as hardware spikes; set to NaN."""
    win = config.HAMPEL_WINDOW
    k = 1.4826  # scale factor: MAD -> std-equivalent for Gaussian data
    total = 0
    for col in df.columns:
        s = df[col]
        med = s.rolling(2 * win + 1, center=True, min_periods=win).median()
        mad = (s - med).abs().rolling(2 * win + 1, center=True, min_periods=win).median()
        threshold = config.HAMPEL_NSIGMA * k * mad
        spikes = (s - med).abs() > threshold
        total += int(spikes.sum())
        df[col] = s.where(~spikes, np.nan)
    log.info("Hampel despike (%.1f MAD): %d spikes -> NaN", config.HAMPEL_NSIGMA, total)
    return df


def _impute(df: pd.DataFrame) -> pd.DataFrame:
    before = int(df.isna().sum().sum())
    # Time interpolation handles the irregular-but-now-regular grid; cap run length
    # so we never invent data across multi-day outages, then forward/back fill edges.
    out = df.interpolate(method="time", limit=24, limit_direction="both")
    out = out.ffill(limit=6).bfill(limit=6)
    # Any residual all-NaN stretches: fill with column median as last resort.
    out = out.fillna(out.median(numeric_only=True))
    after = int(out.isna().sum().sum())
    filled = before - after
    log.info("Imputation: filled %d/%d NaN cells (%.1f%% of data was missing)",
             filled, df.size, 100 * before / df.size)
    return out


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full cleaning pipeline. Returns a gap-free hourly frame."""
    df = _to_nan_sentinel(df)
    df = _prune_dead_channels(df)
    df = _reindex_hourly(df)
    df = _clip_physical(df)
    df = _hampel_despike(df)
    df = _impute(df)
    assert df.isna().sum().sum() == 0, "cleaning left residual NaNs"
    log.info("Clean frame: %d rows x %d cols, fully imputed", len(df), df.shape[1])
    return df
