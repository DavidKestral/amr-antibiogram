"""
backend/encoders.py
===================
Encoder classes for categorical / high-cardinality features.

Exported classes
----------------
OrganismTargetEncoder      — frequency-bucketed + Laplace-smoothed target encoding
WardFrequencyEncoder       — relative ward frequency in training set
WardResistanceRateEncoder  — per-ward resistance rate for a given antibiotic
                             (colonisation pressure proxy; fit on train only)

Design rules
------------
* Every encoder has a fit() / transform() / fit_transform() API.
* fit() is called only on training data; transform() on val / test / live.
* Unknown categories at transform-time fall back to a prior learned at fit-time.
* All encoders serialise cleanly via pickle (no lambdas, no closures).
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. OrganismTargetEncoder
# ---------------------------------------------------------------------------

class OrganismTargetEncoder:
    """
    Two-step organism encoding:
      1. Frequency bucketing: organisms with < freq_threshold rows → 'OTHER'
      2. Target encoding: replace organism name with resistance rate
         (fraction of released R results on TRAIN data, with Laplace smoothing)

    fit() on train only. transform() on train / val / test.
    """

    def __init__(self, freq_threshold: int = 50, smoothing: int = 10) -> None:
        self.freq_threshold = freq_threshold
        self.smoothing = smoothing
        self._freq_map: Dict[str, int] = {}
        self._rate_map: Dict[str, float] = {}
        self._global_rate: float = 0.5
        # Track organism values that triggered a global-mean fallback during
        # transform().  Populated at inference time; cleared on each call to
        # transform() so callers always see fresh fallback state.
        self.fallback_keys_used: set = set()
        # Track organism values bucketed to 'OTHER' because they were too rare
        # (< freq_threshold rows) or completely absent in training data.
        # This is a distinct silent failure from global-mean fallback — the model
        # uses the 'OTHER' group mean (dominated by whatever organisms were rare
        # in training) rather than the true organism-specific resistance rate.
        self.other_bucketed_keys_used: set = set()

    def fit(self, df: pd.DataFrame) -> "OrganismTargetEncoder":
        """Parameters: df must contain columns 'organism' and 'label'."""
        counts = df["organism"].value_counts()
        self._freq_map = counts.to_dict()
        rare_orgs = set(counts[counts < self.freq_threshold].index)

        df = df.copy()
        df["organism_bucketed"] = df["organism"].where(
            ~df["organism"].isin(rare_orgs), other="OTHER"
        )

        self._global_rate = df["label"].mean()
        agg = df.groupby("organism_bucketed")["label"].agg(["sum", "count"])
        agg["rate"] = (agg["sum"] + self.smoothing * self._global_rate) / (
            agg["count"] + self.smoothing
        )
        self._rate_map = agg["rate"].to_dict()
        return self

    def transform(self, series: pd.Series) -> pd.Series:
        """Replace organism names with encoded resistance rate."""
        self.fallback_keys_used = set()       # reset on each call
        self.other_bucketed_keys_used = set() # reset on each call

        bucketed = series.where(
            series.isin(self._freq_map)
            & series.map(self._freq_map).ge(self.freq_threshold),
            other="OTHER",
        )

        # Track organisms that were silently bucketed to OTHER — either absent
        # from training entirely or below freq_threshold.  Exclude literal "OTHER"
        # inputs (an organism genuinely named OTHER is not a bucketing event).
        other_mask = (bucketed == "OTHER") & (series != "OTHER")
        if other_mask.any():
            self.other_bucketed_keys_used = set(series[other_mask].unique().tolist())

        encoded = bucketed.map(self._rate_map)

        # Record which original organism values fell back to the global mean
        # (i.e. not in _rate_map at all — rarer than OTHER-bucketing failure).
        fallback_mask = encoded.isna()
        if fallback_mask.any():
            self.fallback_keys_used = set(series[fallback_mask].unique().tolist())

        return encoded.fillna(self._global_rate)

    def fit_transform(self, df: pd.DataFrame) -> pd.Series:
        self.fit(df)
        return self.transform(df["organism"])


# ---------------------------------------------------------------------------
# 2. WardFrequencyEncoder
# ---------------------------------------------------------------------------

class WardFrequencyEncoder:
    """Replace ward with its relative frequency in the training set."""

    def __init__(self) -> None:
        self._freq_map: Dict[str, float] = {}
        self._default: float = 0.0

    def fit(self, series: pd.Series) -> "WardFrequencyEncoder":
        counts = series.value_counts(normalize=True)
        self._freq_map = counts.to_dict()
        self._default = 1.0 / max(len(self._freq_map), 1)
        return self

    def transform(self, series: pd.Series) -> pd.Series:
        return series.map(self._freq_map).fillna(self._default)

    def fit_transform(self, series: pd.Series) -> pd.Series:
        self.fit(series)
        return self.transform(series)


# ---------------------------------------------------------------------------
# 3. WardResistanceRateEncoder  (Change #9 — colonisation pressure)
# ---------------------------------------------------------------------------

class WardResistanceRateEncoder:
    """
    Per-ward resistance rate for the antibiotic being modelled.

    At fit-time, computes mean(label) per ward in the training subset, with
    Laplace smoothing toward the global resistance rate.  This captures
    ward-level colonisation pressure — one of the strongest literature
    predictors of nosocomial resistance.

    fit() must be called on the per-antibiotic training slice (label=1 if R).
    transform() maps ward names to resistance rates; unseen wards get the
    global training rate.
    """

    def __init__(self, smoothing: int = 20) -> None:
        self.smoothing = smoothing
        self._rate_map: Dict[str, float] = {}
        self._global_rate: float = 0.5

    def fit(self, df: pd.DataFrame) -> "WardResistanceRateEncoder":
        """
        Parameters
        ----------
        df : training subset for one antibiotic; must contain 'ward' and 'label'.
        """
        if "ward" not in df.columns or "label" not in df.columns:
            logger.warning(
                "WardResistanceRateEncoder.fit: missing 'ward' or 'label' column; "
                "encoder will return global mean for all wards."
            )
            self._global_rate = 0.5
            return self

        df = df.copy()
        df["ward"] = df["ward"].fillna("Unknown").astype(str).str.strip()

        self._global_rate = df["label"].mean()
        agg = df.groupby("ward")["label"].agg(["sum", "count"])
        agg["rate"] = (
            agg["sum"] + self.smoothing * self._global_rate
        ) / (agg["count"] + self.smoothing)
        self._rate_map = agg["rate"].to_dict()
        logger.debug(
            f"WardResistanceRateEncoder fitted on {len(df)} rows; "
            f"{len(self._rate_map)} wards; global_rate={self._global_rate:.3f}"
        )
        return self

    def transform(self, series: pd.Series) -> pd.Series:
        """Map ward name → resistance rate (unknown wards → global rate)."""
        cleaned = series.fillna("Unknown").astype(str).str.strip()
        return cleaned.map(self._rate_map).fillna(self._global_rate)

    def fit_transform(self, df: pd.DataFrame) -> pd.Series:
        self.fit(df)
        return self.transform(df.get("ward", pd.Series(["Unknown"] * len(df))))


# ---------------------------------------------------------------------------
# 4. HospitalFrequencyEncoder
# ---------------------------------------------------------------------------

class HospitalFrequencyEncoder:
    """
    Replace hospital name with its relative frequency in the training set.

    Mirrors WardFrequencyEncoder.  Handles casing inconsistencies by
    upper-casing at fit/transform time (raw data may have SVH / Svh / svh).

    Unknown hospitals at transform time receive a small fallback frequency
    (1 / n_hospitals_seen) so XGBoost can still split on the value.
    """

    def __init__(self) -> None:
        self._freq_map: Dict[str, float] = {}
        self._default: float = 0.0

    def fit(self, series: pd.Series) -> "HospitalFrequencyEncoder":
        cleaned = series.fillna("UNKNOWN").astype(str).str.strip().str.upper()
        counts = cleaned.value_counts(normalize=True)
        self._freq_map = counts.to_dict()
        self._default = 1.0 / max(len(self._freq_map), 1)
        return self

    def transform(self, series: pd.Series) -> pd.Series:
        cleaned = series.fillna("UNKNOWN").astype(str).str.strip().str.upper()
        return cleaned.map(self._freq_map).fillna(self._default)

    def fit_transform(self, series: pd.Series) -> pd.Series:
        self.fit(series)
        return self.transform(series)
