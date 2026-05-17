"""
backend/feature_engineering.py
===============================
Computes all model features from the long-format dataframe.

Features computed per released (samp_seq, antibiotic) row,
using ONLY data from strictly prior episodes for that patient:

  Prior-resistance (same antibiotic, same organism):
    prior_{abx}_R_90d   — any released R in last 90 days for the same organism
    prior_{abx}_R_1y    — any released R in last 1 year for the same organism

  Note: organism-stratified (Option A) — resistance in one organism does NOT
  hard-exclude an antibiotic when predicting for a different organism.
  Cross-organism resistance is still captured as a soft signal via
  prior_R_decay_1y and the OrganismTargetEncoder.

  Cross-class resistance:
    prior_class_{class}_R_1y — any R to any drug in same class (1 year)

  MDR flag:
    prior_MDR_flag_1y — resistant to ≥3 distinct drug classes in any
                        single prior episode within last 1 year

  # V2: prior_discordant_flag_1y — requires live DB with unreleased rows

  Demographic & context:
    age, sex (binary M=1), ward, sample_type, site,
    days_since_last_culture, organism_code, organism,
    organism_frequency (raw count — used by TargetEncoder)

Design note
-----------
All lookback joins use a self-join on patient_id + date filter.
For large datasets (>500k rows) consider replacing with a
Polars lazy join or an interval-tree approach.
"""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from backend.logging_utils import normalise_hospital_id


# ---------------------------------------------------------------------------
# Shared "strictly prior" mask — single source of truth for the boundary that
# defines "this patient's prior microbiology" across all consumers.
#
# Rule:
#   same patient AND different episode_id AND episode_date <= current AND released.
#
# Why episode_id and not date alone:
#   - Same-day sibling episodes (different episode_id, same episode_date) MUST
#     be counted as prior history — a date-only `<` rule wrongly excludes them.
#   - The current episode's own rows MUST be excluded — a date-only `<=` rule
#     wrongly includes them.  The episode_id `!=` clause is the load-bearing
#     guard; the `<=` on date keeps temporal consistency.
#
# Callers without episode_id (legacy / ML training paths) should fall back to
# the old `episode_date < reference_date` rule; that's a deliberate
# backward-compat path, not the canonical boundary.
# ---------------------------------------------------------------------------

def _strictly_prior_mask(
    df: pd.DataFrame,
    *,
    patient_id: str,
    current_episode_id: str,
    current_episode_date: pd.Timestamp,
) -> pd.Series:
    """Boolean mask: same patient, NOT current episode, on or before current date, released."""
    return (
        (df["patient_id"].astype(str) == str(patient_id))
        & (df["episode_id"].astype(str) != str(current_episode_id))
        & (df["episode_date"] <= pd.Timestamp(current_episode_date))
        & (df["released"])
    )

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def compute_features(df_long: pd.DataFrame, cfg: Dict) -> pd.DataFrame:
    """
    Build the full feature matrix.

    Parameters
    ----------
    df_long : pd.DataFrame
        Long-format result dataset from data_pipeline.load_and_prepare().
    cfg : dict
        Project config (loaded from config.yaml).

    Returns
    -------
    features_df : pd.DataFrame
        One row per released (samp_seq, antibiotic) pair.
        Contains all engineered features + identity columns + label.
    """
    short_days = cfg["features"]["lookback_short_days"]   # 90
    long_days  = cfg["features"]["lookback_long_days"]    # 365
    mdr_min    = cfg["features"]["mdr_min_classes"]       # 3

    # Drug-class mapping (for cross-class and MDR features)
    dc_map = pd.read_csv(cfg["data"]["drug_class_mapping"])
    dc_map["antibiotic_lower"] = dc_map["antibiotic"].str.strip().str.lower()
    dc_map["drug_class"]       = dc_map["drug_class"].str.strip().str.lower()
    abx_to_class: Dict[str, str] = dict(
        zip(dc_map["antibiotic_lower"], dc_map["drug_class"])
    )

    # Sort globally for temporal integrity
    df_long = df_long.sort_values(["patient_id", "episode_date"]).copy()

    # Released-only history (used for most features)
    released_hist = df_long[df_long["released"]].copy()

    # Target rows: one per released (samp_seq, antibiotic) result
    identity_cols = [
        "patient_id", "episode_id", "samp_seq", "episode_date",
        "age", "sex", "hospital", "ward", "sample_type", "site",
        "organism_code", "organism", "organism_category",
        "antibiotic_code", "antibiotic", "antibiotic_lower",
        "result_clean", "released", "label",
    ]
    targets = df_long[df_long["released"]][[c for c in identity_cols if c in df_long.columns]].copy()

    logger.info(f"Computing features for {len(targets):,} released result rows ...")

    # ------------------------------------------------------------------
    # Build the prior-pairs table (same patient, strictly earlier date)
    # ------------------------------------------------------------------
    hist_cols = ["patient_id", "episode_date", "samp_seq",
                 "antibiotic_lower", "result_clean", "released", "organism"]
    history = df_long[hist_cols].copy()
    history.columns = ["patient_id", "hist_date", "hist_samp_seq",
                       "hist_antibiotic", "hist_result", "hist_released", "hist_organism"]

    target_key = targets[["patient_id", "samp_seq", "episode_date",
                           "antibiotic_lower", "organism"]].copy()

    # Merge targets with full history on patient_id
    pairs = target_key.merge(history, on="patient_id", how="left")

    # Strictly prior only
    pairs = pairs[pairs["hist_date"] < pairs["episode_date"]].copy()

    # Days since history event
    pairs["delta_days"] = (pairs["episode_date"] - pairs["hist_date"]).dt.days

    # Subsets by time window (released only for resistance features)
    pairs_released = pairs[pairs["hist_released"]].copy()
    pairs_90d  = pairs_released[pairs_released["delta_days"] <= short_days]
    pairs_1y   = pairs_released[pairs_released["delta_days"] <= long_days]

    # ------------------------------------------------------------------
    # 6.1  Prior resistance — same antibiotic
    # ------------------------------------------------------------------
    features = _prior_same_antibiotic(targets, pairs_90d, pairs_1y)

    # ------------------------------------------------------------------
    # 6.2  Prior resistance — antibiotic class
    # ------------------------------------------------------------------
    features = _prior_class_resistance(features, pairs_1y, abx_to_class)

    # ------------------------------------------------------------------
    # 6.3  Prior MDR flag
    # ------------------------------------------------------------------
    features = _prior_mdr_flag(features, pairs_1y, abx_to_class, mdr_min)

    # V2: prior_discordant_flag_1y removed — requires live DB with unreleased rows

    # ------------------------------------------------------------------
    # 6.5  Resistance burden score (Change #11)
    # ------------------------------------------------------------------
    features = _prior_resistance_burden(features, pairs_1y)

    # ------------------------------------------------------------------
    # 6.6  Exponential-decay prior resistance (Change #12)
    # ------------------------------------------------------------------
    features = _prior_decay_resistance(features, pairs_1y, cfg)

    # ------------------------------------------------------------------
    # 6.7  Demographic & context features
    # ------------------------------------------------------------------
    features = _context_features(features, df_long)

    # ------------------------------------------------------------------
    # Organism frequency (for TargetEncoder in model_training.py)
    # ------------------------------------------------------------------
    freq = (
        df_long[df_long["released"]]
        .groupby("organism")["samp_seq"]
        .nunique()
        .rename("organism_frequency")
    )
    features = features.merge(freq, on="organism", how="left")
    features["organism_frequency"] = features["organism_frequency"].fillna(0)

    logger.info(f"Feature matrix shape: {features.shape}")
    logger.info(f"Feature columns: {[c for c in features.columns if c.startswith('prior_')]}")

    return features


# ---------------------------------------------------------------------------
# 6.1  Prior resistance — same antibiotic (90d and 1y)
# ---------------------------------------------------------------------------

def _prior_same_antibiotic(
    targets: pd.DataFrame,
    pairs_90d: pd.DataFrame,
    pairs_1y:  pd.DataFrame,
) -> pd.DataFrame:
    """
    Any released R for same antibiotic AND same organism in last 90d / 1y.

    Organism-stratified (Option A): cross-organism resistance does NOT set
    this flag. A patient resistant to Amoxicillin via ESCO will not have
    Amoxicillin hard-excluded when the current organism is ENFA.
    """

    def _any_R(pairs: pd.DataFrame, suffix: str) -> pd.DataFrame:
        same_abx_R = pairs[
            (pairs["hist_antibiotic"] == pairs["antibiotic_lower"]) &
            (pairs["hist_result"] == "R") &
            (pairs["hist_organism"] == pairs["organism"])  # Option A: same organism only
        ]
        agg = (
            same_abx_R.groupby(["samp_seq", "antibiotic_lower"])
            .size()
            .gt(0)
            .astype(int)
            .rename(f"prior_R_{suffix}")
            .reset_index()
        )
        return agg

    r90 = _any_R(pairs_90d, "90d")
    r1y = _any_R(pairs_1y,  "1y")

    features = targets.merge(r90, on=["samp_seq", "antibiotic_lower"], how="left")
    features = features.merge(r1y, on=["samp_seq", "antibiotic_lower"], how="left")
    features["prior_R_90d"] = features["prior_R_90d"].fillna(0).astype(int)
    features["prior_R_1y"]  = features["prior_R_1y"].fillna(0).astype(int)

    return features


# ---------------------------------------------------------------------------
# 6.2  Prior resistance — antibiotic class
# ---------------------------------------------------------------------------

def _prior_class_resistance(
    features: pd.DataFrame,
    pairs_1y: pd.DataFrame,
    abx_to_class: Dict[str, str],
) -> pd.DataFrame:
    """
    For each target row, was there ANY released R to any drug in the same
    drug class in the past year?
    """
    # Map history antibiotic → drug class
    p = pairs_1y.copy()
    p["hist_class"] = p["hist_antibiotic"].map(abx_to_class)
    p = p.dropna(subset=["hist_class"])

    # Map target antibiotic → drug class
    features["target_class"] = features["antibiotic_lower"].map(abx_to_class)

    only_R = p[p["hist_result"] == "R"].copy()

    # Join: same patient, same class, prior 1y
    class_R = only_R.groupby(["patient_id", "hist_class"]).size().gt(0).reset_index()
    class_R.columns = ["patient_id", "hist_class", "has_class_R"]

    # Merge into features using target_class
    features = features.merge(
        class_R.rename(columns={"hist_class": "target_class"}),
        on=["patient_id", "target_class"],
        how="left",
    )
    features["prior_class_R_1y"] = features["has_class_R"].fillna(False).astype(int)
    features = features.drop(columns=["has_class_R"], errors="ignore")

    return features


# ---------------------------------------------------------------------------
# 6.3  Prior MDR flag
# ---------------------------------------------------------------------------

def _prior_mdr_flag(
    features: pd.DataFrame,
    pairs_1y: pd.DataFrame,
    abx_to_class: Dict[str, str],
    mdr_min: int,
) -> pd.DataFrame:
    """
    True if, in any prior single samp_seq within last 1 year, the patient
    had R to ≥ mdr_min distinct drug classes (released results only).
    """
    p = pairs_1y.copy()
    p["hist_class"] = p["hist_antibiotic"].map(abx_to_class)
    p = p[p["hist_result"] == "R"].dropna(subset=["hist_class"])

    # Per (patient, prior samp_seq): count distinct resistant drug classes
    class_per_samp = (
        p.groupby(["patient_id", "hist_samp_seq"])["hist_class"]
        .nunique()
        .reset_index()
        .rename(columns={"hist_class": "n_classes"})
    )
    # Flag if any prior samp_seq had MDR
    mdr_any = (
        class_per_samp[class_per_samp["n_classes"] >= mdr_min]
        .groupby("patient_id")
        .size()
        .gt(0)
        .astype(int)
        .rename("prior_MDR_flag_1y")
        .reset_index()
    )

    features = features.merge(mdr_any, on="patient_id", how="left")
    features["prior_MDR_flag_1y"] = features["prior_MDR_flag_1y"].fillna(0).astype(int)
    return features


# V2: _prior_discordance_flag removed — requires live DB with unreleased rows


# ---------------------------------------------------------------------------
# 6.5  Resistance burden score  (Change #11)
# ---------------------------------------------------------------------------

def _prior_resistance_burden(
    features: pd.DataFrame,
    pairs_1y: pd.DataFrame,
) -> pd.DataFrame:
    """
    Count of distinct antibiotics the patient has been resistant to in the
    last 1 year (released R results, strictly prior episodes).

    This is a compact MDR summary signal — more continuous than the binary
    prior_MDR_flag_1y and reduces multicollinearity in the feature set.
    """
    burden = (
        pairs_1y[pairs_1y["hist_result"] == "R"]
        .groupby("patient_id")["hist_antibiotic"]
        .nunique()
        .rename("prior_resistance_burden_1y")
        .reset_index()
    )
    features = features.merge(burden, on="patient_id", how="left")
    features["prior_resistance_burden_1y"] = (
        features["prior_resistance_burden_1y"].fillna(0).astype(int)
    )
    return features


# ---------------------------------------------------------------------------
# 6.6  Exponential-decay prior resistance  (Change #12)
# ---------------------------------------------------------------------------

def _prior_decay_resistance(
    features: pd.DataFrame,
    pairs_1y: pd.DataFrame,
    cfg: Dict,
) -> pd.DataFrame:
    """
    Exponentially decayed sum of prior resistant events for the same antibiotic
    within the last 1 year.

    decay_weight = exp(-ln(2) / half_life * delta_days)

    A result from today → weight ≈ 1.0.
    A result at exactly half_life days ago → weight = 0.5.
    Sums over all prior R events, so repeated recent resistance accumulates.

    half_life is read from cfg["features"]["decay_halflife_days"] (default 30 d).
    """
    half_life = cfg.get("features", {}).get("decay_halflife_days", 30)
    lam = np.log(2) / float(half_life)

    p = pairs_1y.copy()
    p = p[
        (p["hist_antibiotic"] == p["antibiotic_lower"]) &
        (p["hist_result"] == "R")
    ].copy()

    if p.empty:
        features["prior_R_decay_1y"] = 0.0
        return features

    p["decay_weight"] = np.exp(-lam * p["delta_days"].astype(float))

    decay_agg = (
        p.groupby(["samp_seq", "antibiotic_lower"])["decay_weight"]
        .sum()
        .rename("prior_R_decay_1y")
        .reset_index()
    )
    features = features.merge(
        decay_agg, on=["samp_seq", "antibiotic_lower"], how="left"
    )
    features["prior_R_decay_1y"] = features["prior_R_decay_1y"].fillna(0.0)
    return features


# ---------------------------------------------------------------------------
# 6.7  Demographic & context features
# ---------------------------------------------------------------------------

def _context_features(features: pd.DataFrame, df_long: pd.DataFrame) -> pd.DataFrame:
    """
    Add demographic and context features:
      - sex_binary (M=1, F=0)
      - days_since_last_culture (NaN if first episode)
    """
    # Binary sex encoding
    features["sex_binary"] = (
        features["sex"].str.strip().str.upper().eq("M").astype(float)
    )

    # Days since last culture per patient (last prior episode date)
    episode_dates = (
        df_long[df_long["released"]]
        .groupby(["patient_id", "episode_date"])
        .size()
        .reset_index()[["patient_id", "episode_date"]]
        .drop_duplicates()
        .sort_values(["patient_id", "episode_date"])
    )
    episode_dates["prev_episode_date"] = episode_dates.groupby("patient_id")[
        "episode_date"
    ].shift(1)
    episode_dates["days_since_last_culture"] = (
        episode_dates["episode_date"] - episode_dates["prev_episode_date"]
    ).dt.days

    features = features.merge(
        episode_dates[["patient_id", "episode_date", "days_since_last_culture"]],
        on=["patient_id", "episode_date"],
        how="left",
    )

    return features


# ---------------------------------------------------------------------------
# Canonical inference-time feature builder
# ---------------------------------------------------------------------------

def build_feature_row(
    organism: str,
    sample_type: str,
    antibiotic_lower: str,
    episode_date: pd.Timestamp,
    cfg: Dict,
    df_long: Optional[pd.DataFrame] = None,
    patient_id: Optional[str] = None,
    hospital_id: Optional[str] = None,
    ward: Optional[str] = None,
    age: Optional[float] = None,
    sex_binary: Optional[float] = None,
    prior_R_90d: int = 0,
    prior_R_1y: int = 0,
    prior_class_R_1y: int = 0,
    prior_MDR_flag_1y: int = 0,
    prior_resistance_burden_1y: int = 0,
    prior_R_decay_1y: float = 0.0,
    days_since_last_culture: Optional[float] = None,
    organism_frequency: int = 0,
) -> pd.Series:
    """
    Single canonical function for constructing a feature row at inference time.

    When *patient_id* and *df_long* are provided, prior-resistance features are
    computed from real patient history (``compute_patient_features_for_prediction``).
    When absent (anonymous / manual input), the caller-supplied prior_* values
    are used directly.

    Normalisation applied here:
      - organism: stripped (case preserved — must match encoder training)
      - hospital_id: uppercased via normalise_hospital_id()
      - ward: stripped, None → None
      - None demographics → NaN (not 0)

    Example (doctest)
    -----------------
    >>> import pandas as pd, numpy as np
    >>> from backend.data_pipeline import load_config
    >>> cfg = load_config()
    >>> row = build_feature_row("Escherichia coli", "Urine", "ciprofloxacin",
    ...     pd.Timestamp("2025-06-01"), cfg, hospital_id="SVH")
    >>> row["hospital"] == "SVH"
    True
    >>> row["organism"] == "Escherichia coli"
    True
    """
    organism    = organism.strip() if organism else "Unknown"
    hospital_id = normalise_hospital_id(hospital_id) or "UNKNOWN"
    ward        = ward.strip() if ward and ward.strip() else None

    if patient_id and df_long is not None:
        # Delegate to compute_patient_features_for_prediction which queries
        # real patient history for all prior-resistance features.
        base = compute_patient_features_for_prediction(
            patient_id=patient_id,
            episode_date=episode_date,
            sample_type=sample_type,
            organism=organism,
            antibiotic_lower=antibiotic_lower,
            df_long=df_long,
            cfg=cfg,
            hospital=hospital_id,
        )
        # Overlay demographics from caller (may be more accurate than DB values)
        if age is not None:
            base["age"] = float(age)
        if sex_binary is not None:
            base["sex_binary"] = float(sex_binary)
        if ward is not None:
            base["ward"] = ward
        return base

    # Anonymous / manual path — use caller-supplied values
    return pd.Series({
        "prior_R_90d":                prior_R_90d,
        "prior_R_1y":                 prior_R_1y,
        "prior_class_R_1y":           prior_class_R_1y,
        "prior_MDR_flag_1y":          prior_MDR_flag_1y,
        # V2: prior_discordant_flag_1y — requires live DB with unreleased rows
        "prior_resistance_burden_1y": prior_resistance_burden_1y,
        "prior_R_decay_1y":           prior_R_decay_1y,
        "days_since_last_culture":    float(days_since_last_culture) if days_since_last_culture is not None else np.nan,
        "organism_frequency":         organism_frequency,
        "age":                        float(age) if age is not None else np.nan,
        "sex_binary":                 float(sex_binary) if sex_binary is not None else np.nan,
        "antibiotic_lower":           antibiotic_lower,
        "organism":                   organism,
        "sample_type":                sample_type,
        "hospital":                   hospital_id,
        "ward":                       ward,
    })


# ---------------------------------------------------------------------------
# Helpers used by model_training for inference-time feature computation
# ---------------------------------------------------------------------------

def compute_patient_features_for_prediction(
    patient_id: str,
    episode_date: pd.Timestamp,
    sample_type: str,
    organism: str,
    antibiotic_lower: str,
    df_long: pd.DataFrame,
    cfg: Dict,
    hospital: str = "UNKNOWN",
    current_episode_id: Optional[str] = None,
) -> pd.Series:
    """
    Compute features for a SINGLE (patient, current_episode, antibiotic) at
    prediction time. Uses all available data up to (but not including) episode_date.

    Returns a pd.Series of feature values matching the training feature schema.

    Used by the LiveDataProvider and Streamlit inference path.
    """
    short_days = cfg["features"]["lookback_short_days"]
    long_days  = cfg["features"]["lookback_long_days"]
    mdr_min    = cfg["features"]["mdr_min_classes"]
    hospital   = normalise_hospital_id(hospital) or "UNKNOWN"

    dc_map = pd.read_csv(cfg["data"]["drug_class_mapping"])
    dc_map["antibiotic_lower"] = dc_map["antibiotic"].str.strip().str.lower()
    abx_to_class = dict(zip(dc_map["antibiotic_lower"], dc_map["drug_class"]))

    # Strictly prior released results for this patient.
    # If current_episode_id is provided (active personalised path), use the
    # episode-identity-aware mask so same-day sibling episodes are correctly
    # counted as prior history and the current episode's own rows are excluded.
    # If absent (legacy ML training/inference callers), fall back to the
    # historical date-only `<` boundary for backward compatibility.
    if current_episode_id is not None and "episode_id" in df_long.columns:
        prior = df_long[
            _strictly_prior_mask(
                df_long,
                patient_id=patient_id,
                current_episode_id=current_episode_id,
                current_episode_date=episode_date,
            )
        ].copy()
    else:
        prior = df_long[
            (df_long["patient_id"] == patient_id) &
            (df_long["episode_date"] < episode_date) &
            (df_long["released"])
        ].copy()

    prior["delta_days"] = (episode_date - prior["episode_date"]).dt.days
    p90 = prior[prior["delta_days"] <= short_days]
    p1y = prior[prior["delta_days"] <= long_days]

    # Prior R same antibiotic, same organism (Option A: organism-stratified)
    # Cross-organism resistance does NOT set this flag — it is captured as a
    # soft signal via prior_R_decay_1y and OrganismTargetEncoder instead.
    prior_R_90d = int(
        (
            (p90["antibiotic_lower"] == antibiotic_lower) &
            (p90["result_clean"] == "R") &
            (p90["organism"] == organism)
        ).any()
    )
    prior_R_1y = int(
        (
            (p1y["antibiotic_lower"] == antibiotic_lower) &
            (p1y["result_clean"] == "R") &
            (p1y["organism"] == organism)
        ).any()
    )

    # Prior class R — organism-stratified (matches the convention used by
    # prior_R_90d / prior_R_1y above).  A cross-organism class-level R has
    # weak predictive value for the CURRENT organism's susceptibility, so the
    # flag fires only when the prior R is on the SAME organism.
    target_class = abx_to_class.get(antibiotic_lower)
    if target_class:
        p1y_class = p1y.copy()
        p1y_class["hist_class"] = p1y_class["antibiotic_lower"].map(abx_to_class)
        prior_class_R_1y = int(
            (
                (p1y_class["hist_class"] == target_class) &
                (p1y_class["result_clean"] == "R") &
                (p1y_class["organism"] == organism)
            ).any()
        )
    else:
        prior_class_R_1y = 0

    # MDR flag
    p1y_mdr = p1y.copy()
    p1y_mdr["drug_class"] = p1y_mdr["antibiotic_lower"].map(abx_to_class)
    per_samp = (
        p1y_mdr[p1y_mdr["result_clean"] == "R"]
        .groupby("samp_seq")["drug_class"]
        .nunique()
    )
    prior_MDR_flag_1y = int((per_samp >= mdr_min).any()) if len(per_samp) else 0

    # V2: prior_discordant_flag_1y — requires live DB with unreleased rows

    # Days since last culture
    prev_dates = prior["episode_date"].unique()
    prev_dates = sorted(prev_dates)
    if prev_dates:
        days_since = (episode_date - pd.Timestamp(prev_dates[-1])).days
    else:
        days_since = np.nan

    # Organism frequency
    freq = int(
        df_long[df_long["released"]]["organism"].eq(organism).sum()
    )

    # Change #11: resistance burden score
    prior_resistance_burden_1y = int(
        p1y[p1y["result_clean"] == "R"]["antibiotic_lower"].nunique()
    )

    # Change #12: exponential-decay prior resistance (same antibiotic, 1y)
    _half_life = cfg.get("features", {}).get("decay_halflife_days", 30)
    _lam = np.log(2) / float(_half_life)
    _p1y_same_R = p1y[
        (p1y["antibiotic_lower"] == antibiotic_lower) &
        (p1y["result_clean"] == "R")
    ].copy()
    if _p1y_same_R.empty:
        prior_R_decay_1y = 0.0
    else:
        _p1y_same_R["decay_weight"] = np.exp(-_lam * _p1y_same_R["delta_days"].astype(float))
        prior_R_decay_1y = float(_p1y_same_R["decay_weight"].sum())

    return pd.Series({
        "prior_R_90d":                  prior_R_90d,
        "prior_R_1y":                   prior_R_1y,
        "prior_class_R_1y":             prior_class_R_1y,
        "prior_MDR_flag_1y":            prior_MDR_flag_1y,
        # V2: prior_discordant_flag_1y — requires live DB with unreleased rows
        "prior_resistance_burden_1y":   prior_resistance_burden_1y,
        "prior_R_decay_1y":             prior_R_decay_1y,
        "days_since_last_culture":      days_since,
        "organism_frequency":           freq,
        "age":                          np.nan,   # filled from caller
        "sex_binary":                   np.nan,   # filled from caller
        "antibiotic_lower":             antibiotic_lower,
        "organism":                     organism,
        "sample_type":                  sample_type,
        "hospital":                     hospital,
        "ward":                         None,
    })
