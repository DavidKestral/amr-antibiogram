"""
backend/recommendation.py
==========================
AWaRe-ranked antibiotic recommendation engine.

Pipeline (per patient + sample_type + organism request):
  1. For each antibiotic that has a trained model for this sample_type,
     run predict_with_shap() to get P(resistant).
  2. Compute P(susceptible) = 1 - P(resistant).
  3. Look up per-antibiotic threshold override from config; else use default.
  4. Apply threshold with fallback descent (0.90 → 0.85 → ... → 0.70).
  5. Rank passing antibiotics by AWaRe rank (1 < 2 < 3), then by P(susceptible) desc.
  6. Return top-N recommendations with SHAP explanations.

TGA compliance:
  Every output includes the mandatory non-dismissable disclaimer.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.model_training import predict_with_shap, _model_key, load_model

logger = logging.getLogger(__name__)

# Always-visible TGA disclaimer (non-dismissable in UI)
TGA_DISCLAIMER = (
    "For professional use only. This tool does not replace clinical judgment. "
    "Results are predictive only and must be reviewed by a qualified clinician."
)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def recommend(
    feature_row: pd.Series,
    sample_type: str,
    organism: str,
    registry: Dict[str, dict],
    aware_df: pd.DataFrame,
    cfg: Dict,
    antibiotic_list: Optional[List[str]] = None,
    top_n_shap: int = 3,
    feature_row_map: Optional[Dict[str, pd.Series]] = None,
    organism_abx_counts: Optional[Dict[str, int]] = None,
    local_resistance_rates: Optional[Dict[str, float]] = None,
) -> dict:
    """
    Generate top-N antibiotic recommendations for a patient + sample + organism.

    Parameters
    ----------
    feature_row     : pd.Series — engineered feature vector for this (patient, episode)
    feature_row_map : optional dict mapping antibiotic name → per-antibiotic pd.Series.
                      When provided, each antibiotic is scored using its own feature row
                      (which has the correct prior_R_90d / prior_R_1y values for that
                      specific antibiotic).  Falls back to feature_row when absent.
    sample_type    : e.g. "Urine", "Blood"
    organism       : full organism name, e.g. "Escherichia coli"
    registry       : dict of model bundles keyed by "{sample_type}__{antibiotic}"
    aware_df       : AWaRe mapping DataFrame (columns: antibiotic, aware_category, aware_rank)
    cfg            : project config dict
    antibiotic_list: override list of antibiotics to score — if None, uses all models
                     available for this sample_type
    top_n_shap     : number of SHAP reason codes per recommendation

    Returns
    -------
    {
        "recommendations": [
            {
                "rank":                    int,
                "antibiotic":              str,
                "susceptible_probability": float,
                "aware_category":          str,    # "Access" / "Watch" / "Reserve"
                "aware_rank":              int,
                "shap_explanations":       list,
                "threshold_used":          float,
                "val_auc":                 float,
            },
            ...
        ],
        "threshold_relaxed":   bool,   # True if < default threshold was used
        "final_threshold":     float,
        "warning":             str | None,
        "organism":            str,
        "sample_type":         str,
        "disclaimer":          str,    # TGA disclaimer — always present
    }
    """
    default_thresh = cfg["recommendation"]["default_threshold"]
    floor_thresh   = cfg["recommendation"]["floor_threshold"]
    step           = cfg["recommendation"]["threshold_step"]
    top_n          = cfg["recommendation"]["top_n"]
    overrides      = cfg["recommendation"].get("per_antibiotic_overrides", {})
    high_r_threshold = float(
        cfg.get("workflow", {}).get("antibiogram_high_resistance_threshold", 20)
    )

    # Normalise AWaRe lookup to lowercase
    aware_lookup = _build_aware_lookup(aware_df)

    # 1. Gather all models for this sample_type
    st_key_prefix = _model_key(sample_type, "").rstrip("_")
    candidate_keys = {
        k: v for k, v in registry.items()
        if v["sample_type"].strip().lower() == sample_type.strip().lower()
        and (antibiotic_list is None or v["antibiotic"] in antibiotic_list)
    }

    # 1b. Drop antibiotics with insufficient organism-specific training data.
    #     Prevents spurious recommendations from models trained only on other
    #     organisms (e.g. Flucloxacillin for PRMI+Urine where n=0).
    min_n = cfg.get("recommendation", {}).get("min_organism_antibiotic_results", 0)
    if min_n > 0 and organism_abx_counts is not None:
        before = set(v["antibiotic"] for v in candidate_keys.values())
        candidate_keys = {
            k: v for k, v in candidate_keys.items()
            if organism_abx_counts.get(v["antibiotic"].strip().lower(), 0) >= min_n
        }
        dropped = before - {v["antibiotic"] for v in candidate_keys.values()}
        if dropped:
            logger.info(
                f"  Excluded {len(dropped)} antibiotic(s) with <{min_n} organism "
                f"results for {organism}: {sorted(dropped)}"
            )

    if not candidate_keys:
        logger.warning(f"No models found for sample_type='{sample_type}'")
        return _empty_result(sample_type, organism, warning="No models available for this sample type.")

    # 1c. Drop models whose validation AUC is below the quality floor.
    #     A model with AUC < 0.70 is worse-than-random and must never produce
    #     clinical recommendations.
    min_auc = float(cfg.get("recommendation", {}).get("min_model_auc", 0.70))
    suppressed_models: List[dict] = []
    if min_auc > 0:
        good_keys = {}
        for k, v in candidate_keys.items():
            model_auc = float(v.get("val_auc", 1.0))
            if model_auc < min_auc:
                suppressed_models.append({
                    "antibiotic": v["antibiotic"],
                    "val_auc": model_auc,
                    "reason": "model_auc_below_threshold",
                })
                logger.warning(
                    f"  Suppressed model {k}: val_auc={model_auc:.3f} < min_model_auc={min_auc:.2f}",
                    extra={"event": "amr.model.suppressed", "key": k,
                           "val_auc": model_auc, "min_auc": min_auc},
                )
            else:
                good_keys[k] = v
        candidate_keys = good_keys

    if not candidate_keys:
        logger.warning(f"No models found for sample_type='{sample_type}'")
        return _empty_result(sample_type, organism, warning="No models available for this sample type.")

    # 2. Run predictions for all candidate antibiotics
    scored: List[dict] = []
    for key, bundle in candidate_keys.items():
        abx = bundle["antibiotic"]
        # Use per-antibiotic feature row (encodes correct prior resistance lookback)
        # when the caller provides a feature_row_map; otherwise fall back to the
        # single shared feature_row (backward-compatible).
        _feat = (
            feature_row_map.get(abx, feature_row)
            if feature_row_map is not None
            else feature_row
        )
        try:
            pred = predict_with_shap(bundle, _feat, top_n_shap=top_n_shap)
        except Exception as exc:
            logger.warning(f"  Prediction failed for {key}: {exc}")
            continue

        abx_lower  = abx.strip().lower()
        aware_cat  = aware_lookup.get(abx_lower, {}).get("aware_category", "Not classified")
        aware_rank = aware_lookup.get(abx_lower, {}).get("aware_rank", 99)

        # Per-antibiotic threshold override.
        # threshold_required is the HARD MINIMUM for this antibiotic — the fallback
        # descent can never go below it.  For reserve/carbapenem antibiotics the
        # override (e.g. 0.95) acts as a permanent elevated floor.  For all other
        # antibiotics the floor is floor_thresh (0.70) so the fallback descent is
        # actually effective (without this, the descent is neutered because
        # max(threshold, default_thresh) always equals default_thresh).
        threshold_required = overrides.get(abx, floor_thresh)

        # Local resistance rate for this organism + antibiotic (from antibiogram data).
        # None when the caller did not supply local_resistance_rates.
        local_r_rate = (
            local_resistance_rates.get(abx_lower)
            if local_resistance_rates is not None
            else None
        )
        local_r_high = (
            local_r_rate is not None and local_r_rate >= high_r_threshold
        )

        scored.append({
            "antibiotic":                  abx,
            "susceptible_probability":     pred["susceptible_probability"],
            "resistant_probability":       pred["probability"],
            "aware_category":              aware_cat,
            "aware_rank":                  int(aware_rank),
            "shap_explanations":           pred["shap_explanations"],
            "threshold_required":          float(threshold_required),
            "val_auc":                     pred["val_auc"],
            "n_train":                     int(bundle.get("n_train", 0)),
            "sparse_encoding_warning":     pred.get("sparse_encoding_warning", False),
            "sparse_reason":               pred.get("sparse_reason"),
            "local_resistance_rate":       local_r_rate,
            "local_resistance_high_warning": local_r_high,
        })

    if not scored:
        return _empty_result(sample_type, organism, warning="All predictions failed.")

    # 2b. Hard-exclude antibiotics where this patient has prior documented
    #     resistance within the past year.  Only applied when per-antibiotic
    #     feature rows are available (i.e. a specific patient was identified).
    prior_resistant_excluded: List[str] = []
    if feature_row_map is not None:
        non_prior_resistant: List[dict] = []
        for s in scored:
            abx = s["antibiotic"]
            feat_for_abx = feature_row_map.get(abx, feature_row)
            has_prior_R = bool(int(float(feat_for_abx.get("prior_R_1y", 0) or 0)))
            if has_prior_R:
                prior_resistant_excluded.append(abx)
                logger.info(
                    f"  Excluding {abx}: patient has documented prior resistance (1y)"
                )
            else:
                non_prior_resistant.append(s)
        scored = non_prior_resistant

    # 2c. Hard-suppress antibiotics where the organism encoder cannot characterise
    #     this organism for the given antibiotic model.  Two cases are caught by
    #     sparse_encoding_warning:
    #       • organism bucketed to 'OTHER' (too rare in training — dominated by
    #         whatever rare organisms happened to be grouped together)
    #       • organism completely absent from training (global-mean fallback)
    #     In both cases the model's resistance-rate estimate for this organism is
    #     unreliable, so including it in recommendations would be misleading.
    #     Treatment is identical to the AUC floor: move to a labelled list and
    #     exclude from the threshold/ranking pipeline.
    sparse_suppressed: List[dict] = []
    non_sparse: List[dict] = []
    for s in scored:
        if s.get("sparse_encoding_warning"):
            sparse_suppressed.append({
                "antibiotic": s["antibiotic"],
                "reason":     s.get("sparse_reason") or "Organism not characterised by training data",
            })
            logger.info(
                f"  Sparse-suppressed {s['antibiotic']}: {s.get('sparse_reason')}"
            )
        else:
            non_sparse.append(s)
    scored = non_sparse

    # 3. Apply threshold with fallback descent
    recommendations, final_thresh, relaxed = _apply_threshold_with_fallback(
        scored, default_thresh, floor_thresh, step, top_n
    )

    # 4. Sort: AWaRe rank ASC, then susceptible probability DESC
    recommendations.sort(key=lambda x: (x["aware_rank"], -x["susceptible_probability"]))
    recommendations = recommendations[:top_n]

    # 5. Add ordinal rank
    for i, rec in enumerate(recommendations, 1):
        rec["rank"] = i
        rec["threshold_used"] = final_thresh

    # 6. Build warning if threshold was relaxed or zero passed
    warning = None
    if len(recommendations) == 0:
        warning = "No suitable candidates. Manual review required."
    elif relaxed:
        warning = (
            f"Fewer than {top_n} antibiotics met the standard threshold. "
            f"Threshold relaxed to {final_thresh:.0%}. Clinical judgment required."
        )

    return {
        "recommendations":          recommendations,
        "threshold_relaxed":        relaxed,
        "final_threshold":          final_thresh,
        "warning":                  warning,
        "organism":                 organism,
        "sample_type":              sample_type,
        "disclaimer":               TGA_DISCLAIMER,
        "prior_resistant_excluded": prior_resistant_excluded,
        "suppressed_models":        suppressed_models,
        "sparse_suppressed":        sparse_suppressed,
    }


# ---------------------------------------------------------------------------
# Epidemiology summary (Component 5)
# ---------------------------------------------------------------------------

def epidemiology_summary(
    df_long: pd.DataFrame,
    sample_type: str,
    organism: str,
    hospital: Optional[str],
    aware_df: pd.DataFrame,
    lookback_days: int = 365,
    ward: Optional[str] = None,
) -> pd.DataFrame:
    """
    Local resistance rates for the selected organism + sample type
    for the past `lookback_days` days.

    Returns a DataFrame with columns:
      antibiotic, n_tested, n_resistant, pct_resistant,
      pct_resistant_prior_year, trend_direction,
      mdr_rate, aware_category, aware_rank
    """
    aware_lookup = _build_aware_lookup(aware_df)

    # Current period
    max_date = df_long["episode_date"].max()
    cutoff   = max_date - pd.Timedelta(days=lookback_days)
    cutoff_2 = max_date - pd.Timedelta(days=lookback_days * 2)

    base = df_long[
        (df_long["released"]) &
        (df_long["sample_type"].str.lower() == sample_type.strip().lower()) &
        (df_long["organism"].str.lower() == organism.strip().lower())
    ]
    if hospital:
        base = base[base["hospital"].str.strip() == hospital.strip()]
    if (
        ward
        and "ward" in base.columns
        and ward.strip().lower() not in {"all", "all wards"}
    ):
        base = base[base["ward"].str.strip().str.lower() == ward.strip().lower()]

    current = base[base["episode_date"] >= cutoff]
    prev    = base[(base["episode_date"] >= cutoff_2) & (base["episode_date"] < cutoff)]

    def _agg(df: pd.DataFrame, suffix: str) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame(
                {
                    "antibiotic": pd.Series(dtype="object"),
                    f"n_tested_{suffix}": pd.Series(dtype="int64"),
                    f"n_resistant_{suffix}": pd.Series(dtype="int64"),
                    f"pct_resistant_{suffix}": pd.Series(dtype="float64"),
                }
            )

        agg = (
            df.groupby("antibiotic")["result_clean"]
            .agg(
                **{
                    f"n_tested_{suffix}":    "count",
                    f"n_resistant_{suffix}": lambda x: (x == "R").sum(),
                }
            )
            .reset_index()
        )

        agg[f"n_tested_{suffix}"] = (
            pd.to_numeric(agg[f"n_tested_{suffix}"], errors="coerce")
            .fillna(0)
            .astype(int)
        )
        agg[f"n_resistant_{suffix}"] = (
            pd.to_numeric(agg[f"n_resistant_{suffix}"], errors="coerce")
            .fillna(0)
            .astype(int)
        )
        agg[f"pct_resistant_{suffix}"] = (
            agg[f"n_resistant_{suffix}"] / agg[f"n_tested_{suffix}"]
        ).fillna(np.nan)
        return agg

    curr_agg = _agg(current, "curr")
    prev_agg = _agg(prev,    "prev")

    summary = curr_agg.merge(prev_agg[
        ["antibiotic", "pct_resistant_prev"]
    ], on="antibiotic", how="left")

    # Trend direction
    def _trend(row):
        if pd.isna(row.get("pct_resistant_prev")):
            return "→"
        delta = row["pct_resistant_curr"] - row["pct_resistant_prev"]
        if delta > 0.02:
            return "↑"
        elif delta < -0.02:
            return "↓"
        return "→"

    summary["trend_direction"] = summary.apply(_trend, axis=1)
    summary = summary.rename(columns={
        "n_tested_curr":    "n_tested",
        "n_resistant_curr": "n_resistant",
        "pct_resistant_curr": "pct_resistant",
    })

    # MDR rate per organism (current period)
    mdr_rate = _compute_mdr_rate(current)

    summary["mdr_rate"]       = mdr_rate
    summary["aware_category"] = summary["antibiotic"].str.lower().map(
        lambda x: aware_lookup.get(x, {}).get("aware_category", "Not classified")
    )
    summary["aware_rank"] = summary["antibiotic"].str.lower().map(
        lambda x: aware_lookup.get(x, {}).get("aware_rank", 99)
    )

    summary["pct_resistant"] = (
        pd.to_numeric(summary["pct_resistant"], errors="coerce")
        .mul(100)
        .round(1)
    )

    return summary.sort_values("aware_rank")


# ---------------------------------------------------------------------------
# De-escalation list (Component 6)
# ---------------------------------------------------------------------------

def deescalation_opportunities(
    current_inpatients: pd.DataFrame,
    feature_df: pd.DataFrame,
    registry: Dict[str, dict],
    aware_df: pd.DataFrame,
    cfg: Dict,
    susceptibility_threshold: float = 0.90,
) -> pd.DataFrame:
    """
    Identify inpatients on Watch/Reserve antibiotics where an Access
    alternative is predicted susceptible with ≥ threshold probability.

    Parameters
    ----------
    current_inpatients : DataFrame with columns:
        patient_id, ward, current_antibiotic (Watch/Reserve), days_on_abx,
        sample_type, organism
    feature_df : precomputed feature matrix for eligible patients
    registry   : loaded model registry

    Returns DataFrame with de-escalation opportunities.
    """
    aware_lookup = _build_aware_lookup(aware_df)

    results = []
    for _, pt in current_inpatients.iterrows():
        pid  = pt["patient_id"]
        st   = pt.get("sample_type", "Urine")
        org  = pt.get("organism",    "Unknown")
        curr_abx = pt.get("current_antibiotic", "")
        curr_aware_rank = aware_lookup.get(curr_abx.strip().lower(), {}).get("aware_rank", 99)

        # Only flag patients on Watch (2) or Reserve (3) antibiotics
        if curr_aware_rank not in (2, 3):
            continue

        # Get feature row for this patient
        pt_feats = feature_df[feature_df["patient_id"] == pid]
        if pt_feats.empty:
            continue
        feat_row = pt_feats.iloc[0]

        # Score all Access antibiotics for this sample_type
        for key, bundle in registry.items():
            if bundle["sample_type"].strip().lower() != st.strip().lower():
                continue
            alt_abx = bundle["antibiotic"]
            alt_aware = aware_lookup.get(alt_abx.strip().lower(), {}).get("aware_rank", 99)
            if alt_aware != 1:  # Only suggest Access alternatives
                continue

            try:
                pred = predict_with_shap(bundle, feat_row, top_n_shap=1)
            except Exception:
                continue

            susc_prob = pred["susceptible_probability"]
            if susc_prob >= susceptibility_threshold:
                results.append({
                    "patient_id":             pid,
                    "ward":                   pt.get("ward", ""),
                    "current_antibiotic":     curr_abx,
                    "current_aware_category": aware_lookup.get(
                        curr_abx.strip().lower(), {}
                    ).get("aware_category", "Unknown"),
                    "suggested_alternative":  alt_abx,
                    "predicted_susceptibility_pct": round(susc_prob * 100, 1),
                    "days_on_current_abx":    pt.get("days_on_abx", None),
                    "organism":               org,
                })

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _apply_threshold_with_fallback(
    scored: List[dict],
    default_thresh: float,
    floor_thresh: float,
    step: float,
    top_n: int,
) -> Tuple[List[dict], float, bool]:
    """
    Apply threshold with descending fallback to get ≥ top_n recommendations.
    Returns (filtered_list, final_threshold, threshold_was_relaxed).
    """
    threshold = default_thresh
    relaxed   = False

    while True:
        passing = [
            s for s in scored
            if s["susceptible_probability"] >= max(threshold, s["threshold_required"])
        ]
        if len(passing) >= top_n or threshold <= floor_thresh:
            break
        threshold = round(threshold - step, 2)
        relaxed   = True

    return passing, threshold, relaxed


def _build_aware_lookup(aware_df: pd.DataFrame) -> Dict[str, dict]:
    """Build lowercase antibiotic → {aware_category, aware_rank} dict."""
    aware_df = aware_df.copy()
    aware_df["antibiotic"] = aware_df["antibiotic"].str.strip().str.lower()
    return {
        row["antibiotic"]: {
            "aware_category": row["aware_category"],
            "aware_rank":     int(row["aware_rank"]),
        }
        for _, row in aware_df.iterrows()
    }


def _compute_mdr_rate(df: pd.DataFrame, mdr_min_classes: int = 3) -> float:
    """
    Fraction of episodes (by samp_seq) that are MDR:
    resistant to ≥ mdr_min_classes distinct drug classes.
    Returned as 0–100 float.
    """
    try:
        dc_map_path = "data/drug_class_mapping.csv"
        dc_map = pd.read_csv(dc_map_path)
        dc_map["antibiotic_lower"] = dc_map["antibiotic"].str.strip().str.lower()
        abx_to_class = dict(zip(dc_map["antibiotic_lower"], dc_map["drug_class"]))
    except Exception:
        return float("nan")

    r_results = df[df["result_clean"] == "R"].copy()
    if r_results.empty:
        return 0.0

    r_results["drug_class"] = r_results["antibiotic_lower"].map(abx_to_class)
    per_samp = (
        r_results.dropna(subset=["drug_class"])
        .groupby("samp_seq")["drug_class"]
        .nunique()
    )
    total = df["samp_seq"].nunique()
    mdr   = (per_samp >= mdr_min_classes).sum()
    return round(100.0 * mdr / total, 1) if total else 0.0


def _empty_result(sample_type: str, organism: str, warning: str = "") -> dict:
    return {
        "recommendations":          [],
        "threshold_relaxed":        False,
        "final_threshold":          None,
        "warning":                  warning or "No recommendations could be generated.",
        "organism":                 organism,
        "sample_type":              sample_type,
        "disclaimer":               TGA_DISCLAIMER,
        "prior_resistant_excluded": [],
        "suppressed_models":        [],
        "sparse_suppressed":        [],
    }
