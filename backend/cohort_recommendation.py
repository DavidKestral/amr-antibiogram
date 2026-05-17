"""
Layered statistics engine for Personalised Antibiotic Guidance (tab_personal).

Replaces the per-(sample_type, antibiotic) ML model with a two-layer
non-ML pipeline:

  Layer 1 — Patient-history rule:
    Surfaces the patient's prior documented resistance per antibiotic.
    For each antibiotic where prior_R_1y == 1, the antibiotic is hard-
    excluded from the recommendation list ("excluded_prior_R").

  Layer 2 — Stratified cohort antibiogram ("patients like this"):
    Filters df_long by {sample_type, organism, age band, sex, ward,
    hospital} and computes %S per antibiotic on released results only.
    When the strict cell has n_tested < min_cell_n, hierarchical fallback
    fires (drop ward -> drop age -> drop sex -> drop hospital). The base
    level is {organism, sample_type}; if n_tested is still below the
    after-broaden floor at that level, the antibiotic is suppressed.

The public entry point ``recommend_personalised`` returns a dict shaped
like the legacy ML rec_data so the UI layer stays compact.

NO ML, NO SHAP, NO calibration. Output is fully traceable to raw counts.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import logging
import pandas as pd

from backend.feature_engineering import (
    _strictly_prior_mask,
    compute_patient_features_for_prediction,
)
from backend.logging_utils import normalise_hospital_id

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Age bands (copied from dashboard._GEN_AGE_BANDS to keep this module
# decoupled from the Streamlit script).
# ---------------------------------------------------------------------------
AGE_BANDS: "Dict[str, Tuple[int, int]]" = {
    "0–17 (Paediatric)":   (0, 17),
    "18–39 (Young adult)": (18, 39),
    "40–64 (Adult)":       (40, 64),
    "65–79 (Older adult)": (65, 79),
    "80+ (Elderly)":       (80, 200),
}


def _age_to_band(age: Optional[float]) -> Optional[Tuple[str, Tuple[int, int]]]:
    """Map a numeric age to (label, (lo, hi)) or None if age is missing."""
    if age is None or pd.isna(age):
        return None
    try:
        a = int(round(float(age)))
    except (TypeError, ValueError):
        return None
    for label, (lo, hi) in AGE_BANDS.items():
        if lo <= a <= hi:
            return label, (lo, hi)
    return None


def _classify_status(pct_susceptible: float, *, recommend_pct: float, caution_pct: float) -> str:
    """Map %S to a status pill."""
    if pct_susceptible >= recommend_pct:
        return "recommended"
    if pct_susceptible >= caution_pct:
        return "caution"
    return "avoid"


# ---------------------------------------------------------------------------
# Drug class mapping
# ---------------------------------------------------------------------------

def _load_drug_class_mapping(cfg: dict) -> Dict[str, str]:
    """Build lowercase antibiotic -> drug_class lookup from drug_class_mapping.csv."""
    path = cfg.get("data", {}).get("drug_class_mapping", "data/drug_class_mapping.csv")
    dc_map = pd.read_csv(path)
    dc_map["antibiotic_lower"] = dc_map["antibiotic"].str.strip().str.lower()
    return dict(zip(dc_map["antibiotic_lower"], dc_map["drug_class"]))


# ---------------------------------------------------------------------------
# Tiered prior-resistance classification (Phase 1)
# ---------------------------------------------------------------------------

def _classify_prior_resistance_tier(
    abx_lower: str,
    last_R_date: Optional[pd.Timestamp],
    episode_date: pd.Timestamp,
    tier_cfg: dict,
    very_recent_days: int,
    abx_to_class: Dict[str, str],
) -> Tuple[str, Optional[int], str]:
    """
    Classify prior-resistance tier for a single antibiotic.

    Returns
    -------
    (tier, days_since_R, rationale_text)
      tier ∈ {"hard_exclude", "caution", "no_flag"}
      days_since_R : int or None
      rationale_text : human-readable explanation
    """
    if last_R_date is None:
        return "no_flag", None, ""
    days = (episode_date - pd.Timestamp(last_R_date)).days
    if days < 0:
        return "no_flag", None, ""
    drug_class = abx_to_class.get(abx_lower, "default")
    cfg_entry = tier_cfg.get(drug_class, tier_cfg.get("default", {
        "hard_exclude_days": 365, "caution_days": 365,
    }))
    hard_days = int(cfg_entry.get("hard_exclude_days", 365))
    caution_days_limit = int(cfg_entry.get("caution_days", 365))
    if days <= hard_days:
        very_recent = days <= very_recent_days
        tag = " (very recent)" if very_recent else ""
        return "hard_exclude", days, f"Prior R {days}d ago{tag}"
    if days <= caution_days_limit:
        return "caution", days, f"Historical R recorded {days}d ago"
    return "no_flag", days, ""


# ---------------------------------------------------------------------------
# AWaRe lookup
# ---------------------------------------------------------------------------

def _load_aware_lookup(aware_mapping_path: str) -> Dict[str, dict]:
    """Build lowercase antibiotic -> {aware_category, aware_rank} dict."""
    df = pd.read_csv(aware_mapping_path)
    df["antibiotic"] = df["antibiotic"].astype(str).str.strip().str.lower()
    out: Dict[str, dict] = {}
    for _, r in df.iterrows():
        out[r["antibiotic"]] = {
            "aware_category": str(r["aware_category"]),
            "aware_rank":     int(r["aware_rank"]),
        }
    return out


# ---------------------------------------------------------------------------
# Layer 2 — cohort filtering with hierarchical fallback
# ---------------------------------------------------------------------------

def _build_strict_mask(
    df_long: pd.DataFrame,
    *,
    organism: str,
    sample_type: str,
    age_band: Optional[Tuple[int, int]],
    sex_code: Optional[str],
    ward: Optional[str],
    hospital: Optional[str],
) -> pd.Series:
    """Strictest mask using all available stratification dimensions."""
    m = (
        df_long["released"]
        & (df_long["sample_type"].astype(str).str.lower() == sample_type.strip().lower())
        & (df_long["organism"].astype(str).str.strip() == organism.strip())
    )
    if age_band is not None and "age" in df_long.columns:
        lo, hi = age_band
        m = m & df_long["age"].between(lo, hi)
    if sex_code and "sex" in df_long.columns:
        m = m & (df_long["sex"].astype(str).str.upper() == sex_code.upper())
    if ward and "ward" in df_long.columns:
        # ward already normalised at data source (see Task 2 — MockDataProvider.__init__).
        # Filter value still `.strip().upper()`-ed as defence-in-depth in case a future
        # caller bypasses recommend_personalised's normalisation block.
        m = m & (df_long["ward"] == ward.strip().upper())
    if hospital and "hospital" in df_long.columns:
        # hospital already normalised at data source (see Task 2 — MockDataProvider.__init__).
        m = m & (df_long["hospital"] == hospital.strip().upper())
    return m


# Order of dimensions to drop for hierarchical fallback.
# Each entry is (dimension_label, kwargs_to_override).
_FALLBACK_LADDER: List[Tuple[str, Dict[str, None]]] = [
    ("organism+sample+sex+age+hospital",  {"ward": None}),
    ("organism+sample+sex+hospital",      {"ward": None, "age_band": None}),
    ("organism+sample+hospital",          {"ward": None, "age_band": None, "sex_code": None}),
    ("organism+sample",                   {"ward": None, "age_band": None, "sex_code": None, "hospital": None}),
]


def _compute_antibiotic_cell(
    *,
    df_long: pd.DataFrame,
    antibiotic: str,
    organism: str,
    sample_type: str,
    age_band: Optional[Tuple[int, int]],
    age_band_label: Optional[str],
    sex_code: Optional[str],
    ward: Optional[str],
    hospital: Optional[str],
    min_cell_n: int,
) -> Optional[dict]:
    """
    Compute a single antibiotic's cohort %S with hierarchical fallback.
    Organism and sample_type are locked at every level — only ward, age,
    sex, hospital are dropped. Returns ``None`` if no level (strict
    through {organism, sample_type}) reaches min_cell_n.
    """
    abx_lower = antibiotic.strip().lower()
    abx_mask = df_long["antibiotic_lower"] == abx_lower

    levels: List[Tuple[str, dict]] = [(
        "organism+sample+sex+age+ward+hospital",
        dict(age_band=age_band, sex_code=sex_code, ward=ward, hospital=hospital),
    )]
    for label, override in _FALLBACK_LADDER:
        kwargs = dict(age_band=age_band, sex_code=sex_code, ward=ward, hospital=hospital)
        kwargs.update(override)
        levels.append((label, kwargs))

    broadened = False
    chosen_level: Optional[Tuple[str, dict]] = None
    n_tested = 0
    n_susceptible = 0
    n_resistant = 0

    for idx, (level_label, kwargs) in enumerate(levels):
        cell_mask = _build_strict_mask(
            df_long,
            organism=organism,
            sample_type=sample_type,
            **kwargs,
        ) & abx_mask
        cell = df_long[cell_mask]
        n_tested = int(len(cell))
        if n_tested >= min_cell_n:
            n_susceptible = int((cell["result_clean"] == "S").sum())
            n_resistant   = int((cell["result_clean"] == "R").sum())
            chosen_level = (level_label, kwargs)
            broadened = idx > 0
            break

    if chosen_level is None:
        # No fallback level — strict through {organism, sample_type} — reached
        # min_cell_n while keeping organism locked.  Suppress this antibiotic.
        return None

    pct_susceptible = (100.0 * n_susceptible / n_tested) if n_tested > 0 else 0.0
    pct_resistant   = (100.0 * n_resistant   / n_tested) if n_tested > 0 else 0.0

    level_label, kwargs = chosen_level
    strata_used = {
        "organism":    organism,
        "sample_type": sample_type,
        "age_band":    age_band_label if kwargs.get("age_band") is not None else None,
        "sex":         kwargs.get("sex_code"),
        "ward":        kwargs.get("ward"),
        "hospital":    kwargs.get("hospital"),
        "level_label": level_label,
    }

    return {
        "n_tested":              n_tested,
        "n_susceptible":         n_susceptible,
        "n_resistant":           n_resistant,
        "pct_susceptible":       pct_susceptible,
        "pct_resistant":         pct_resistant,
        "strata_used":           strata_used,
        "broadened_from_strict": broadened,
    }


# ---------------------------------------------------------------------------
# Layer 1 — patient-history flagging
# ---------------------------------------------------------------------------

def _patient_history_flags(
    *,
    df_long: pd.DataFrame,
    cfg: dict,
    patient_id: Optional[str],
    current_episode_id: Optional[str],
    episode_date: pd.Timestamp,
    sample_type: str,
    organism: str,
    hospital: str,
    antibiotics: List[str],
) -> Tuple[Dict[str, dict], dict]:
    """
    Compute per-antibiotic history flags using compute_patient_features_for_prediction.

    Returns
    -------
    (per_abx_flags, summary)
      per_abx_flags : {antibiotic_lower: {prior_R_90d, prior_R_1y, prior_class_R_1y,
                                          prior_MDR_flag_1y, prior_resistance_burden_1y,
                                          last_R_date}}
      summary       : {n_prior_episodes, prior_MDR_flag_1y,
                       prior_resistance_burden_1y, antibiotics_with_prior_R: [...]}
    """
    if not patient_id:
        return {}, {
            "n_prior_episodes": 0,
            "prior_MDR_flag_1y": 0,
            "prior_resistance_burden_1y": 0,
            "antibiotics_with_prior_R_1y": [],
            "antibiotics_with_prior_R_90d": [],
            "antibiotics_with_prior_class_R_1y": [],
        }

    # n_prior_episodes — distinct episodes before this date.
    # When current_episode_id is provided, use the episode-identity-aware mask
    # so same-day sibling episodes are correctly counted (and the current
    # episode's own rows are excluded).  Falls back to legacy date-only
    # `<` boundary only when episode_id is absent.
    if current_episode_id is not None and "episode_id" in df_long.columns:
        prior = df_long[
            _strictly_prior_mask(
                df_long,
                patient_id=str(patient_id),
                current_episode_id=current_episode_id,
                current_episode_date=episode_date,
            )
        ]
    else:
        prior = df_long[
            (df_long["patient_id"] == str(patient_id))
            & (df_long["episode_date"] < episode_date)
            & df_long["released"]
        ]
    n_prior_episodes = int(prior["episode_id"].nunique()) if not prior.empty else 0

    # --------------------------------------------------
    # Compute last_R_date per antibiotic (organism-specific) for tiered lookback.
    # This mirrors the organism filter used by compute_patient_features_for_prediction
    # (prior_R_1y is organism-stratified — see feature_engineering.py Option A).
    # --------------------------------------------------
    _prior_R_organism = prior[
        (prior["result_clean"] == "R")
        & (prior["organism"].astype(str).str.strip() == organism.strip())
    ] if not prior.empty else prior
    _last_R_dates: Dict[str, pd.Timestamp] = {}
    if not _prior_R_organism.empty and "antibiotic_lower" in _prior_R_organism.columns:
        _last_R_by_abx = _prior_R_organism.groupby("antibiotic_lower")["episode_date"].max()
        _last_R_dates = _last_R_by_abx.to_dict()

    per_abx: Dict[str, dict] = {}
    abx_R_1y: List[str] = []
    abx_R_90d: List[str] = []
    abx_class_R_1y: List[str] = []
    mdr_flag = 0
    burden = 0

    for abx in antibiotics:
        abx_lower = abx.strip().lower()
        try:
            feats = compute_patient_features_for_prediction(
                patient_id=str(patient_id),
                episode_date=episode_date,
                sample_type=sample_type,
                organism=organism,
                antibiotic_lower=abx_lower,
                df_long=df_long,
                cfg=cfg,
                hospital=hospital,
                current_episode_id=current_episode_id,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("compute_patient_features failed for %s: %s", abx_lower, exc)
            continue

        flag = {
            "prior_R_90d":               int(feats.get("prior_R_90d", 0) or 0),
            "prior_R_1y":                int(feats.get("prior_R_1y", 0) or 0),
            "prior_class_R_1y":          int(feats.get("prior_class_R_1y", 0) or 0),
            "prior_MDR_flag_1y":         int(feats.get("prior_MDR_flag_1y", 0) or 0),
            "prior_resistance_burden_1y": int(feats.get("prior_resistance_burden_1y", 0) or 0),
            "last_R_date":               _last_R_dates.get(abx_lower),
        }
        per_abx[abx_lower] = flag

        if flag["prior_R_1y"]:
            abx_R_1y.append(abx)
        if flag["prior_R_90d"]:
            abx_R_90d.append(abx)
        if flag["prior_class_R_1y"]:
            abx_class_R_1y.append(abx)
        mdr_flag = max(mdr_flag, flag["prior_MDR_flag_1y"])
        burden = max(burden, flag["prior_resistance_burden_1y"])

    summary = {
        "n_prior_episodes":                  n_prior_episodes,
        "prior_MDR_flag_1y":                 mdr_flag,
        "prior_resistance_burden_1y":        burden,
        "antibiotics_with_prior_R_1y":       sorted(set(abx_R_1y)),
        "antibiotics_with_prior_R_90d":      sorted(set(abx_R_90d)),
        "antibiotics_with_prior_class_R_1y": sorted(set(abx_class_R_1y)),
    }
    return per_abx, summary


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def recommend_personalised(
    *,
    df_long: pd.DataFrame,
    cfg: dict,
    organism: str,
    sample_type: str,
    hospital: Optional[str],
    ward: Optional[str],
    patient_id: Optional[str],
    episode_date: pd.Timestamp,
    age: Optional[float] = None,
    sex: Optional[str] = None,
    current_episode_id: Optional[str] = None,
) -> dict:
    """
    Two-layer non-ML recommendation engine.

    Parameters
    ----------
    df_long : the canonical long-form data (provider._df_long).
    cfg     : the loaded YAML config (provider._cfg).
    organism, sample_type : required strata (must match df_long values).
    hospital, ward        : None disables that dimension ("All" sentinel).
    patient_id, episode_date : for Layer 1 history rule.
    age, sex                 : for Layer 2 stratification.

    Returns a dict with keys: recommendations, prior_resistant_excluded,
    patient_history_summary, cohort_total_n, stratification_used, warning.
    """
    rec_cfg = (cfg or {}).get("recommendation", {})
    min_cell_n      = int(rec_cfg.get("cohort_min_cell_n", 30))
    recommend_pct   = float(rec_cfg.get("cohort_recommend_pct", 80.0))
    caution_pct     = float(rec_cfg.get("cohort_caution_pct", 50.0))
    lookback_months = int(rec_cfg.get("cohort_lookback_months", 24))
    aware_mapping_path = cfg["data"]["aware_mapping"]

    # Normalisation
    organism    = (organism or "").strip()
    sample_type = (sample_type or "").strip()
    ward        = ward.strip() if (ward and ward.strip()) else None
    hospital    = normalise_hospital_id(hospital) if hospital else None
    sex_code    = None
    if sex:
        s = str(sex).strip().upper()
        if s.startswith("M"):
            sex_code = "M"
        elif s.startswith("F"):
            sex_code = "F"
    age_band_info = _age_to_band(age)
    age_band_range = age_band_info[1] if age_band_info else None
    age_band_label = age_band_info[0] if age_band_info else None

    # Ward/hospital casing is normalised at the data source in
    # MockDataProvider.__init__ (CHANGE_REQUEST_general_guidance_released_and_casing.md
    # Task 2) — no df-column normalisation here.  The 591k-row copy that used
    # to live at this point is gone.
    # Filter VALUES still need uppercase matching since they come straight from
    # session state.  hospital is already uppercased by normalise_hospital_id()
    # above; ward must be uppercased explicitly.
    if ward is not None:
        ward = ward.strip().upper()

    if not organism or not sample_type:
        return {
            "recommendations":          [],
            "prior_resistant_excluded": [],
            "patient_history_summary":  {
                "n_prior_episodes": 0,
                "prior_MDR_flag_1y": 0,
                "prior_resistance_burden_1y": 0,
                "antibiotics_with_prior_R_1y": [],
                "antibiotics_with_prior_R_90d": [],
                "antibiotics_with_prior_class_R_1y": [],
            },
            "cohort_total_n":           0,
            "stratification_used":      "",
            "warning":                  "Organism and Sample Type are required.",
        }

    # --- Apply cohort lookback window FIRST (cohort %S only — NOT history flags) ---
    cohort_df = df_long
    lookback_start = None
    lookback_anchor = str(rec_cfg.get("cohort_lookback_anchor", "data")).strip().lower()
    if lookback_months and lookback_months > 0 and "episode_date" in df_long.columns:
        # Anchor choice:
        #   "data"  → max episode_date in df_long (for PoC / static CSV where
        #              today is months after the last record)
        #   "today" → current date (for production with live LIS feed)
        # Patient prior-history (L1) continues to anchor on episode_date
        # via compute_patient_features_for_prediction().
        if lookback_anchor == "today":
            anchor_date = pd.Timestamp.today().normalize()
        else:
            anchor_date = df_long["episode_date"].max()
        lookback_start = anchor_date - pd.DateOffset(months=lookback_months)
        cohort_df = df_long[df_long["episode_date"] >= lookback_start]

    # Antibiotic universe — only antibiotics present in the LOOKBACK-FILTERED
    # cohort for this organism+sample_type.  Antibiotics with zero data in the
    # window are never iterated.
    cohort_organism_base = cohort_df[
        cohort_df["released"]
        & (cohort_df["sample_type"].astype(str).str.lower() == sample_type.lower())
        & (cohort_df["organism"].astype(str).str.strip() == organism)
    ]
    if cohort_organism_base.empty:
        _window_phrase = (
            f" within the last {lookback_months} months"
            if lookback_months and lookback_months > 0
            else ""
        )
        return {
            "recommendations":          [],
            "prior_resistant_excluded": [],
            "patient_history_summary":  {
                "n_prior_episodes": 0,
                "prior_MDR_flag_1y": 0,
                "prior_resistance_burden_1y": 0,
                "antibiotics_with_prior_R_1y": [],
                "antibiotics_with_prior_R_90d": [],
                "antibiotics_with_prior_class_R_1y": [],
            },
            "cohort_total_n":           0,
            "stratification_used":      f"{organism}+{sample_type}",
            "warning":                  f"No released results for {organism} in {sample_type} samples{_window_phrase}.",
        }

    antibiotics = sorted(cohort_organism_base["antibiotic"].dropna().unique().tolist())

    aware_lookup = _load_aware_lookup(aware_mapping_path)

    # --- Layer 1: patient history flags (scans the FULL df_long — no lookback) ---
    per_abx_flags, history_summary = _patient_history_flags(
        df_long=df_long,
        cfg=cfg,
        patient_id=patient_id,
        current_episode_id=current_episode_id,
        episode_date=episode_date,
        sample_type=sample_type,
        organism=organism,
        hospital=hospital or "UNKNOWN",
        antibiotics=antibiotics,
    )

    # --- Layer 2: cohort %S per antibiotic ---
    recommendations: List[dict] = []
    prior_resistant_excluded: List[dict] = []
    insufficient_data: List[str] = []

    # Tiered lookback configuration (Phase 1)
    tier_cfg = rec_cfg.get("prior_resistance_tiers", {
        "default": {"hard_exclude_days": 365, "caution_days": 365},
    })
    very_recent_days = int(rec_cfg.get("prior_resistance_very_recent_days", 90))
    abx_to_class = _load_drug_class_mapping(cfg)

    for abx in antibiotics:
        abx_lower = abx.strip().lower()
        cell = _compute_antibiotic_cell(
            df_long=cohort_df,
            antibiotic=abx,
            organism=organism,
            sample_type=sample_type,
            age_band=age_band_range,
            age_band_label=age_band_label,
            sex_code=sex_code,
            ward=ward,
            hospital=hospital,
            min_cell_n=min_cell_n,
        )

        aware = aware_lookup.get(abx_lower, {
            "aware_category": "Not classified",
            "aware_rank":     99,
        })

        l1 = per_abx_flags.get(abx_lower, {})
        prior_R_90d = bool(l1.get("prior_R_90d"))
        prior_class_R_1y = bool(l1.get("prior_class_R_1y"))

        # --- Tiered prior-resistance classification (replaces binary prior_R_1y gate) ---
        last_R_date = l1.get("last_R_date")
        tier, days_since_R, rationale = _classify_prior_resistance_tier(
            abx_lower, last_R_date, episode_date,
            tier_cfg, very_recent_days, abx_to_class,
        )

        if cell is None:
            insufficient_data.append(abx)
            continue

        if tier == "hard_exclude":
            prior_resistant_excluded.append({
                "antibiotic":      abx,
                "aware_category":  aware["aware_category"],
                "aware_rank":      aware["aware_rank"],
                "n_tested":        cell["n_tested"],
                "pct_susceptible": cell["pct_susceptible"],
                "prior_R_90d":     prior_R_90d,
                "strata_used":     cell["strata_used"],
                "tier":            tier,
                "days_since_R":    days_since_R,
                "rationale":       rationale,
                "very_recent":     days_since_R is not None and days_since_R <= very_recent_days,
            })
            continue

        status = _classify_status(
            cell["pct_susceptible"],
            recommend_pct=recommend_pct,
            caution_pct=caution_pct,
        )

        recommendations.append({
            "antibiotic":            abx,
            "aware_category":        aware["aware_category"],
            "aware_rank":            aware["aware_rank"],
            "n_tested":              cell["n_tested"],
            "n_susceptible":         cell["n_susceptible"],
            "n_resistant":           cell["n_resistant"],
            "pct_susceptible":       cell["pct_susceptible"],
            "pct_resistant":         cell["pct_resistant"],
            "strata_used":           cell["strata_used"],
            "broadened_from_strict": cell["broadened_from_strict"],
            "prior_class_R_1y":      prior_class_R_1y,
            "status":                status,
            "prior_R_tier":          tier,
            "prior_R_days":          days_since_R,
            "prior_R_rationale":     rationale,
        })

    # Rank: AWaRe tier ascending (Access < Watch < Reserve < Not classified),
    # then pct_susceptible descending.
    recommendations.sort(key=lambda r: (r["aware_rank"], -r["pct_susceptible"]))

    # Enrich history summary with tiered-lookback information
    history_summary["antibiotics_with_prior_R_caution"] = sorted(set(
        r["antibiotic"] for r in recommendations if r.get("prior_R_tier") == "caution"
    ))

    # Cohort total N at the strictest level (for the header caption) — within lookback
    strict_mask = _build_strict_mask(
        cohort_df,
        organism=organism,
        sample_type=sample_type,
        age_band=age_band_range,
        sex_code=sex_code,
        ward=ward,
        hospital=hospital,
    )
    cohort_total_n = (
        int(cohort_df[strict_mask]["samp_seq"].nunique())
        if "samp_seq" in cohort_df.columns
        else int(strict_mask.sum())
    )

    # Stratification label
    dims = ["organism", "sample_type"]
    if age_band_label: dims.append("age band")
    if sex_code:       dims.append("sex")
    if ward:           dims.append("ward")
    if hospital:       dims.append("hospital")
    stratification_used = " + ".join(dims)

    return {
        "recommendations":          recommendations,
        "prior_resistant_excluded": prior_resistant_excluded,
        "patient_history_summary":  history_summary,
        "insufficient_data":        insufficient_data,
        "cohort_total_n":           cohort_total_n,
        "stratification_used":      stratification_used,
        "thresholds":               {
            "recommend_pct":   recommend_pct,
            "caution_pct":     caution_pct,
            "min_cell_n":      min_cell_n,
            "lookback_months": lookback_months,
            "lookback_start":  str(lookback_start.date()) if lookback_start is not None else None,
        },
        "warning":                  None,
    }
