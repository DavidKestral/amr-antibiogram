"""
utils/naps_export.py
====================
NAPS-style prescribing audit export module.

Pre-populates National Antimicrobial Prescribing Survey (NAPS) audit
fields from the de-escalation opportunity list and recommendation engine
output, ready for review and submission via ncas-australia.org.

Reference
---------
  National Antimicrobial Prescribing Survey (NAPS)
  https://www.ncas-australia.org

Audit-flag logic
----------------
  'De-escalation Opportunity'
      current AWaRe ∈ {Watch, Reserve}
      AND recommended alternative AWaRe = Access
      AND predicted susceptibility ≥ 90 %

  'Appropriate'
      current AWaRe = Access

  'No Data Available'
      no model prediction available for this patient

Usage
-----
    from utils.naps_export import build_naps_audit, generate_naps_export

    audit_df = build_naps_audit(deesc_df, aware_df, df_long)
    path     = generate_naps_export(audit_df, cfg)

    # or combined in one call:
    path = generate_naps_export(
        build_naps_audit(deesc_df, aware_df, df_long), cfg
    )
"""

import logging
from datetime import date
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEESCALATION_THRESHOLD_PCT = 90.0   # minimum predicted susceptibility %
NAPS_COLUMNS = [
    "patient_id",
    "ward",
    "episode_date",
    "organism",
    "current_antibiotic",
    "current_aware_category",
    "recommended_alternative",
    "recommended_aware_category",
    "predicted_susceptibility_pct",
    "days_on_current_antibiotic",
    "audit_flag",
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_naps_audit(
    deesc_df: pd.DataFrame,
    aware_df: pd.DataFrame,
    df_long: pd.DataFrame,
) -> pd.DataFrame:
    """
    Construct the NAPS audit DataFrame from the de-escalation opportunity
    list and supporting lookup tables.

    Parameters
    ----------
    deesc_df : pd.DataFrame
        Output of MockDataProvider.get_deescalation_opportunities() or
        backend.recommendation.deescalation_opportunities().
        Expected columns:
            patient_id, ward, current_antibiotic, current_aware_category,
            suggested_alternative, predicted_susceptibility_pct,
            days_on_current_abx, organism
    aware_df : pd.DataFrame
        AWaRe mapping (columns: antibiotic, aware_category).
    df_long : pd.DataFrame
        Full long-format dataset — used to look up latest episode_date
        per patient.

    Returns
    -------
    pd.DataFrame with exactly the NAPS_COLUMNS column set.
    """
    if deesc_df is None or deesc_df.empty:
        logger.warning("build_naps_audit: de-escalation DataFrame is empty — "
                       "returning empty NAPS audit table.")
        return pd.DataFrame(columns=NAPS_COLUMNS)

    audit = deesc_df.copy()

    # ------------------------------------------------------------------
    # 1. Rename columns to NAPS spec
    # ------------------------------------------------------------------
    audit = audit.rename(columns={
        "suggested_alternative": "recommended_alternative",
        "days_on_current_abx":   "days_on_current_antibiotic",
    })

    # ------------------------------------------------------------------
    # 2. Attach episode_date — latest released episode per patient
    # ------------------------------------------------------------------
    episode_dates = (
        df_long[df_long["released"]]
        .groupby("patient_id")["episode_date"]
        .max()
        .reset_index()
        .rename(columns={"episode_date": "episode_date"})
    )
    audit = audit.merge(episode_dates, on="patient_id", how="left")
    audit["episode_date"] = pd.to_datetime(audit["episode_date"]).dt.date

    # ------------------------------------------------------------------
    # 3. Attach recommended_aware_category from AWaRe lookup
    # ------------------------------------------------------------------
    aware_lookup = _build_aware_category_lookup(aware_df)
    audit["recommended_aware_category"] = (
        audit["recommended_alternative"]
        .str.strip()
        .str.lower()
        .map(aware_lookup)
        .fillna("Not classified")
    )

    # ------------------------------------------------------------------
    # 4. Compute audit_flag
    # ------------------------------------------------------------------
    audit["audit_flag"] = audit.apply(_assign_audit_flag, axis=1)

    # ------------------------------------------------------------------
    # 5. Return only NAPS spec columns, in spec order
    # ------------------------------------------------------------------
    # Add any missing columns as empty strings before selecting
    for col in NAPS_COLUMNS:
        if col not in audit.columns:
            audit[col] = ""

    return (
        audit[NAPS_COLUMNS]
        .sort_values(["ward", "patient_id"])
        .reset_index(drop=True)
    )


def generate_naps_export(
    audit_df: pd.DataFrame,
    cfg: dict,
    output_dir: Optional[str] = None,
    export_date: Optional[date] = None,
) -> Path:
    """
    Write the NAPS audit DataFrame to a CSV file.

    Filename pattern: NAPS_audit_{hospital_id}_{date}.csv

    Parameters
    ----------
    audit_df   : Output of build_naps_audit().
    cfg        : Project config dict (from load_config()).
    output_dir : Directory to write to. Defaults to 'exports/'.
    export_date: Date to embed in the filename. Defaults to today.

    Returns
    -------
    Path — absolute path to the written CSV file.
    """
    hospital_id  = cfg.get("hospital_id", "UNKNOWN_HOSPITAL")
    export_date  = export_date or date.today()
    date_str     = export_date.strftime("%Y-%m-%d")

    out_dir = Path(output_dir) if output_dir else Path("exports")
    out_dir.mkdir(parents=True, exist_ok=True)

    filename = f"NAPS_audit_{hospital_id}_{date_str}.csv"
    out_path = out_dir / filename

    audit_df.to_csv(out_path, index=False)

    logger.info(
        "NAPS audit export written: %s  (%d rows)",
        out_path, len(audit_df),
    )
    return out_path.resolve()


def get_audit_summary(audit_df: pd.DataFrame) -> dict:
    """
    Return a brief summary dict for display in the dashboard status line.

    Keys: total, de_escalation, appropriate, no_data
    """
    if audit_df.empty:
        return dict(total=0, de_escalation=0, appropriate=0, no_data=0)

    counts = audit_df["audit_flag"].value_counts().to_dict()
    return dict(
        total         = len(audit_df),
        de_escalation = counts.get("De-escalation Opportunity", 0),
        appropriate   = counts.get("Appropriate",               0),
        no_data       = counts.get("No Data Available",         0),
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _assign_audit_flag(row: pd.Series) -> str:
    """
    Apply NAPS audit-flag logic to a single row.

    Priority order:
      1. No Data Available  — no recommendation exists
      2. De-escalation Opportunity — Watch/Reserve → Access, susceptibility ≥ 90%
      3. Appropriate        — already on Access
      (any other state falls through to 'No Data Available')
    """
    current_aware     = str(row.get("current_aware_category", "")).strip()
    recommended_alt   = str(row.get("recommended_alternative", "")).strip()
    recommended_aware = str(row.get("recommended_aware_category", "")).strip()
    susc_pct          = row.get("predicted_susceptibility_pct", None)

    # No prediction available
    if not recommended_alt or recommended_alt.lower() in ("", "nan", "none"):
        return "No Data Available"

    # Current antibiotic already in Access category
    if current_aware == "Access":
        return "Appropriate"

    # De-escalation opportunity criteria
    if (
        current_aware in ("Watch", "Reserve")
        and recommended_aware == "Access"
        and susc_pct is not None
        and float(susc_pct) >= DEESCALATION_THRESHOLD_PCT
    ):
        return "De-escalation Opportunity"

    return "No Data Available"


def _build_aware_category_lookup(aware_df: pd.DataFrame) -> dict:
    """Return lowercase antibiotic → aware_category dict."""
    if "antibiotic" not in aware_df.columns or "aware_category" not in aware_df.columns:
        logger.warning("aware_df missing expected columns; AWaRe lookup will be empty.")
        return {}
    return (
        aware_df
        .assign(_key=aware_df["antibiotic"].str.strip().str.lower())
        .set_index("_key")["aware_category"]
        .to_dict()
    )
