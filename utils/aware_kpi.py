"""
utils/aware_kpi.py
==================
AWaRe Usage KPI computation for NSQHS Standard 3 compliance reporting.

All functions operate on the existing df_long DataFrame (released results
only) and the aware_mapping.csv lookup.  No pharmacy / prescribing data
is required; released susceptibility results serve as the proxy for
antibiotic usage events.

WHO AWaRe targets
-----------------
  Access   ≥ 60 % of all antibiotic use
  Reserve  < 10 % of all antibiotic use  (best practice)

Reference
---------
  WHO AWaRe Classification 2023
  NSQHS Standard 3 — Preventing and Controlling Healthcare-Associated Infections
"""

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

AWARE_ORDER   = ["Access", "Watch", "Reserve", "Not classified"]
COLOUR_MAP    = {
    "Access":        "#2ecc71",   # green
    "Watch":         "#f39c12",   # amber
    "Reserve":       "#e74c3c",   # red
    "Not classified": "#95a5a6",  # grey
}
TARGET_ACCESS_PCT  = 60.0   # NSQHS / WHO target
TARGET_RESERVE_PCT = 10.0   # best-practice upper bound


# ---------------------------------------------------------------------------
# Main public helpers
# ---------------------------------------------------------------------------

def compute_aware_breakdown(
    df_long: pd.DataFrame,
    aware_df: pd.DataFrame,
    filter_ward: Optional[str]        = None,
    filter_sample_type: Optional[str] = None,
    filter_organism: Optional[str]    = None,
    lookback_days: int                = 365,
    filter_hospital: Optional[str]    = None,
) -> pd.DataFrame:
    """
    Count released antibiotic-use events per AWaRe category for the
    given look-back window and optional filters.

    Parameters
    ----------
    df_long : pd.DataFrame
        Full long-format dataset from load_and_prepare().
    aware_df : pd.DataFrame
        AWaRe mapping (columns: antibiotic, aware_category).
    filter_hospital : str, optional
        Restrict to this hospital (exact match, case-insensitive).
    filter_ward : str, optional
        Restrict to this ward (exact match, case-insensitive).
    filter_sample_type : str, optional
        Restrict to this sample type.
    filter_organism : str, optional
        Restrict to this organism.
    lookback_days : int
        How many calendar days back from the latest episode date to include.

    Returns
    -------
    pd.DataFrame with columns:
        aware_category, count, pct
    Ordered by AWARE_ORDER.
    """
    df = _filter_released(df_long, filter_ward, filter_sample_type,
                          filter_organism, lookback_days, filter_hospital)
    if df.empty:
        return _empty_breakdown()

    df = _attach_aware(df, aware_df)

    counts = (
        df.groupby("aware_category", observed=False)
        .size()
        .rename("count")
        .reset_index()
    )
    counts["pct"] = (counts["count"] / counts["count"].sum() * 100).round(1)

    return _reorder_categories(counts)


def compute_aware_kpis(
    df_long: pd.DataFrame,
    aware_df: pd.DataFrame,
    filter_ward: Optional[str]        = None,
    filter_sample_type: Optional[str] = None,
    filter_organism: Optional[str]    = None,
    lookback_days: int                = 365,
    filter_hospital: Optional[str]    = None,
) -> dict:
    """
    Return a dict of headline KPI values for the KPI card display.

    Keys
    ----
    access_pct        : float   – Access % current period
    reserve_pct       : float   – Reserve % current period
    access_target     : float   – 60.0
    reserve_target    : float   – 10.0
    access_on_target  : bool    – access_pct >= target
    reserve_on_target : bool    – reserve_pct < target
    trend             : str     – "↑", "↓", or "→"  (Access% vs prior period)
    prior_access_pct  : float   – Access % prior period
    total_events      : int     – total released results in current period
    """
    breakdown = compute_aware_breakdown(
        df_long, aware_df, filter_ward, filter_sample_type,
        filter_organism, lookback_days, filter_hospital,
    )

    access_pct  = _pct_for(breakdown, "Access")
    reserve_pct = _pct_for(breakdown, "Reserve")
    total       = int(breakdown["count"].sum())

    # Prior-period comparison (same length window, immediately before)
    prior_breakdown = compute_aware_breakdown(
        df_long, aware_df, filter_ward, filter_sample_type,
        filter_organism,
        lookback_days=lookback_days * 2,   # pull double the window …
        filter_hospital=filter_hospital,
    )
    # … then subtract the current-period counts to get the prior half
    # (simpler than slicing by date twice — acceptable for a KPI trend)
    prior_all = compute_aware_breakdown(
        df_long, aware_df, filter_ward, filter_sample_type,
        filter_organism,
        lookback_days=lookback_days,
        filter_hospital=filter_hospital,
    )
    prior_access_pct = _compute_prior_access(
        df_long, aware_df, filter_ward, filter_sample_type,
        filter_organism, lookback_days, filter_hospital,
    )

    delta = access_pct - prior_access_pct
    if abs(delta) < 1.0:
        trend = "→"
    elif delta > 0:
        trend = "↑"
    else:
        trend = "↓"

    return dict(
        access_pct        = access_pct,
        reserve_pct       = reserve_pct,
        access_target     = TARGET_ACCESS_PCT,
        reserve_target    = TARGET_RESERVE_PCT,
        access_on_target  = access_pct >= TARGET_ACCESS_PCT,
        reserve_on_target = reserve_pct < TARGET_RESERVE_PCT,
        trend             = trend,
        prior_access_pct  = prior_access_pct,
        total_events      = total,
    )


def compute_monthly_access_trend(
    df_long: pd.DataFrame,
    aware_df: pd.DataFrame,
    months: int                       = 24,
    filter_ward: Optional[str]        = None,
    filter_sample_type: Optional[str] = None,
    filter_organism: Optional[str]    = None,
    filter_hospital: Optional[str]    = None,
) -> pd.DataFrame:
    """
    Compute monthly Access% for the last ``months`` calendar months.

    Returns
    -------
    pd.DataFrame with columns:
        month_start (Timestamp), access_pct (float), total_events (int)
    Ordered chronologically.  Months with zero released results are
    included with access_pct = NaN so the chart shows a gap.
    """
    df = _filter_released(
        df_long, filter_ward, filter_sample_type, filter_organism,
        lookback_days=months * 31,   # generous window
        filter_hospital=filter_hospital,
    )
    if df.empty:
        return pd.DataFrame(columns=["month_start", "access_pct", "total_events"])

    df = _attach_aware(df, aware_df)

    df["month_start"] = df["episode_date"].dt.to_period("M").dt.to_timestamp()

    # Build a complete month spine for the requested window
    max_date  = df_long["episode_date"].max()
    spine_end = max_date.to_period("M").to_timestamp()
    spine_beg = (max_date - pd.DateOffset(months=months)).to_period("M").to_timestamp()
    month_spine = pd.date_range(spine_beg, spine_end, freq="MS")

    monthly = (
        df.groupby(["month_start", "aware_category"], observed=False)
        .size()
        .unstack(fill_value=0)
        .reindex(month_spine, fill_value=0)
        .reset_index()
        .rename(columns={"index": "month_start"})
    )
    monthly.index.name = None

    # Ensure all category columns exist
    for cat in AWARE_ORDER:
        if cat not in monthly.columns:
            monthly[cat] = 0

    monthly["total_events"] = monthly[AWARE_ORDER].sum(axis=1)
    monthly["access_pct"]   = (
        monthly["Access"] / monthly["total_events"].replace(0, float("nan")) * 100
    ).round(1)

    return monthly[["month_start", "access_pct", "total_events"]].copy()


def get_filter_options(df_long: pd.DataFrame) -> dict:
    """
    Return sorted lists of available filter values for the KPI sidebar.

    Returns
    -------
    dict with keys: hospitals, wards, sample_types, organisms
    """
    hospitals    = ["All"] + sorted(df_long["hospital"].dropna().unique().tolist()) if "hospital" in df_long.columns else ["All"]
    wards        = ["All"] + sorted(df_long["ward"].dropna().unique().tolist())
    sample_types = ["All"] + sorted(df_long["sample_type"].dropna().unique().tolist())
    organisms    = ["All"] + sorted(df_long["organism"].dropna().unique().tolist())
    return dict(hospitals=hospitals, wards=wards, sample_types=sample_types, organisms=organisms)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _filter_released(
    df_long: pd.DataFrame,
    filter_ward: Optional[str],
    filter_sample_type: Optional[str],
    filter_organism: Optional[str],
    lookback_days: int,
    filter_hospital: Optional[str] = None,
) -> pd.DataFrame:
    """Apply released flag + optional dimension filters + date window."""
    df = df_long[df_long["released"]].copy()

    if df.empty:
        return df

    max_date   = df["episode_date"].max()
    cutoff     = max_date - pd.Timedelta(days=lookback_days)
    df         = df[df["episode_date"] > cutoff]

    if filter_hospital and filter_hospital != "All" and "hospital" in df.columns:
        df = df[df["hospital"].str.upper() == filter_hospital.strip().upper()]
    if filter_ward and filter_ward != "All":
        df = df[df["ward"].str.lower() == filter_ward.strip().lower()]
    if filter_sample_type and filter_sample_type != "All":
        df = df[df["sample_type"].str.lower() == filter_sample_type.strip().lower()]
    if filter_organism and filter_organism != "All":
        df = df[df["organism"].str.lower() == filter_organism.strip().lower()]

    return df


def _attach_aware(df: pd.DataFrame, aware_df: pd.DataFrame) -> pd.DataFrame:
    """Left-join AWaRe category onto df by antibiotic name (case-insensitive)."""
    lookup = (
        aware_df
        .assign(_key=aware_df["antibiotic"].str.strip().str.lower())
        .set_index("_key")["aware_category"]
        .to_dict()
    )
    df = df.copy()
    df["aware_category"] = (
        df["antibiotic"].str.strip().str.lower().map(lookup).fillna("Not classified")
    )
    df["aware_category"] = pd.Categorical(df["aware_category"], categories=AWARE_ORDER)
    return df


def _pct_for(breakdown: pd.DataFrame, category: str) -> float:
    row = breakdown[breakdown["aware_category"] == category]
    return float(row["pct"].iloc[0]) if not row.empty else 0.0


def _compute_prior_access(
    df_long: pd.DataFrame,
    aware_df: pd.DataFrame,
    filter_ward: Optional[str],
    filter_sample_type: Optional[str],
    filter_organism: Optional[str],
    lookback_days: int,
    filter_hospital: Optional[str] = None,
) -> float:
    """Compute Access% for the period immediately before the current window."""
    df = df_long[df_long["released"]].copy()
    if df.empty:
        return 0.0

    if filter_hospital and filter_hospital != "All" and "hospital" in df.columns:
        df = df[df["hospital"].str.upper() == filter_hospital.strip().upper()]
    if filter_ward and filter_ward != "All":
        df = df[df["ward"].str.lower() == filter_ward.strip().lower()]
    if filter_sample_type and filter_sample_type != "All":
        df = df[df["sample_type"].str.lower() == filter_sample_type.strip().lower()]
    if filter_organism and filter_organism != "All":
        df = df[df["organism"].str.lower() == filter_organism.strip().lower()]

    max_date = df_long["episode_date"].max()
    window_end   = max_date - pd.Timedelta(days=lookback_days)
    window_start = window_end - pd.Timedelta(days=lookback_days)

    prior = df[
        (df["episode_date"] > window_start) &
        (df["episode_date"] <= window_end)
    ]
    if prior.empty:
        return 0.0

    prior = _attach_aware(prior, aware_df)
    counts = prior["aware_category"].value_counts()
    total  = counts.sum()
    return round(float(counts.get("Access", 0)) / total * 100, 1) if total else 0.0


def _empty_breakdown() -> pd.DataFrame:
    return pd.DataFrame({
        "aware_category": AWARE_ORDER,
        "count": [0] * len(AWARE_ORDER),
        "pct":   [0.0] * len(AWARE_ORDER),
    })


def _reorder_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure rows follow AWARE_ORDER, filling missing categories."""
    df = df.set_index("aware_category").reindex(AWARE_ORDER).reset_index()
    df["count"] = df["count"].fillna(0).astype(int)
    df["pct"]   = df["pct"].fillna(0.0)
    return df
