"""
utils/aura_export.py
====================
AURA-compatible antibiogram export module.

Generates a summary CSV report for submission to Australia's national
AMR surveillance program (AURA).

Reference:
  https://www.safetyandquality.gov.au/our-work/antimicrobial-resistance/
  antimicrobial-use-and-resistance-australia-aura

Usage (CLI / batch)
-------------------
    from utils.aura_export import generate_aura_export
    path = generate_aura_export(df_long, aware_df, cfg)

Usage (dashboard preview — no file written)
-------------------------------------------
    from utils.aura_export import get_aura_preview
    df = get_aura_preview(df_long, aware_df, cfg, year=2025)
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_aura_export(
    df_long: pd.DataFrame,
    aware_df: pd.DataFrame,
    cfg: dict,
    year: Optional[int] = None,
    output_dir: Optional[str] = None,
) -> Path:
    """
    Aggregate released results into an AURA-compatible antibiogram and
    write the result to a CSV file.

    Parameters
    ----------
    df_long : pd.DataFrame
        Long-format dataset from data_pipeline.load_and_prepare().
        Expected columns: episode_date, released, result_clean,
        sample_type, organism, antibiotic.
    aware_df : pd.DataFrame
        AWaRe mapping table. Must contain columns:
        'antibiotic' and 'aware_category'.
    cfg : dict
        Project config dict (from config.yaml via load_config()).
    year : int, optional
        Reporting year.  Defaults to the most recent calendar year
        present in the data (or the current year if data is live).
    output_dir : str, optional
        Directory in which to write the CSV.
        Defaults to an 'exports/' folder in the repo root.

    Returns
    -------
    Path
        Absolute path to the written CSV file.
    """
    aura_df, hospital_id, year = _build_aura_df(df_long, aware_df, cfg, year)

    out_dir = Path(output_dir) if output_dir else Path("exports")
    out_dir.mkdir(parents=True, exist_ok=True)

    filename = f"AURA_export_{hospital_id}_{year}.csv"
    out_path = out_dir / filename

    aura_df.to_csv(out_path, index=False)

    logger.info(
        "AURA export written: %s  (%d rows, %d organisms, %d antibiotics)",
        out_path,
        len(aura_df),
        aura_df["organism"].nunique(),
        aura_df["antibiotic"].nunique(),
    )

    return out_path.resolve()


def get_aura_preview(
    df_long: pd.DataFrame,
    aware_df: pd.DataFrame,
    cfg: dict,
    year: Optional[int] = None,
) -> pd.DataFrame:
    """
    Return the AURA summary as a DataFrame without writing to disk.
    Intended for the dashboard preview before the user downloads.

    Parameters
    ----------
    Same as generate_aura_export() — no output_dir required.

    Returns
    -------
    pd.DataFrame with AURA spec columns.
    """
    aura_df, _, _ = _build_aura_df(df_long, aware_df, cfg, year)
    return aura_df


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_aura_df(
    df_long: pd.DataFrame,
    aware_df: pd.DataFrame,
    cfg: dict,
    year: Optional[int],
) -> tuple[pd.DataFrame, str, int]:
    """
    Core aggregation logic shared by generate_aura_export() and
    get_aura_preview().

    Returns
    -------
    (aura_df, hospital_id, year)
    """
    hospital_id = cfg.get("hospital_id", "UNKNOWN_HOSPITAL")

    if year is None:
        year = _infer_reporting_year(df_long)

    start_date = pd.Timestamp(f"{year}-01-01")
    end_date   = pd.Timestamp(f"{year}-12-31")

    logger.info(
        "Building AURA export — hospital: %s, year: %s (%s to %s)",
        hospital_id, year, start_date.date(), end_date.date(),
    )

    # ------------------------------------------------------------------
    # 1. Filter: released results only, within the reporting year
    # ------------------------------------------------------------------
    _validate_columns(df_long)

    mask = (
        df_long["released"]
        & (df_long["episode_date"] >= start_date)
        & (df_long["episode_date"] <= end_date)
    )
    filtered = df_long[mask].copy()

    if filtered.empty:
        logger.warning(
            "No released results found for year %s — export will be empty.", year
        )
        return _empty_aura_df(hospital_id, year), hospital_id, year

    # ------------------------------------------------------------------
    # 2. Normalise result_clean to uppercase for consistent R/S/I counts
    # ------------------------------------------------------------------
    filtered["result_clean"] = filtered["result_clean"].str.strip().str.upper()

    # ------------------------------------------------------------------
    # 3. Aggregate: hospital × sample_type × organism × antibiotic
    # ------------------------------------------------------------------
    agg = (
        filtered
        .groupby(["sample_type", "organism", "antibiotic"], observed=True)
        .agg(
            total_tested    =("result_clean", "count"),
            total_resistant =("result_clean", lambda x: (x == "R").sum()),
        )
        .reset_index()
    )

    agg["percent_resistant"] = (
        agg["total_resistant"] / agg["total_tested"] * 100
    ).round(1)

    # ------------------------------------------------------------------
    # 4. Merge AWaRe category
    # ------------------------------------------------------------------
    aware_lookup = _build_aware_lookup(aware_df)
    agg["aware_category"] = (
        agg["antibiotic"]
        .str.strip()
        .str.lower()
        .map(aware_lookup)
        .fillna("Not classified")
    )

    # ------------------------------------------------------------------
    # 5. Add AURA metadata columns and reorder to spec
    # ------------------------------------------------------------------
    agg.insert(0, "reporting_year", year)
    agg.insert(0, "hospital_id",    hospital_id)

    aura_cols = [
        "hospital_id",
        "reporting_year",
        "sample_type",
        "organism",
        "antibiotic",
        "total_tested",
        "total_resistant",
        "percent_resistant",
        "aware_category",
    ]
    aura_df = (
        agg[aura_cols]
        .sort_values(["sample_type", "organism", "aware_category", "antibiotic"])
        .reset_index(drop=True)
    )

    return aura_df, hospital_id, year


def _build_aware_lookup(aware_df: pd.DataFrame) -> dict:
    """Return a lowercase-antibiotic → aware_category dict."""
    if "antibiotic" not in aware_df.columns or "aware_category" not in aware_df.columns:
        logger.warning(
            "aware_mapping.csv missing expected columns. "
            "Expected 'antibiotic' and 'aware_category'."
        )
        return {}
    return (
        aware_df
        .assign(_key=aware_df["antibiotic"].str.strip().str.lower())
        .set_index("_key")["aware_category"]
        .to_dict()
    )


def _validate_columns(df_long: pd.DataFrame) -> None:
    """Raise ValueError if required columns are missing."""
    required = {"episode_date", "released", "result_clean",
                "sample_type", "organism", "antibiotic"}
    missing = required - set(df_long.columns)
    if missing:
        raise ValueError(
            f"df_long is missing required columns for AURA export: {missing}"
        )


def _empty_aura_df(hospital_id: str, year: int) -> pd.DataFrame:
    """Return an empty DataFrame with AURA spec columns."""
    return pd.DataFrame(columns=[
        "hospital_id", "reporting_year", "sample_type", "organism",
        "antibiotic", "total_tested", "total_resistant",
        "percent_resistant", "aware_category",
    ]).assign(hospital_id=hospital_id, reporting_year=year)


def _infer_reporting_year(df_long: pd.DataFrame) -> int:
    """
    Choose a sensible default reporting year from the dataset.

    - If the most recent episode is in the current calendar year,
      return the current year (partial-year export).
    - Otherwise return the most recent calendar year present in
      the data (full-year export).
    """
    if df_long.empty or "episode_date" not in df_long.columns:
        return datetime.now().year

    max_date = pd.to_datetime(df_long["episode_date"]).max()
    return int(max_date.year)
