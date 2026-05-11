"""
backend/data_pipeline.py
========================
Step 0–2 of the data preparation pipeline:
  - Load raw Microsens_all.Csv (wide format)
  - Rename columns to canonical names
  - Derive age, sample_type, organism full name
  - Melt antibiotic columns to long format
  - Derive `released` and `result_clean`
  - Filter non-clinical antibiotic codes

Date parsing is explicit (D/MM/YYYY first, ISO fallback) to avoid
format-inference warnings and keep parsing deterministic.
"""

import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Identity columns (non-antibiotic) recognised after renaming
# ---------------------------------------------------------------------------
_ID_COLS = {
    "patient_id", "episode_id", "samp_seq", "episode_date",
    "dob", "age", "sex", "hospital", "ward",
    "sample_type", "site", "site_lower", "site_code",
    "organism_code", "organism", "organism_category",
    "rep_code", "doctor_flag", "unit",
    # raw pre-rename originals kept for safety
    "patientkey", "Date", "DOB",
    # non-antibiotic columns present in exported CSV that must not be melted
    "Patient", "URNO", "Source", "Bionumber", "decoded_episodekey", "Patient_no",
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_config(path: str | Path = "config.yaml") -> Dict:
    """Load and return the project YAML config as a dict."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_and_prepare(cfg: Dict) -> pd.DataFrame:
    """
    Full pipeline: load CSV → rename → derive columns → melt → clean.

    Returns
    -------
    df_long : pd.DataFrame
        Long-format dataframe with one row per (samp_seq, antibiotic) result.
        Columns include:
          patient_id, episode_id, samp_seq, episode_date, age, sex,
          hospital, ward, sample_type, site, organism_code, organism,
          organism_category, antibiotic_code, antibiotic,
          result, result_clean, released, label (where applicable)
    """
    df_wide = _load_raw(cfg)
    df_wide = _derive_columns(df_wide, cfg)
    df_long = _melt_and_clean(df_wide, cfg)
    df_long = _derive_result_flags(df_long)
    df_long = _dedupe_alias_collisions(df_long)
    _log_summary(df_long)
    return df_long


# ---------------------------------------------------------------------------
# Step 0: Load raw CSV
# ---------------------------------------------------------------------------

def _load_raw(cfg: Dict) -> pd.DataFrame:
    raw_path = cfg["data"]["raw_file"]
    logger.info(f"Loading raw data from: {raw_path}")

    # Read everything as string to avoid dtype surprises
    df = pd.read_csv(raw_path, dtype=str, encoding="utf-8-sig")

    # Strip surrounding whitespace from all column names and values
    df.columns = df.columns.str.strip()
    df = df.apply(lambda col: col.str.strip() if col.dtype == object else col)

    logger.info(f"Raw shape: {df.shape}  columns: {list(df.columns)}")
    return df


# ---------------------------------------------------------------------------
# Step 0: Rename to canonical column names
# ---------------------------------------------------------------------------

_COLUMN_RENAME = {
    "Epsiode":   "episode_id",   # intentional typo in LIS export
    "Episode":   "episode_id",   # handle both spellings defensively
    "SampSeq":   "samp_seq",
    "Sex":       "sex",
    "Hosp":      "hospital",
    "Ward":      "ward",
    "Organism":  "organism_code",
    "Category":  "organism_category",
    "Site":      "site",
    "Rep.":      "rep_code",
    "Doctor":    "doctor_flag",
    "Unit":      "unit",
    "Date":      "Date",         # parsed below; kept as-is until then
    "DOB":       "DOB",
    "patientkey": "patientkey",
}


def _parse_known_date_formats(series: pd.Series) -> pd.Series:
    """
    Parse known date formats without pandas inference warnings.

    Accepted formats (in order):
      1) D/MM/YYYY
      2) YYYY-MM-DD
    """
    values = series.astype("string").str.strip()

    parsed = pd.to_datetime(values, format="%d/%m/%Y", dayfirst=True, errors="coerce")
    missing = parsed.isna()
    if missing.any():
        parsed.loc[missing] = pd.to_datetime(
            values.loc[missing], format="%Y-%m-%d", dayfirst=True, errors="coerce"
        )
    return parsed


def _derive_columns(df: pd.DataFrame, cfg: Dict) -> pd.DataFrame:
    """Rename, strip patientkey commas, parse dates, derive age and sample_type."""
    # -- rename known identity columns
    df = df.rename(columns={k: v for k, v in _COLUMN_RENAME.items() if k in df.columns})

    # -- patient_id: strip comma formatting ("2,671,251" → "2671251")
    df["patient_id"] = df["patientkey"].str.replace(",", "", regex=False).str.strip()

    # -- normalise hospital casing (raw export has SVH / Svh / svh variants)
    # Mirrors normalise_hospital_id() from logging_utils — vectorised for bulk load.
    if "hospital" in df.columns:
        df["hospital"] = df["hospital"].str.strip().str.upper().fillna("UNKNOWN")

    # -- parse dates (D/MM/YYYY, with ISO fallback)
    df["episode_date"] = _parse_known_date_formats(df["Date"])
    df["dob"]          = _parse_known_date_formats(df["DOB"])

    # -- drop rows with implausible / unparseable episode_date.
    # All valid data in this project is from 2021 onwards; anything earlier
    # (or NaT) is a parsing artefact from ambiguous source date formats.
    _valid_from = pd.Timestamp("2021-01-01")
    _bad = df["episode_date"].isna() | (df["episode_date"] < _valid_from)
    if _bad.sum() > 0:
        import warnings
        warnings.warn(
            f"data_pipeline: dropping {_bad.sum()} rows with implausible or "
            "unparseable dates (before 2021-01-01)."
        )
    df = df[~_bad].copy()

    # -- clamp DOB to a plausible range to avoid overflow on extreme/malformed values
    _dob_min = pd.Timestamp("1900-01-01")
    _dob_max = pd.Timestamp("today")
    df["dob"] = df["dob"].where(
        df["dob"].between(_dob_min, _dob_max), other=pd.NaT
    )

    # -- age in decimal years at time of episode
    df["age"] = (df["episode_date"] - df["dob"]).dt.days / 365.25

    # -- sample_type via site→sample_type lookup (configurable, case-insensitive)
    site_map = pd.read_csv(cfg["data"]["site_to_sample_type"])
    site_map["site_code"] = site_map["site_code"].str.strip().str.lower()
    df["site_lower"] = df["site"].str.strip().str.lower()
    df = df.merge(site_map, left_on="site_lower", right_on="site_code", how="left")
    df["sample_type"] = df["sample_type"].fillna("Other")

    # -- organism full name via organism_lookup
    org_map = pd.read_csv(cfg["data"]["organism_lookup"], usecols=["code", "description"])
    org_map = org_map.rename(columns={"description": "organism"})
    org_map["code"] = org_map["code"].str.strip()
    df = df.merge(org_map, left_on="organism_code", right_on="code", how="left")
    df["organism"] = df["organism"].fillna(df["organism_code"])

    return df


# ---------------------------------------------------------------------------
# Step 1: Melt antibiotic columns to long format
# ---------------------------------------------------------------------------

def _melt_and_clean(df: pd.DataFrame, cfg: Dict) -> pd.DataFrame:
    """
    Identify antibiotic columns (anything not in _ID_COLS), melt to long,
    resolve code → full name, apply alias canonicalisation, drop non-clinical
    codes and untested ('-') rows.
    """
    # Load lookup tables
    ant_map = pd.read_csv(cfg["data"]["antibiotic_lookup"])
    ant_map["code_lower"] = ant_map["code"].astype(str).str.strip().str.lower()

    alias_map = pd.read_csv(cfg["data"]["antibiotic_aliases"])
    alias_map["code_lower"]      = alias_map["code"].astype(str).str.strip().str.lower()
    alias_map["canonical_lower"] = alias_map["canonical_code"].astype(str).str.strip().str.lower()

    # Codes to exclude entirely
    exclude_lower = {
        str(c).strip().lower()
        for c in cfg["data"].get("exclude_antibiotic_codes", [])
    }

    # Identify antibiotic columns
    id_cols_present = [c for c in df.columns if c in _ID_COLS
                       or c in ("Date", "DOB", "patientkey", "code",
                                "site_lower", "site_code")]
    abx_cols = [c for c in df.columns if c not in id_cols_present]

    # Drop excluded antibiotic columns before melt
    abx_cols = [
        c for c in abx_cols
        if c.strip().lower() not in exclude_lower
    ]

    logger.info(f"Antibiotic columns found: {len(abx_cols)}")

    # Melt
    id_vars = [c for c in df.columns if c in id_cols_present]
    df_long = df.melt(
        id_vars=id_vars,
        value_vars=abx_cols,
        var_name="antibiotic_code",
        value_name="result",
    )

    # Drop not-tested rows (dash = not applicable / not tested)
    df_long = df_long[df_long["result"].notna()]
    df_long = df_long[df_long["result"].str.strip() != "-"]
    df_long = df_long[df_long["result"].str.strip() != ""]

    # -- apply alias canonicalisation
    alias_lookup = dict(zip(alias_map["code_lower"], alias_map["canonical_lower"]))
    df_long["abx_code_lower"] = df_long["antibiotic_code"].str.strip().str.lower()
    df_long["abx_code_lower"] = df_long["abx_code_lower"].map(alias_lookup).fillna(
        df_long["abx_code_lower"]
    )

    # -- resolve code → full antibiotic name
    ant_lookup = dict(zip(ant_map["code_lower"], ant_map["description"]))
    df_long["antibiotic"] = df_long["abx_code_lower"].map(ant_lookup).fillna(
        df_long["antibiotic_code"]
    )
    # Normalise antibiotic name: lowercase for lookups, keep original for display
    df_long["antibiotic_lower"] = df_long["antibiotic"].str.strip().str.lower()

    # -- drop rows where antibiotic name resolves to a non-clinical description
    _bad_desc_fragments = ("input_type", "test")
    mask_bad = df_long["antibiotic_lower"].apply(
        lambda x: any(frag in x for frag in _bad_desc_fragments)
    )
    n_dropped = mask_bad.sum()
    if n_dropped:
        logger.info(f"Dropping {n_dropped} rows with non-clinical antibiotic descriptions")
    df_long = df_long[~mask_bad].copy()

    return df_long


# ---------------------------------------------------------------------------
# Step 2: Derive released flag and result_clean
# ---------------------------------------------------------------------------

def _derive_result_flags(df_long: pd.DataFrame) -> pd.DataFrame:
    """
    Derive `released` and `result_clean` from the case of the result character.

    Released (uppercase): R, S, I
    Not released (lowercase): r, s, i
    """
    first_char = df_long["result"].str.strip().str[0]

    df_long["released"]     = first_char.str.isupper()
    df_long["result_clean"] = first_char.str.upper()

    # Keep only valid result characters
    valid_mask = df_long["result_clean"].isin(["R", "S", "I"])
    n_invalid = (~valid_mask).sum()
    if n_invalid:
        logger.warning(f"Dropping {n_invalid} rows with unrecognised result characters")
    df_long = df_long[valid_mask].copy()

    # Binary label: S=0, R or I=1 (Non-Susceptible)
    df_long["label"] = (df_long["result_clean"] != "S").astype(int)

    return df_long


# ---------------------------------------------------------------------------
# Step 3: Dedupe alias collisions
# ---------------------------------------------------------------------------

def _dedupe_alias_collisions(df_long: pd.DataFrame) -> pd.DataFrame:
    """Collapse rows where multiple raw antibiotic codes alias to the same
    canonical antibiotic for the same isolate.

    Priority for the surviving row:
      1. released > unreleased
      2. R > I > S (most clinically conservative — never hide resistance)

    Dedup key: ``["samp_seq", "antibiotic"]``. Rows with NaN samp_seq are
    not deduped (we can't be sure they belong to the same isolate).
    """
    if df_long.empty or "samp_seq" not in df_long.columns:
        return df_long

    n_before = len(df_long)
    _priority = {"R": 0, "I": 1, "S": 2}
    df_long = df_long.assign(
        _result_priority=df_long["result_clean"].map(_priority).fillna(99).astype(int),
    )
    df_long = df_long.sort_values(
        ["released", "_result_priority"],
        ascending=[False, True],
        kind="mergesort",   # stable, so ties keep original order
    )

    mask_known   = df_long["samp_seq"].notna()
    known_part   = df_long[mask_known].drop_duplicates(
        subset=["samp_seq", "antibiotic"], keep="first"
    )
    unknown_part = df_long[~mask_known]
    df_long = pd.concat([known_part, unknown_part], ignore_index=True)
    df_long = df_long.drop(columns=["_result_priority"])

    n_after = len(df_long)
    if n_after < n_before:
        logger.info(
            f"Alias deduplication removed {n_before - n_after:,} duplicate rows "
            f"({n_before:,} → {n_after:,})"
        )
    return df_long


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _log_summary(df_long: pd.DataFrame) -> None:
    logger.info(
        f"Long-format dataset: {len(df_long):,} rows | "
        f"{df_long['patient_id'].nunique():,} patients | "
        f"{df_long['samp_seq'].nunique():,} samp_seqs | "
        f"Released: {df_long['released'].sum():,} | "
        f"Antibiotics: {df_long['antibiotic'].nunique()} | "
        f"Organisms: {df_long['organism_code'].nunique()}"
    )


def temporal_split(
    df_long: pd.DataFrame,
    cfg: Dict,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Fixed date-based train / val / test split.

      Train : Jan 2021 – Dec 2023  (episode_date <  cutoff_val)
      Val   : Jan 2024 – Jun 2024  (cutoff_val  <= episode_date < cutoff_test)
      Test  : Jul 2024 – Dec 2024  (episode_date >= cutoff_test)  — touch once only

    Cutoff dates are read from config.yaml split.cutoff_val / split.cutoff_test.
    Returns (train, val, test) DataFrames of the LONG format dataset.
    Feature engineering should be applied AFTER this split (fit on train only).
    """
    cutoff_val  = pd.Timestamp(cfg["split"]["cutoff_val"])
    cutoff_test = pd.Timestamp(cfg["split"]["cutoff_test"])

    train = df_long[df_long["episode_date"] <  cutoff_val].copy()
    val   = df_long[
        (df_long["episode_date"] >= cutoff_val) &
        (df_long["episode_date"] <  cutoff_test)
    ].copy()
    test  = df_long[df_long["episode_date"] >= cutoff_test].copy()

    logger.info(
        f"Split: train={len(train):,}  val={len(val):,}  test={len(test):,} | "
        f"cutoffs: val={cutoff_val.date()}  test={cutoff_test.date()}"
    )
    return train, val, test
