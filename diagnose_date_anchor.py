"""
Diagnose date anchor difference between General Guidance and Personalised Guidance.

General Guidance:  lookback anchored to MAX episode_date in the filtered slice
Personalised:       lookback anchored to today (pd.Timestamp.today().normalize())

Usage:
    python diagnose_date_anchor.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from backend.data_pipeline import load_config, load_and_prepare

cfg = load_config()
df = load_and_prepare(cfg)

# Normalise (matching the fix)
df["ward"] = df["ward"].str.strip().str.upper()
df["hospital"] = df["hospital"].str.strip().str.upper()

ORGANISM = "ENFA"
SAMPLE_TYPE = "Urine"
ANTIBIOTIC = "Amoxicillin"
HOSPITAL = "PRIVAT"
WARD = "GPR"
GENDER = "F"

LOOKBACK_DAYS = 730  # "Last 24 months" = 730 days

today = pd.Timestamp.today().normalize()

# --- Base filter (organism + sample_type + hospital + ward + gender + released) ---
base_mask = (
    (df["organism_code"] == ORGANISM)
    & (df["sample_type"] == SAMPLE_TYPE)
    & (df["hospital"] == HOSPITAL)
    & (df["ward"] == WARD)
    & (df["sex"] == GENDER)
    & (df["released"])
    & (df["result_clean"].isin({"S", "R", "I"}))
)
base = df[base_mask].copy()

print(f"Today: {today.date()}")
print(f"Base filter (ENFA + Urine + PRIVAT + GPR + F + released + S/R/I): N = {len(base)}")

# --- General Guidance approach: anchor to MAX episode_date in slice ---
max_date = base["episode_date"].max()
gen_cutoff = max_date - pd.Timedelta(days=LOOKBACK_DAYS)
gen_slice = base[base["episode_date"] >= gen_cutoff]

print(f"\n--- GENERAL GUIDANCE ---")
print(f"  Max episode_date in filtered slice: {max_date.date()}")
print(f"  Lookback: {LOOKBACK_DAYS} days")
print(f"  Cutoff = max_date - {LOOKBACK_DAYS} days = {gen_cutoff.date()}")
print(f"  N (Amoxicillin): {len(gen_slice[gen_slice['antibiotic'] == ANTIBIOTIC])}")
print(f"  N (all antibiotics): {len(gen_slice)}")

# Amoxicillin specific
gen_amox = gen_slice[gen_slice["antibiotic"] == ANTIBIOTIC]
print(f"  Amoxicillin date range: {gen_amox['episode_date'].min().date()} to {gen_amox['episode_date'].max().date()}")

# --- Personalised Guidance approach: anchor to TODAY ---
pers_cutoff = today - pd.DateOffset(months=24)
pers_slice = base[base["episode_date"] >= pers_cutoff]

print(f"\n--- PERSONALISED GUIDANCE ---")
print(f"  Anchor: today = {today.date()}")
print(f"  Cutoff = today - 24 months = {pers_cutoff.date()}")
print(f"  N (Amoxicillin): {len(pers_slice[pers_slice['antibiotic'] == ANTIBIOTIC])}")
print(f"  N (all antibiotics): {len(pers_slice)}")

pers_amox = pers_slice[pers_slice["antibiotic"] == ANTIBIOTIC]
print(f"  Amoxicillin date range: {pers_amox['episode_date'].min().date()} to {pers_amox['episode_date'].max().date()}")

# --- The gap ---
gen_n = len(gen_amox)
pers_n = len(pers_amox)
print(f"\n--- GAP ---")
print(f"  General N:      {gen_n}")
print(f"  Personalised N: {pers_n}")
print(f"  Difference:     {gen_n - pers_n}")

# --- Records in the gap (in General but not Personalised) ---
gap = gen_amox[gen_amox["episode_date"] < pers_cutoff]
print(f"\n  Records in General but before Personalised cutoff: {len(gap)}")
if len(gap) > 0:
    print(f"  Date range of gap records: {gap['episode_date'].min().date()} to {gap['episode_date'].max().date()}")

# Records in Personalised but not General (if any)
gap2 = pers_amox[pers_amox["episode_date"] < gen_cutoff]
print(f"  Records in Personalised but before General cutoff: {len(gap2)}")

# --- Also check: does General pre-filter by organism BEFORE computing max_date? ---
# If General filters organism first, then computes max_date from the organism slice,
# the max_date might differ from the overall max
print(f"\n--- Max episode_date checks ---")
print(f"  Max date in full df_long (released): {df[df['released']]['episode_date'].max().date()}")
print(f"  Max date in ENFA+Urine+PRIVAT+GPR+F: {max_date.date()}")
all_enfa = df[(df["organism_code"] == ORGANISM) & (df["released"])]
print(f"  Max date in all ENFA (any filter):   {all_enfa['episode_date'].max().date()}")

# --- Compare 730 days vs 24 months (they're NOT the same!) ---
print(f"\n--- 730 days vs 24 months ---")
print(f"  today - 730 days  = {(today - pd.Timedelta(days=730)).date()}")
print(f"  today - 24 months = {pers_cutoff.date()}")
print(f"  max_date - 730 days = {gen_cutoff.date()}")
print(f"  max_date - 24 months = {(max_date - pd.DateOffset(months=24)).date()}")

# --- Final: what N does General Guidance actually show? ---
# Simulate the EXACT General Guidance code path:
# 1. Start with _gen_df (provider._df_long)
# 2. Filter by organism + sample_type
# 3. Call _gen_filter_df_long (released, sex, age, hospital, ward)
# 4. Apply time cutoff: max_date - lookback_days
# NOTE: _gen_filter_df_long does NOT filter by organism — that's done BEFORE
_gen_df = df.copy()
_slice = _gen_df[
    (_gen_df["organism_code"] == ORGANISM) &
    (_gen_df["sample_type"] == SAMPLE_TYPE)
]
# Apply released + demographic filters
_slice = _slice[_slice["released"]]
_slice = _slice[_slice["sex"].astype(str).str.upper() == GENDER.upper()]
_slice = _slice[_slice["hospital"] == HOSPITAL]
_slice = _slice[_slice["ward"] == WARD]
# Time cutoff
_slice_max = _slice["episode_date"].max()
_slice = _slice[_slice["episode_date"] >= _slice_max - pd.Timedelta(days=LOOKBACK_DAYS)]
# Now count Amoxicillin
_slice_amox = _slice[_slice["antibiotic"] == ANTIBIOTIC]
# Dedup by samp_seq + antibiotic (matching _gen_compute_abx_rates)
if "samp_seq" in _slice_amox.columns:
    _known = _slice_amox[_slice_amox["samp_seq"].notna()].drop_duplicates(
        subset=["samp_seq", "antibiotic"], keep="first"
    )
    _unknown = _slice_amox[_slice_amox["samp_seq"].isna()]
    _slice_amox_dedup = pd.concat([_known, _unknown], ignore_index=True)
else:
    _slice_amox_dedup = _slice_amox

print(f"\n--- Simulated General Guidance (exact code path) ---")
print(f"  Max date in filtered slice: {_slice_max.date()}")
print(f"  Cutoff: {(_slice_max - pd.Timedelta(days=LOOKBACK_DAYS)).date()}")
print(f"  Amoxicillin N (before dedup): {len(_slice[_slice['antibiotic'] == ANTIBIOTIC])}")
print(f"  Amoxicillin N (after dedup):  {len(_slice_amox_dedup)}")
print(f"  Result: S={(_slice_amox_dedup['result_clean']=='S').sum()}, "
      f"R={(_slice_amox_dedup['result_clean']=='R').sum()}, "
      f"I={(_slice_amox_dedup['result_clean']=='I').sum()}")
