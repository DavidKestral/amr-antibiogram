"""
Diagnose remaining N gap: General (267) vs Personalised (214)
for ENFA + Urine + Amoxicillin + PRIVAT + GPR + Female

Usage:
    python diagnose_n_gap_v2.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from backend.data_pipeline import load_config, load_and_prepare

cfg = load_config()
df = load_and_prepare(cfg)

# Normalise casing (matching the fix)
df["ward"] = df["ward"].str.strip().str.upper()
df["hospital"] = df["hospital"].str.strip().str.upper()

ORGANISM = "ENFA"
SAMPLE_TYPE = "Urine"
ANTIBIOTIC = "Amoxicillin"
HOSPITAL = "PRIVAT"
WARD = "GPR"
GENDER = "F"

today = pd.Timestamp.today().normalize()
lookback = today - pd.DateOffset(months=24)

print(f"Today (normalised):  {today.date()}")
print(f"Lookback cutoff:     {lookback.date()}")

# --- Base filter (organism + sample_type + antibiotic + demographic) ---
demo_mask = (
    (df["organism_code"] == ORGANISM)
    & (df["sample_type"] == SAMPLE_TYPE)
    & (df["antibiotic"] == ANTIBIOTIC)
    & (df["hospital"] == HOSPITAL)
    & (df["ward"] == WARD)
    & (df["sex"] == GENDER)
    & (df["episode_date"] >= lookback)
)

# --- Split by released ---
all_rows = df[demo_mask]
released_only = df[demo_mask & (df["released"] == True)]
unreleased_only = df[demo_mask & (df["released"] == False)]

print(f"\n--- ENFA + Urine + Amoxicillin + PRIVAT + GPR + F (24m from today) ---")
print(f"All rows (released + unreleased):  N = {len(all_rows)}")
print(f"Released only:                     N = {len(released_only)}")
print(f"Unreleased only:                   N = {len(unreleased_only)}")

# --- Check result_clean distribution ---
print(f"\nAll rows - result_clean distribution:")
print(all_rows["result_clean"].value_counts().to_string())

print(f"\nReleased - result_clean distribution:")
print(released_only["result_clean"].value_counts().to_string())

# --- Check if General Guidance uses result_clean filter ---
# Some implementations only count S + R (exclude I, empty, etc.)
sr_mask = all_rows["result_clean"].isin(["S", "R"])
sr_released = released_only["result_clean"].isin(["S", "R"])
print(f"\nAll rows with result_clean in (S, R):       N = {sr_mask.sum()}")
print(f"Released with result_clean in (S, R):        N = {sr_released.sum()}")

# --- Also check: does General Guidance filter on result_clean at all? ---
# It might count all non-null results
non_null = all_rows["result_clean"].notna() & (all_rows["result_clean"] != "")
non_null_released = released_only["result_clean"].notna() & (released_only["result_clean"] != "")
print(f"\nAll rows with non-null result_clean:         N = {non_null.sum()}")
print(f"Released with non-null result_clean:          N = {non_null_released.sum()}")

# --- Check episode_date range ---
print(f"\nDate range (all rows):     {all_rows['episode_date'].min().date()} to {all_rows['episode_date'].max().date()}")
print(f"Date range (released):     {released_only['episode_date'].min().date()} to {released_only['episode_date'].max().date()}")

# --- Cross-check: what does _gen_compute_abx_rates likely see? ---
# Check if it uses organism vs organism_code
print(f"\n--- Organism column check ---")
enfa_organisms = df[df["organism_code"] == ORGANISM]["organism"].unique()
print(f"organism_code='ENFA' maps to organism=: {enfa_organisms}")

# Does General Guidance filter on organism or organism_code?
# Check both
org_full_mask = (
    (df["organism"].isin(enfa_organisms))
    & (df["sample_type"] == SAMPLE_TYPE)
    & (df["antibiotic"] == ANTIBIOTIC)
    & (df["hospital"] == HOSPITAL)
    & (df["ward"] == WARD)
    & (df["sex"] == GENDER)
    & (df["episode_date"] >= lookback)
)
print(f"Filter by organism (full name):    N = {df[org_full_mask].sum() if False else len(df[org_full_mask])}")
print(f"Filter by organism_code ('ENFA'):  N = {len(all_rows)}")

# --- Final: what about the 'pending' mock samples? ---
print(f"\n--- Pending sample check ---")
print(f"Unique samp_seq in all_rows: {all_rows['samp_seq'].nunique()}")
# The mock marks newest 10% as pending — are those included?