"""
Diagnose why General Guidance shows N=267 when the max possible
(released + unreleased) is only 227.

Usage:
    python diagnose_n_gap_v3.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from backend.data_pipeline import load_config, load_and_prepare

cfg = load_config()
df = load_and_prepare(cfg)

today = pd.Timestamp.today().normalize()
lookback = today - pd.DateOffset(months=24)

ORGANISM = "ENFA"
SAMPLE_TYPE = "Urine"
ANTIBIOTIC = "Amoxicillin"
HOSPITAL = "PRIVAT"
WARD_UPPER = "GPR"
GENDER = "F"

# --- Check 1: Does General Guidance normalise ward BEFORE or AFTER filtering? ---
# Without normalisation
raw_mask = (
    (df["organism_code"] == ORGANISM)
    & (df["sample_type"] == SAMPLE_TYPE)
    & (df["antibiotic"] == ANTIBIOTIC)
    & (df["hospital"] == HOSPITAL)
    & (df["ward"] == WARD_UPPER)
    & (df["sex"] == GENDER)
    & (df["episode_date"] >= lookback)
)
print(f"Raw ward='GPR' (exact, no normalisation):  N = {len(df[raw_mask])}")

# With normalised ward column
df_norm = df.copy()
df_norm["ward"] = df_norm["ward"].str.strip().str.upper()
df_norm["hospital"] = df_norm["hospital"].str.strip().str.upper()

norm_mask = (
    (df_norm["organism_code"] == ORGANISM)
    & (df_norm["sample_type"] == SAMPLE_TYPE)
    & (df_norm["antibiotic"] == ANTIBIOTIC)
    & (df_norm["hospital"] == HOSPITAL)
    & (df_norm["ward"] == WARD_UPPER)
    & (df_norm["sex"] == GENDER)
    & (df_norm["episode_date"] >= lookback)
)
print(f"Normalised ward='GPR' (after .upper()):    N = {len(df_norm[norm_mask])}")

# --- Check 2: Does General Guidance count per-row or per-episode? ---
norm_subset = df_norm[norm_mask]
print(f"\nUnique samp_seq:   {norm_subset['samp_seq'].nunique()}")
print(f"Unique episode_id: {norm_subset['episode_id'].nunique()}")
print(f"Total rows:        {len(norm_subset)}")

# --- Check 3: Are there duplicate antibiotic rows per episode? ---
dupes = norm_subset.groupby(["samp_seq", "antibiotic"]).size()
multi = dupes[dupes > 1]
print(f"\nSamp_seqs with >1 Amoxicillin row: {len(multi)}")
if len(multi) > 0:
    print("Examples:")
    for idx in multi.head(5).index:
        samp = idx[0]
        rows = norm_subset[norm_subset["samp_seq"] == samp][
            ["samp_seq", "episode_id", "episode_date", "antibiotic",
             "result_clean", "released", "ward", "hospital"]
        ]
        print(rows.to_string())
        print()

# --- Check 4: Hospital casing variants ---
print(f"\n--- Hospital casing variants for 'PRIVAT' ---")
privat_variants = df[df["hospital"].str.strip().str.upper() == "PRIVAT"]["hospital"].unique()
print(f"Variants: {privat_variants}")

# --- Check 5: What does _gen_compute_abx_rates actually receive? ---
# Simulate: does dashboard.py normalise _df_long before passing to _gen_*?
print(f"\n--- Checking if dashboard normalises _df_long ---")
print(f"Raw ward unique values containing 'gpr' (case-insensitive):")
gpr_variants = df[df["ward"].str.strip().str.upper() == "GPR"]["ward"].unique()
print(f"  {gpr_variants}")
for v in gpr_variants:
    n = len(df[
        (df["organism_code"] == ORGANISM)
        & (df["sample_type"] == SAMPLE_TYPE)
        & (df["antibiotic"] == ANTIBIOTIC)
        & (df["hospital"].str.strip().str.upper() == HOSPITAL)
        & (df["ward"] == v)
        & (df["sex"] == GENDER)
        & (df["episode_date"] >= lookback)
    ])
    print(f"    ward='{v}': N = {n}")

# --- Check 6: Total across all GPR variants ---
all_gpr = df[
    (df["organism_code"] == ORGANISM)
    & (df["sample_type"] == SAMPLE_TYPE)
    & (df["antibiotic"] == ANTIBIOTIC)
    & (df["hospital"].str.strip().str.upper() == HOSPITAL)
    & (df["ward"].str.strip().str.upper() == WARD_UPPER)
    & (df["sex"] == GENDER)
    & (df["episode_date"] >= lookback)
]
print(f"\nTotal across all GPR casing variants + all PRIVAT variants: N = {len(all_gpr)}")
print(f"  Released: {(all_gpr['released']==True).sum()}")
print(f"  Unreleased: {(all_gpr['released']==False).sum()}")

# --- Check 7: Does General Guidance maybe NOT filter by gender? ---
no_gender = df_norm[
    (df_norm["organism_code"] == ORGANISM)
    & (df_norm["sample_type"] == SAMPLE_TYPE)
    & (df_norm["antibiotic"] == ANTIBIOTIC)
    & (df_norm["hospital"] == HOSPITAL)
    & (df_norm["ward"] == WARD_UPPER)
    & (df_norm["episode_date"] >= lookback)
]
print(f"\nWithout gender filter (normalised): N = {len(no_gender)}")
print(f"  Released: {(no_gender['released']==True).sum()}")