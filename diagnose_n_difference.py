"""
Diagnose why General Guidance and Personalised Guidance show different N
for the same filters (Organism=ENFA, Sample Type=Urine, Amoxicillin).

Usage:
    python diagnose_n_difference.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from backend.data_pipeline import load_config, load_and_prepare

cfg = load_config()
df_long = load_and_prepare(cfg)

# --- Constants ---
ORGANISM = "ENFA"  # organism_code
SAMPLE_TYPE = "Urine"
ANTIBIOTIC = "Amoxicillin"
HOSPITAL = "PRIVAT"
WARD = "GPR"
GENDER = "F"

# Find the episode date for M871092
sample_rows = df_long[df_long["samp_seq"] == "M871092"]
if len(sample_rows) == 0:
    # Try without M prefix or with different format
    sample_rows = df_long[df_long["samp_seq"].str.contains("871092", na=False)]

if len(sample_rows) > 0:
    episode_date = sample_rows.iloc[0]["episode_date"]
    print(f"M871092 episode_date: {episode_date}")
else:
    print("WARNING: M871092 not found in df_long")
    episode_date = pd.Timestamp("2025-06-15")  # fallback guess

today = pd.Timestamp("2026-05-12")

print(f"\nToday:         {today.date()}")
print(f"Episode date:  {episode_date.date() if hasattr(episode_date, 'date') else episode_date}")

# --- Base filter (organism + sample_type + antibiotic + released) ---
base_mask = (
    (df_long["organism_code"] == ORGANISM)
    & (df_long["sample_type"] == SAMPLE_TYPE)
    & (df_long["antibiotic"] == ANTIBIOTIC)
    & (df_long["released"])
)
base = df_long[base_mask].copy()
print(f"\nBase (ENFA + Urine + Amoxicillin + released): N = {len(base)}")

# --- Additional demographic filters ---
demo_mask = (
    base_mask
    & (df_long["hospital"] == HOSPITAL)
    & (df_long["ward"] == WARD)
    & (df_long["sex"] == GENDER)
)
demo = df_long[demo_mask].copy()
print(f"+ Hospital={HOSPITAL}, Ward={WARD}, Gender={GENDER}: N = {len(demo)}")

# --- Time windows ---
lookback_24m_from_today = today - pd.DateOffset(months=24)
lookback_24m_from_episode = episode_date - pd.DateOffset(months=24)

print(f"\n24 months back from today:        {lookback_24m_from_today.date()}")
print(f"24 months back from episode_date:  {lookback_24m_from_episode.date()}")

# --- General Guidance: 24m from today, all demographic filters ---
gen_mask = demo_mask & (df_long["episode_date"] >= lookback_24m_from_today)
gen = df_long[gen_mask]
print(f"\nGeneral Guidance (24m from today + all filters):  N = {len(gen)}")

# --- Personalised Guidance: 24m from episode_date ---
# Scenario A: with all demographic filters
pers_a_mask = demo_mask & (df_long["episode_date"] >= lookback_24m_from_episode)
pers_a = df_long[pers_a_mask]
print(f"Personalised (24m from episode + all filters):    N = {len(pers_a)}")

# Scenario B: broadened to organism+sample only (no demo filters)
pers_b_mask = base_mask & (df_long["episode_date"] >= lookback_24m_from_episode)
pers_b = df_long[pers_b_mask]
print(f"Personalised (24m from episode + org+sample):     N = {len(pers_b)}")

# Scenario C: 24m from today, organism+sample only
pers_c_mask = base_mask & (df_long["episode_date"] >= lookback_24m_from_today)
pers_c = df_long[pers_c_mask]
print(f"Personalised (24m from today + org+sample):       N = {len(pers_c)}")

# --- Also check: does Personalised exclude the current episode? ---
# feature_engineering uses strict < for prior history, but cohort should include current
pers_excl_mask = base_mask & (
    df_long["episode_date"] >= lookback_24m_from_episode
) & (df_long["episode_date"] < episode_date)
pers_excl = df_long[pers_excl_mask]
print(f"Personalised (24m from episode, EXCLUDING current episode): N = {len(pers_excl)}")

# --- Date range analysis ---
print(f"\n{'='*60}")
print("Date distribution of base set (ENFA + Urine + Amoxicillin):")
print(f"  Min date: {base['episode_date'].min().date()}")
print(f"  Max date: {base['episode_date'].max().date()}")
print(f"\n  Records by year-month (last 36 months):")
cutoff_36m = today - pd.DateOffset(months=36)
recent = base[base["episode_date"] >= cutoff_36m].copy()
recent["ym"] = recent["episode_date"].dt.to_period("M")
print(recent.groupby("ym").size().to_string())

# --- Vancomycin check ---
print(f"\n{'='*60}")
print("Vancomycin availability for ENFA + Urine:")
vanc_base = (
    (df_long["organism_code"] == ORGANISM)
    & (df_long["sample_type"] == SAMPLE_TYPE)
    & (df_long["antibiotic"] == "Vancomycin")
    & (df_long["released"])
)
vanc_all = df_long[vanc_base]
print(f"  All time: N = {len(vanc_all)}")

vanc_24m_today = df_long[vanc_base & (df_long["episode_date"] >= lookback_24m_from_today)]
print(f"  24m from today: N = {len(vanc_24m_today)}")

vanc_24m_ep = df_long[vanc_base & (df_long["episode_date"] >= lookback_24m_from_episode)]
print(f"  24m from episode: N = {len(vanc_24m_ep)}")

# With demographic filters
vanc_demo = (
    vanc_base
    & (df_long["hospital"] == HOSPITAL)
    & (df_long["ward"] == WARD)
    & (df_long["sex"] == GENDER)
)
vanc_demo_24m = df_long[vanc_demo & (df_long["episode_date"] >= lookback_24m_from_today)]
print(f"  24m from today + Hospital+Ward+Gender: N = {len(vanc_demo_24m)}")