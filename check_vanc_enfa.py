import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from backend.data_pipeline import load_config, load_and_prepare

cfg = load_config()
df = load_and_prepare(cfg)

# Check Vancomycin + ENFA + Urine
mask = (
    (df["organism_code"] == "ENFA")
    & (df["sample_type"] == "Urine")
    & (df["antibiotic"] == "Vancomycin")
    & (df["released"])
)
subset = df[mask]
print(f"ENFA + Urine + Vancomycin (released): N = {len(subset)}")
if len(subset) > 0:
    print(subset[["episode_date", "result_clean", "hospital", "ward"]].head(20))
else:
    # Maybe different antibiotic name?
    vanc_names = df[df["antibiotic"].str.contains("vanc", case=False, na=False)]["antibiotic"].unique()
    print(f"Vancomycin-like antibiotic names in data: {vanc_names}")

    # Maybe organism_code vs organism mismatch?
    enfa_rows = df[df["organism_code"] == "ENFA"]
    enfa_abx = enfa_rows["antibiotic"].unique()
    print(f"\nAll antibiotics tested for ENFA: {sorted(enfa_abx)}")

# Now check what cohort_recommendation sees
print(f"\n--- What does cohort_recommendation use? ---")
from backend.cohort_recommendation import recommend_personalised
# Check if it uses organism_code or organism (full name)
enfa_full = df[df["organism_code"] == "ENFA"]["organism"].unique()
print(f"ENFA full organism names: {enfa_full}")