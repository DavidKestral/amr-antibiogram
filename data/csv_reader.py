import pandas as pd
import os

data_dir = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Load source files
# ---------------------------------------------------------------------------

# Microsens_all – strip leading/trailing whitespace from column names and values.
microsens = pd.read_csv(os.path.join(data_dir, 'Microsens_all.Csv'))
microsens.columns = microsens.columns.str.strip()
for col in microsens.select_dtypes(include='object').columns:
    microsens[col] = microsens[col].str.strip()

# sampseq – build join key: Letter + SampleSequenceNumber (concatenated as strings)
#   e.g. Letter='M', SampleSequenceNumber=700582  →  'M700582'
sampseq = pd.read_csv(os.path.join(data_dir, 'sampseq.Csv'))
sampseq['SampSeq_key'] = (
    sampseq['Letter'].astype(str) + sampseq['SampleSequenceNumber'].astype(str)
)

# epe – contains Patient_no (links to ant_pat) and Epno (used as Episode value)
epe = pd.read_csv(os.path.join(data_dir, 'epe.Csv'))

# ant_pat – contains Patient_No (= epe.Patient_no), Sex, Dob
ant_pat = pd.read_csv(os.path.join(data_dir, 'ant_pat.Csv'))

# ---------------------------------------------------------------------------
# Join 1: Microsens_all → sampseq
#   Microsens_all.SampSeq = sampseq.Letter + sampseq.SampleSequenceNumber
#   Brings in: EpisodeKey (needed for join 2)
# ---------------------------------------------------------------------------
pre = len(microsens)
merged = microsens.merge(
    sampseq[['SampSeq_key', 'EpisodeKey']],
    left_on='SampSeq',
    right_on='SampSeq_key',
    how='left'
).drop(columns=['SampSeq_key'])
matched_j1 = merged['EpisodeKey'].notna().sum()
print(f"[Join 1] Microsens rows: {pre}  →  matched via SampSeq: {matched_j1}")

# ---------------------------------------------------------------------------
# Join 2: sampseq → epe
#   sampseq.EpisodeKey = epe.Epno
#   Brings in: Episode (= epe.Epno), Patient_no (needed for join 3)
#
#   NOTE: sampseq.EpisodeKey is an integer; epe.Epno is alphanumeric
#   (e.g. '66P660673').  Both sides are cast to str for the join.
#   If matches are 0, verify that EpisodeKey and Epno share the same
#   identifier space in your source system.
# ---------------------------------------------------------------------------
merged['EpisodeKey'] = merged['EpisodeKey'].astype(str)
epe['Epno'] = epe['Epno'].astype(str)

merged = merged.merge(
    epe[['Epno', 'Patient_no']],
    left_on='EpisodeKey',
    right_on='Epno',
    how='left'
).rename(columns={'Epno': 'Episode'}).drop(columns=['EpisodeKey'])
matched_j2 = merged['Episode'].notna().sum()
print(f"[Join 2] Matched via EpisodeKey → Epno: {matched_j2} / {pre}")

# ---------------------------------------------------------------------------
# Join 3: epe → ant_pat
#   epe.Patient_no = ant_pat.Patient_No
#   Brings in: patientkey (= ant_pat.Patient_No), Sex, DOB (= ant_pat.Dob)
# ---------------------------------------------------------------------------
merged = merged.merge(
    ant_pat[['Patient_No', 'Sex', 'Dob']],
    left_on='Patient_no',
    right_on='Patient_No',
    how='left'
).drop(columns=['Patient_no'])

merged = merged.rename(columns={
    'Patient_No': 'patientkey',
    'Dob': 'DOB',
})
matched_j3 = merged['patientkey'].notna().sum()
print(f"[Join 3] Matched via Patient_no → Patient_No: {matched_j3} / {pre}")

# ---------------------------------------------------------------------------
# Save result
# ---------------------------------------------------------------------------
output_path = os.path.join(data_dir, 'microsens_enriched.csv')
merged.to_csv(output_path, index=False)

print()
print(f"Output: {output_path}")
print(f"Shape:  {merged.shape}")
print()
print(merged[['SampSeq', 'Episode', 'patientkey', 'Sex', 'DOB']].head(10))
