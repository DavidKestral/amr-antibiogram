# CONTEXT.md
# AMR Lab Decision-Support Tool — Full Project Context
# Last updated: May 2026 (schema confirmed from Microsens_all.Csv export + vt_ant/vt_org/vt_orgrq/vt_orgat/vt_orgrs/vt_audit SQL schemas)

---

## 1. Project Purpose

You are helping adapt and extend the open-source research project
`clinicalml/amr-uti-stm` (GitHub) into a **commercial antimicrobial
stewardship (AMS) decision-support tool** for hospital microbiology labs
in Melbourne, Australia.

This is NOT a research project and NOT a Clinical Decision Support (CDS)
device — it is a **laboratory reference tool** for lab scientists and
microbiologists. It does not make clinical prescribing decisions and is
not subject to FDA/TGA medical device regulatory compliance.

It is a commercial product to be sold to hospitals as a SaaS module.
It must be:
- Clinically defensible (peer-reviewed methodology)
- Explainable (traceable to raw cohort counts, not black-box ML)
- Aligned with Australian hospital microbiology workflows (NSQHS Standard 3)
- Operated by laboratory scientists/microbiologists, not prescribing clinicians

---

## 2. What the Original Repo Does (Starting Point)

- Predicts antibiotic susceptibility for **uncomplicated UTIs only** (the original scope)
- Uses XGBoost, one model per antibiotic
- Features: patient demographics (age, sex), care setting
  (inpatient/outpatient), prior culture resistance results
- Labels: binary Susceptible (S) vs Non-Susceptible (R/I)
- Static, hardcoded antibiotic list limited to UTI-relevant drugs

> **This tool extends the original scope** to cover **all infection types
> and sample types** present in the LIS data (urine, blood, wound,
> respiratory, swabs, and others), across all organisms and antibiotics
> tested — not UTI only.

> **This tool extends the original scope** to cover **all infection types
> and sample types** present in the LIS data (urine, blood, wound,
> respiratory, swabs, and others), across all organisms and antibiotics
> tested, not UTI only.

---

## 3. What We Are Building (Commercial Extension)

A **multi-site, multi-organism, multi-antibiotic AMR prediction and
antibiotic recommendation engine**.

---

## 4. Data Sources & Schema

### 4.1 Primary File: Microsens_all.csv
- **Unit of analysis: SampSeq** (not Episode)
- One row per SampSeq
- One column per antibiotic result (WIDE FORMAT)
- One Episode can have multiple SampSeqs
- Each SampSeq is specific to ONE organism, ONE test type, ONE site

#### Actual column names (confirmed from export file):
| Raw column    | Canonical name    | Notes |
|---------------|-------------------|-------|
| `patientkey`  | `patient_id`      | Numeric but exported with comma-formatting (e.g. "2,671,251") — strip commas on load |
| `Epsiode`     | `episode_id`      | Typo in export (missing 's'). Alphanumeric, e.g. "22P122356" |
| `Date`        | `episode_date`    | D/MM/YYYY format — parse with `dayfirst=True` |
| `DOB`         | `dob`             | D/MM/YYYY — compute `age = (episode_date - dob).dt.days / 365.25` |
| `Sex`         | `sex`             | 'F' / 'M' |
| `Hosp`        | `hospital`        | Hospital code, e.g. 'SVH' |
| `Ward`        | `ward`            | Ward identifier |
| `Site`        | `site`            | Collection site code — see site→sample_type mapping (Section 4.7) |
| `Organism`    | `organism_code`   | Short code (e.g. 'ESCO', 'STAU') — map to full name via vt_org.description |
| `Category`    | `organism_category` | Broad category code (e.g. 'GNR', 'BHS') — can be empty |
| `SampSeq`     | `samp_seq`        | Unique sample ID, e.g. 'M713105' |
| `Rep.`        | `rep_code`        | Microsens report/release code — encoding unknown; do NOT use as feature |
| `Doctor`      | `doctor_flag`     | Y/N — doctor notification flag |
| `Unit`        | `unit`            | Unit (often empty) |
| `[abx cols]`  | `antibiotic_code` | One column per antibiotic, named by LIS code (e.g. PEN, Amx, CIPR, MERO) |

**NOTE — no `age` column**: must be derived: `age = (episode_date - dob).dt.days / 365.25`

**NOTE — no `sample_type` column**: must be derived from `Site` via configurable mapping (Section 4.7)

#### Antibiotic column naming:
Columns are named by the LIS short code, NOT the human-readable drug name.
Two formats observed:
- Short alphabetic codes: `PEN`, `Amx`, `AUGM`, `CLIN`, `TIME`, `PITA`, `FLUC`,
  `CEF11`, `CN1`, `CEF6`, `VANC`, `TETR`, `CIPR`, `Ofl`, `NORF`, `MERO`
- Zero-padded numeric codes: `0000000026` (Ampicillin), `0000000028` (Cephalexin),
  `0000000062` (Cefaclor), `0000000024` (Chloramphenicol) — confirmed from Antibiotics table.csv

All codes resolve via `data/antibiotic_lookup.csv` (populated from Antibiotics table.csv).
The full system contains ~130 antibiotic codes; only a subset appear in any one export.
Always normalise antibiotic codes to **lowercase, stripped** for joins.

#### Duplicate / alias codes to be aware of:
| Group | Codes that map to the same drug | Canonical to use |
|---|---|---|
| Meropenem | `MERO`, `0000000081` | `MERO` |
| Ceftriaxone | `CEF8`, `CEF9`, `CEF10` | `CEF10` |
| Cefotaxime | `CEF2`, `CEF12`, `CEF20` | `CEF12` |
| Cefazolin | `CEF4`, `CEF11` | `CEF11` |
| Amox/Clav | `AUGM`, `0000000029`, `0000000056`, `0000000064`, `0000000088` | `AUGM` |
| Penicillin | `PEN`, `PEN1`, `PENC`, `PENI`, `PENN`, `PENO`, `PO`, `0000000047` | `PEN` |
| Nitrofurantoin | `NIT`, `NITR`, `0000000039` | `NITR` |
| Trimethoprim/Sulfa | `COTR`, `T`+`Sx`, `0000000054`, `0000000061`, `0000000087`, `0000000091` | `COTR` |
| Gentamicin (std) | `GENT`, `CN1` | `GENT` |
| Ertapenem | `ERTA`, `etp` | `ERTA` |
| Fosfomycin | `FOSF`, `fos03`, `fos06` | `FOSF` |

Store a canonical alias map at `data/antibiotic_aliases.csv` (columns: `code`, `canonical_code`).
Apply alias resolution BEFORE any feature engineering or model training to ensure
prior resistance features aggregate across alias codes correctly.

**NOTE — code `0000000092`** (`INPUT_TYPE=REVERSE`) and **`123123123`** (`test`) are
non-clinical system codes. Filter these out on load: drop any antibiotic column whose
code resolves to a description containing 'INPUT_TYPE' or 'test'.

#### Result values:
| Value | Meaning |
|-------|---------|
| `R`   | Resistant + Released |
| `r`   | Resistant + Not Released |
| `S`   | Susceptible + Released |
| `s`   | Susceptible + Not Released |
| `I`   | Intermediate + Released |
| `i`   | Intermediate + Not Released |
| `-`   | Not tested / not applicable — treat as NaN, drop on melt |

### 4.2 Released Result Encoding (NO separate released_flag column)
Release status is encoded IN the result value itself using CASE:
  R = Resistant   + Released   (sent to doctor)
  r = Resistant   + Not Released (overridden/suppressed)
  S = Susceptible + Released
  s = Susceptible + Not Released
  I = Intermediate + Released
  i = Intermediate + Not Released

Derive two columns immediately after loading:
  df['released'] = df['result'].str.isupper()
  df['result_clean'] = df['result'].str.upper()  # R / S / I

### 4.3 Polymicrobial Episodes
One episode CAN have multiple organisms (polymicrobial).
The model provides ONE prediction PER organism (per SampSeq).
Do not merge or deduplicate organisms within an episode.

### 4.4 MIC Data — EXCLUDED FROM V1
MIC values are available in a separate file ('PatientHistoric.csv')
but CANNOT currently be linked to SampSeq (join key not yet identified).

EXCLUDE ALL MIC features from V1:
  prior_MIC_last_90d, prior_MIC_max_1y, prior_MIC_mean_1y,
  mic_log2, mic_censored_high, mic_censored_low

These will be added in V2 once the join key is identified.
Do NOT build any MIC feature engineering code in V1.

### 4.5 PatientHistoric.csv — Future Use Only
Contains: sensitivity, MIC, cutoff, isolate number, organism count
per patient (one row per antibiotic result, long format).
NOT used in V1. Reserved for future MIC feature integration.

---

### 4.6 LIS Database Schema (c-treeACE via ODBC)
These are the live source tables. The LiveDataProvider will query these.
All tables are in schema `admin`.

#### vt_ant — Antibiotic reference table
| Column          | Type           | Notes |
|-----------------|----------------|-------|
| `key`           | integer        | PK — antibiotic internal ID |
| `code`          | char(10)       | Short code (e.g. 'PEN', 'CIPR') — matches CSV column headers |
| `description`   | char(50)       | Full antibiotic name (e.g. 'Penicillin', 'Ciprofloxacin') |
| `shortname`     | char(15)       | Abbreviated name |
| `reportname`    | char(15)       | Name used on lab reports |
| `isstandard`    | bit            | Standard panel flag |
| `externalcode`  | char(16)       | External system code |
| `loinccode`     | char(20)       | LOINC code |

#### vt_org — Organism reference table
| Column                  | Type     | Notes |
|-------------------------|----------|-------|
| `key`                   | integer  | PK — organism internal ID |
| `code`                  | char(10) | Short code (e.g. 'ESCO', 'STAU') — matches `Organism` column in CSV |
| `description`           | char(50) | Full organism name (e.g. 'Escherichia coli', 'Staphylococcus aureus') |
| `shortname`             | char(15) | Abbreviated name |
| `primarycategorykey`    | integer  | FK → category table |
| `secondarycategorykey`  | integer  | FK → category table |
| `organismtype`          | tinyint  | Organism type code |
| `isreleasable`          | bit      | Whether organism results can be released |

#### vt_orgrq — Organism request (isolate level)
| Column                | Type        | Notes |
|-----------------------|-------------|-------|
| `key`                 | integer     | PK — organism request ID |
| `organismkey`         | integer     | FK → vt_org.key |
| `organismresultkey`   | integer     | FK → result set |
| `isolatenumber`       | smallint    | Isolate number |
| `released`            | bit         | **RELEASED FLAG** (separate column in live DB) |
| `isfinal`             | bit         | Final result flag |
| `ispreliminary`       | bit         | Preliminary result flag |
| `outstanding`         | bit         | Outstanding (not yet complete) |
| `edited`              | bit         | Result was edited |
| `organismcount`       | char(20)    | Colony count |
| `vitekbionumber`      | char(20)    | Vitek ID number |
| `organismprobability` | char(8)     | MALDI-TOF identification probability |

**IMPORTANT**: In the live DB, `released` is a separate bit field here.
In the CSV export, release status is encoded in the CASE of the result character.
The MockDataProvider uses CSV case-encoding; the LiveDataProvider uses this bit field.

#### vt_orgat — Organism antibiotic test result (per isolate + antibiotic)
| Column               | Type     | Notes |
|----------------------|----------|-------|
| `key`                | integer  | PK |
| `antibiotickey`      | integer  | FK → vt_ant.key |
| `organismrequestkey` | integer  | FK → vt_orgrq.key |
| `deviceid`           | tinyint  | Automated instrument ID (0 = manual) |
| `manualid`           | tinyint  | Manual entry ID |
| `sensitivity`        | tinyint  | Result: encoded R/S/I as integer |
| `mic`                | char(10) | MIC value (e.g. '<=0.25') |
| `cutoff`             | char(10) | Breakpoint cutoff |

#### vt_orgrs — Organism result set (patient→result link)
| Column       | Type      | Notes |
|--------------|-----------|-------|
| `key`        | integer   | PK |
| `patientkey` | integer   | FK → patient table |
| `resultkey`  | integer   | FK → result/episode table |

#### vt_audit — Audit trail of result edits
| Column        | Type        | Notes |
|---------------|-------------|-------|
| `episodekey`  | integer     | FK → episode |
| `resultkey`   | integer     | FK → result |
| `isolate`     | smallint    | Isolate number |
| `description` | char(30)    | Field that was changed |
| `name`        | char(15)    | Who changed it |
| `oldvalue`    | char(10)    | Previous value (e.g. 'S') |
| `newvalue`    | char(10)    | New value (e.g. 'r') |
| `auditaction` | tinyint     | Action type |

**V2 potential**: vt_audit can be used to detect discordance in the live system
(old released result vs new suppressed result for same isolate+antibiotic).
In V1 CSV, discordance is detected from case-encoded result values within same SampSeq.

---

### 4.7 Site → Sample Type Mapping
`Site` in the CSV is a raw LIS collection site code. It must be mapped to the
`sample_type` categories used in model training (Urine, Blood, Respiratory,
Stool, Fluid, Wound, Other).

Store mapping at: `data/site_to_sample_type.csv`
Columns: `site_code`, `sample_type`

Known examples from CSV export:
| site_code (raw) | sample_type  | Notes |
|-----------------|--------------|-------|
| Urine           | Urine        | |
| Faeces          | Stool        | |
| Fluid           | Fluid        | |
| Sputum          | Respiratory  | |
| swab / Swab     | Wound        | Case-insensitive match |
| Intrav          | Blood        | Intravenous line / blood |
| Gastri          | Other        | GI/gastric aspirate |
| CSF             | Other        | |
| ??????          | Other        | Unknown/garbled codes → Other |

This mapping is hospital-configurable. Load at runtime — do NOT hardcode.
Apply case-insensitive, strip-whitespace matching when joining.

---

## 5. Data Preparation Pipeline

### Step 0: Load and rename columns
  # Read CSV with correct dtypes
  df = pd.read_csv('Microsens_all.Csv', dtype=str)

  # Fix typo in episode column
  df = df.rename(columns={'Epsiode': 'episode_id'})

  # Strip comma-formatting from patientkey ("2,671,251" → "2671251")
  df['patient_id'] = df['patientkey'].str.replace(',', '', regex=False)

  # Parse dates (D/MM/YYYY format)
  df['episode_date'] = pd.to_datetime(df['Date'], dayfirst=True)
  df['dob']          = pd.to_datetime(df['DOB'],  dayfirst=True)

  # Derive age in years at time of episode
  df['age'] = (df['episode_date'] - df['dob']).dt.days / 365.25

  # Rename remaining identity columns to canonical names
  df = df.rename(columns={
      'SampSeq':   'samp_seq',
      'Sex':       'sex',
      'Hosp':      'hospital',
      'Ward':      'ward',
      'Organism':  'organism_code',
      'Category':  'organism_category',
      'Site':      'site',
      'Rep.':      'rep_code',   # retain but do not use as feature
      'Doctor':    'doctor_flag',
      'Unit':      'unit',
  })

  # Derive sample_type from site via configurable lookup
  site_map = pd.read_csv('data/site_to_sample_type.csv')
  site_map['site_code'] = site_map['site_code'].str.strip().str.lower()
  df['site_lower'] = df['site'].str.strip().str.lower()
  df = df.merge(site_map, left_on='site_lower', right_on='site_code', how='left')
  df['sample_type'] = df['sample_type'].fillna('Other')

  # Resolve organism code → full name via vt_org lookup
  # (CSV: use local lookup table; live DB: join vt_org)
  org_map = pd.read_csv('data/organism_lookup.csv')   # code, description
  org_map['code'] = org_map['code'].str.strip()
  df = df.merge(org_map[['code','description']].rename(columns={'description':'organism'}),
                left_on='organism_code', right_on='code', how='left')
  df['organism'] = df['organism'].fillna(df['organism_code'])  # fallback to code

  # Resolve antibiotic column codes → full names (for display + AWaRe lookup)
  # Handled later during melt step via ant_map
  ant_map = pd.read_csv('data/antibiotic_lookup.csv')  # code, description

### Step 1: Identify and melt antibiotic columns
  # The non-antibiotic columns (identity columns)
  id_cols = ['patient_id', 'episode_id', 'samp_seq', 'episode_date',
             'dob', 'age', 'sex', 'hospital', 'ward',
             'sample_type', 'site', 'organism_code', 'organism',
             'organism_category', 'rep_code', 'doctor_flag', 'unit',
             'patientkey', 'Date', 'DOB', 'site_lower', 'site_code']

  # Antibiotic columns = all columns not in id_cols
  abx_cols = [c for c in df.columns if c not in id_cols]

  df_long = df.melt(
      id_vars=[c for c in id_cols if c in df.columns],
      value_vars=abx_cols,
      var_name='antibiotic_code',
      value_name='result'
  )

  # Drop not-tested rows (dash = not applicable)
  df_long = df_long[df_long['result'].str.strip() != '-']
  df_long = df_long.dropna(subset=['result'])

  # Resolve antibiotic code → full name
  ant_map['code_lower'] = ant_map['code'].str.strip().str.lower()
  df_long['abx_code_lower'] = df_long['antibiotic_code'].str.strip().str.lower()
  df_long = df_long.merge(
      ant_map[['code_lower','description']].rename(columns={'description':'antibiotic'}),
      left_on='abx_code_lower', right_on='code_lower', how='left'
  )
  df_long['antibiotic'] = df_long['antibiotic'].fillna(df_long['antibiotic_code'])  # fallback

### Step 2: Derive released and result_clean columns
  df_long['released']     = df_long['result'].str.strip().str[0].str.isupper()
  df_long['result_clean'] = df_long['result'].str.strip().str[0].str.upper()
  # Guard: keep only valid result characters
  df_long = df_long[df_long['result_clean'].isin(['R', 'S', 'I'])]

### Step 3: Derive binary label (for released rows only)
  Label = 0 if result_clean == 'S'
  Label = 1 if result_clean in ['R', 'I']  (Non-Susceptible)
  Only rows where released == True are used as training labels.

### Step 4: Lookup tables to create (one-time setup)
  data/antibiotic_lookup.csv    — columns: code, description (populated from Antibiotics table.csv)
  data/antibiotic_aliases.csv  — columns: code, canonical_code (deduplicates alias codes)
  data/organism_lookup.csv     — columns: code, description (from vt_org export)
  data/site_to_sample_type.csv — columns: site_code, sample_type (manually curated)

---

## 6. Feature Engineering

Compute ALL features BEFORE the train/val/test split.
Sort by `patient_id` then `episode_date` (ascending) before computing
any rolling/lookback features to ensure temporal integrity.
Use `antibiotic` (full name resolved from vt_ant) — NOT `antibiotic_code` — as the
feature column name and model key. This ensures AWaRe and drug-class lookups work correctly.

### 6.1 Prior Resistance — Same Antibiotic
Using released == True results from PRIOR episodes only:
  prior_{abx}_R_90d: any released R in last 90 days
  prior_{abx}_R_1y:  any released R in last 1 year

### 6.2 Prior Resistance — Antibiotic Class (Cross-resistance)
Using released == True results from PRIOR episodes only.
Build AWaRe/EUCAST-based drug class mapping (see Section 8).
  prior_class_{class_name}_R_1y: any R to any drug in same class
  Example classes: fluoroquinolones, cephalosporins_3g,
                   carbapenems, aminoglycosides, penicillins,
                   glycopeptides, folate_inhibitors, tetracyclines

Cross-antibiotic resistance MUST be included as features
inside each (sample_type, antibiotic) model.
For example, when training (Urine, Ciprofloxacin):
  include prior_trimethoprim_R_90d,
          prior_class_fluoroquinolone_R_1y,
          prior_ceftriaxone_R_1y

### 6.3 Prior MDR Flag
Using released == True results from PRIOR episodes only.
  prior_MDR_flag_1y: True if organism was resistant to ≥3 DISTINCT
  drug classes in any single prior episode within last 1 year.
  MDR is based on RELEASED results ONLY.

### 6.4 Discordance Flag
Uses BOTH released and unreleased results.
Discordance is flagged WITHIN THE SAME prior SampSeq (episode),
NOT across different episodes.
  prior_discordant_flag_1y: True if, in any prior SampSeq within
  last year, the SAME antibiotic had one released result (e.g. S)
  and one unreleased result (e.g. r) that conflict.
  Clinical meaning: heteroresistance signal.

### 6.5 MIC Features — EXCLUDED FROM V1
See Section 4.4. Do not implement.

### 6.6 Demographic & Context Features
  age, sex, ward, sample_type, site (all as categoricals)
  days_since_last_culture (NaN if first episode for this patient)
  prior_hospitalisation_count (if available)

---

## 7. Model Architecture

### 7.1 Model Granularity
Train ONE XGBoost model per (sample_type, antibiotic) pair.
Do NOT merge models across antibiotics or sample types.
Organism is a FEATURE, not a split dimension.

### 7.2 Dynamic Antibiotic List
At training time, only train a model for a given antibiotic if it has
≥100 TOTAL released results (R + S + I combined) for that sample_type.
This threshold is configurable in config.yaml.
The list regenerates automatically at each retraining cycle.
Do NOT hardcode any antibiotic list.

### 7.3 Organism Encoding — Target Encoding
777 organisms exist in the organism table — one-hot is too sparse.
Step 1: Count SampSeq rows per organism name across the full dataset.
        Replace organism names with fewer than 50 rows → 'OTHER'.
        (50 is the organism frequency threshold, configurable.)
Step 2: Apply Target Encoding per model:
        organism → historical resistance RATE for that specific
        antibiotic (computed from released results, fit on TRAIN only).
Step 3: Add organism_frequency as a companion numeric feature.
Do NOT use one-hot encoding or label/ordinal encoding for organism.

### 7.4 Labels
Use ONLY released == True rows as labels.
Binary: S=0, R or I=1 (Non-Susceptible).

---

## 8. AWaRe Mapping

Build AWaRe mapping from the WHO AWaRe 2023 list:
https://www.who.int/publications/i/item/WHO-MHP-HPS-EML-2023.04

Create and store at: /data/aware_mapping.csv
Columns: antibiotic_name, aware_category, aware_rank

aware_rank encoding:
  Access         → 1  (preferred / first-line)
  Watch          → 2  (use with caution)
  Reserve        → 3  (last resort)
  Not classified → 99 (include but flag separately)

Normalise antibiotic names to lowercase + strip whitespace.
Load at runtime — do NOT hardcode AWaRe categories in model code.
This allows the hospital to update the mapping without changing code.

Also build a drug class mapping (EUCAST/WHO-based) for cross-resistance
features (Section 6.2). Store at: /data/drug_class_mapping.csv
Columns: antibiotic_name, drug_class

---

## 9. Train / Val / Test Split

### 9.1 Global Time-Based Split
Use episode_date GLOBALLY (not per-patient):
  cutoff_val  = df['episode_date'].quantile(0.70)
  cutoff_test = df['episode_date'].quantile(0.85)

  train = df[df['episode_date'] <  cutoff_val]
  val   = df[(df['episode_date'] >= cutoff_val) &
             (df['episode_date'] <  cutoff_test)]
  test  = df[df['episode_date'] >= cutoff_test]

### 9.2 Episode-Level Splitting is Acceptable
A patient CAN appear in both train and val/test sets.
This is safe because all history features use only PRIOR episodes
(no future data leakage).
Do NOT enforce patient-level splitting (wastes data).

### 9.3 Leakage Prevention
All feature engineering fit steps (target encoding, class resistance
rates) must be fit on TRAIN only, then transform-only on val and test.

---

## 10. Recommendation Engine (Post-Model Business Rules)

### 10.1 AWaRe Ranking
After model outputs susceptibility probabilities:
  Step 1: Filter to antibiotics with probability ≥ threshold
          (default 0.90, configurable in config.yaml)
  Step 2: Rank by AWaRe rank (1=Access first, 3=Reserve last)
  Step 3: If AWaRe rank equal, rank by probability descending
  Step 4: Output Top 3 recommended antibiotics

### 10.2 Threshold Fallback (Fewer Than 3 Qualify)
If fewer than 3 antibiotics meet the threshold:
  Relax in 5% steps: 0.90 → 0.85 → 0.80 → 0.75 → 0.70
  If still <3 at 0.70: show however many qualify + WARNING banner.
  If zero qualify: show "No suitable candidates. Manual review required."
  Floor threshold (0.70) is configurable in config.yaml.

### 10.3 Per-Antibiotic Threshold Overrides
config.yaml supports per-antibiotic threshold overrides:
  default_threshold: 0.90
  per_antibiotic_overrides:
    meropenem: 0.95
    colistin: 0.95
Check per-antibiotic override first, fall back to default.

### 10.4 SHAP Explainability
For each prediction, compute SHAP values.
Output top 3 contributing features and their direction.
Example: "Prior ciprofloxacin resistance in last 90 days
          → increases resistance probability"
This is MANDATORY for clinical trust and TGA compliance.

---

## 11. Regulatory Position

This is a **laboratory decision-support tool**, NOT a Clinical Decision
Support (CDS) device and NOT a diagnostic. It is operated by laboratory
scientists/microbiologists, not prescribing clinicians.

- Not subject to FDA/TGA medical device regulatory compliance
- All outputs must display (always visible, non-dismissable):
  "For professional use only. This tool does not replace clinical
   judgment. Results are based on statistical cohort analysis and
   must be reviewed by a qualified clinician before prescribing."
- Never claim to "diagnose" resistance. Outputs are population-level
  susceptibility rates (%S) traceable to raw cohort counts — not
  patient-level diagnoses.
- The professional (lab scientist/microbiologist) can review and
  verify the basis of any recommendation before communicating it.

---

## 12. Dashboard / Front-End

### 12.1 Architecture
Framework: Streamlit (Python, fastest for MVP) or React + Tailwind CSS.
The database connection layer MUST be abstracted behind a
DataProvider interface so the UI works with mock CSV data now
and connects to live LIS (c-treeACE via ODBC) later without
changing UI code.

DataProvider interface methods:
  get_patient_list()
  get_patient_episodes(patient_id)
  get_patient_tests(patient_id, episode_id=None)
  get_ml_prediction(patient_id, sample_type, organism, antibiotic_list)
  get_epidemiology_summary(sample_type, organism)

Implement now as MockDataProvider reading from CSV/Excel example files.
Later replace with LiveDataProvider connecting to c-treeACE via ODBC.

### 12.2 Component 1: Patient Selector
Search/select input at the top.
Search by patient_id or patient name.
On selection, all components below populate for that patient.

### 12.3 Component 2: Previous Episodes Table
All prior episodes for the selected patient.
Columns: Date (DD/MM/YYYY), Location (ward), Type (Emergency /
         Outpatient / Inpatient)
Sort: most recent first.
Clicking a row filters Component 3 to that episode.

### 12.4 Component 3: Previous Tests Table
Microbiology results for selected patient
(all episodes or filtered by clicked episode).
Columns: Date, Sample Type, Site, Organism, Antibiotic, Result,
         MIC (placeholder column — empty in V1)
Visual rules:
  Released (uppercase R/S/I)   → BOLD
  Unreleased (lowercase r/s/i) → GREY ITALIC
  R or r → RED cell (dark red=R, light red=r)
  S or s → GREEN cell (dark green=S, light green=s)
  I or i → AMBER cell
  Most recent positive (R/r) per antibiotic → 🚩 flag icon
  Discordant antibiotic (prior_discordant_flag) → ⚠️ warning icon

### 12.5 Component 4: ML Recommendation Panel
User selects: patient + sample_type + organism
Output shows Top 3 Recommended Antibiotics.
For each:
  - Antibiotic name
  - Predicted susceptibility probability (e.g. 94%)
  - AWaRe badge (green=Access, yellow=Watch, red=Reserve)
  - Top 3 SHAP reason codes
  - Confidence warning if threshold was relaxed
Always-visible disclaimer (non-dismissable).

### 12.6 Component 5: Epidemiology Summary
Local resistance rates for selected organism + sample_type:
  - % Resistant per antibiotic (last 12 months, this hospital)
  - Trend arrow (↑ ↓ →) vs prior 12 months
  - MDR rate for this organism (% of MDR episodes)
Static epidemiology — no ML needed. Replaces static annual PDF
antibiogram the hospital currently uses.

### 12.7 Component 6: De-escalation Opportunity List
Daily-refreshed list of current inpatients where:
  - Patient is on a Watch or Reserve antibiotic AND
  - ML model predicts ≥90% susceptibility to an Access antibiotic
    for the same organism
Display: Patient ID, Ward, Current Antibiotic (AWaRe category),
         Suggested Alternative (Access), Predicted Susceptibility %,
         Days on Current Antibiotic.
For MVP: populate from example dataset (not live pharmacy data).
Primary tool for AMS Pharmacist morning ward round.

---

## 13. Target Users

- Antimicrobial Stewardship (AMS) Pharmacists
- Infectious Disease (ID) Doctors
- Hospital Microbiology Senior Scientists
- Melbourne, Australia hospital setting

---

## CRITICAL: 

Before any feature engineering begins, sort the entire
dataset by ['patient_id', 'episodedate'] ascending.
This must happen before the train/val/test split.
Failure to sort will cause temporal leakage in all lookback
window features.


## 14. What To Do Now

Starting from the `clinicalml/amr-uti-stm` codebase in this workspace:

1. Read all files in the workspace first. Confirm what you can see.
2. Load and inspect Microsens_all.csv and Antibiotics table.csv.
3. Implement Step 1–3 of Data Preparation (Section 5).
4. Implement Feature Engineering (Section 6), excluding MIC.
5. Implement Organism Target Encoding (Section 7.3).
6. Implement temporal train/val/test split (Section 9).
7. Implement per-(sample_type, antibiotic) XGBoost model training
   with dynamic antibiotic list (Section 7.1–7.2).
8. Implement AWaRe recommendation engine (Section 10).
9. Add SHAP explainability output (Section 10.4).
10. Build MockDataProvider and Streamlit dashboard (Section 12).

Ask clarifying questions ONLY if something in this document is
ambiguous. Do not ask questions already answered here.
Do not begin coding until you confirm you have read the workspace files.

---

## Recently Applied Fixes (do not redo)

- `data/antibiotic_aliases.csv`: removed erroneous `CN1,GENT` row (CN1 → Cephalexin)
- `backend/recommendation.py`: prior-resistance hard-exclusion added (antibiotics with `prior_R_1y == 1` excluded, returned in `"prior_resistant_excluded"` key)
- `utils/quick_prediction.py`: now passes `patient_id` and `episode_date` so actual patient history is used
- UI exclusion banners added to `utils/quick_prediction.py` and `utils/manual_prediction.py`
