# Data specification for training and testing resistance models

Use this as a checklist when pulling data from your hospital database. File names and antibiotic/sample-type lists are configurable in the code; only **structure and required columns** are fixed.

---

## 1. Training (and optionally test) features

**Used by:** `experiment_train_outcome_models.py`  
**Arguments:** `--features_path`, `--test_features_path`

| Column / rule | Type | Description |
|---------------|------|-------------|
| **example_id** | unique identifier (int or string) | One row per specimen/episode. Must match resistance and cohort files. |
| **Feature columns** | numeric (int/float) | All other columns are used as model inputs. No missing values in columns you use; code drops zero-variance features. |

- **Format:** CSV, comma-separated, header row.
- **Optional columns** (you can filter on them before training): e.g. `is_train`, `sample_type`, `uncomplicated`. Drop or exclude them from the feature matrix if they should not be used as predictors.
- **Hospital mapping:** One row per culture/specimen. Include demographics, prior resistance, prior antibiotics, lab values, sample type, organism, etc. Use the same feature set for train and test.

**Example:** `templates/train_features.csv`, `templates/test_features.csv`.

---

## 2. Resistance labels (and optional prescription)

**Used by:** `experiment_train_outcome_models.py`, `experiment_thresholding.py`  
**Arguments:** `--resist_data_path`, `--test_resist_data_path`

| Column / rule | Type | Description |
|---------------|------|-------------|
| **example_id** | same as in features | Links to the features table. |
| **One column per antibiotic** | 0 / 1 / NaN | 0 = susceptible, 1 = resistant, NaN = not tested. Column names = antibiotic codes (e.g. `NIT`, `SXT`, `AMX`). Configure the list in code (`abx_list`). Rows with NaN for a drug are excluded when training that drug’s model. |
| **prescription** (optional) | string | Antibiotic actually prescribed (same code as column names). Used for thresholding to compute “doctor IAT/broad” and policy comparison. |

- **Format:** CSV.
- **Hospital mapping:** From susceptibility results (e.g. S/I/R or MIC). Map to 0/1 per antibiotic; leave NaN when that drug was not tested. Add `prescription` from pharmacy/order data if you want to evaluate vs clinician choices.

**Example:** `templates/train_resist_data.csv`, `templates/test_resist_data.csv`. Use your own antibiotic codes as column names (e.g. `ABX1`, `AMX`, `CIP`).

---

## 3. Cohort metadata (optional but recommended)

**Used by:** `experiment_train_outcome_models.py` (person-level splits)  
**Argument:** `--cohort_info_path`

| Column | Type | Description |
|--------|------|-------------|
| **example_id** | same as features/resistance | One row per specimen. |
| **person_id** | identifier | Patient id. Same person can have multiple rows (multiple specimens). |
| **hosp** (optional) | string | e.g. site or hospital code. Only needed if you use `--split_by_hosp`. |

- **Format:** CSV.
- **Hospital mapping:** Link specimen id (`example_id`) to patient id (`person_id`) and optionally site. Enables train/validation splits by **person** so the same patient is not in both train and validation.

**Example:** `templates/cohort_info.csv`.

---

## 4. Subcohort list (optional)

**Used by:** `experiment_train_outcome_models.py` (e.g. restrict validation to a subset)  
**Argument:** `--subcohort_info_path`

| Column | Type | Description |
|--------|------|-------------|
| **example_id** | same as in features | List of example_ids that form the subcohort (e.g. uncomplicated only, or one sample type). |

- **Format:** CSV with header `example_id`.
- **Hospital mapping:** Filter your cohort (e.g. by sample type, complexity) and export the list of `example_id`s to this file.

**Example:** `templates/subcohort_info.csv`.

---

## 5. Contraindications (optional)

**Used by:** `experiment_thresholding.py`  
**Argument:** `--contraindications_data_path`

| Column | Type | Description |
|--------|------|-------------|
| **EID** | same as example_id | Specimen/episode id. |
| **abx** | string | Antibiotic code (same as in resistance columns). Patient has a contraindication to this drug. |

- **Format:** CSV. One row per (example_id, antibiotic) pair with a contraindication.
- **Hospital mapping:** From allergies, drug interactions, or local rules. Policy will never recommend that antibiotic for that episode.

**Example:** `templates/contraindications.csv`. Column must be `EID` (same as example_id) and `abx` (antibiotic code).

---

## 6. Predictions file (output of training, input to thresholding)

**Produced by:** `construct_train_val_preds_df` → saved as `val_predictions.csv`.  
**Used by:** `experiment_thresholding.py`  
**Argument:** `--preds_path`

| Column | Type | Description |
|--------|------|-------------|
| **example_id** | same as elsewhere | |
| **split_ct** | int | Split index (0 to num_splits-1). |
| **is_train** | 0 or 1 | 1 = in training portion of that split, 0 = in validation portion. |
| **predicted_prob_&lt;ABX&gt;** | float | Predicted probability of resistance for each antibiotic (one column per code in `abx_list`). |

- You do **not** create this from the hospital DB; the pipeline creates it. When you run thresholding, point `--preds_path` to this file (and merge with resistance data that has `prescription` if you use it).
- **Example (output shape):** `templates/val_predictions_example.csv`.

---

## Summary: minimum to run training and test

| File | Required? | Purpose |
|------|-----------|---------|
| Train features CSV | Yes | Features + `example_id` for training. |
| Train resistance CSV | Yes | Labels per antibiotic + `example_id`. |
| Test features CSV | If you run test evaluation | Same structure as train features. |
| Test resistance CSV | If you run test evaluation | Same structure as train resistance. |
| Cohort info CSV | Optional | Person-level splits (recommended). |
| Subcohort CSV | Optional | Restrict validation (e.g. one sample type). |
| Contraindications CSV | Optional | Exclude certain abx per episode in policy. |

---

## Adapting for your hospital

- **Antibiotics:** Replace `abx_list` (e.g. `['NIT','SXT','CIP','LVX']`) everywhere in the code with your antibiotic codes. Ensure resistance CSVs have one column per code and that thresholding/broad definitions use your “broad” list (e.g. update `get_iat_broad` to your broad-spectrum codes).
- **Sample types:** Either (a) one cohort with a `sample_type` (or similar) column and filter to the types you want, or (b) build separate features/resistance files per sample type. Subcohort file can list `example_id`s for the sample type(s) you want to validate on.
- **Features:** Any numeric columns (besides `example_id`) in the features CSV are used as predictors. Add/remove columns to match what your hospital can provide (demographics, prior resistance, prior antibiotics, organism, sample type, etc.).
