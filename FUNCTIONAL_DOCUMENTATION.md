# Functional Documentation
## AMR Clinical Decision Support System
### Version: March 2026

---

> **Audience:** Clinical informaticists, AMS pharmacists, hospital IT managers.
> This document describes what the system does and how, strictly based on the deployed source code. It does not describe planned or aspirational behaviour.

---

## Table of Contents

1. [Antibiotic Guidance — Auto Mode](#section-1a-auto-mode)
2. [Antibiotic Guidance — Quick Prediction Tab](#section-1b-quick-prediction-tab)
3. [Antibiotic Guidance — Manual Input Tab](#section-1c-manual-input-tab)
4. [Antibiogram Explorer Tab](#section-2-antibiogram-explorer-tab)
5. [Shared Infrastructure](#section-3-shared-infrastructure)

---

## Section 1 — Antibiotic Guidance

The Antibiotic Guidance panel appears in the right column of the main dashboard under the header "Antibiotic Guidance". A radio button allows the user to switch between three modes: **Auto (from selected patient)**, **Quick Prediction**, and **Manual Input (Test Mode)**.

All three modes invoke the same underlying `recommend()` function in `backend/recommendation.py` and produce output in an identical visual layout.

---

### Section 1A — Auto Mode

#### 1A.1 Purpose and Intended User

Auto mode is designed for use at the point of care when a microbiology sample result is pending or has just returned. The intended user is a clinical microbiologist, infectious disease physician, or AMS pharmacist who has already located a patient in the system. Auto mode uses the full patient record — including complete resistance history — to generate the most patient-specific recommendation possible.

It is preferred over Quick Prediction when:
- The patient has been located via the search bar or a pending sample click.
- The clinician wants prior resistance history to influence the recommendation (e.g. to hard-exclude antibiotics the patient was resistant to in the past year).

#### 1A.2 Inputs

The following fields are displayed in two rows of four columns. Mandatory fields must be set before the "Get Recommendation" button activates.

| Field | Source | Mandatory | Notes |
|---|---|---|---|
| Sample ID | Auto-filled from pending sample click or search result | No | Display only; not passed to model |
| Patient ID | Session state from search bar selection | Implicit — patient must be selected | Display only |
| Age | Most recent row for patient in `_df_long` | No | Display only; passed to model |
| Sex | Most recent row for patient in `_df_long` | No | Display only; converted to binary (M=1, F=0) |
| Ward | Auto-filled from pending sample; overridable via selectbox | No | Passed to model; falls back to most-recent episode ward |
| Sample Type | Auto-filled; overridable via selectbox | **Yes** | Controls which trained models are loaded |
| Collection Site | Auto-filled; overridable via selectbox | No | Used for display; not a direct model feature |
| Organism | Auto-filled from pending sample (blank if "Pending ID"); overridable | **Yes** | Controls model selection and prior-resistance lookup |
| Days Since Last Culture | Computed from patient history; display only | No | Passed to model; NaN if first episode |
| Prior Hospitalisations | Count of prior episode records; display only | No | Displayed only; not a direct model feature |
| Hospital | Auto-filled from pending sample or patient record | No | Frequency-encoded model feature; defaults to patient's most-recent episode hospital |
| Episode Date | Stored from the pending sample click (`c4_episode_date`) | No | Anchors the prior-resistance lookback; defaults to today if no pending sample was clicked |

**Missing value handling:** Age and sex default to NaN (not zero) when absent. The trained models handle NaN via their internal missing-value imputation. Ward defaults to the patient's most-recent episode ward when not supplied by the caller.

#### 1A.3 How the Recommendation is Generated

The following is the complete step-by-step logic executed when "Get Recommendation" is clicked.

**Step 1 — Resolve demographics and episode anchor date**

`MockDataProvider.get_ml_prediction()` is called with `patient_id`, `sample_type`, `organism`, `episode_date` (from `c4_episode_date`, or today), `hospital` (from `c4_hospital` or patient's most-recent hospital), and `ward` (from the ward selectbox).

The ward is resolved with priority: caller-supplied value > patient's most-recent episode ward. The hospital is normalised to uppercase via `normalise_hospital_id()`.

**Step 2 — Enumerate candidate antibiotics**

The method iterates every bundle in `self._registry` where `bundle["sample_type"]` matches the requested sample type (case-insensitive). If `antibiotic_list` is supplied, only those antibiotics are considered; otherwise all models for that sample type are used.

**Step 3 — Build per-antibiotic feature rows**

For each candidate antibiotic, `compute_patient_features_for_prediction()` is called with the resolved `patient_id`, `episode_date` (the anchor date, not today), `sample_type`, `organism`, and `antibiotic_lower`. This function queries `self._df_long` for all released results for the patient strictly before `episode_date` and computes the following features:

| Feature | Description | Lookback |
|---|---|---|
| `prior_R_90d` | Binary: any released Resistant result for same antibiotic AND same organism | 90 days |
| `prior_R_1y` | Binary: any released Resistant result for same antibiotic AND same organism | 365 days |
| `prior_class_R_1y` | Binary: any released Resistant result for any antibiotic in the same drug class | 365 days |
| `prior_MDR_flag_1y` | Binary: any single prior episode with R to 3 or more distinct drug classes | 365 days |
| `prior_resistance_burden_1y` | Count of distinct antibiotics with at least one R result | 365 days |
| `prior_R_decay_1y` | Exponentially decayed sum of R results for same antibiotic (half-life = 30 days) | 365 days |
| `days_since_last_culture` | Days between episode_date and most recent prior episode date | All prior |
| `organism_frequency` | Total released results for this organism across the full dataset | All data |
| `age` | Overlaid from patient demographics | — |
| `sex_binary` | Overlaid from patient demographics (M=1, F=0) | — |
| `ward` | Overlaid from the caller-supplied ward value | — |
| `hospital` | Normalised hospital identifier | — |

**Note on organism stratification:** `prior_R_90d` and `prior_R_1y` are computed for the same organism only. A patient resistant to Amoxicillin via *E. coli* will NOT have Amoxicillin hard-excluded when the current organism is *E. faecalis*.

**Step 4 — Compute organism-antibiotic training counts**

The provider counts how many released results exist in `_df_long` for the selected organism and sample type combination, grouped by antibiotic. This produces a dict of lowercase antibiotic names to counts, passed to `recommend()` as `organism_abx_counts`.

**Step 5 — Compute local resistance rates**

`_compute_local_resistance_rates()` queries `_df_long` for all released results matching organism, sample type, and (when provided) hospital within the past 365 days. It returns a dict of lowercase antibiotic names to percentage resistance rates (0–100). This is used in Step 9 to surface a high-resistance warning.

**Step 6 — Call `recommend()`**

The `recommend()` function in `backend/recommendation.py` receives:
- `feature_row` (representative row from Step 3)
- `feature_row_map` (per-antibiotic feature rows, one per candidate antibiotic)
- `sample_type`, `organism`
- `registry`, `aware_df`, `cfg`
- `organism_abx_counts` (from Step 4)
- `local_resistance_rates` (from Step 5)

Inside `recommend()`:

**Step 6a — Filter by organism-antibiotic training count**

Antibiotics where the organism has fewer than `min_organism_antibiotic_results` (default: 10) released results in training data are removed from the candidate list. This prevents recommendations for models trained entirely on other organisms. Dropped antibiotics are logged but not shown in the UI.

**Step 6b — Filter by minimum model AUC**

Models with `val_auc` below `min_model_auc` (default: 0.70) are moved to a `suppressed_models` list and excluded from scoring. This prevents recommendations from models that perform at or below chance level.

**Step 6c — Score all remaining candidates**

For each remaining candidate antibiotic, `predict_with_shap()` is called with the antibiotic's own feature row from `feature_row_map`. This returns:
- `susceptible_probability` = 1 minus P(resistant)
- `probability` = P(resistant)
- `shap_explanations`: top-N SHAP values with `feature`, `shap_value`, and `direction` fields
- `val_auc`: model's validation AUC
- `sparse_encoding_warning`: True if the organism was bucketed to 'OTHER' or was absent from training

The AWaRe category and rank are looked up from `aware_df` using the lowercase antibiotic name.

**Step 6d — Hard-exclude antibiotics with prior resistance**

Because `feature_row_map` was supplied, the function checks `prior_R_1y` for each antibiotic. Any antibiotic where `prior_R_1y == 1` is removed from the scored list and placed in `prior_resistant_excluded`. These are reported in the UI as exclusions.

**Step 6e — Suppress antibiotics with sparse organism encoding**

Any antibiotic where `sparse_encoding_warning == True` (organism bucketed to 'OTHER' or unseen in training) is moved to `sparse_suppressed` and excluded from the threshold/ranking pipeline.

**Step 6f — Apply threshold with fallback descent**

The threshold descent works as follows:

1. Start at `default_threshold` (0.90).
2. Identify all antibiotics where `susceptible_probability >= max(current_threshold, threshold_required)`.
   - `threshold_required` is the per-antibiotic override from `per_antibiotic_overrides` in config, or `floor_threshold` (0.70) if no override exists.
   - The seven reserve/carbapenem antibiotics (Meropenem, Imipenem, Ertapenem, Colistin, Linezolid, Daptomycin, Tigecycline) have `threshold_required = 0.95`, so fallback descent cannot bring their threshold below 0.95.
3. If fewer than `top_n` (3) antibiotics pass, reduce threshold by `threshold_step` (0.05) and repeat.
4. Stop when at least 3 antibiotics pass OR when `threshold <= floor_threshold` (0.70).
5. If relaxation occurred, `threshold_relaxed` is set to True.

**Step 6g — Sort and truncate**

Passing antibiotics are sorted by `(aware_rank ASC, susceptible_probability DESC)`. The sorted list is truncated to `top_n` (3). Ordinal rank 1, 2, 3 and `threshold_used` are attached to each entry.

**Step 6h — Construct return dict**

The function returns a dict containing `recommendations`, `threshold_relaxed`, `final_threshold`, `warning`, `organism`, `sample_type`, `disclaimer`, `prior_resistant_excluded`, `suppressed_models`, and `sparse_suppressed`.

#### 1A.4 Output

The following elements appear after "Get Recommendation" is clicked:

- **Warning banner** (yellow): shown if `threshold_relaxed == True`, displays the relaxed threshold percentage.
- **"No suitable candidates" warning**: shown if the recommendations list is empty after threshold descent.
- **Recommendation entries** (up to 3): for each recommendation:
  - Antibiotic name in bold, with an AWaRe badge (green = Access, amber = Watch, red = Reserve).
  - A Streamlit progress bar showing predicted susceptibility percentage.
  - A training-data confidence caption:
    - Orange "Limited data" if `100 <= n_train < 200`.
    - Grey "Moderate data" if `200 <= n_train < sparse_sample_warning_threshold` (default 150 — note: this means the grey label only shows if the threshold is raised above 200 in config).
  - A SHAP expander ("Show Reason Codes (SHAP)") containing up to 3 reason codes. Each code shows direction (red "Increases resistance risk" or green "Decreases resistance risk") and a mapped clinical explanation string. Ward resistance rate feature values are presented with the ward name and percentage.
  - A **high local resistance error banner** (red) if the local resistance rate for this organism+antibiotic exceeds `antibiogram_high_resistance_threshold` (default 20%). Displays the actual local rate and threshold.
- **Exclusion info banner**: lists antibiotics removed due to `prior_R_1y == 1`.
- **Suppressed models expander**: lists models excluded due to AUC below minimum, with their AUC values.
- **Sparse-suppressed expander**: lists antibiotics excluded because the organism was not characterised in training data.
- **TGA Disclaimer**: always-visible yellow banner at the top of the page: "For professional use only. This tool does not replace clinical judgment. Results are predictive only and must be reviewed by a qualified clinician." This banner is rendered at dashboard load time and is non-dismissable.

#### 1A.5 Known Limitations

- **Issue A (Auto vs Manual mode divergence):** If the ward, hospital, episode_date, or organism string casing differ between Auto mode and Manual Input, predictions will differ for the same apparent inputs. The pending sample click populates `c4_episode_date`, but if no pending sample is clicked, `episode_date` defaults to today, which shifts the prior-resistance lookback window.
- **First name and surname not available in MockDataProvider:** `get_patient_info()` returns `first_name=None` and `surname=None`; the UI renders "—" for these fields.
- **DOB approximation:** When DOB is not present in the raw data, it is approximated as `{year - age}-01-01`.
- **Prior-hospitalisation count** displayed in the UI is the count of distinct episode records in the CSV, not verified admission records.
- **`prior_discordant_flag_1y` not implemented:** This feature is noted throughout the code as requiring live DB access to unreleased rows (`vt_audit`). It is absent from all feature rows. The toggle was removed from Manual Input.
- **MIC values not implemented:** `mic` is returned as an empty string for all results (code comment: "V1 has no MIC data").
- **`aged_care_mode`** is listed in `config.yaml` as `false` and is marked "not yet implemented".
- **`max_ece_warning`** (Expected Calibration Error threshold) is present in config (0.10) but no calibration check is performed in the current recommendation pipeline.

---

### Section 1B — Quick Prediction Tab

#### 1B.1 Purpose and Intended User

Quick Prediction is the intended mode for live clinical use. It requires only an organism name to produce recommendations. Patient context (age, sex) improves accuracy but is optional. Sample type defaults to "All", causing the system to run all available models for the selected organism across every sample type.

It is preferred over Auto mode when:
- The organism has been identified (MALDI result available) but the patient has not been located in the system.
- A rapid orientation is needed across multiple sample types at once.
- The clinician does not need to confirm the exact pending sample.

#### 1B.2 Inputs

| Field | Source | Mandatory | Notes |
|---|---|---|---|
| Patient (search) | Optional mini patient search bar | No | Populates age and sex as read-only when selected; also enables history-based prior-resistance lookup |
| Age | Read-only, from `get_patient_info()` | No | Passed to model; NaN if no patient selected |
| Sex | Read-only, from `get_patient_info()` | No | Converted to binary; NaN if no patient selected |
| Sample Type | Selectbox: "All" + model-backed types | No | Defaults to "All"; if "All", iterates all model sample types |
| Organism | Selectbox (required) | **Yes** | Run button disabled until populated |
| Hospital | Selectbox from `get_distinct_hospitals()` | No | Auto-filled from patient info if patient selected; affects frequency-encoded hospital feature |

**Missing value handling:** When no patient is selected, age and sex are NaN, and all prior-resistance features default to 0. The feature row is constructed via `build_feature_row()` with only organism, sample type, hospital, age, and sex populated. `organism_frequency` is looked up via `provider.get_organism_frequency()`.

#### 1B.3 How the Recommendation is Generated

1. When "Run Quick Prediction" is clicked, the system determines the list of sample types to run:
   - If Sample Type is a specific value: `[selected_st]`.
   - If "All": `model_sts` (from `provider.get_model_sample_types()`), or `provider.get_available_sample_types()` as fallback.
2. For each sample type in the list, `_build_feature_row()` constructs a pd.Series using `build_feature_row()` (the canonical constructor). Prior-resistance features all default to 0; `organism_frequency` is populated from `provider.get_organism_frequency()`.
3. `provider.get_ml_prediction_from_features()` is called with `feature_row`, `sample_type`, `organism`, `patient_id` (if a patient was selected), and `episode_date=pd.Timestamp.now().normalize()`.
4. Inside `get_ml_prediction_from_features()`: if a `patient_id` is present and found in `_df_long`, the method rebuilds per-antibiotic feature rows using `compute_patient_features_for_prediction()`, overlaying the manually supplied age/sex/ward from `feature_row`. This means **when a patient is selected, Quick Prediction uses actual resistance history**, identical to Auto mode.
5. `recommend()` is then called with the same logic as Auto mode (Steps 6a–6h above).
6. Sample types that have no models or where all predictions fail are silently skipped (logged at DEBUG level).
7. Results are stored in `qp_rec_data` as a list of `(sample_type_label, rec_dict)` tuples.

#### 1B.4 Output

Results are rendered grouped by sample type, each in a collapsible expander. When only one sample type produced results, that expander is expanded by default.

Within each sample type block, the output is identical to Auto mode:
- AWaRe-coloured recommendation entries with susceptibility progress bars.
- SHAP expanders per antibiotic.
- Prior-resistance exclusion error banners.
- Threshold-relaxed warning banners.
- TGA disclaimer caption at the bottom of the results section.

If no trained models exist for any sample type for the selected organism, a single warning is shown: "No trained models found for this organism across all sample types."

#### 1B.5 Known Limitations

- When no patient is selected, all prior-resistance features are zero (no history). This may produce overly optimistic susceptibility predictions for patients with known resistance history.
- Hospital defaults to "UNKNOWN" if not supplied or not found in the dropdown, which may produce less accurate ward/hospital resistance-rate encoding.
- Episode date is always today (`pd.Timestamp.now().normalize()`); there is no mechanism in Quick Prediction to specify a historical anchor date.

---

### Section 1C — Manual Input Tab

#### 1C.1 Purpose and Intended User

Manual Input (labelled "Test Mode" in the UI with an amber banner) is designed for post-training validation. Its intended user is a developer or clinical informaticist who wants to:
- Look up a real laboratory case by M# in the LIS.
- Enter that case's features manually.
- Compare the model's prediction to the actual released result.

It is not recommended for routine clinical use. The amber banner states: "Test mode — for proof of concept only. Use Quick Prediction for clinical guidance."

#### 1C.2 Inputs

**Patient section (optional):**

| Field | Notes |
|---|---|
| Mini patient search bar | Searches `provider.search_records()`. Displays one result per patient (no episode list). |
| First Name / Surname / DOB | Read-only, from `get_patient_info()`. Returns "—" in mock mode (not in CSV). |
| Age | Read-only, from `get_patient_info()`. Passed to model; NaN if absent. |
| Sex / Gender | Read-only, from `get_patient_info()`. Passed to model; NaN if absent. |

**Episode details section:**

| Field | Mandatory | Notes |
|---|---|---|
| Sample Type | **Yes** | Selectbox from `provider.get_available_sample_types()` |
| Organism | **Yes** | Selectbox from `provider.get_organisms_for_manual_mode(selected_st)` |
| Hospital | No | Selectbox from `provider.get_distinct_hospitals()`; frequency-encoded model feature; auto-filled from patient info |
| Ward | No | Selectbox from `provider.get_distinct_wards()`; falls back to text input if no wards available |
| Days Since Last Culture | No | Free-text integer; blank encodes as NaN |
| Prior Hospitalisation Count | No | Free-text integer; displayed only; not passed directly to model |
| LIS Reference (M# or Episode) | No | Tester reference only; NOT passed to model |

**Prior Resistance toggles (inside expandable section, all default False):**

| Toggle | Feature Set |
|---|---|
| Prior resistance to same antibiotic — last 90 days | `prior_R_90d` |
| Prior resistance to same antibiotic — last 1 year | `prior_R_1y` |
| Prior resistance to same antibiotic class — last 1 year | `prior_class_R_1y` |
| Prior multi-drug resistance (MDR) flag — last 1 year | `prior_MDR_flag_1y` |

Note: `prior_discordant_flag_1y` **[NOT IMPLEMENTED — see Known Limitations]** is absent from the toggle list.

#### 1C.3 How the Recommendation is Generated

1. When "Run Antibiotic Guidance" is clicked, `_build_feature_row()` constructs a pd.Series from the form values using `build_feature_row()`. `prior_resistance_burden_1y` and `prior_R_decay_1y` are both set to 0 (not independently settable via the form). `organism_frequency` is looked up via `provider.get_organism_frequency()`.
2. `provider.get_ml_prediction_from_features()` is called with `feature_row`, `sample_type`, `organism`, `patient_id` (from `man_patient_id` if a patient was selected), and `episode_date=pd.Timestamp.now().normalize()`.
3. Inside `get_ml_prediction_from_features()`: if a real `patient_id` is found in `_df_long`, the method computes per-antibiotic feature rows from actual history (same as Auto mode), overlaying the manually entered age/sex/ward/hospital from `feature_row`. The toggles are NOT used in this path — actual history takes precedence.
4. If no patient is found (anonymous manual entry), the feature row from Step 1 is used directly, including the toggle values.
5. `recommend()` is called with the same logic as Auto mode (Steps 6a–6h).
6. The result is stored in `man_rec_data` and `man_form_values` in session state, persisting until the user changes inputs or runs again.
7. `render_tester_notes()` is called with the result, providing a form for the tester to record the actual LIS result and save a row to `test_log.csv`.

#### 1C.4 Output

The output panel is identical in layout to Auto mode and Quick Prediction:
- Recommendation entries with AWaRe badges, susceptibility progress bars, SHAP expanders.
- Prior-resistance exclusion error banners (triggered by `prior_R_1y == 1`, either from toggle or actual history).
- Threshold-relaxed warning banners.
- TGA disclaimer caption.

The tester notes panel (from `utils/tester_notes.py`) appears below the recommendations and allows the tester to record the actual susceptibility result and append to `test_log.csv`.

#### 1C.5 Known Limitations

- **Toggle values ignored when a real patient is selected:** When `patient_id` is set, actual resistance history overrides all toggles. This is by design but may surprise users who expect toggle changes to affect the output.
- **`prior_resistance_burden_1y` and `prior_R_decay_1y` are not independently settable** in the manual form; both are locked to 0 for anonymous entry. This means the model receives less information in anonymous mode than it would for a known patient.
- **`prior_discordant_flag_1y` not implemented:** The toggle was removed; the feature is absent from all feature rows. Code comment reads: "requires live DB with unreleased rows."
- **Episode date is always today:** Manual Input always uses `pd.Timestamp.now().normalize()` as the episode date, which anchors the prior-resistance lookback to today regardless of the case being validated.
- **Issue A (Auto vs Manual divergence):** See Section 1A.5. If a real patient is selected in both Auto and Manual mode but a different ward, hospital, or organism casing is used, predictions may differ.

---

## Section 2 — Antibiogram Explorer Tab

The Antibiogram Explorer is accessed via the "Antibiogram Explorer" tab (Tab 8) at the bottom of the dashboard.

### 2.1 Purpose and Intended User

The Antibiogram Explorer provides an interactive, filterable local antibiogram — a summary of actual susceptibility rates from the laboratory's own data. It is intended to replace the hospital's static annual printed antibiogram with a live, on-demand view.

Intended users: AMS pharmacists, clinical microbiologists, infection control nurses, hospital administrators preparing for NSQHS compliance or AURA submission.

### 2.2 Data Source

**Source dataset:** `provider._df_long` — the full long-format dataset loaded from `data/microsens_enriched.csv` at startup and cached in memory via `@st.cache_resource`.

**Released results only:** All aggregation is restricted to rows where `released == True`. Unreleased results (e.g. preliminary or amended) are excluded.

**Aggregation logic** (in `compute_antibiogram()`, `utils/antibiogram_explorer.py`):
1. The dataset is filtered to rows matching: organism (case-insensitive), sample_type (if not "All"), site (if not "All"), ward (exact match), hospital (uppercase match).
2. The most recent date in the filtered data is identified as `max_date`. The current period window is `[max_date - lookback_days, max_date]`. The prior period window (for trend comparison) is `[max_date - 2 x lookback_days, max_date - lookback_days]`.
3. For the current period: `n_tested` = count of released results per antibiotic; `n_resistant` = count where `result_clean == "R"`.
4. `pct_resistant` = `(n_resistant / n_tested) x 100`, rounded to 1 decimal place.
5. The prior period is aggregated identically and left-joined on antibiotic to compute `pct_resistant_prior`.

**No isolate deduplication:** There is no first-isolate-per-patient deduplication. Multiple results from the same patient contribute multiple rows. This matches a typical cumulative antibiogram rather than a CLSI-compliant first-isolate antibiogram. **[NOT IMPLEMENTED — see Known Limitations]**

**Minimum organism threshold:** The organism dropdown is populated only with organisms having at least `organism_min_frequency` (config default: 50) released results across the full dataset. This threshold applies to the organism dropdown in the Antibiogram Explorer, not to the per-antibiotic counts used in the recommendation engine.

**Refresh frequency:** The data is loaded once at dashboard startup and cached. There is no live refresh mechanism. The "Data last updated" caption in the Epidemiology Summary tab shows the maximum `episode_date` in the loaded data.

**Lookup files used:**
- `data/aware_mapping.csv`: maps antibiotic names (lowercase) to `aware_category` (Access/Watch/Reserve) and `aware_rank` (1/2/3).
- `data/drug_class_mapping.csv`: used by the MDR rate computation in the Epidemiology Summary (not the Antibiogram Explorer directly).

### 2.3 Filters and Interactivity

Filters are rendered in two rows and computed live on every filter change (no separate "Search" button is required for the Antibiogram Explorer; results recompute automatically).

**Row 1 filters:**

| Filter | Options | Default | Behaviour when changed |
|---|---|---|---|
| Organism | Alphabetically sorted organisms with >= `organism_min_frequency` released results | First in list | Resets antibiotic multiselect to all available antibiotics for new combination |
| Sample Type | "All" + all distinct sample types in data | "All" | Restricts antibiotic list to those tested for that sample type |
| Site | "All" + all distinct sites | "All" | Restricts results to that collection site |
| Ward | "All Wards" + all distinct wards | "All Wards" | Restricts results to that ward |
| Hospital | "All" + all distinct hospitals | "All" | Restricts results to that hospital (uppercase match) |

**Row 2 filters:**

| Filter | Options | Default |
|---|---|---|
| Time Period | "Last 3 months" (90d), "Last 6 months" (182d), "Last 12 months" (365d), "Last 24 months" (730d) | "Last 12 months" |
| Antibiotics multiselect | All antibiotics available for current organism/sample type/site/ward/hospital combination | All selected |

The antibiotic multiselect is reset to "all selected" whenever the organism or sample type changes. "Select All" and "Clear All" buttons are provided.

**Below-minimum-threshold behaviour:** If the filtered combination returns no rows, `compute_antibiogram()` returns an empty DataFrame and the dashboard shows: "No data for the selected combination. Try broadening the filters (wider time period, different site/ward)."

There is no per-antibiotic minimum isolate count displayed or enforced in the Antibiogram Explorer (unlike the `min_organism_antibiotic_results` guardrail applied in the recommendation engine).

### 2.4 What is Displayed

**Summary metrics strip (4 columns):**
- Antibiotics Shown: count of rows in the filtered antibiogram.
- Total Tests: sum of `n_tested` across all antibiotics.
- High-Resistance Antibiotics: count of rows where `pct_resistant > antibiogram_high_resistance_threshold` (default 20%).
- Time Period: the selected time period label.

**Resistance Summary Table:**

Columns displayed: Antibiotic, AWaRe Category, Total Tested, % Resistant, Trend.

The table is sorted by `aware_rank ASC`, then antibiotic name ASC.

Conditional formatting applied:
- **Row background colour:** Rows where `high_resistance == True` (i.e. `pct_resistant > threshold`) have a pale red background (`#fdecea`).
- **AWaRe Category cell:** Text is coloured by category — green (`#27ae60`) for Access, amber (`#e67e22`) for Watch, red (`#e74c3c`) for Reserve, grey (`#95a5a6`) for Not classified.
- **% Resistant cell:** Text is bold red (`#c0392b`) when the value exceeds `antibiogram_high_resistance_threshold`.

A caption appears below the table when any high-resistance rows are present: "Rows highlighted in red: % Resistant > {threshold}% (threshold configurable in config.yaml -> workflow.antibiogram_high_resistance_threshold)."

**Trend arrows:**
- `up arrow`: `pct_resistant` increased by more than 2 percentage points vs prior period.
- `down arrow`: decreased by more than 2 percentage points.
- `right arrow`: stable (within plus or minus 2 percentage points).
- `right arrow` is also shown when no prior-period data is available.

**Resistance Bar Chart:**

A horizontal Plotly bar chart showing % Resistant per antibiotic. Bars are colour-coded by AWaRe category using the same colour map as the table. Bars exceeding the high-resistance threshold have a bold red border outline (width 3). A dashed vertical reference line at the threshold value is annotated "Alert threshold ({threshold}%)".

Hover tooltip shows: antibiotic name, AWaRe category, resistance %, N tested, trend direction.

**AWaRe colour map used throughout:**
- Access: `#27ae60` (green)
- Watch: `#e67e22` (amber/orange)
- Reserve: `#e74c3c` (red)
- Not classified: `#95a5a6` (grey)

### 2.5 Export Features

**PDF Export (Antibiogram Explorer tab):**

A "Generate PDF Report" button calls `build_antibiogram_pdf()` using the `reportlab` library (requires `pip install reportlab>=4.0.0`). The PDF contains:
- Header: "Local Antibiogram Report — {hospital_id}" with organism, sample type, and generation date.
- Applied filters block (site, ward, time period) if any non-default filters are active.
- A formatted table with columns: Antibiotic, AWaRe, N Tested, % Resistant, Trend.
  - Header row: dark background (`#2c3e50`), white text.
  - Alternating row backgrounds (white and `#f9f9f9`).
  - AWaRe category text coloured by category.
  - High-resistance rows have a pale red background (`#fdecea`) and bold red % Resistant cell.
- Legend and footer: colour coding explanation, trend arrow explanation, high-resistance threshold note, TGA disclaimer.

The filename format is `Antibiogram_{Organism}_{SampleType}_{YYYY-MM-DD}.pdf`.

**AURA Surveillance Export (Epidemiology Summary tab, conditional):**

Shown only when `app_features.aura_export: true` in config.yaml (current value: true).

The user selects a reporting year from a dropdown of years present in the data. "Preview AURA Report" builds the export in memory using `get_aura_preview()` and displays a summary count (rows, organisms, antibiotics). A download button then provides the CSV.

The export contains one row per `(sample_type, organism, antibiotic)` combination. Columns:
- `hospital_id`, `reporting_year`, `sample_type`, `organism`, `antibiotic`
- `total_tested`, `total_resistant`, `percent_resistant`, `aware_category`

The data is filtered to released results only within the selected calendar year. No first-isolate deduplication is applied.

Filename format: `AURA_export_{hospital_id}_{year}.csv`.

**NAPS Prescribing Audit Export (De-escalation Opportunities tab, conditional):**

Shown only when `app_features.naps_export: true` in config.yaml (current value: true).

Requires that "Run De-escalation Analysis" has been completed first. "Build NAPS Audit" calls `build_naps_audit()` which joins the de-escalation opportunity list with the AWaRe lookup and the most recent episode date per patient.

Audit flag logic:

| Flag | Condition |
|---|---|
| "De-escalation Opportunity" | current AWaRe in {Watch, Reserve} AND recommended alternative AWaRe = Access AND predicted susceptibility >= 90% |
| "Appropriate" | current antibiotic AWaRe = Access |
| "No Data Available" | no model prediction available for this patient |

NAPS columns: `patient_id`, `ward`, `episode_date`, `organism`, `current_antibiotic`, `current_aware_category`, `recommended_alternative`, `recommended_aware_category`, `predicted_susceptibility_pct`, `days_on_current_antibiotic`, `audit_flag`.

The table is colour-coded in the UI: yellow (`#fff3cd`) for De-escalation Opportunity, green (`#d4edda`) for Appropriate, red (`#f8d7da`) for No Data Available.

Summary metrics displayed: Total Rows, De-escalation Opportunities, Appropriate, No Data Available.

Filename format: `NAPS_audit_{hospital_id}_{YYYY-MM-DD}.csv`.

### 2.6 Known Limitations

- **No first-isolate-per-patient deduplication:** The antibiogram includes all released results, not the first isolate per patient per species per year. This inflates isolate counts for patients with repeat cultures and may differ from CLSI M39-compliant antibiogram methodology.
- **`max_date` is the most recent date in the filtered data, not today:** If the data is stale (e.g. loaded from a CSV months ago), the "current period" window may be entirely in the past.
- **No antibiotic minimum isolate count enforced in Antibiogram Explorer:** Antibiotics with very few tests (e.g. n=1) will appear in the table without any warning. CLSI guidelines recommend a minimum of 30 isolates for reliable susceptibility percentages.
- **reportlab dependency for PDF:** PDF export will fail with an ImportError if `reportlab>=4.0.0` is not installed. The UI shows an error message with install instructions.
- **AURA export format is approximate:** The current export does not implement the full AURA submission template. It should be reviewed against the current AURA submission guide before use in national reporting.
- **NAPS export is pre-populated, not validated:** The `audit_flag` classification is algorithmic. A pharmacist must review and correct audit flags before submission.
- **The Antibiogram Explorer does not show confidence intervals** for resistance rates, which may lead to overconfidence in rates based on small sample sizes.

---

## Section 3 — Shared Infrastructure

### 3.1 DataProvider Abstraction

The dashboard interacts exclusively with a `DataProvider` object. The abstract base class is defined in `backend/data_providers/base.py`. The concrete class currently in use is `MockDataProvider` (`backend/data_providers/mock.py`). The future production class is `LiveDataProvider` (`backend/data_providers/live.py`).

**What changes in production (when LiveDataProvider is activated):**

| Capability | MockDataProvider (current) | LiveDataProvider (future) |
|---|---|---|
| Data source | `data/microsens_enriched.csv` loaded at startup | c-treeACE LIS via ODBC (DSN configured on server) |
| Patient search | Searches in-memory pandas DataFrame | Queries patient table via SQL — **[NOT IMPLEMENTED]** |
| Patient demographics | Derived from CSV (no first name/surname) | Direct from patient demographics table — **[NOT IMPLEMENTED]** |
| Pending samples | Simulated: most-recent 10% of samp_seq records flagged as pending | Queries `vt_orgrq` where `isfinal=False` within pending window — **[NOT IMPLEMENTED]** |
| ML prediction | Builds features from in-memory CSV history | **[NOT IMPLEMENTED]** Requires `get_patient_tests()` first |
| De-escalation | Runs against in-memory feature matrix | **[NOT IMPLEMENTED]** Requires pharmacy system integration |
| Discordance flag | Not available (feature absent) | Requires `vt_audit` join (V2) |

All `LiveDataProvider` methods currently raise `NotImplementedError`. The ODBC connection infrastructure (DSN configuration, `pyodbc` install, schema joins) is documented in `backend/data_providers/live.py` and `data_spec/*.sql`.

The dashboard is instantiated with `MockDataProvider` in `get_provider()` (decorated with `@st.cache_resource`). To switch to `LiveDataProvider`, the import and instantiation in `dashboard.py` must be changed; no other UI code requires modification.

### 3.2 config.yaml — Configuration Reference

The following table covers every key in `config.yaml` that affects the Antibiotic Guidance or Antibiogram Explorer sections.

| Key | Current Value | What it controls |
|---|---|---|
| `data.raw_file` | `data/microsens_enriched.csv` | Input data file for MockDataProvider |
| `data.antibiotic_lookup` | `data/antibiotic_lookup.csv` | Maps numeric LIS codes to antibiotic names |
| `data.antibiotic_aliases` | `data/antibiotic_aliases.csv` | Deduplicates variant antibiotic codes to canonical codes |
| `data.organism_lookup` | `data/organism_lookup.csv` | Maps organism codes to full names |
| `data.site_to_sample_type` | `data/site_to_sample_type.csv` | Maps collection site strings to standardised sample type labels |
| `data.aware_mapping` | `data/aware_mapping.csv` | WHO AWaRe 2023 classification for each antibiotic |
| `data.drug_class_mapping` | `data/drug_class_mapping.csv` | Maps antibiotic names to drug classes (for cross-class resistance and MDR features) |
| `data.models_dir` | `models/trained` | Directory from which trained model bundles (.pkl) are loaded |
| `model.min_results_per_antibiotic` | `100` | Minimum released results needed to train a model for a given (sample_type, antibiotic) pair |
| `model.organism_min_frequency` | `50` | Organisms below this are encoded as 'OTHER' in OrganismTargetEncoder; also controls Antibiogram Explorer organism dropdown minimum |
| `model.organism_encoding_smoothing` | `10` | Laplace smoothing factor for OrganismTargetEncoder |
| `model.type` | `"xgboost"` | Model backend: "xgboost", "catboost", or "ensemble" |
| `model.sparse_threshold` | `200` | Models with n_train below this receive walk-forward cross-validation diagnostics at training time |
| `features.lookback_short_days` | `90` | Window for `prior_R_90d` feature |
| `features.lookback_long_days` | `365` | Window for `prior_R_1y`, `prior_class_R_1y`, `prior_MDR_flag_1y`, `prior_resistance_burden_1y`, `prior_R_decay_1y` features |
| `features.mdr_min_classes` | `3` | Minimum distinct resistant drug classes in a single episode to set `prior_MDR_flag_1y = 1` |
| `features.decay_halflife_days` | `30` | Half-life in days for the exponential decay weighting of `prior_R_decay_1y` |
| `hospital_id` | `HOSP` | Identifier inserted into AURA and NAPS export filenames |
| `app_features.aura_export` | `true` | Enables AURA Surveillance Export button in Epidemiology Summary tab |
| `app_features.aware_kpi_dashboard` | `true` | Enables AWaRe KPI dashboard (Tab 7) |
| `app_features.naps_export` | `true` | Enables NAPS Audit Export button in De-escalation tab |
| `app_features.aged_care_mode` | `false` | **[NOT IMPLEMENTED]** Aged Care Lite mode |
| `workflow.pending_sample_window_days` | `7` | Samp_seq records within this many days of today are shown as "Pending Samples" |
| `workflow.antibiogram_high_resistance_threshold` | `20` | Resistance rate (%) above which an antibiotic row is highlighted red in both the Antibiogram Explorer and the recommendation engine high-resistance warning |
| `recommendation.default_threshold` | `0.90` | Starting susceptibility probability required for an antibiotic to be included in recommendations |
| `recommendation.floor_threshold` | `0.70` | Minimum threshold; fallback descent stops here |
| `recommendation.threshold_step` | `0.05` | Amount by which the threshold is reduced per descent step (0.90 -> 0.85 -> 0.80 -> 0.75 -> 0.70) |
| `recommendation.top_n` | `3` | Maximum number of recommendations returned |
| `recommendation.min_model_auc` | `0.70` | Models with validation AUC below this are suppressed from recommendations |
| `recommendation.min_organism_antibiotic_results` | `10` | Antibiotics where the organism has fewer than this many released results in training data are excluded from recommendations |
| `recommendation.sparse_sample_warning_threshold` | `150` | n_train below this causes an amber "Limited data" caption below the recommendation |
| `recommendation.max_ece_warning` | `0.10` | Expected Calibration Error threshold; logged as warning if exceeded (no UI effect currently) |
| `recommendation.per_antibiotic_overrides.Meropenem` | `0.95` | Minimum susceptibility threshold for Meropenem; fallback descent cannot go below this |
| `recommendation.per_antibiotic_overrides.Imipenem` | `0.95` | As above for Imipenem |
| `recommendation.per_antibiotic_overrides.Ertapenem` | `0.95` | As above for Ertapenem |
| `recommendation.per_antibiotic_overrides.Colistin` | `0.95` | As above for Colistin |
| `recommendation.per_antibiotic_overrides.Linezolid` | `0.95` | As above for Linezolid |
| `recommendation.per_antibiotic_overrides.Daptomycin` | `0.95` | As above for Daptomycin |
| `recommendation.per_antibiotic_overrides.Tigecycline` | `0.95` | As above for Tigecycline |

### 3.3 AWaRe Mapping

**File:** `data/aware_mapping.csv`

**Format:** `antibiotic,aware_category,aware_rank`

**Classification standard:** WHO AWaRe 2023. The file contains three integer ranks: 1 = Access, 2 = Watch, 3 = Reserve.

**How it is used:**
- In the recommendation engine (`recommend()`): used to look up `aware_category` and `aware_rank` for each candidate antibiotic. Sorting is by `aware_rank ASC` then susceptibility probability descending, which prioritises Access antibiotics over Watch over Reserve at equal confidence.
- In the Antibiogram Explorer (`compute_antibiogram()`): attached to each antibiotic row for display colouring and sorting.
- In the AURA export: `aware_category` is appended to each row.
- In the NAPS export: AWaRe category of the recommended alternative determines the De-escalation Opportunity audit flag.
- In the De-escalation engine (`deescalation_opportunities()`): identifies which current antibiotics (Watch/Reserve) should be flagged for de-escalation, and filters candidate alternatives to Access only (aware_rank == 1).

**Matching:** All lookups normalise the antibiotic name to lowercase and strip whitespace before matching against the file. Antibiotics not present in the file receive `aware_category = "Not classified"` and `aware_rank = 99`.

**Representative entries from the file:**

| Antibiotic | Category | Rank |
|---|---|---|
| amoxicillin | Access | 1 |
| flucloxacillin | Access | 1 |
| gentamicin | Access | 1 |
| cefazolin | Watch | 2 |
| ciprofloxacin | Watch | 2 |
| meropenem | Reserve | 3 |

### 3.4 Organism and Antibiotic Lookup Tables

**`data/organism_lookup.csv`** — columns: `code, description, shortname, category`

Maps LIS organism codes (e.g. `ESCO`) to full species names (e.g. `Escherichia coli`), short display names (e.g. `E. coli`), and Gram-stain categories (e.g. `GNR` for Gram-negative rod). Used during data pipeline preprocessing to normalise organism names before feature engineering and model training. The Antibiogram Explorer and all clinical display use the full species name as the organism value.

**`data/antibiotic_lookup.csv`** — columns: `code, description`

Maps numeric LIS antibiotic codes (e.g. `0000000026`) to antibiotic names (e.g. `Ampicillin`). Used in data pipeline preprocessing to convert raw LIS codes to display names before any aggregation or model training.

**`data/antibiotic_aliases.csv`** — columns: `code, canonical_code`

Maps variant antibiotic codes (including different code formats from different instruments) to a single canonical code. This deduplication step ensures that the same antibiotic tested on different platforms is counted as a single entity in feature engineering and model training. For example, multiple Augmentin codes (`0000000029`, `0000000056`, `0000000064`, `0000000088`) all map to `AUGM`. An erroneous mapping (`CN1 -> GENT`, which assigned Cephalexin to Gentamicin) was removed as a documented recent fix.

**`data/site_to_sample_type.csv`** — columns: `site_code, sample_type`

Maps raw collection site strings from the LIS (e.g. `bal`, `bronchoalveolar lavage`, `mid stream urine`) to standardised sample type labels (e.g. `Respiratory`, `Urine`). Contains 136 mappings covering a broad range of site string variations including typos and encoding variants. The seven standardised labels are: Urine, Blood, Respiratory, Stool, Fluid, Wound, Other.

**`data/drug_class_mapping.csv`** — columns: `antibiotic, drug_class`

Maps lowercase antibiotic names to drug class strings (e.g. `ciprofloxacin -> fluoroquinolones`, `amoxicillin -> penicillins`). Used by feature engineering to compute `prior_class_R_1y` and `prior_MDR_flag_1y`. Also used by the MDR rate computation in `_compute_mdr_rate()` which underlies the Epidemiology Summary's `mdr_rate` column.

---

*End of document. Generated from code review of the deployed repository at `c:\Projects\AMS Prediction\amr-uti-stm` on 2026-03-26.*
