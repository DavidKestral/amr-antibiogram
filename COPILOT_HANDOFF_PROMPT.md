# Handoff Prompt — AMR CDS Tool: Two Open Issues

You are working on a Python/Streamlit AMR (Antimicrobial Resistance) Clinical Decision
Support tool located at `c:\Projects\AMS Prediction\amr-uti-stm`.

The stack is: Streamlit dashboard → DataProvider → XGBoost models (one per sample_type +
antibiotic pair) → AWaRe-ranked recommendations.

Two bugs have been identified by the user but not yet fixed. Please investigate and fix
both of them.

---

## ISSUE A — Auto mode vs Manual mode give different recommendations for the same patient

### Symptom
When the user selects a **Pending Sample** in the dashboard (Auto mode), the
recommendation for patient with episode `25P663065`/sample `M872590`, organism `PRMI`
(Proteus mirabilis), sample type `Urine` is:
  1. Amoxicillin/Clavulanate
  2. Vancomycin
  3. Ceftazidime

When the **same patient, same organism (PRMI), same sample type (Urine)** is entered
manually in the **Manual Input** tab, different recommendations appear.

### Root-cause area to investigate
The two code paths call the prediction engine differently:

**Auto mode** (pending-sample click):
- Called from `dashboard.py` via `provider.get_ml_prediction(patient_id, sample_type, organism, episode_date=...)`
- This is `MockDataProvider.get_ml_prediction()` in `backend/data_providers/mock.py`
- Reads demographics from the **most-recent row** of `df_long` for that patient
  (`latest_demo = pt_data.sort_values("episode_date").iloc[-1]`)
- Calls `compute_patient_features_for_prediction()` per antibiotic with the actual
  patient's history from `df_long`

**Manual mode** (Manual Input tab):
- Called from `utils/manual_prediction.py` via
  `provider.get_ml_prediction_from_features(feature_row, sample_type, organism, patient_id, episode_date)`
- Demographics (age, sex_binary) come from `pinfo = provider.get_patient_info(patient_id)`
  and are overlaid on the history-computed features
- `_build_feature_row()` in `manual_prediction.py` constructs a fallback feature row
  from form inputs (prior-resistance toggles defaulting to False)

**Key differences to check:**
1. In `mock.py::get_ml_prediction()`, `ward_val` is taken from `latest_demo["ward"]`
   (most-recent episode ward). In `get_ml_prediction_from_features()`, `feat["ward"]`
   is set from `feature_row.get("ward")`, which in Manual mode comes from a selectbox
   the user may not have filled.
2. In `mock.py::get_ml_prediction()`, `hosp_val` falls back to the patient's most-recent
   episode hospital. In Manual mode, hospital defaults to "UNKNOWN" if not selected.
3. `episode_date` in Manual mode is always `pd.Timestamp.now().normalize()` (today =
   17 March 2026). In Auto mode it is the actual sample collection date from the
   pending-sample row. If the pending sample date is in the past, the lookback window
   for prior-resistance features differs between the two paths.
4. Check that `organism` is passed identically — Auto mode uses the full organism
   description (e.g. "Proteus mirabilis") from the organism lookup; Manual mode uses
   whatever the user selected from the organisation dropdown. If they differ in string
   case or whitespace, the `OrganismTargetEncoder` will encode them differently.

**Files to read:**
- `backend/data_providers/mock.py` — `get_ml_prediction()` and `get_ml_prediction_from_features()`
- `utils/manual_prediction.py` — `_build_feature_row()` and `_render_episode_form()`
- `utils/quick_prediction.py` — `_build_feature_row()` (Quick Prediction shares the same issue)
- `backend/feature_engineering.py` — `compute_patient_features_for_prediction()` (the
  function that builds per-antibiotic feature rows from actual patient history)
- `dashboard.py` — look for where `get_ml_prediction()` is called for the pending-sample
  auto-fill path (search for `get_ml_prediction`)

**Fix required:**
Ensure both paths produce identical feature rows for the same patient/organism/sample_type
combination. The most important equivalences are:
- `ward` — Auto uses the pending-sample's ward; Manual should use the same or at minimum
  the patient's most-recent ward, not None/UNKNOWN
- `hospital` — same: must not default to "UNKNOWN" when a known patient is selected
- `episode_date` — document whether the two paths deliberately differ (pending sample
  date vs today) or whether they should be aligned
- `organism` string — confirm the exact string used by Auto mode is what populates the
  Manual mode organism dropdown

---

## ISSUE B — Flucloxacillin recommended for PRMI+Urine despite zero PRMI+Urine+FLUC training rows

### Confirmed data facts (already verified by running the pipeline):
```
PRMI + Urine + Flucloxacillin released rows: 0
Top organisms for Urine+Flucloxacillin training data:
  STAU  312
  STEP   60
  STLU   43
  STHA   13
  (no PRMI at all)
```

The `urine__flucloxacillin` model is trained entirely on Staph species. Its
`OrganismTargetEncoder` will therefore have learned a resistance rate for STAU/STEP/etc
but will use the **global mean** or a Laplace-smoothed fallback for PRMI (an unseen
organism at training time for this antibiotic).

### Why it still gets recommended
The model produces *some* probability for PRMI+Urine, the organism-encoded feature
falls back to the global/smoothed mean, and the predicted susceptibility happens to
exceed the recommendation threshold. The model has no mechanism to say "I have never
seen this organism tested against this antibiotic and my output is unreliable."

### Fix required — add a minimum-data guardrail in the recommendation engine

In `backend/recommendation.py`, inside the `recommend()` function, after scoring but
before applying the threshold, add a **per-(organism, antibiotic) minimum released-row
check**. Any antibiotic for which the patient's organism has fewer than
`cfg["recommendation"]["min_organism_antibiotic_results"]` released rows in the training
data should be excluded from the recommendation with a logged warning.

Implementation steps:

1. **Add config key** in `config.yaml` under `recommendation:`:
   ```yaml
   recommendation:
     min_organism_antibiotic_results: 10   # exclude antibiotic if organism has <N released results
   ```

2. **Pass `df_long` into `recommend()`** (or pre-compute a lookup table at provider
   init time). The MockDataProvider already holds `self._df_long`; it should build a
   `pd.Series` indexed by `(organism_lower, antibiotic_lower)` counting released rows,
   and pass it as `organism_abx_counts: pd.Series` to `recommend()`.

   Alternatively, compute the counts inside `MockDataProvider.__init__()`:
   ```python
   self._organism_abx_counts = (
       self._df_long[self._df_long["released"]]
       .groupby(["organism", "antibiotic_lower"])
       .size()
   )
   ```
   …and pass it through to `recommend()`.

3. **In `recommend()`**, add a new parameter `organism_abx_counts: Optional[pd.Series] = None`
   and, after the scoring loop, filter:
   ```python
   if organism_abx_counts is not None:
       min_n = cfg["recommendation"].get("min_organism_antibiotic_results", 10)
       org_lower = organism.strip().lower()
       filtered_scored = []
       for s in scored:
           abx_lower = s["antibiotic"].strip().lower()
           n = organism_abx_counts.get((org_lower, abx_lower), 0)
           if n < min_n:
               logger.info(
                   f"  Excluding {s['antibiotic']}: only {n} released results "
                   f"for {organism} (min={min_n})"
               )
           else:
               filtered_scored.append(s)
       scored = filtered_scored
   ```

4. **Update all callers of `recommend()`** — primarily `MockDataProvider.get_ml_prediction()`
   and `MockDataProvider.get_ml_prediction_from_features()` in `backend/data_providers/mock.py`
   — to pass `organism_abx_counts=self._organism_abx_counts`.

5. **Note on organism name normalisation**: `df_long["organism"]` contains full names
   (e.g. "Proteus mirabilis") after the organism lookup join in `data_pipeline.py`.
   The `organism` argument to `recommend()` is also the full name. Ensure the groupby
   uses `organism` (full name, lowercased), not `organism_code`.

**Files to modify:**
- `config.yaml` — add `min_organism_antibiotic_results`
- `backend/recommendation.py` — add `organism_abx_counts` param + filter step
- `backend/data_providers/mock.py` — build `_organism_abx_counts` in `__init__`,
  pass it in both `get_ml_prediction()` and `get_ml_prediction_from_features()`
- `backend/data_providers/base.py` — no interface change needed (this is internal)

---

## Context on recent changes already made (do NOT redo these)

The following fixes were applied in the previous session and are already in the codebase:

1. `data/antibiotic_aliases.csv` — removed the erroneous `CN1,GENT` alias row.
   `CN1` now resolves to Cephalexin via `antibiotic_lookup.csv`. **Models need
   to be retrained** before the Cephalexin model replaces the old Gentamicin model.

2. `backend/recommendation.py` — added a **prior-resistance hard-exclusion** step:
   any antibiotic where the selected patient's `prior_R_1y == 1` (from the
   per-antibiotic feature row) is removed from the scored list and returned in
   `"prior_resistant_excluded"` key of the result dict.

3. `utils/quick_prediction.py` — now passes `patient_id` and `episode_date` to
   `get_ml_prediction_from_features()` so that actual patient history is used
   instead of zeroed-out prior-resistance features.

4. UI exclusion banners — both `utils/quick_prediction.py` and
   `utils/manual_prediction.py` now show a red `st.error()` banner listing
   antibiotics excluded due to prior documented resistance.

---

## Key file map

```
backend/
  data_pipeline.py          — CSV load, melt, alias resolution, organism lookup
  data_providers/
    mock.py                 — MockDataProvider (get_ml_prediction, get_ml_prediction_from_features)
    base.py                 — Abstract DataProvider interface
  feature_engineering.py    — compute_features() + compute_patient_features_for_prediction()
  model_training.py         — train_all_models(), predict_with_shap(), _model_key()
  recommendation.py         — recommend() — AWaRe-ranked scoring + threshold logic
config.yaml                 — all tuneable parameters
data/
  microsens_enriched.csv    — raw wide-format LIS export (training data)
  antibiotic_aliases.csv    — code → canonical_code deduplication map
  antibiotic_lookup.csv     — code → full description
  aware_mapping.csv         — antibiotic → AWaRe category + rank
utils/
  manual_prediction.py      — Manual Input tab UI + _build_feature_row()
  quick_prediction.py       — Quick Prediction tab UI
dashboard.py                — main Streamlit app (1351 lines)
train_models.py             — training entry point
```
