# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a **commercial antimicrobial stewardship (AMS) decision-support tool** for Australian hospital microbiology labs. It provides statistical susceptibility guidance for any pending microbiology sample (urine, blood, wound, respiratory, and other sample types) to assist laboratory scientists and microbiologists in their workflow. It is **not** a Clinical Decision Support (CDS) device and does not make clinical prescribing decisions — it is a laboratory reference tool built on peer-reviewed research methodology, not subject to FDA/TGA medical device regulatory compliance.

> **Branch note:** The ML-based Personalised Guidance is preserved on the `master` branch (tag `ml-personalised-guidance-backup`). The current branch (`feature/statistical-personal-guidance`) replaces ML with a two-layer statistical engine (`backend/cohort_recommendation.py`).

> **Note on `README.md`:** The top-level `README.md` is the original MIT research-paper README (2020 replication code for the AMR-UTI dataset at clinicalml.org/data/amr-dataset). Its setup instructions (Physionet data, `Rscript`, `run_all.sh`) do **not** apply to this product — use the commands in this file instead.

## Related documentation
- **`CONTEXT.md`** — Full product/clinical context, schema notes, and the original build brief. Authoritative for *why* behind the design.
- **`FUNCTIONAL_DOCUMENTATION.md`** — What the deployed dashboard does, per tab, strictly from source. Authoritative for *current behaviour*.
- **`DASHBOARD_RESTRUCTURE_PROMPT.md`** — Spec for the 3-tab dashboard layout (Data Explorer / General Guidance / Personalised Guidance). The restructure is complete; this file is kept for reference.

**Key dependencies:** pandas, xgboost, catboost, lightgbm, scikit-learn, shap, optuna, streamlit, plotly, pyarrow (see `requirements.txt` for versions)

**What's NOT in git:** Trained model bundles (`models/trained/*.pkl`), feature parquets (`models/features/*.parquet`), and large data files (`microsens_enriched.csv`, `epe.Csv`, `sampseq*.csv`) are all gitignored. You must run `train_models.py` after cloning to generate models.

## Commands

### Setup
```bash
# Configure paths (set DATA_PATH and REPO_PATH)
edit setup/paths.sh

# Install dependencies (Python 3.11+)
conda activate amr
pip install -r requirements.txt
# Note: setup/setup_env.sh is stale (targets Python 3.7) — do not use it
```

### Training
```bash
# Standard training (~2-3 hours)
python train_models.py

# With Optuna hyperparameter tuning
python train_models.py --tune

# Override model type
python train_models.py --model-type catboost  # or ensemble

# Test data pipeline only (skip training)
python train_models.py --skip-training

# Enable structured JSON logging
python train_models.py --json-logs
```

### Dashboard
```bash
streamlit run dashboard.py
# Access at http://localhost:8501
```

### Drift Diagnostics
```bash
# Simulate monthly AUC drift across all trained models
python drift_simulation.py
python drift_simulation.py --alert-threshold 0.05  # default 5% AUC drop
# Outputs: drift_simulation_results.csv + table of fastest-degrading models
```

### Data Preprocessing
```bash
python process_sampseq.py  # Decode episodekey from sampseq data
python utils/export_hosp_sample_antibiotic_counts.py  # Export counts for capacity planning
```

### Testing
There is no automated test suite. Validation is done manually via the Streamlit dashboard's **Manual Input** tab, with results recorded to `test_log.csv`. The `utils/tester_notes.py` component handles this recording.

## Architecture

### High-Level Data Flow
```
Raw CSV (data/Microsens_all.Csv)
    → data_pipeline.py (load, melt, normalize, ward/hospital casing normalisation)
    → feature_engineering.py (compute 20+ features per patient history)
    → cohort_recommendation.py (two-layer statistical engine — patient history + stratified cohort %S)
    → dashboard.py (Streamlit UI)
```

> **ML pipeline (preserved on master branch):** `feature_engineering.py → model_training.py → models/trained/*.pkl → recommendation.py → dashboard.py`

### DataProvider Abstraction (`backend/data_providers/`)
The dashboard accesses all data through a swappable `DataProvider` interface:
- **`MockDataProvider`** (`mock.py`) — CSV-backed, used for MVP development
- **`LiveDataProvider`** (`live.py`) — c-treeACE ODBC connection (future)

Key methods: `get_patient_list()`, `get_episodes()`, `get_ml_prediction()`, `get_ml_prediction_from_features()`, `get_epidemiology_summary()`, `get_deescalation_opportunities()`

### Cohort Recommendation Engine (`backend/cohort_recommendation.py`)
The current Personalised Guidance engine — replaces per-model ML inference with a two-layer non-ML pipeline:

**Layer 1 — Patient-history rule (Phase 1 tiered lookback):** Computes per-antibiotic prior-resistance flags from strictly-prior released results. Instead of a simple `prior_R_1y` binary gate, a **tiered lookback** classifies each antibiotic into one of three outcomes:
- `hard_exclude` — prior R within `hard_exclude_days` (default 365 for all classes) → antibiotic removed from recommendations entirely
- `caution` — prior R within `(hard_exclude_days, caution_days]` → antibiotic remains in recommendations with a ⚠ historical-R caption
- `no_flag` — prior R older than `caution_days`, or no prior R → no flag shown

Drug-class-specific windows (Honda 2025, J Antimicrob Chemother — OR ≈ 2–4 beyond 12m):
- `fluoroquinolones`: hard_exclude 365d / caution 730d
- `folate_inhibitors`: hard_exclude 365d / caution 730d
- All other classes (`default`): hard_exclude 365d / caution 365d (equivalent to original behaviour)

Class membership resolved via `data/drug_class_mapping.csv` through `_load_drug_class_mapping(cfg)`. Returns 96 mappings (lowercase antibiotic → lowercase drug class).

**`_patient_history_flags()` return contract:** `per_abx_flags` dict maps `antibiotic_lower → {prior_R_90d, prior_R_1y, prior_class_R_1y, prior_MDR_flag_1y, prior_resistance_burden_1y, last_R_date}`. `last_R_date` is `pd.Timestamp | None` — the most recent prior R date for that organism/antibiotic pair, used by `_classify_prior_resistance_tier()` for continuous day-count comparison.

**`prior_resistant_excluded` entry shape contract:** Each entry must contain `{antibiotic, aware_category, aware_rank, n_tested, pct_susceptible, prior_R_90d, strata_used, tier, days_since_R, rationale, very_recent}`. `prior_R_90d` (fixed 90d boolean, backward-compat) and `very_recent` (config-driven `prior_resistance_very_recent_days`, Phase 1 badge) are distinct — do not use them interchangeably. UI renderer in `personalised_guidance.py` reads `very_recent` for the ⛔ badge and never reads `prior_R_90d` from individual excluded entries.

**Layer 2 — Stratified cohort antibiogram ("patients like this"):** Filters `_df_long` by `{organism, sample_type, hospital, ward, sex, age_group}` and computes `%S` per antibiotic on released results only. When the strict cell has `n_tested < cohort_min_cell_n` (default 30), hierarchical fallback fires: drop ward → drop age → drop sex → drop hospital. The base level is `{organism, sample_type}`; if still below `cohort_min_after_broaden` (default 10), the antibiotic is suppressed entirely.

**Critical invariant:** The organism filter is **never dropped** during fallback. Susceptibility rates from mixed organisms are clinically meaningless.

**Lookback anchor:** Controlled by `recommendation.cohort_lookback_anchor` in `config.yaml`:
- `"data"` — anchor to `max(episode_date)` in `_df_long` (for PoC / static CSV testing)
- `"today"` — anchor to current date (for production / live LIS feed)

Both General Guidance and Personalised Guidance use the same anchor to ensure identical N values for matching filters.

Entry point: `recommend_personalised()`. Returns a dict shaped like the legacy ML `rec_data` so the UI layer stays compact.

UI rendering: `utils/personalised_guidance.py` — session prefix `c4_*`.

### Per-Model Architecture (ML — master branch only)
Models are trained individually per `(sample_type, antibiotic)` pair with ≥100 released results. Each saved bundle (`models/trained/{sample_type}__{antibiotic}.pkl`) contains:
- The fitted classifier (XGBoost/CatBoost/Ensemble)
- Fitted encoders: `OrganismTargetEncoder`, `WardFrequencyEncoder`, `WardResistanceRateEncoder`
- Metadata: `feature_names`, `val_auc`, `val_brier`, `threshold`, `n_train`

Sparse models (<200 training rows) get walk-forward CV diagnostics (`sparse_threshold` in `config.yaml`).

### Feature Engineering (`backend/feature_engineering.py`)
All features are computed using only strictly prior episodes (temporal integrity). Key features:
- `prior_{abx}_R_90d` / `prior_{abx}_R_1y` — binary prior resistance flags per antibiotic
- `prior_class_{class}_R_1y` — cross-class resistance (using `data/drug_class_mapping.csv`)
- `prior_MDR_flag_1y` — resistant to ≥3 distinct drug classes in any single prior episode
- `prior_resistance_burden_1y` — count of distinct resistant antibiotics in 1 year
- `prior_R_decay_1y` — exponentially decay-weighted resistance (halflife=30 days)
- `prior_discordant_flag_1y` — heteroresistance signal
- Demographics: `age`, `sex_binary`, `ward`, `sample_type`, `days_since_last_culture`

### Encoders (`backend/encoders.py`)
Four encoder classes (all fit/transform/fit_transform compatible, pickle-safe):
- **`OrganismTargetEncoder`** — organisms below `freq_threshold` (50) are bucketed to `'OTHER'`; applies Laplace-smoothed resistance rate encoding; tracks `fallback_keys_used` (global mean) and `other_bucketed_keys_used` separately for debugging sparse predictions
- **`WardFrequencyEncoder`** / **`WardResistanceRateEncoder`** — relative ward frequency and per-ward resistance rate; unknown wards fall back to global train rate
- **`HospitalFrequencyEncoder`** — same pattern; normalises casing at fit/transform

When `OrganismTargetEncoder.fallback_keys_used` is non-empty after prediction, the model is using global-mean estimates for that organism+antibiotic pair — this is the root cause of Issue B.

### Recommendation Engine (`backend/recommendation.py`) (ML — master branch only)
1. Runs `predict_with_shap()` for each antibiotic with a trained model
2. Applies per-antibiotic thresholds (default 0.90, floor 0.70, step 0.05)
3. Carbapenems, Colistin, Linezolid, Daptomycin, Tigecycline all use 0.95
4. Ranks by WHO AWaRe category (Access → Watch → Reserve), then by P(susceptible)
5. Returns top-N recommendations with SHAP explanations
6. Excludes antibiotics where `prior_R_1y == 1` (hard exclusion, returned in `"prior_resistant_excluded"` key)
7. Filters antibiotics with fewer than `min_organism_antibiotic_results` (10) organism-specific training rows

### Structured Logging (`backend/logging_utils.py`)
For production monitoring, use `emit_event(event, payload)` to emit JSONL-structured domain events (e.g. `"amr.model.trained"`). Enable via `--json-logs` flag or `configure_json_logging(log_dir)`. Output is compatible with Datadog/CloudWatch/Splunk. `normalise_hospital_id()` is a shared utility for safe hospital ID normalisation.

### Configuration (`config.yaml`)
All tunable parameters live here:
- Data paths, model type, split cutoffs (`cutoff_val: 2025-01-01`, `cutoff_test: 2025-07-01`)
- `recommendation.default_threshold`, `floor_threshold`, `per_antibiotic_overrides`
- `recommendation.cohort_lookback_months` (24), `cohort_lookback_anchor` (`"data"` or `"today"`)
- `recommendation.cohort_min_cell_n` (30), `cohort_min_after_broaden` (10), `cohort_recommend_pct` (80.0), `cohort_caution_pct` (50.0)
- `recommendation.prior_resistance_tiers` — Phase 1 tiered lookback config. Each drug class maps to `{hard_exclude_days, caution_days}`. Keys must match lowercase class strings from `data/drug_class_mapping.csv`. Defined classes: `default` (365/365), `fluoroquinolones` (365/730), `folate_inhibitors` (365/730). β-lactam classes resolve to `default` until local validation supports relaxation.
- `recommendation.prior_resistance_very_recent_days` (90) — config-driven threshold for the ⛔ "very recent R" UI intensifier badge (used in `very_recent` key of excluded entries; distinct from the fixed-90d `prior_R_90d` boolean)
- `model.min_results_per_antibiotic` (100), `organism_min_frequency` (50)
- `features.lookback_short_days` (90), `lookback_long_days` (365)
- Feature flags: `app_features.aura_export`, `aware_kpi_dashboard`, `naps_export`, `aged_care_mode`

### Three Prediction Modes (important for Issue A — ML branch only)
The dashboard has three distinct ML prediction paths with **different data flows** (on the `master` branch):

1. **Auto Mode** (Pending Samples tab → `mock.py::get_ml_prediction()`): Uses full patient history; episode date from pending sample or today; ward from most-recent episode.
2. **Quick Prediction** (`quick_prediction.py` → `mock.py::get_ml_prediction_from_features()`): Optional patient selection (all zeros if none); episode date always today; can run across all sample types at once. Session prefix: `qp_*`.
3. **Manual Input / Test Mode** (`manual_prediction.py`): Form-based feature entry with toggles; all prior-resistance features default to False. Amber "Test Mode" banner. Session prefix: `man_*`.

Different ward/hospital/episode_date/organism casing between modes is the root cause of Issue A.

### Dashboard (`dashboard.py`)
Streamlit app organised as three top-level tabs:

1. **Data Explorer** (`tab_data`) — Antibiogram Explorer (filters, resistance summary table, bar chart) with a compact "Export table as PDF" button rendered inline below the table (not a standalone section). Below the antibiogram: three sub-tabs in this order: **Stewardship KPIs**, **WHO AWaRe Reference**, **AURA Surveillance Export**.
2. **General Antibiotic Guidance** (`tab_general`) — Organism-optional form (Organism · Sample Type · Site · Hospital · Age · Gender · Ward). When organism is specified: per-sample-type recommendation blocks with SHAP. When organism is blank: a top-5 organisms × top-10 antibiotics susceptibility grid filtered by demographics. Session prefix `gen_*`.
3. **Personalised Antibiotic Guidance** (`tab_personal`) — Two-column patient view. `col_left`: universal search bar, Patient Information card, Episodes, Pending Samples, Microbiology Results. `col_right`: Antibiotic Guidance panel with Episode Details form (auto-prefilled from selected sample), Hospital/Ward selectboxes with "All" options. Uses `backend/cohort_recommendation.py` for statistical recommendations (no ML). Session prefix `c4_*`.

The De-escalation Opportunities + NAPS Export block is commented out under `# --- DE-ESCALATION TAB COMMENTED OUT ---` (kept for future re-enablement).

**Stewardship KPIs sub-tab behaviour:** KPIs respect the active Antibiogram Explorer filter state (`ae_*` session keys) for sample type and date range. Hospital and Ward are controlled by **standalone selectboxes** within the KPI block (`kpi_hospital_filter`, `kpi_ward_filter`) — they default to "All" and are independent of the Antibiogram Explorer. There is **no** organism multiselect in the KPI block; organism filtering is disabled (`filter_organisms = None` always).

**WHO AWaRe Reference sub-tab:** Loads `data/WHO AWaRe classification.csv` (270+ rows) and renders a filterable, colour-coded table. Filter widgets use `wr_*` session state keys (`wr_antibiotic`, `wr_class`, `wr_atc`, `wr_category`). Category cells are colour-coded: green (Access), amber (Watch), red (Reserve).

Utility tabs loaded from `utils/`: `personalised_guidance.py`, `antibiogram_explorer.py`, `aura_export.py`, `naps_export.py`, `aware_kpi.py`, `tester_notes.py`. Each uses Streamlit session state with a unique prefix (`c4_*`, `ae_*`, `au_*`, `ne_*`, `aw_*`, `tn_*`, `gen_*`) to avoid key conflicts.

> **Legacy ML utils (master branch only):** `manual_prediction.py`, `quick_prediction.py` — session prefixes `man_*`, `qp_*`.

### Dashboard Development Conventions

When editing `dashboard.py`, follow these rules:

1. **Read `dashboard.py` in full before making any edits.** The file is large; do not assume the structure from the prompt alone.
2. **Make changes incrementally.** Move or rewrite one section at a time (e.g. one tab at a time), verify the structure is intact, then proceed to the next section. Do not rewrite the entire file in one pass.
3. **Key shared functions to preserve and not rename or duplicate:**
   - `render_rec_block(rec_data)` in `utils/quick_prediction.py` — renders AWaRe badges, progress bars, SHAP expanders, and exclusion banners for a single recommendation result. Imported by `dashboard.py` for Quick Prediction, Manual, and General Guidance tabs.
   - `_apply_prefill()`, `_reset_on_patient_change()`, `get_provider()` in `dashboard.py` — session-state helpers and the cached DataProvider; must remain at module top-level.
   - General Guidance helpers prefixed `_gen_*` in `dashboard.py` (filter, top-N, raw-rate compute, AWaRe-threshold ranker, grid build/style, alerts, organism summaries, raw-rec renderer, filtered epi table) — reused across both branches of `tab_general`. After the raw-data refactor (May 2026) `tab_general` no longer calls ML inference; ML stays in `tab_personal`.
4. **Epidemiology table rendering** — rendered in two places: inline in `tab_personal`'s Auto mode (search for `Local Resistance Rates` in `dashboard.py`, consumes `provider.get_epidemiology_summary(...)`), and via `_gen_render_filtered_epi_table` in `tab_general` (consumes the in-memory `_rates` DataFrame produced by `_gen_compute_abx_rates`, derived directly from the user-filtered `_df_long` slice).
5. **`build_feature_row()` signature** — inspect `backend/feature_engineering.py` for the current signature before calling it. Do not guess parameter names or order.
6. **Session state key audit** — before adding any new `key=` widget argument, grep `dashboard.py` and all `utils/` files for existing keys to avoid collisions. Existing prefixes: `ae_*`, `au_*`, `ne_*`, `aw_*`, `tn_*`, `gen_*`, `c4_*`. Legacy ML prefixes (master branch): `man_*`, `qp_*`. Named KPI keys: `kpi_hospital_filter`, `kpi_ward_filter`. Named WHO AWaRe Reference keys: `wr_antibiotic`, `wr_class`, `wr_atc`, `wr_category`.
8. **SHAP reason code labels** — the `feature_map` dict used in `utils/quick_prediction.py`, `utils/manual_prediction.py`, and `dashboard.py` is **direction-aware**: it uses `_sv["direction"]` (starts with `"increases"` or `"decreases"`) to produce a clinically specific label for each feature. When adding new features, add both direction variants to the map. The `ward_resist_encoded` feature additionally appends the ward name and resistance rate percentage — preserve that branch when editing.
7. **Deprecated arg**: use `width="stretch"` (not `use_container_width=True`) for new `st.dataframe` calls in `tab_personal`. Older Tab 1 calls still use `use_container_width=True`; convert opportunistically.

## Ward & Hospital Casing Normalisation
Ward and hospital columns are normalised to `.str.strip().str.upper()` at the data source (`MockDataProvider.__init__()`) so all downstream consumers (General Guidance, Personalised Guidance, Antibiogram Explorer, KPIs) operate on consistent uppercase values. Raw data contains mixed casing (e.g. `GPR`, `Gpr`, `gPR`, `gpr` for the same physical ward). Filter values from UI selectboxes are also normalised before comparison.

## Released Filter Convention
All susceptibility rate calculations (`_gen_compute_abx_rates`, `_gen_filter_df_long`, `cohort_recommendation.py`) filter on `released == True` to exclude unreleased/pending results. This is enforced upstream in `_gen_filter_df_long()` for General Guidance and in `cohort_recommendation.py` for Personalised Guidance.

## Pending Samples (Mock vs Production)
The `MockDataProvider._build_pending_samples()` labels the newest 10% of `samp_seq` records as "pending" — a demo workaround because the CSV contains only fully released data. In production (`LiveDataProvider`), a sample is pending **if and only if** it has no released results. The `pending_sample_window_days` config value is dead code and can be removed.

## Known Active Issues

### Issue A: Auto vs Manual mode give different recommendations (ML branch only)
Auto mode (Pending Samples tab) and Manual Input tab produce different results for the same patient/organism. Root causes: different `ward_val`, `hospital_val`, `episode_date`, or organism string casing. Feature rows must be identical for same inputs. Files: `backend/data_providers/mock.py`, `utils/manual_prediction.py`, `utils/quick_prediction.py`, `backend/feature_engineering.py`.

### Issue B: Flucloxacillin recommended for PRMI+Urine with zero training rows (ML branch only)
`OrganismTargetEncoder` uses global mean for unseen organism+antibiotic combos, producing unreliable predictions. The `min_organism_antibiotic_results: 10` guardrail in `config.yaml` is intended to address this in `backend/recommendation.py` — verify it is enforced there.

> **Note:** Issues A and B apply only to the ML inference path on the `master` branch. The statistical branch (`feature/statistical-personal-guidance`) avoids these issues by using raw cohort counts instead of trained encoders.

## Code Comment Convention
The codebase uses numbered change markers (e.g. `# Change #9`) in comments to cross-reference features across files — grep for `# Change #` to find them.

## Data Notes
- Raw data: `data/Microsens_all.Csv` (raw LIS export), `data/microsens_enriched.csv` (processed)
- Organism codes resolved via `data/organism_lookup.csv`; antibiotic deduplication via `data/antibiotic_aliases.csv`
- **Site-to-sample-type mapping:** `data/site_to_sample_type.csv` (136 rows) maps raw LIS site codes (including typos/truncations) to canonical sample types. Critical for the data pipeline.
- AWaRe mapping: `data/aware_mapping.csv` (WHO AWaRe 2023, used by the recommendation engine and training pipeline); drug classes: `data/drug_class_mapping.csv`
- **WHO AWaRe Reference table:** `data/WHO AWaRe classification.csv` (270+ rows, used by the WHO AWaRe Reference sub-tab in the dashboard for display/filtering only — not used in model training or recommendation logic)
- Trained models: `models/trained/{sample_type}__{antibiotic}.pkl`; archives in `models/trained/archive/`
- Feature tables: `models/features/{train,val,test}_features.parquet`
- Test log: `test_log.csv` (recorded from Manual Input tab via `utils/tester_notes.py`)
- `data_spec/` contains the canonical data specification, c-treeACE SQL views (`vt_ant`, `vt_org`, `vt_orgrq`, `vt_orgat`, `vt_orgrs`, `vt_audit`), and template CSVs for LIS integration
- `analysis_utils/` contains legacy research analysis code (IDSA baselines, calibration, policy analysis) — references deleted `models/indirect/` infrastructure
