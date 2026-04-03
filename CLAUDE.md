# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a **commercial Clinical Decision Support (CDS) product** for antimicrobial stewardship (AMS) in Australian hospital microbiology labs. It predicts antibiotic susceptibility for microbiology samples using ML, built on peer-reviewed research methodology. It is positioned as CDS (not diagnostic) for TGA compliance.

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
    → data_pipeline.py (load, melt, normalize)
    → feature_engineering.py (compute 20+ features per patient history)
    → model_training.py (train per-(sample_type, antibiotic) classifiers)
    → models/trained/*.pkl (model bundles)
    → recommendation.py (AWaRe ranking + threshold logic)
    → dashboard.py (Streamlit UI)
```

### DataProvider Abstraction (`backend/data_providers/`)
The dashboard accesses all data through a swappable `DataProvider` interface:
- **`MockDataProvider`** (`mock.py`) — CSV-backed, used for MVP development
- **`LiveDataProvider`** (`live.py`) — c-treeACE ODBC connection (future)

Key methods: `get_patient_list()`, `get_episodes()`, `get_ml_prediction()`, `get_ml_prediction_from_features()`, `get_epidemiology_summary()`, `get_deescalation_opportunities()`

### Per-Model Architecture
Models are trained individually per `(sample_type, antibiotic)` pair with ≥100 released results. Each saved bundle (`models/trained/{sample_type}__{antibiotic}.pkl`) contains:
- The fitted classifier (XGBoost/CatBoost/Ensemble)
- Fitted encoders: `OrganismTargetEncoder`, `WardFrequencyEncoder`, `WardResistanceRateEncoder`
- Metadata: `feature_names`, `val_auc`, `val_brier`, `threshold`, `n_train`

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

### Recommendation Engine (`backend/recommendation.py`)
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
- `model.min_results_per_antibiotic` (100), `organism_min_frequency` (50)
- `features.lookback_short_days` (90), `lookback_long_days` (365)
- Feature flags: `app_features.aura_export`, `aware_kpi_dashboard`, `naps_export`, `aged_care_mode`

### Dashboard (`dashboard.py`)
Streamlit app with 6 components:
1. Patient search and selector
2. Episodes table
3. Previous tests table
4. ML recommendation panel (with SHAP)
5. Epidemiology summary / local antibiogram
6. De-escalation opportunities

Utility tabs are loaded from `utils/`: `manual_prediction.py`, `quick_prediction.py`, `antibiogram_explorer.py`, `aura_export.py`, `naps_export.py`, `aware_kpi.py`, `tester_notes.py`. Each uses Streamlit session state with a unique prefix (`man_*`, `qp_*`, etc.) to avoid key conflicts.

## Known Active Issues

### Issue A: Auto vs Manual mode give different recommendations
Auto mode (Pending Samples tab) and Manual Input tab produce different results for the same patient/organism. Root causes: different `ward_val`, `hospital_val`, `episode_date`, or organism string casing. Feature rows must be identical for same inputs. Files: `backend/data_providers/mock.py`, `utils/manual_prediction.py`, `utils/quick_prediction.py`, `backend/feature_engineering.py`.

### Issue B: Flucloxacillin recommended for PRMI+Urine with zero training rows
`OrganismTargetEncoder` uses global mean for unseen organism+antibiotic combos, producing unreliable predictions. The `min_organism_antibiotic_results: 10` guardrail in `config.yaml` is intended to address this in `backend/recommendation.py` — verify it is enforced there.

## Recently Applied Fixes (do not redo)
- `data/antibiotic_aliases.csv`: removed erroneous `CN1,GENT` row (CN1 → Cephalexin)
- `backend/recommendation.py`: prior-resistance hard-exclusion added (antibiotics with `prior_R_1y == 1` excluded, returned in `"prior_resistant_excluded"` key)
- `utils/quick_prediction.py`: now passes `patient_id` and `episode_date` so actual patient history is used
- UI exclusion banners added to `utils/quick_prediction.py` and `utils/manual_prediction.py`

## Data Notes
- Raw data: `data/Microsens_all.Csv` (raw LIS export), `data/microsens_enriched.csv` (processed)
- Organism codes resolved via `data/organism_lookup.csv`; antibiotic deduplication via `data/antibiotic_aliases.csv`
- AWaRe mapping: `data/aware_mapping.csv` (WHO AWaRe 2023)
- Trained models: `models/trained/{sample_type}__{antibiotic}.pkl`; archives in `models/trained/archive/`
- Feature tables: `models/features/{train,val,test}_features.parquet`
- Test log: `test_log.csv` (recorded from Manual Input tab)
- `data_spec/` contains the canonical data specification, SQL views, and template CSVs for LIS integration
