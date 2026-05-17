# skills.md

Skills, domain knowledge, and technical context that an AI agent (or human developer) should have before working on this codebase — especially the Personalised Antibiotic Guidance engine and its phased refinement roadmap.

---

## 1. Clinical Microbiology & Antimicrobial Stewardship

### Must-have
- **Susceptibility testing vocabulary**: S/I/R results, MIC, disk diffusion, breakpoints. Know that "released" means the result has been reviewed and authorised by a scientist — unreleased results must never enter any calculation.
- **Organism–antibiotic–sample-type relationships**: Not every antibiotic is tested against every organism. Nitrofurantoin is only clinically relevant for urine. Flucloxacillin is only meaningful for Staphylococci. A model that doesn't understand this will produce nonsensical recommendations.
- **Drug class hierarchy**: Penicillins → cephalosporins (1st–4th gen) → carbapenems is a spectrum. Resistance to a 1st-gen cephalosporin does NOT automatically imply resistance to a 3rd-gen — **unless** the mechanism is ESBL, in which case the entire β-lactam class (excluding carbapenems) is compromised. This distinction is the core of Phase 2.
- **Resistance mechanisms vs. resistance phenotypes**: ESBL, AmpC, MRSA, CPE are _mechanisms_ inferred from _phenotypic_ patterns (e.g., ceftriaxone-R + cefoxitin-S + carbapenem-S → probable ESBL). The codebase does not have molecular confirmation data — all mechanism flags are phenotypic inferences with known false-positive/negative rates.
- **MRSA**: S. aureus resistant to flucloxacillin/oxacillin. Colonisation persists far longer than Gram-negative resistance (~18 months half-life vs ~6 months for ESBL). This biological reality drives the 24-month flag in Phase 2.
- **WHO AWaRe classification**: Access (first-line, narrow) → Watch (higher resistance potential) → Reserve (last resort). The recommendation engine ranks by AWaRe tier — Access-class antibiotics are preferred when %S is equivalent.
- **Australian context**: AURA/AGAR/APAS surveillance programs, RCPA selective reporting guidelines, Therapeutic Guidelines: Antibiotic. Australian resistance rates differ from US/European benchmarks (e.g., lower fluoroquinolone use historically, but rising ESBL prevalence).

### Good-to-have
- **Cumulative antibiogram methodology** (CLSI M39 / ACSQHC 2019 Specification): first isolate per patient per period, ≥30 isolates per cell, annual reporting. This standard governs every cohort %S calculation in the engine.
- **Recurrent UTI definitions** (IDSA/AUA): ≥2 infections in 6 months or ≥3 in 12 months. Relevant for Phase 3's recurrence count feature.
- **Polymicrobial infection significance**: A polymicrobial culture is a marker of complicated infection but not independently predictive of resistance beyond constituent organism histories.

---

## 2. Epidemiology of Resistance Persistence

This is the scientific foundation for the tiered lookback. Without it, the tier boundaries are arbitrary.

- **Honda 2025** (J Antimicrob Chemother, IORD n=10,216): The key quantitative reference. Odds ratios for repeat resistance decay over time, but the decay rate is **antibiotic-class-dependent**:
  - β-lactams (amoxicillin, cefalexin, augmentin): OR halves between 0–3m and 3–6m bins, converges to background by ~36 months.
  - Fluoroquinolones / trimethoprim: OR remains 2–4× at >12 months. Signal persists beyond 36 months for ciprofloxacin.
  - This is why the config has `fluoroquinolones: { caution_days: 730 }` but `default: { caution_days: 365 }`.

- **MacFadden 2018** (Clin Microbiol Infect, n=1,832 Gram-negative BSI): 12-month prior R rule has specificity 0.92, PPV 0.66. The strongest blood-culture evidence for a 12-month lookback.

- **Biological persistence**:
  - ESBL Enterobacterales faecal carriage: median clearance ~6.6 months (Birgand 2013), 25% still colonised at 12 months.
  - MRSA: median colonisation ~8.5 months (Robicsek 2009), half-life 549 days in re-admitted patients (Chaberny 2010).
  - CPE: can persist >12 months; Australian CARAlert practice treats any historical CPE as permanent until 3 negative screens.
  - FQ-resistant E. coli ST131/ST1193: enhanced gut persistence ~8 months (Tchesnokova 2019). Explains Honda's longer signal.

- **Key insight for implementers**: The lookback window is NOT a software design choice — it's a clinical parameter grounded in microbial ecology. Changing it without understanding the biology can cause harm (under-exclusion) or unnecessary broad-spectrum prescribing (over-exclusion).

---

## 3. Architecture & Data Flow Understanding

### Critical invariants to internalise before editing
- **Organism filter is NEVER dropped** during hierarchical fallback. Susceptibility rates from mixed organisms are clinically meaningless.
- **Two distinct date anchors**: Layer 1 (patient history) anchors on `episode_date` (the pending sample's collection date). Layer 2 (cohort %S) anchors on either `max(episode_date)` in data or today, configured via `cohort_lookback_anchor`. Confusing these breaks both layers.
- **Released filter**: All susceptibility calculations filter on `released == True`. Pending/unreleased results are never counted.
- **Ward/hospital casing normalisation**: Done at data source (`MockDataProvider.__init__`). Filter values from UI must be `.strip().upper()` before comparison. This was a multi-day bug hunt — respect it.
- **Session state key prefixes**: `c4_*` for personalised guidance, `ae_*` for antibiogram, `gen_*` for general guidance, etc. Collisions cause silent UI bugs.

### Data shape awareness
- `df_long` is the canonical long-form table: one row per (patient, episode, antibiotic, result). ~591k rows.
- `_df_long` columns to know: `patient_id`, `episode_id`, `episode_date`, `samp_seq`, `sample_type`, `organism`, `antibiotic`, `antibiotic_lower`, `result_clean` (S/I/R), `released` (bool), `age`, `sex`, `ward`, `hospital`, `site`.
- `drug_class_mapping.csv`: 99 rows mapping antibiotic → drug class. Used by both `feature_engineering.py` and `cohort_recommendation.py`. The class names (`fluoroquinolones`, `folate_inhibitors`, `penicillins`, `cephalosporins_1g`, etc.) are the keys used in `config.yaml`'s `prior_resistance_tiers`.

### The recommendation dict contract
`recommend_personalised()` returns a dict consumed by `utils/personalised_guidance.py`. Adding new keys to `recommendations[]` or `prior_resistant_excluded[]` entries is safe as long as the UI handles missing keys gracefully (use `.get()` with defaults). Breaking the existing key names breaks the UI.

---

## 4. What I Needed During Phase 1 Implementation

Things that would have saved time or prevented mistakes:

1. **PowerShell string escaping**: Python one-liners with f-strings containing `{` and `\"` break in PowerShell. Always use a script file for multi-line Python tests — don't try to inline them.

2. **The `compute_patient_features_for_prediction` function is organism-stratified**: `prior_R_90d` and `prior_R_1y` only fire when the prior R is for the **same organism**. I needed to match this when computing `last_R_date`. If I'd computed `last_R_date` across all organisms, the tier classifier would have fired on irrelevant cross-organism R results.

3. **The binary `prior_R_1y` flag came from `compute_patient_features_for_prediction`**, not from a direct query. The tier classifier needed `last_R_date` (a continuous value) which didn't exist — I had to add a new aggregation against `df_long` inside `_patient_history_flags`. Understanding that the existing flags were per-call-to-feature-engineering (one call per antibiotic) was key to placing the new aggregation correctly.

4. **No real patient in the 591k-row dataset had ciprofloxacin R in the 12–24 month gap**. The dataset spans ~4 years, but inter-episode gaps exceeding 12 months for the same patient with a specific resistance are rare. Synthetic unit tests were essential to validate the caution window — relying only on integration tests with real data would have left the FQ/folate caution path untested.

5. **The `_FALLBACK_LADDER` design**: Understanding that fallback drops dimensions in order (ward → age → sex → hospital) and that organism+sample_type are always locked was necessary to avoid accidentally breaking Layer 2 when modifying Layer 1.

---

## 5. Skills Needed for Future Phases

### Phase 2: Phenotype detection (ESBL/AmpC/MRSA/CPE)
- **Phenotypic inference rules**: Know the standard lab rules (ceftriaxone-R + cefoxitin-S + carbapenem-S → ESBL; ceftriaxone-R + cefoxitin-R → AmpC). Critical caveat: this dataset has **zero cefoxitin rows** — Phase 2 must use a "3GC-R Enterobacterales" proxy flag instead of strict ESBL classification.
- **Class-level propagation logic**: ESBL phenotype should exclude all penicillins and cephalosporins (through 4th-gen) but NOT carbapenems. AmpC should exclude all penicillins/cephalosporins except cefepime and carbapenems. Getting this wrong has direct clinical safety implications.
- **MRSA flag extension to 24 months**: Requires a new `prior_R_24m` computation (currently only 90d and 1y exist). Must decide whether to add it to `compute_patient_features_for_prediction` or compute it locally in `_patient_history_flags`.

### Phase 3: Recurrence count, MDR composite, ward grouping
- **Recurrence count**: Number of same-organism+same-site isolates in trailing 12 months. Need to define "same organism" carefully — CIKO vs. Citrobacter koseri string matching, organism aliases.
- **Ward category collapse**: Grouping wards into ICU / oncology-haem / surgery / general medicine / rehab+aged-care / outpatient-ED. Requires a new mapping table (doesn't exist yet). The ≥30 isolate threshold from CLSI M39 governs when to use ward-group vs. hospital-wide.
- **MDR composite display persistence**: MDR flag should persist for 24 months (longer than per-antibiotic flags) — this is a **display rule**, not a data rule. The underlying per-antibiotic history is unchanged; only the MDR badge persists longer.

### Phase 4 (v2): Continuous decay, empirical Bayes smoothing
- **Generalised additive models (GAMs)**: Honda 2025 used GAMs to model the OR decay curve. Replicating this on local data requires fitting logistic GAMs per organism × antibiotic class. The `pyGAM` or `statsmodels` libraries can do this.
- **Empirical Bayes shrinkage estimators**: When ward-level antibiogram cells are small, shrinkage toward the hospital-wide rate reduces noise. This is technically preferable to hard fallback but harder to explain to clinicians. The skill here is implementing it AND explaining it in the UI.
- **Held-out validation methodology**: Non-inferiority testing of empiric guidance against a held-out set, reporting drug-bug mismatch rates by sample type and ward. Requires careful temporal splitting (no future leakage).

---

## 6. General Engineering Skills

- **Streamlit session state management**: Every widget needs a unique key. Keys persist across reruns. Race conditions between `st.button` clicks and `st.session_state` reads are a common source of bugs.
- **Pandas performance awareness**: `_patient_history_flags` calls `compute_patient_features_for_prediction` once per antibiotic (typically 5–15 calls). Each call scans the full patient history. For patients with many prior episodes, this can be slow. Phase 2+ should consider batching the antibiotic loop.
- **Config-driven design**: All numeric thresholds live in `config.yaml`. Never hardcode clinical parameters. The lab scientist or auditor must be able to inspect and modify tier boundaries without reading Python.
- **Git workflow for clinical software**: Always branch before changing recommendation logic. The ability to roll back to the pre-change branch (`feature/statistical-personal-guidance`) is not optional — it's a safety requirement.
- **"False negatives are more dangerous than false positives"**: This is the stated design constraint. Every threshold is set asymmetrically: hard exclusion is broader than the OR data suggests; the caution tier provides a second safety net. When in doubt, err toward more cautious (excluding more), not less.
