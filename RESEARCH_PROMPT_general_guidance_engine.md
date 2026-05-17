# Research Prompt: General Antibiotic Guidance — Recommendation Engine Design

## Purpose
This prompt is for Claude Research (or equivalent deep-research mode). It asks for an evidence-based recommendation on whether the **General Antibiotic Guidance** tab of an antimicrobial stewardship (AMS) laboratory tool should remain a pure raw-%S engine, or should be extended with epidemiological tier logic analogous to the Phase 1 tiered lookback already implemented for Personalised Antibiotic Guidance.

---

## Product Context (read before answering)

This tool is a **laboratory decision-support reference** for Australian hospital microbiology scientists. It is **not** a clinical prescribing tool and does not interact directly with patient care pathways. Its two guidance tabs serve different purposes:

| Tab | Who uses it | Patient context available? | Current engine |
|-----|-------------|---------------------------|----------------|
| **Personalised Antibiotic Guidance** | Lab scientist reviewing a specific pending sample | Yes — full patient history, prior resistance dates per antibiotic | Two-layer statistical engine: (1) tiered patient history lookback per drug class per Honda 2025 (OR ≈ 2–4 beyond 12m for FQs/folate inhibitors), (2) stratified cohort %S with hierarchical fallback |
| **General Antibiotic Guidance** | Lab scientist or microbiologist wanting quick population-level guidance | No — organism/sample type/demographics only, no individual patient history | Raw %S with AWaRe tier ordering + descending-fallback threshold (90% → 70%), plus two pre-existing epidemiological alerts (carbapenem resistance and ESBL 3GC pattern) |

---

## Current General Guidance Engine — Detailed Description

### Input
User selects: `Organism` (optional), `Sample Type`, `Hospital`, `Age Group`, `Gender`, `Ward`, `Time Period`.

### Data source
`df_long` — a canonical long-form table of released laboratory susceptibility results (one row per patient × episode × antibiotic × result). `released == True` filter applied. Isolates deduplicated per `samp_seq` so N = unique isolates, not antibiotic-result rows.

### Branch 1 — Organism specified
1. Filter `df_long` to `{organism, sample_type, hospital, ward, sex, age, time_period}`.
2. **`_gen_compute_abx_rates()`**: compute per-antibiotic `n_tested`, `n_S`, `n_R`, `%S`, `%R`. Minimum 30 tested to include an antibiotic. Join WHO AWaRe tier (Access/Watch/Reserve).
3. **`_gen_apply_aware_threshold()`**: start at 90% susceptibility threshold; if fewer than 3 antibiotics qualify, step down by 5% to a floor of 70%. Sort passing antibiotics by AWaRe rank ascending (Access first), then `%S` descending.
4. **`_gen_render_raw_recommendation()`**: render grouped by AWaRe tier with `%S` and N.

### Branch 2 — Organism blank (population grid)
- Top-5 organisms × top-10 antibiotics susceptibility heat-map grid.
- Each organism gets its own `_gen_compute_abx_rates()` call filtered to that organism.
- Column order = mean `%S` across organisms descending.
- Grid cells are greyscale-styled by %S value.

### Pre-existing resistance-pattern alerts (already implemented)
These fire **before** the recommendation list, alongside it:
1. **Carbapenem alert** (AND-gate): `%R ≥ 5%` AND `n_resistant ≥ 3` for any carbapenem, Gram-negative organisms only. Fires an `st.error` banner.
2. **ESBL alert** (AND-gate): `%R ≥ 10%` AND `n_resistant ≥ 5` for any 3rd-gen cephalosporin, ESCAPPM organisms only. Fires an `st.warning` banner.

### What is NOT currently present
- **Resistance drift detection** — no time-series comparison between current period and a prior baseline period; no trend arrows or "increasing resistance" annotations.
- **Cross-class suppression rules** — no rule that demotes or suppresses an entire drug class when resistance patterns indicate class-level failure (e.g., suppress all fluoroquinolones when local FQ-R exceeds a threshold for an ESCAPPM organism).
- **Epidemiological caution tiers** — no distinction between "high %S but class risk" vs "high %S, low class risk" similar to the Honda-2025-informed caution tiers in Personalised Guidance.
- **I (Intermediate) handling** — currently I results are counted in `n_tested` denominator but not in `n_susceptible` (so CLSI/EUCAST "I = susceptible if dose-optimised" is not applied).
- **Minimum inhibitory concentration (MIC) distribution** — not available in source data.

### Infrastructure already available
- `data/drug_class_mapping.csv` — 96 antibiotic → drug class mappings (lowercase), already loaded by `_gen_load_class_set()` at module level for carbapenem/3GC alert detection. Classes include: `fluoroquinolones`, `folate_inhibitors`, `carbapenems`, `cephalosporins_3g`, `cephalosporins_4g`, `aminoglycosides`, `penicillins`, `beta_lactam_combinations`, etc.
- `data/aware_mapping.csv` — WHO AWaRe 2023 classification for all antibiotics in the dataset.
- `_GEN_GRAM_NEG_ORGANISMS`, `_GEN_ESCAPPM_ORGANISMS` — sets of organism codes already used for alert targeting.
- The alert threshold constants (`_GEN_CARBAPENEM_ALERT_PCT`, `_GEN_ESBL_ALERT_PCT`, etc.) are module-level, making them easy to extend with new alert classes.
- `config.yaml` already has a `recommendation.prior_resistance_tiers` block with drug-class-specific day windows (fluroquinolones/folate_inhibitors 730d caution) — this pattern could be extended to hold epidemiological thresholds.

---

## The Core Research Question

**Should the General Antibiotic Guidance recommendation engine remain a pure raw-%S/%R engine, or should it be extended with one or more of the following epidemiological tier mechanisms?**

Please evaluate each candidate extension independently against the AMS evidence base and provide a recommendation (Adopt / Adopt with conditions / Defer / Reject) with supporting rationale:

---

### Candidate Extension A — Resistance Drift Alerts (Trend Detection)
**Description:** Compare current-period `%R` vs a baseline period (e.g. prior 12 months) for each antibiotic × organism combination. Flag antibiotics/classes where `%R` has increased by ≥ a configurable delta (e.g. +5 percentage points) with a "Resistance increasing ↑" annotation alongside the recommendation.

**Research questions:**
1. Is routine in-dashboard resistance drift detection (comparing rolling 12m windows) recommended in AMS guidelines or the peer-reviewed literature (EUCAST, ECCMID, SHEA/IDSA, CAR, ACSQHC)?
2. What minimum sample size per period is needed for drift to be statistically meaningful (e.g. ≥30 isolates per period)? What are the confidence interval implications?
3. Does drift annotation improve empiric prescribing decisions at the laboratory level, or does it add noise that undermines the %S primary signal?
4. Is there a standard methodology for local antibiogram trend display (e.g. CLSI M39 cumulative antibiogram guideline)?

---

### Candidate Extension B — Cross-Class Epidemiological Suppression Rules
**Description:** When local `%R` for an antibiotic class exceeds a threshold for a given organism, suppress all members of that class from the recommendation list (analogous to Personalised Guidance `hard_exclude`) or demote them to a "caution" tier:
- Example: if FQ `%R` ≥ 20% for *E. coli* in Urine → suppress/deprioritise all fluoroquinolones for that organism+sample_type, regardless of individual antibiotic `%S`
- Example: if 3GC `%R` ≥ 15% for *K. pneumoniae* → caution tier for all 3rd-gen cephalosporins (possible ESBL institution-wide)

**Research questions:**
1. Do AMS stewardship guidelines recommend class-level suppression rules in population antibiograms, or do they rely on individual antibiotic `%S` to capture intra-class variation?
2. Is a 20% `%R` threshold for FQ class suppression in Gram-negatives supported by evidence (EUCAST wildtype distributions, population-level ORs)? What threshold is used by NAPS, AURA, or comparable Australian programs?
3. Does cross-class suppression at the population level risk over-restricting antibiotics that still have valid clinical utility (e.g. norfloxacin in UTI when ciprofloxacin `%R` is high but norfloxacin is still ≥80% S)?
4. How do institutions that have implemented such rules (e.g. GARP, WHO GLASS) handle intra-class resistance variability?

---

### Candidate Extension C — Epidemiological Caution Tiers (Soft Demotion, Not Hard Exclude)
**Description:** Analogous to the Phase 1 tiered lookback in Personalised Guidance, but operating at the population/cohort level rather than per-patient. Instead of hard-excluding based on individual patient history, add a soft "Caution" tier to the General Guidance recommendation list when an antibiotic's population `%R` crosses a warning threshold that is class-specific:
- `fluoroquinolones` (Honda 2025-aligned) — caution when `%R > 15%` (population-level signal predicting individual resistance persistence)
- `folate_inhibitors` — caution when `%R > 20%`
- `carbapenems` — caution when `%R > 5%` (already handled by existing alert; could be unified)
- `default` — no caution tier; raw %S already captures this adequately

The distinction from Extension B: antibiotics remain visible in recommendations but receive a ⚠ annotation and are ranked below antibiotic tiers of the same or lower %S without the annotation.

**Research questions:**
1. Is there evidence that class-specific %R inflection points (e.g. FQ ≥15%, TMP ≥20%) predict meaningful increases in treatment failure risk at the population level, above and beyond what raw %S captures?
2. Does the Honda 2025 (J Antimicrob Chemother) OR ≈ 2–4 for FQ resistance persistence have direct implications for population-level antibiogram thresholds, or does it apply specifically to patient-level prior-resistance predictions?
3. Are population-level soft demotion tiers used in any published or deployed antibiogram tools (LabPulse, WHONET, EARS-Net, NAPS national reports)?
4. Would dual-tier output (hard vs soft) in a non-prescribing laboratory reference tool cause confusion among clinical users who are not trained in interpreting probabilistic tiers?

---

### Candidate Extension D — Intermediate (I) Susceptibility Handling (EUCAST Dose-Optimisation)
**Description:** Under current EUCAST guidelines, I ("Intermediate") indicates "susceptible, increased exposure" — the antibiotic may work if dose-optimised or administered at an alternative site. Currently, I results are counted in `n_tested` denominator but not `n_susceptible`. A EUCAST-compliant approach would count I as susceptible in `%S` calculations, increasing observed susceptibility rates and reducing risk of unnecessarily discarding potentially useful antibiotics.

**Research questions:**
1. What is the current EUCAST 2024/CLSI M100 guidance on handling I category results in cumulative antibiograms?
2. For which antibiotic classes and organisms does the I → S reclassification materially change `%S` in typical Australian hospital data (e.g. notably for aminoglycosides, cephalosporins)?
3. Does NAPS (National Antimicrobial Prescribing Survey) or AURA (Australian Antimicrobial Use and Resistance) report %S with or without I counts?
4. What is the risk of over-recommending antibiotics that require dose optimisation in a tool that is used as a reference by laboratory scientists who may not communicate dose optimisation requirements to clinicians?

---

### Candidate Extension E — Status Quo (No Change)
**Description:** General Guidance continues to use raw %S/%R with AWaRe ordering, the two existing alerts, and the descending threshold fallback. No new tier logic is added. The rationale for status quo would be: (a) General Guidance is explicitly population-level and organism-optional — additional tier logic increases cognitive load without patient-level anchoring; (b) the two existing alerts already capture the highest-risk patterns; (c) adding tiers to both tabs may create inconsistency between a "soft caution" in General Guidance and a "hard exclude" for the same antibiotic in Personalised Guidance if the same patient is viewed in both tabs.

**Research questions:**
1. Is there a documented risk in AMS tools of alert fatigue or recommendation complexity undermining adoption, particularly in laboratory settings vs clinical ward settings?
2. Does the clinical/AMS literature distinguish between the appropriate level of decision support for population-level antibiogram displays vs patient-specific guidance?
3. What is the simplest evidence-based enhancement to General Guidance that improves stewardship outcomes without adding material complexity?

---

## Constraints for the Researcher

The following constraints must be respected by any recommended approach. Proposals that violate these are out of scope:

1. **No patient-identifiable data in General Guidance** — no individual prior R history is available in this tab; all recommendations must be derived from population cohort %S/%R only.
2. **No ML inference in General Guidance** — ML models were removed from this tab in the May 2026 raw-data refactor. Any tiering must be purely statistical/rule-based from raw counts.
3. **No modification to `drug_class_mapping.csv`** — shared with `feature_engineering.py` and `cohort_recommendation.py`; class strings must remain lowercase, consistent with the existing 96-row schema.
4. **Backward-compatible config** — any new threshold parameters must be addable to `config.yaml` under `recommendation:` without breaking existing keys. New keys should have safe defaults that reproduce current behaviour when the key is absent.
5. **AWaRe ordering is fixed** — Access antibiotics are always ranked before Watch, Watch before Reserve. Any tier logic must operate within this ordering constraint, not replace it.
6. **Minimum N = 30 per antibiotic** — enforced by `_gen_compute_abx_rates(min_n=30)`. Any alert or tier logic must respect this floor; never fire on < 30 tested isolates.
7. **This is a laboratory tool, not a clinical prescribing tool** — output informs laboratory reporting; it does not generate prescriptions. Any recommended tier logic should be clearly scoped to this context.

---

## Deliverables Expected from the Researcher

1. **For each of Extensions A–E:** Adopt / Adopt with conditions / Defer / Reject, with a 2–4 sentence evidence-based rationale and at least one specific guideline, study, or standard citation.
2. **Recommended implementation priority order** — if multiple extensions are adoptable, which should be implemented first and why?
3. **A note on consistency with Personalised Guidance** — if Extensions B or C are adopted, how should the General Guidance tier logic relate to (or deliberately diverge from) the Honda-2025-aligned tiers already active in Personalised Guidance? Should thresholds be harmonised or intentionally kept different because population-level vs patient-level contexts warrant different calibration?
4. **Minimum viable enhancement recommendation** — if only one change could be made to General Guidance to improve stewardship value without adding complexity, what is it?
