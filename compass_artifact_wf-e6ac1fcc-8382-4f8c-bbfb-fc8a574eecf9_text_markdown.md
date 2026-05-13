# Optimal Prior-Resistance Lookback Window and LIS-Derived Personalisation Features for an Australian Lab-Facing AMS Decision-Support Tool

## TL;DR
- A uniform 365-day hard exclusion is **defensible as a safety floor but suboptimal**: published evidence supports a **tiered, antibiotic-class-aware lookback** — hard-exclude at 0–90 days for any prior resistant result, retain hard exclusion to 12 months for fluoroquinolones, trimethoprim, and any documented ESBL/AmpC/carbapenemase/MRSA phenotype, and downgrade most β-lactams (amoxicillin, cefalexin, co-amoxiclav) to a "caution/flag" tier between 6–24 months. Honda et al. (*J Antimicrob Chemother* 2025;80(8):2234–2240, IORD cohort n=10,216) show that for β-lactams the OR for repeat resistance roughly halves between the <3-month and 3–6-month bin (amoxicillin OR 12.4→6.6; co-amoxiclav 10.6→7.1; cefalexin 9.8→6.7) and ORs largely converge to background by ~36 months, whereas for ciprofloxacin and trimethoprim the predictive signal remains separated beyond 36 months.
- Beyond lookback, the highest-yield LIS-only personalisation signals are: (1) **derived phenotypic flags** (ESBL/AmpC/MRSA/CPE) propagated to drug class — MacFadden et al. *Clin Microbiol Infect* 2018;24(5):493–499 reported specificity 0.92 (95% CI 0.91–0.93) for a 12-month prior R rule in Gram-negative bacteraemia; (2) **recurrence count** ≥3 same-organism episodes in 12 months; (3) **specimen-type-matched prior cultures** as the primary predictor with cross-site lookups restricted to phenotypic mechanisms; and (4) **class-level inference rules** (1st-gen cephalosporin R does *not* hard-exclude 3rd-gen, but ESBL phenotype *does* exclude the whole β-lactam class through 4th-gen).
- For an Australian lab-facing reference tool explicitly NOT a CDS device, the most defensible design is a **two-tier display** ("Hard exclude" with verbatim prior R citation and date; "Caution — historical resistance >X months" displayed alongside the stratified-cohort %S). Population-level antibiograms should follow CLSI M39 5th ed. (2022) and the Australian Commission on Safety and Quality in Health Care's *Specification for a Hospital Cumulative Antibiogram* (December 2019), maintaining ≥30 isolates per cell with hierarchical fallback when ward-level cells are too thin.

## Key Findings

### 1. The lookback window question is antibiotic-, organism- and mechanism-dependent

The single best quantitative dataset is **Honda T, Vazquez-Montes MDLA, Fanshawe TR, Stoesser N, Butler CC, Walker AS, Hayward G. "The impact of inter-infection time on antimicrobial resistance profiles in women with multiple urinary tract infections over time." *J Antimicrob Chemother* 2025;80(8):2234–2240** (n=10,216 women aged ≥16, Oxfordshire, IORD, 2013–2019). Using generalized additive logistic models on paired UTIs, they showed that the odds ratio for resistance at the second UTI, given resistance at the first, decays continuously over the first 12 months and then plateaus, with magnitude of decay differing sharply by drug:

| Antibiotic | OR 0–<3 mo | 3–<6 mo | 6–<12 mo | ≥12 mo |
|---|---|---|---|---|
| Amoxicillin | 12.4 | 6.6 | 4.9 | 1.8 |
| Co-amoxiclav | 10.6 | 7.1 | 4.3 | 2.1 |
| Cefalexin | 9.8 | 6.7 | 4.1 | 2.0 |
| Ciprofloxacin | 19.7 | 9.4 | 7.9 | **3.6** |
| Nitrofurantoin | 15.0 | 6.3 | 5.8 | 3.8 |
| Trimethoprim | 10.9 | 5.9 | 4.6 | **2.3** |
| Pivmecillinam | 41.7 | 16.5 | 9.0 | 4.7 |
| Fosfomycin | 19.9 | 13.8 | 14.5 | 2.5 |

All p<0.001 (fosfomycin ≥12 mo p=0.02). For **E. coli-only pairs**, short-window ORs are dramatically larger (cipro 0–<3 mo OR 104; nitrofurantoin 91; fosfomycin 61). Honda et al. explicitly note that predicted probabilities of resistance for resistant- vs. susceptible-index patients "converged by 36 months for most, but not all (e.g. ciprofloxacin, trimethoprim) antibiotics" — direct evidence that fluoroquinolone and trimethoprim resistance signals persist substantially longer than β-lactam signals.

**MacFadden DR, Coburn B, Shah N, Robicsek A, Savage R, Elligsen M, Daneman N. *Clin Microbiol Infect* 2018;24(5):493–499** (n=1,832 Gram-negative bacteraemia, Canada/US) is the strongest blood-culture study: a prior Gram-negative isolate resistant to a drug within the previous 12 months had **specificity 0.92 (95% CI 0.91–0.93) and PPV 0.66 (0.61–0.70)** for resistance in the index bacteraemia. The authors conclude that a 12-month rule "is highly specific for resistance and should preclude use of that antibiotic." This is the principal evidence base supporting a 12-month bloodstream lookback.

For respiratory recurrent infection, **Zhao et al., *Front Cell Infect Microbiol* 2025** reported that prior cultures had Bayesian PPV >70% for 21 antimicrobials in RRTI, with ciprofloxacin, levofloxacin, cefuroxime, cefotaxime, ampicillin, ampicillin-sulbactam, and ceftriaxone all ≥85%. For wound/SSTIs, Caltabiano et al. (*JAC* 2024 — "Repurposing antibiotic resistance surveillance data … in a remote setting") found prior infection with a resistant pathogen was a strong predictor of both recurrence and resistance.

### 2. Persistence of resistant organisms — the biological floor for the lookback

- **ESBL Enterobacterales (faecal carriage)**: median time to clearance after hospital discharge **6.6 months** in re-admitted patients (Birgand et al., *AJIC* 2013, 40% persistent carriers among 448 re-screened). Travel-acquired ESBL: only 11% of travellers who acquired ESBL-PE during their travels had sustained colonisation 12 months after return (Southeast Sweden Travel Study Group, *PLOS ONE* 2018;13(10):e0205504, n=64). Pooled community colonisation rates from systematic review: 52% at 1 month, 25% at 12 months (Bar-Yoseph et al., *JAC* 2016).
- **ESBL-related subsequent infection**: Goodman et al., *ICHE* 2023 — subsequent ESBL infection occurred only when the index culture was ESBL-producing, with the strongest association within **180 days**; a time-as-continuous nomogram showed risk attenuates after 6 months but remains non-zero through 12 months.
- **MRSA**: median duration of colonisation ~8.5 months / 252 days in the Robicsek A, Beaumont JL, Peterson LR study (*Clin Infect Dis* 2009;48(7):910–913, Northwestern/NorthShore, n=1,564 admissions), but in re-admitted cohorts the half-life of carriage is **549 days** with strong dependence on anatomical site (Chaberny IF et al., "Long-term persistence of MRSA in re-admitted patients," *Infection* 2010;38(5):363–371: HLT only wounds 117 days; HLT mouth/throat/bronchial 627 days; HLT nose/wounds/other 801 days). Community SSTI cohorts show median 140 days to clearance with 44% recurrent colonisation within 6 months (Cluzet et al., *CID* 2015). MRSA flagging beyond 24 months is justified.
- **CPE/carbapenemase**: Bar-Yoseph et al. found CPE carriage can persist >12 months in a significant minority; international consensus and Australian CARAlert practice is to treat any historical CPE as a permanent flag until at least three negative screens.
- **Fluoroquinolone-resistant E. coli (pandemic clones ST131-H30R, ST1193)**: enhanced gut persistence over ~8 months without further antibiotic exposure (Tchesnokova V et al., *CID* 2019). This explains the longer signal persistence Honda et al. observe.

### 3. Guideline positions

- **IDSA 2025 complicated UTI guideline** (Trautner BW, Cortés-Penfield NW, Gupta K, et al., *Clin Infect Dis* 2025, ciaf460; conditional recommendations, very low certainty): "In patients with complicated UTI (including acute pyelonephritis), we suggest avoiding antibiotics to which the patient has had a resistant pathogen isolated from the urine previously … More recent urine cultures may be a better guide than more distant urine cultures. The time frame for paired cultures … varied, but the median was 3–6 months." Separately: "avoiding fluoroquinolones if the patient has been exposed to that class of antibiotic in the past 12 months." IDSA does **not** specify a numeric prior-resistance cut-off.
- **CLSI M39 5th ed. (2022)**: governs cumulative antibiogram methodology — first-isolate per patient per period, ≥30 isolates per organism, only diagnostic isolates, annual reporting; supports stratification by ward/specimen "where threshold volumes are sufficient." Cautions explicitly against unit-stratified antibiograms with <30 isolates.
- **ACSQHC *Specification for a Hospital Cumulative Antibiogram* (Dec 2019)** mirrors CLSI M39 and is the operative Australian standard. **RCPA's *Guideline for Selective Reporting of Antimicrobials in Australia*** (Turnidge, Robson et al.) governs which agents are reported by which sample type — a critical interface with this tool.
- **AURA / AGAR / APAS (Australia)**: APAS captures >124 million susceptibility results to December 2024. AGAR 2024 ASSOP reported 14.9% MRSA among 3,358 SAB episodes. APAS data show ceftriaxone resistance in hospital-onset E. coli bacteraemia rising from 6.8% (2013) to 12.4% (2020), and fluoroquinolone resistance from 13.7% to 21.8% — Australian background prevalence is now high enough that personalisation has clinical and stewardship value.
- **Therapeutic Guidelines: Antibiotic v16/17** does not specify a numeric lookback but consistently advises that empiric choice be tailored to prior microbiology where available, and lists "previous infection or colonisation with MRSA / ESBL / CPE" as standing risk factors influencing empiric choice for sepsis, BSI, cUTI, and febrile neutropenia.

### 4. Predictive-value studies summary

- Linder JA et al., *Clin Infect Dis* 2014, "Predictive Utility of Prior Positive Urine Cultures": at 4–8 weeks between cultures, 57% same isolate identity; at >32 weeks 49%; susceptibility profile same or better in 83% at 4–8 wk and 75% at >32 wk — predictive value remains above chance well beyond 6 months.
- Valentine-King M et al. (*ASH* 2022; follow-up in *J Urol* 2024): in rUTI patients, prior cultures within 2 years had excellent PPV ≥0.85 for ceftriaxone and fluoroquinolone resistance; NPV ≥0.83 for gentamicin/ceftriaxone/cefepime/ciprofloxacin/levofloxacin/nitrofurantoin.
- Yelin I et al., *Nat Med* 2019;25:1143–1152 (n=700,000 UTIs, Maccabi/Israel): personal history (past resistance + past purchases) outperformed local antibiograms — the seminal personalisation paper.
- Kanjilal S et al., *Sci Transl Med* 2020;12:eaay5067: ML decision algorithm reduced second-line antibiotic use 67% and inappropriate prescribing 18% relative to clinicians.
- Elligsen M, Pinto R, Leis JA et al., *Clin Infect Dis* 2021;73:e417–e425 — IDEAS prospective implementation for Gram-negative bacteraemia at Sunnybrook — feasibility evidence for embedding such tools in stewardship.
- Goodman et al., *ICHE* 2023, "Analysis of infections among patients with historical ESBL culture": decision tree for ESBL bacteraemia using history of ESBL within previous 6 months, chronic vascular hardware, age ≥43, recent hospitalisation in high-burden region, ≥6 days antibiotic exposure in prior 6 months — PPV 90.8%, NPV 91.9%.

### 5. Other LIS-only personalisation signals (no prescribing data required)

- **Prior resistance phenotype as an antibiotic-exposure proxy**: Stracy M et al., *Science* 2022 ("Minimizing treatment-induced emergence of antibiotic resistance in bacterial infections") confirmed that observed resistance patterns within the prior year are nearly as informative as prescription history; the marginal value of prescription data over LIS-only history is modest. **The LIS-only constraint is workable.**
- **Recurrence count**: ≥2 same-organism cultures in 6 months or ≥3 in 12 months (the IDSA/AUA rUTI definition) is independently associated with increased resistance odds (Pujades-Rodriguez et al.). The strongest threshold of clinical meaningfulness is ≥3 same-organism episodes in 12 months.
- **Age**: Older age is an independent risk factor for ciprofloxacin, cefazolin, and ceftriaxone resistance in E. coli UTI. Fasugba O, Mitchell BG, Mnatzaganian G, Das A, Collignon P, Gardner A, *PLoS One* 2016;11(10):e0164306 (Canberra Hospital, 5,333 first E. coli UTIs 2009–2013): "Regression analysis indicated an association between increasing age and resistance to ciprofloxacin (regression coefficient = 0.01; P = 0.004), cefazolin (regression coefficient = 0.004; P = 0.038) and ceftriaxone (regression coefficient = 0.01)." A >65 vs. <65 break is the most-cited threshold; the strongest signal is ≥80. Boggan JC et al. demonstrated that paediatric and adult unit antibiograms differ substantially when stratified.
- **Sex**: Beyond UTI, male sex is associated with subsequent ESBL EC/KP infection (Goodman 2023); but for blood/wound/respiratory the signal is modest and largely mediated by age/comorbidity confounders not in LIS data — treat sex as a stratification variable, not a primary risk factor for non-UTI sites.
- **Prior MDR flag**: Resistance to ≥3 drug classes in any prior isolate within 12 months substantially raises the prior probability of MDR in the current episode (Goodman 2023; Stracy 2022). Persist the MDR flag for **24 months** (longer than the per-antibiotic flag), reflecting plasmid-mediated multi-drug resistance epidemiology.
- **Class-level cross-resistance**: A patient resistant to cephalexin (1st-gen) should NOT automatically have ceftriaxone (3rd-gen) hard-excluded — the mechanisms are separable (early UK data: 69% of cefalexin-R E. coli were 3GC-R, but a substantial 31% were not — Findlay J et al., *bioRxiv* 2021). However, **ESBL phenotype** (ceftriaxone-R E. coli/Klebsiella with no carbapenem R) should trigger a class-wide flag covering all penicillins, all cephalosporins through 4th-gen (Australian APAS data confirm 89% of ceftriaxone-R E. coli in Victorian community urine are ESBL: Sherry NL et al., *Antimicrob Resist Infect Control* 2019;8:34). **AmpC phenotype** (chromosomal in Enterobacter, Citrobacter, Serratia; or plasmid-mediated) should trigger flag of all penicillins/cephalosporins except cefepime and carbapenems.
- **Ward-level antibiogram stratification**: Kuster SP et al., *J Antimicrob Chemother* 2008 found E. coli ciprofloxacin %S varied from 64.5% to 95.1% across hospital departments and recommended unit-specific over hospital-wide antibiograms. Critical caveat: ≥30 isolates per stratum is mandatory (CLSI M39); below this, hierarchical fallback to specimen-type→hospital-wide. ICU, oncology/haem, and rehab wards consistently show the largest deviations.
- **Polymicrobial episodes**: Evidence is weaker; a polymicrobial culture is a marker of complicated infection but not independently predictive of resistance beyond what the constituent organism histories already signal.

### 6. Lookback should NOT be uniform across sample types

- **UTI**: prior urine culture is the most predictive — Honda et al. quantification applies primarily here.
- **Bloodstream**: 12-month window from MacFadden's data is appropriate; specificity is very high but PPV is lower because of organism turnover. Bacteraemic patients are often older with comorbidities — the prior signal can come from any sample site, especially for phenotypic flags.
- **Wound/SSTI**: For S. aureus, persistence is much longer than for Gram-negatives — extend MRSA/MSSA flags to 24 months and consider longer for documented MRSA without negative re-screen (Chaberny 2010 HLT 549 days).
- **Respiratory**: In RRTI, the Zhao 2025 cohort suggests prior cultures are excellent predictors for ≥85% PPV antibiotics within the 6–12 month observation window.

## Details

### Recommended tiered lookback configuration

**Tier 1 — Hard exclude (do not display as susceptible regardless of antibiogram)**
- Any prior R result for the same antibiotic within **90 days**, any sample type, any organism (universal safety floor).
- Within **180 days** for fluoroquinolones, trimethoprim, ESBL/AmpC-implicated cephalosporins (ceftriaxone, ceftazidime, cefotaxime, cefepime), and any documented MDR organism (≥3 classes resistant).
- Within **365 days** for ESBL phenotype across all β-lactams except carbapenems; AmpC phenotype across all penicillins/cephalosporins except cefepime/carbapenems; MRSA across all β-lactams except 5th-gen anti-MRSA cephalosporins; any prior CPE for all β-lactams except newer combinations.
- Within **24 months** for MRSA flucloxacillin/oxacillin exclusion (matches MRSA biological persistence half-life ~18 months in Chaberny 2010).
- Permanent (until 3 negative screens) for CPE/CRE.

**Tier 2 — Caution flag (display with warning text + show the prior R result and date)**
- 91–365 days for β-lactams (amoxicillin, augmentin, cefalexin) with prior R — Honda ORs at this range are 2–4× background, no longer >5×.
- 366 days–24 months for fluoroquinolones and trimethoprim — Honda data show ORs of 2–4 persist, especially in E. coli.
- ≥24 months: no flag for non-MDR β-lactam history; informational only.

**Tier 3 — No flag**
- Susceptible (S) prior result has high NPV for continued susceptibility but is NOT a substitute for current susceptibility testing — do not "promote" an antibiotic on the basis of a historical S; only refrain from flagging it.

### Recommended LIS-derivable features for personalisation

1. **Most recent R within 90 / 180 / 365 days, per antibiotic** (currently implemented at 365; refine to graded).
2. **MDR composite flag** — boolean, ≥3 distinct drug classes R in any isolate within 12 months — display persists 24 months.
3. **ESBL / AmpC / MRSA / CPE phenotypic inference** — Enterobacterales R to ceftriaxone with S to cefoxitin and S to carbapenems → ESBL; R to ceftriaxone + R to cefoxitin → AmpC; R to ertapenem/meropenem → CPE-suspect. Apply class-level Tier-1 flags.
4. **MRSA flag** — S. aureus R to oxacillin/flucloxacillin in any prior isolate within 24 months.
5. **Recurrence count** — number of same-organism+same-site isolates in trailing 12 months; meaningful threshold ≥3.
6. **Age band** — paediatric (<16), adult (16–64), older adult (65–79), frail/aged (≥80) — use as stratifier in cohort antibiogram, not as a flag.
7. **Inter-isolate interval** — days since most recent positive culture; use as continuous covariate or weight in cohort calculation.
8. **Polymicrobial history flag** — informational; do not exclude antibiotics on this basis alone.
9. **Ward category collapse** — group wards into ICU / oncology-haem / surgery / general medicine / rehabilitation+aged-care / outpatient/ED for stratification when individual-ward cells <30.

### Cross-sample-type guidance

- The lookback window should be **configurable per sample type AND per antibiotic class** rather than a single global parameter. The "hard exclude / caution / no flag" architecture is the same; only the numeric boundaries differ.
- Urine→urine pairs are the strongest predictor; **cross-sample lookups** (e.g., urine R → BSI flag) are valid for ESBL/MDR/MRSA/CPE phenotypes but should NOT be used to hard-exclude an antibiotic for a different site in a non-resistant-mechanism case. A single nitrofurantoin-R urinary E. coli should not flag any agent in a respiratory sample (nitrofurantoin isn't used there) and should not flag ampicillin for a wound — the cross-site predictive value for non-phenotypic resistance is much weaker.

### Risks of the current uniform 365-day hard exclusion

- **Over-exclusion** for β-lactams: Honda et al. data show that at ≥12 months the OR for cefalexin/amoxicillin is ~2, meaning that the majority of patients with old aminopenicillin R will be susceptible again — hard-exclusion misclassifies the majority. This narrows the recommended panel unnecessarily, potentially driving broader-spectrum prescribing — the opposite of the stewardship goal.
- **Under-exclusion** for MRSA, CPE, fluoroquinolone-R E. coli ST131/ST1193: 12 months is too short. A 24-month or permanent flag is appropriate for these.
- **Sample-type insensitivity**: a remote urine R should not block flucloxacillin choice for a fresh wound culture in a non-MRSA context.
- **No mechanism-aware logic**: ESBL phenotype should propagate to a class — the current per-antibiotic logic misses this and leaves the lab scientist to do the inference manually.

## Recommendations

### Stage 1 (4–8 weeks) — minimum viable refinement
1. Keep the 365-day hard exclusion as a **safety floor** but add a **90-day "very recent R" intensifier** that hard-excludes even at the class level for ESBL/AmpC/MRSA/CPE phenotype detection.
2. Implement an **ESBL/AmpC/MRSA/CPE phenotype detector** as a derived field per organism per episode using standard phenotypic rules. Propagate to class-level Tier-1 flags.
3. Add a **"caution" tier** for antibiotics where the most recent R is 91–365 days old, displaying the prior R date and result alongside the current cohort %S.
4. Document the lookback configuration in a versioned YAML or rule table that the lab scientist (and an external auditor) can inspect — defensibility.

### Stage 2 (3–6 months) — calibrated to local data
5. **Validate** the proposed tier boundaries against your own ~130,000-row dataset by replicating Honda's GAM/categorical OR analysis on your network. Specifically: compute conditional probability of R at episode N+1 given R at episode N as a function of inter-episode interval, for the top 6 organism × top 10 antibiotic cells. Expect to find local-specific decay constants.
6. Extend MRSA flag to 24 months; extend CPE flag to permanent-until-screen-negative; align with state-based critical AMR alert lists (CARAlert).
7. Implement ward-grouping logic with hierarchical fallback: ward → ward-category → hospital → network, switching levels only when cell N≥30 per CLSI M39.
8. Implement the recurrence-count and MDR-composite features.

### Stage 3 (6–12 months) — advanced
9. Replace the discrete tier with a **continuous decay function** (logistic or exponential) fitted per organism × antibiotic class on local data, with the tier display still presented to the user. The underlying probability informs recommendation ranking; the discrete display preserves explainability.
10. Add an **explanation panel** for each recommendation listing: (a) the cohort %S and N used, (b) any historical R results with dates and sample types, (c) any phenotypic class flags, (d) the lookback configuration version. This is the path to defensibility under professional responsibility.
11. Validate non-inferiority of empiric guidance against a held-out set, reporting drug-bug mismatch rates broken down by sample type and ward.

### Thresholds that should change the recommendations
- If your local Honda-style decay analysis shows OR <2 at 6 months for any β-lactam, **shorten** that drug's Tier-1 window to 90 days.
- If local data show >5% of patients with a >24-month-old MRSA culture re-presenting with MSSA, **shorten** the MRSA flag to 18 months.
- If ward-level antibiograms show <5 percentage-point variation from hospital-wide for a given organism, **do not** stratify by ward for that organism — small-cell noise outweighs signal.
- If the Australian Critical Antimicrobial Resistance (CARAlert) priority list adds a new mechanism, automatically promote that mechanism to Tier-1 permanent.

## Caveats

- Honda et al. ORs are derived from a single UK region in women aged ≥16 with culture-positive UTIs; generalisation to Australian male patients, BSI, wound, and respiratory sites is by analogy. Local validation is essential before relying on the exact OR boundaries.
- IDSA 2025 explicitly graded its "avoid antibiotics with prior resistant pathogen" recommendation as **conditional, very low certainty of evidence**. There is no RCT-grade evidence for any specific lookback window.
- The tool's LIS-only constraint is real: prior antibiotic exposure (especially for fluoroquinolones, which IDSA flags at 12 months) cannot be observed directly. The compensating signal — prior fluoroquinolone resistance in any isolate, or prior aminopenicillin R as a proxy for amoxicillin exposure — is informative but imperfect. Document this limitation in the tool's intended-use statement.
- Hierarchical antibiogram fallback when cells are <30 introduces a discontinuity in displayed %S as the patient population changes. Smoothing (e.g., shrinkage estimators / empirical Bayes) is technically preferable but harder to explain; the simpler hierarchical-fallback approach is defensible if the level being used is displayed alongside the rate.
- ESBL/AmpC/CPE phenotypic inference from disk-diffusion/MIC data alone has known false-positive and false-negative rates; cross-checking against any molecular results in the LIS, where available, is preferred.
- The current 1-year lookback is **not unsafe** — its principal failure mode is over-exclusion (the safer side of the error trade-off for an AMS tool designed to be cautious). The recommended refinements improve specificity without compromising safety.
- "False negatives are more dangerous than false positives" is the stated design constraint. Every threshold in the proposed framework is set asymmetrically: hard exclusion is broader than the OR point estimate would suggest, and the caution tier provides a second safety net. This is the correct posture for a lab reference tool flagging pending samples to treating clinicians.
- The tool is a **laboratory reference tool**, not a CDS or medical device. Recommendations must therefore be framed as statistical guidance about cohort %S and patient history annotations, never as prescriptive treatment instructions. Display language matters: "Historical resistance recorded — review" is appropriate; "Do not prescribe X" is not.