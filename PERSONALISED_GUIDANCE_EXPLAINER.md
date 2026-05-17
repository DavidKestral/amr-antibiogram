# How Personalised Antibiotic Guidance Works
### A guide for laboratory microbiology scientists

---

## What this tool does — and what it doesn't

The **Personalised Antibiotic Guidance** tab gives you a ranked antibiotic recommendation list for a specific pending microbiology sample, based on two things:

1. **This patient's own prior resistance history** — have they had a resistant result for this antibiotic before, and how recently?
2. **What worked for similar patients in this institution** — what percentage of isolates matching this organism, sample type, and demographic context were susceptible?

> **This tool does not prescribe.** It is a laboratory reference — a structured way to surface the same information you would look up manually. It does not replace clinical judgement, and no recommendation should be acted on without review by a qualified microbiologist or clinician.

---

## The two-layer engine

Every time you click **Run Personalised Guidance**, the engine runs two independent analyses and combines them to produce the recommendation list.

```
Patient history (Layer 1)          Cohort antibiogram (Layer 2)
─────────────────────────          ───────────────────────────
Prior R results for this patient   Released results for:
filtered to this organism          • same organism
                                   • same sample type
                                   • same hospital / ward / age / sex
                                   (with fallback if N is too small)

       ↓ hard-exclude if           ↓ %S calculated from
         recent prior R              matched isolates

       FINAL RANKED LIST (AWaRe ordered, %S descending within each tier)
```

---

## Layer 1 — Patient history: the prior-resistance check

Before any cohort statistics are calculated, the engine reviews this patient's **complete prior released microbiology record** (all episodes before the current sample collection date). It is looking for prior **Resistant (R)** results for the same organism and each antibiotic being considered.

### Three possible outcomes per antibiotic

The engine does not use a simple "resistant in the last year → exclude" rule. It applies a **tiered lookback** that considers both how recent the prior R was and which drug class the antibiotic belongs to.

| Outcome | What it means | What you see |
|---------|---------------|--------------|
| **Hard exclude** | Prior R was recent enough that the antibiotic is clinically unsafe to recommend | Antibiotic moves to the ❌ Excluded section, removed from recommendation list |
| **Caution** | Prior R was recorded, but it is old enough that the risk may have resolved — however the class biology means it is worth flagging | Antibiotic stays in the recommendation list with a ⚠ caption |
| **No flag** | No prior R found, or prior R is old enough that it is not considered relevant | Antibiotic appears normally in the recommendation list |

### How "recent enough" is defined — drug-class-specific windows

The thresholds differ by drug class, based on published evidence about how long resistance tends to persist:

| Drug class | Hard-exclude window | Caution window |
|------------|--------------------:|---------------:|
| **Fluoroquinolones** (e.g. ciprofloxacin, norfloxacin) | Prior R within **365 days** | Prior R within **365–730 days** (up to 2 years) |
| **Folate inhibitors** (e.g. trimethoprim, trimethoprim/sulfamethoxazole) | Prior R within **365 days** | Prior R within **365–730 days** (up to 2 years) |
| **All other classes** (penicillins, cephalosporins, aminoglycosides, etc.) | Prior R within **365 days** | No extended caution window |

The extended 2-year caution window for fluoroquinolones and folate inhibitors is based on Honda et al. (2025, *Journal of Antimicrobial Chemotherapy*), which found that the odds of resistance persisting beyond 12 months remained approximately 2–4× elevated for these classes compared to background rates. For β-lactam classes (penicillins, cephalosporins, carbapenems), the evidence for extended persistence is weaker, so the standard 12-month window is used conservatively.

### The "Very recent R" intensifier

If prior R was documented within the last **90 days**, the excluded entry shows a ⛔ badge labelled **"Very recent R — Xd ago"** to distinguish it from older documented resistance. This matters clinically because very recent R is more likely to reflect the organism currently being cultured.

### What the prior-resistance check uses — and what it ignores

- ✅ Uses: Released results only. Pending or unreleased results are never used.
- ✅ Uses: Same organism as the current sample. Prior R to a different organism does not trigger exclusion.
- ✅ Uses: The collection date of the current sample as the cut-off ("strictly prior"). Future-dated or same-day results are excluded to prevent data leakage.
- ❌ Does not use: Intermediate (I) results. Only R results trigger exclusion or caution.
- ❌ Does not use: Results from other institutions unless they appear in the local LIS record.

---

## Layer 2 — Cohort antibiogram: "patients like this"

Once the prior-resistance check is complete, the engine calculates a local susceptibility rate (%S) for each antibiotic using **released results from patients who match this one**. This is effectively a real-time, filtered antibiogram.

### What "matching" means

The engine applies filters in this order, from most specific to least:

1. **Organism + Sample type + Hospital + Ward + Age group + Sex** (strictest)
2. Drop Ward → **Organism + Sample type + Hospital + Age group + Sex**
3. Drop Age → **Organism + Sample type + Hospital + Sex**
4. Drop Sex → **Organism + Sample type + Hospital**
5. Drop Hospital → **Organism + Sample type** (broadest allowed)

The engine moves to the next level only if the current level has **fewer than 30 matching isolates**. At the broadest level, if there are still fewer than 10 isolates for a given antibiotic, that antibiotic is **silently suppressed** — you will not see it in the list. This prevents recommendations based on statistically meaningless sample sizes.

> **Critical rule:** The organism filter is **never dropped**. A susceptibility rate calculated across mixed organisms is clinically meaningless, so the engine will always require an organism match.

When a result is shown from a broader cohort than the strict match, you will see:  
⚠ *Stratification broadened (organism+sample+hospital) due to N<30 at the strict level.*

### Time window

The cohort %S calculation only uses results from the **last 24 months** (configurable). This means the recommendation reflects recent local patterns, not historical data that may no longer be representative.

### How %S is calculated

```
%S = (number of Susceptible results) / (total Susceptible + Intermediate + Resistant results) × 100
```

Each unique isolate (identified by sample ID) is counted once per antibiotic, not per result row.

### Recommendation status thresholds

| Status | %S range | Display |
|--------|----------|---------|
| **Recommended** | ≥ 80% | Green pill |
| **Caution** | 50–79% | Amber pill |
| **Avoid** | < 50% | Red pill |

---

## How the final list is ordered

Within the layer-2 recommendations, antibiotics are ordered by:

1. **WHO AWaRe category** — Access antibiotics always appear before Watch; Watch before Reserve. This reflects stewardship principles: use the narrowest appropriate spectrum first.
2. **%S descending** — within the same AWaRe tier, higher susceptibility appears first.

| AWaRe tier | Meaning | Icon |
|------------|---------|------|
| **Access** | First-line, narrow spectrum, low resistance selection pressure | 🟢 |
| **Watch** | Broader spectrum; use when Access agents fail or are unsuitable | 🟡 |
| **Reserve** | Last-resort agents; use only when all else fails | 🔴 |

---

## What the captions under each antibiotic tell you

Each recommendation entry has a caption line with context:

| Caption | What it means |
|---------|---------------|
| *Cohort: organism+sample+sex+age+ward+hospital (last 24 months, N=47)* | The strictest matching cohort was used; 47 isolates contributed to this rate |
| *⚠ Stratification broadened (organism+sample+hospital) due to N<30 at the strict level* | Not enough local ward/age/sex data; the rate comes from a broader pool |
| *⚠ Historical R recorded 420d ago — within extended caution window. Review prior results.* | This patient had a prior resistant result 420 days ago. For fluoroquinolones/folate inhibitors, the caution window extends to 730 days, so this is flagged |
| *⚠ Patient has prior resistance to another drug in the same class (≤12 months)* | A different drug in the same class was resistant within the past year — may indicate class-level resistance (e.g. another fluoroquinolone was R; ciprofloxacin may behave similarly) |

---

## The excluded section

Antibiotics removed by the Layer 1 prior-resistance check appear below the recommendation list under **"Excluded due to prior documented resistance"**.

Each entry shows:
- The antibiotic name and AWaRe tier
- How long ago the prior R was documented (e.g. "Prior R — 87d ago")
- The cohort %S the antibiotic *would have had* if it had not been excluded — useful context for whether the cohort data would have supported it

> **Why show the counterfactual %S?** Because if a patient's prior R is 370 days old and the cohort %S is 92%, you may want to consider whether a specialist review of the exclusion is warranted. The tool excludes it automatically, but gives you the information to make a clinical judgement call.

Excluded entries are shown in two ways:
- ⛔ **Very recent R — Xd ago** — prior R within 90 days (highest concern)
- ❌ **Prior R — Xd ago** — prior R within the hard-exclude window but not very recent

---

## The Patient History panel

Above the recommendation list, the **Patient History** panel summarises this patient's prior microbiology:

| Metric | What it counts |
|--------|---------------|
| **Prior episodes** | Distinct sample episodes before this collection date |
| **Distinct R antibiotics (1y)** | How many different antibiotics this patient was resistant to in the past 12 months |
| **Prior R in last 90d** | How many antibiotics had a resistant result within the last 90 days |
| **MDR flag (1y)** | Whether this patient was resistant to ≥3 distinct drug classes in any single prior episode |

Banners shown in the history panel:
- 🔴 *Documented prior resistance (≤12 months): Ciprofloxacin, Trimethoprim* — antibiotics with prior R in the last year (these will appear in the excluded section)
- ⚠ *Historical resistance in extended caution window for: Ciprofloxacin* — prior R between 12–24 months for a class with extended caution (these appear in the recommendation list with a caution annotation, not excluded)
- ⚠ *Prior resistance in the same drug class (≤12 months)* — a different antibiotic in the same class was recently resistant

---

## What happens when there is no patient selected

If you run guidance without a patient selected (e.g. using the Episode Details form manually without selecting from the patient list), Layer 1 is skipped entirely — no prior-resistance flags are applied. The recommendation list is derived from Layer 2 alone (cohort %S for the specified organism, sample type, and demographics). This mode is useful for testing or for organism/site combinations where no patient context is relevant.

---

## Common questions

**Q: Why is an antibiotic I expected to see not in the list?**

Most common reasons:
1. Fewer than 10 isolates matched this organism at any fallback level → suppressed due to insufficient data
2. Prior R within the hard-exclude window → check the Excluded section below the list
3. The antibiotic is not routinely tested for this organism/sample type in local practice → not in the source data

**Q: The cohort %S is high (e.g. 91%) but the recommendation says "Caution" — why?**

This can happen when an antibiotic is in the Caution tier because of a prior-class resistance flag (⚠ caption), not because of the %S. The status pill reflects cohort %S only; the caution captions are separate annotations.

**Q: Why does the cohort show N=12 when I expected more isolates?**

Check whether the stratification was broadened (caption will say so). If N=12 is shown at the broadest level (organism+sample type only), it means this organism has genuinely been tested against this antibiotic fewer than 30 times in the last 24 months at this institution — the result is shown with N=12 as a "use with caution" value, not suppressed, because ≥10 isolates is the floor for display.

**Q: The excluded section shows a counterfactual %S of 95% — can I override the exclusion?**

The tool does not have an override mechanism. If you believe the exclusion is not clinically warranted (e.g. the prior R was a different strain, or there is other clinical context), the recommendation decision should be escalated to a microbiologist or infectious diseases physician who can review the full record.

**Q: Why are some antibiotics shown in the recommendation list with ⚠ caution but not excluded?**

These are antibiotics in the "caution tier" of the tiered lookback — prior R was documented, but it is old enough (e.g. 15 months ago for a fluoroquinolone) that it falls outside the hard-exclude window and inside the extended caution window. The antibiotic remains available as a recommendation, but you are alerted to review the history before proceeding.

---

## Source data and reliability

All recommendations are derived directly from **released laboratory susceptibility results** in the local LIS database. No machine learning models, calibration models, or external reference populations are used. The output is fully traceable — every %S value shown corresponds to a specific count of S and R results from real isolates at this institution.

The tool is only as current as the data it can access. During periods of rapid local resistance emergence, the 24-month cohort window may lag behind the current situation — the stewardship KPI dashboard and antibiogram explorer can help identify emerging trends.

---

*For professional use only. Not a substitute for clinical judgement. All guidance should be reviewed by a qualified microbiologist or clinician before acting.*
