"""
dashboard.py
============
Streamlit front-end for the AMR Clinical Decision Support tool.

Implements the 6 dashboard components described in CONTEXT.md §12:
  1. Patient Selector
  2. Previous Episodes Table
  3. Previous Tests Table (with conditional formatting)
  4. ML Recommendation Panel (with SHAP)
  5. Epidemiology Summary (local antibiogram)
  6. De-escalation Opportunity List

The UI is driven by a DataProvider interface, allowing it to run on
mock CSV data (MockDataProvider) or a live LIS database (LiveDataProvider)
without changing the UI code.

Usage
-----
    streamlit run dashboard.py
"""

import logging
import inspect
import re
import sys
from datetime import date as _date
from pathlib import Path

import pandas as pd
from pandas.io.formats.style import Styler
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Ensure repo root is on sys.path
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent))

from backend.data_pipeline import load_config
from backend.data_providers import MockDataProvider
from backend.model_training import load_registry
from utils.antibiogram_explorer import (
    TIME_PERIOD_OPTIONS,
    antibiogram_pdf_filename,
    build_antibiogram_pdf,
    compute_antibiogram,
    get_antibiogram_antibiotics,
    get_antibiogram_organisms,
)
from utils.aura_export import generate_aura_export, get_aura_preview
from utils.aware_kpi import (
    compute_aware_breakdown,
    compute_aware_kpis,
    compute_monthly_access_trend,
    COLOUR_MAP,
    TARGET_ACCESS_PCT,
    TARGET_RESERVE_PCT,
)
from utils.manual_prediction import render_manual_prediction  # dormant — kept for rollback
from utils.personalised_guidance import render_personalised_guidance
from utils.naps_export import build_naps_audit, generate_naps_export, get_audit_summary
# from utils.tester_notes import render_tester_notes  # disabled: Test Mode

# ---------------------------------------------------------------------------
# Page config and initial setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AMR Clinical Decision Support",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# TGA Disclaimer (always visible)
st.markdown(
    "<div style='background-color: #FFFFE0; padding: 10px; border: 1px solid #E6DB55; "
    "border-radius: 5px; margin-bottom: 20px;'>"
    "<b>Disclaimer:</b> For professional use only. This tool does not replace clinical "
    "judgment. Results are predictive only and must be reviewed by a qualified clinician."
    "</div>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------
@st.cache_resource
def get_provider():
    """Load config, model registry, and initialize the DataProvider."""
    cfg = load_config()
    models_dir = cfg["data"]["models_dir"]
    try:
        registry = load_registry(models_dir)
    except FileNotFoundError:
        st.error(
            f"Model registry not found in `{models_dir}`. "
            "Please run `train_models.py` first."
        )
        registry = None
    # Ward/hospital casing normalisation happens at the data source inside
    # MockDataProvider.__init__ (CHANGE_REQUEST_general_guidance_released_and_casing.md
    # Task 2) — no further normalisation needed here.
    return MockDataProvider(cfg, registry)

provider = get_provider()

# ---------------------------------------------------------------------------
# Session-state initialisation
# ---------------------------------------------------------------------------
_SS_DEFAULTS: dict = {
    "selected_patient_id":  None,   # active patient
    "selected_episode_id":  None,   # episode filter (Components 3a + 3)
    "selected_samp_seq":    None,   # currently highlighted pending sample
    "search_bar_query":     "",     # text held in the universal search bar
    "search_bar_next_value": None,  # deferred update applied before widget draw
    "c4_sample_id":         "",     # Component 4 field values
    "c4_age":               None,
    "c4_sex":               "",
    "c4_ward":              "",
    "c4_hospital":          "",
    "c4_sample_type":       "",
    "c4_site":              "",
    "c4_organism":          "",
    "c4_auto_filled":       False,  # flag → show "pre-filled" banner in C4
    "c4_episode_date":      None,   # episode_date of the selected pending sample (or None = today)
}
for _k, _v in _SS_DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ---------------------------------------------------------------------------
# Flush any deferred search-bar value BEFORE the widget is rendered.
# We cannot write to a widget's session-state key after it has been drawn;
# instead, result buttons and the Clear button write to 'search_bar_next_value'
# and we apply it here, at the very top of the run.
# ---------------------------------------------------------------------------
_next_search = st.session_state.pop("search_bar_next_value", None)
if _next_search is not None:
    st.session_state["search_bar_query"] = _next_search


def _apply_prefill(prefill: dict) -> None:
    """Atomically apply a search / pending-sample click prefill to session state."""
    st.session_state["c4_sample_id"]   = str(prefill.get("sample_id",   "") or "")
    st.session_state["c4_age"]         = prefill.get("age")
    st.session_state["c4_sex"]         = str(prefill.get("sex",         "") or "")
    st.session_state["c4_ward"]        = str(prefill.get("ward",        "") or "")
    st.session_state["c4_hospital"]    = str(prefill.get("hospital",    "") or "")
    st.session_state["c4_sample_type"] = str(prefill.get("sample_type", "") or "")
    st.session_state["c4_site"]        = str(prefill.get("site",        "") or "")
    st.session_state["c4_organism"]    = str(prefill.get("organism",    "") or "")
    st.session_state["c4_auto_filled"] = True
    # Store the pending sample's collection date so get_ml_prediction uses it
    # as the episode_date reference (prior-history cutoff).  None = fall back to today.
    raw_ep = prefill.get("episode_date")
    st.session_state["c4_episode_date"] = pd.Timestamp(raw_ep).normalize() if raw_ep is not None else None
    # NOTE: the selectboxes use no widget key= so they always re-evaluate
    # index= from the data keys above — no widget-key purge needed.

    # Bridge to the Manual Prediction form (man_*) so Episode Details
    # auto-populate when a pending sample is selected.
    st.session_state["man_sample_type"] = str(prefill.get("sample_type", "") or "")
    st.session_state["man_organism"]    = str(prefill.get("organism",    "") or "")
    st.session_state["man_ward"]        = str(prefill.get("ward",        "") or "")
    st.session_state["man_hospital"]    = str(prefill.get("hospital",    "") or "")
    # Partial pinfo so age/sex flow to the model via _render_episode_form
    st.session_state["man_pinfo"] = {
        "age":    prefill.get("age"),
        "gender": str(prefill.get("sex", "") or ""),
    }
    st.session_state["man_auto_filled"] = True
    # Clear stale prediction result from a previous sample selection
    st.session_state["man_rec_data"]    = None
    st.session_state["man_form_values"] = None
    # Write directly to the selectbox widget keys.  Streamlit selectboxes with
    # key= ignore index= when the key already exists in session state, so
    # populating the data keys above is not enough — we must set the widget
    # keys themselves.  Pending-sample values come from the same _df_long
    # source as the option lists, so they are guaranteed to be valid options.
    _samp_v = str(prefill.get("sample_type", "") or "")
    _org_v  = str(prefill.get("organism",    "") or "")
    _hosp_v = str(prefill.get("hospital",    "") or "")
    _ward_v = str(prefill.get("ward",        "") or "")
    if _samp_v: st.session_state["man_st_widget"]   = _samp_v
    else:       st.session_state.pop("man_st_widget", None)
    # Organism dropdown includes "" as the first option, so writing "" is safe
    st.session_state["man_org_widget"] = _org_v
    if _hosp_v: st.session_state["man_hosp_widget"] = _hosp_v
    else:       st.session_state["man_hosp_widget"] = "All hospitals"
    if _ward_v: st.session_state["man_ward_widget"] = _ward_v
    else:       st.session_state["man_ward_widget"] = "All wards"


def _reset_on_patient_change() -> None:
    """Clear all per-patient state (call on patient switch or search clear)."""
    st.session_state["selected_episode_id"] = None
    st.session_state["selected_samp_seq"]   = None
    st.session_state["c4_auto_filled"]      = False
    st.session_state["c4_episode_date"]     = None
    st.session_state["c4_hospital"]         = ""
    for _k in ("c4_sample_id", "c4_sex", "c4_ward", "c4_sample_type",
               "c4_site", "c4_organism"):
        st.session_state[_k] = ""
    st.session_state["c4_age"] = None
    # Selectboxes have no widget key= so they reset automatically via index=.

    # Also clear Manual Prediction form state on patient switch
    for _k in ("man_sample_type", "man_organism", "man_ward", "man_hospital"):
        st.session_state[_k] = ""
    st.session_state["man_pinfo"]       = {}
    st.session_state["man_auto_filled"] = False
    st.session_state["man_rec_data"]    = None
    st.session_state["man_form_values"] = None
    # Reset widget keys so selectboxes show their default options on next render.
    # Sample-Type/Organism: pop so Streamlit falls back to index=0.
    # Hospital/Ward: write the sentinel value (the index-0 option).
    st.session_state.pop("man_st_widget",  None)
    st.session_state.pop("man_org_widget", None)
    st.session_state["man_hosp_widget"] = "All hospitals"
    st.session_state["man_ward_widget"] = "All wards"


# ---------------------------------------------------------------------------
# General Antibiotic Guidance (Tab 2) — helpers
# ---------------------------------------------------------------------------
_GEN_TOP_ORGANISMS  = 5
_GEN_TOP_COLS       = 10
_GEN_AGE_BANDS: "dict[str, tuple[int, int]]" = {
    "0–17 (Paediatric)":   (0, 17),
    "18–39 (Young adult)": (18, 39),
    "40–64 (Adult)":       (40, 64),
    "65–79 (Older adult)": (65, 79),
    "80+ (Elderly)":       (80, 200),
}
_GEN_AWARE_PREFIX   = {
    "Access":         "🟢",
    "Watch":          "🟡",
    "Reserve":        "🔴",
    "Not classified": "⚪",
}

# Best-effort Gram-negative organism set — values match what appears in
# `_df_long["organism"]` (mix of full Linnaean names + 4-letter LIS codes).
# Used to filter intrinsically-resistant organism × antibiotic pairs from the grid.
_GEN_GRAM_NEG_ORGANISMS: "set[str]" = {
    "Escherichia coli",          "ESCO",
    "Klebsiella pneumoniae",     "KLPN",
    "Klebsiella oxytoca",        "KLOX",
    "Klebsiella aerogenes",      "KLAE",
    "Proteus mirabilis",         "PRMI",
    "Proteus vulgaris",          "PRVU",
    "Pseudomonas aeruginosa",    "PSAE",
    "Acinetobacter baumannii",   "ABS1", "ACBA",
    "Acinetobacter species",     "ACSP",
    "Enterobacter cloacae",      "ENCL",
    "Enterobacter aerogenes",    "ENAE",
    "Citrobacter freundii",      "CIFR",
    "Citrobacter koseri",        "CIKO",
    "Serratia marcescens",       "SEMA",
    "Morganella morganii",       "MOMO",
    "Stenotrophomonas maltophilia", "STMA",
    "Providencia rettgeri",      "PRRE",
    "Providencia stuartii",      "PRST",
}

# ESCAPPM (chromosomal AmpC) organisms — used for the ESBL/AmpC alert in Branch 2.
_GEN_ESCAPPM_ORGANISMS: "set[str]" = {
    "Enterobacter cloacae",    "ENCL",
    "Enterobacter aerogenes",  "ENAE",
    "Serratia marcescens",     "SEMA",
    "Citrobacter freundii",    "CIFR",
    "Aeromonas hydrophila",    "AEHY",
    "Proteus vulgaris",        "PRVU",
    "Providencia rettgeri",    "PRRE",
    "Providencia stuartii",    "PRST",
    "Morganella morganii",     "MOMO",
}

# Antibiotic class membership for resistance-pattern alerts. Derived from
# `data/drug_class_mapping.csv` so adding a new carbapenem / 3GC there
# automatically widens detection. All names stored lowercase for matching.
def _gen_load_class_set(class_name: str, fallback: "set[str]") -> "set[str]":
    try:
        _dc = pd.read_csv(Path(__file__).parent / "data" / "drug_class_mapping.csv")
        _dc.columns = [c.strip().lower() for c in _dc.columns]
        members = (
            _dc.loc[_dc["drug_class"].astype(str).str.strip().str.lower() == class_name,
                    "antibiotic"]
            .astype(str).str.strip().str.lower()
            .tolist()
        )
        return set(members) if members else set(fallback)
    except Exception:
        return set(fallback)

_GEN_CARBAPENEMS_LC: "set[str]" = _gen_load_class_set(
    "carbapenems", fallback={"meropenem", "imipenem", "ertapenem", "doripenem"},
)
_GEN_3GC_LC: "set[str]" = _gen_load_class_set(
    "cephalosporins_3g", fallback={"ceftriaxone", "cefotaxime", "ceftazidime"},
)

# Resistance-pattern alert thresholds — both conditions must be met (AND logic)
# to fire. EUCAST/NAPS-aligned: 5%/3 for carbapenems, 10%/5 for 3GC ESBL pattern.
_GEN_CARBAPENEM_ALERT_PCT: float = 5.0
_GEN_CARBAPENEM_ALERT_N:   int   = 3
_GEN_ESBL_ALERT_PCT:       float = 10.0
_GEN_ESBL_ALERT_N:         int   = 5

# Intrinsic-resistance pairs — antibiotic → set of organisms with no native activity.
# Best-effort; not exhaustive. Hides the cell so it doesn't waste a column slot.
_INTRINSIC_RESISTANCE: "dict[str, set[str]]" = {
    "Vancomycin":      _GEN_GRAM_NEG_ORGANISMS,
    "Flucloxacillin":  _GEN_GRAM_NEG_ORGANISMS,
}


def _gen_dedupe_isolates(df: pd.DataFrame) -> pd.DataFrame:
    """Reduce a `_df_long` slice to one row per unique isolate.

    Prefers `samp_seq` (LIS sample ID) when available; falls back to the
    composite `(patient_id, episode_date, organism)` key. Without dedup,
    `_df_long` row counts are inflated ~10× by per-antibiotic rows.
    """
    if df.empty:
        return df
    if "samp_seq" in df.columns:
        return df.drop_duplicates(subset=["samp_seq"])
    composite = [c for c in ("patient_id", "episode_date", "organism") if c in df.columns]
    return df.drop_duplicates(subset=composite) if composite else df


def _gen_strip_aware_prefix(label: str) -> str:
    """Drop the leading AWaRe emoji prefix from a grid column header."""
    parts = label.split(" ", 1)
    if len(parts) == 2 and parts[0] in _GEN_AWARE_PREFIX.values():
        return parts[1]
    return label


def _gen_filter_df_long(
    df: pd.DataFrame,
    *,
    sex_code: "str | None" = None,      # "M" or "F" (raw _df_long value)
    age_lo: "int | None"   = None,
    age_hi: "int | None"   = None,
    sample_type: "str | None" = None,
    hospital: "str | None" = None,
    ward: "str | None"     = None,
) -> pd.DataFrame:
    """Filter _df_long to the slice matching the user's General-tab filters."""
    out = df
    # Only released laboratory results are counted in General Guidance —
    # matches the Personalised Guidance cohort engine and the antibiotic
    # rate table.  Applied here (upstream) rather than only in
    # _gen_compute_abx_rates so the "Matching isolates" metric and
    # _gen_top_organisms also operate on released-only data.
    # See CHANGE_REQUEST_general_guidance_released_and_casing.md Task 3.
    if "released" in out.columns:
        out = out[out["released"]]
    if sex_code:
        out = out[out["sex"].astype(str).str.upper() == sex_code.upper()]
    if age_lo is not None and age_hi is not None:
        out = out[out["age"].between(int(age_lo), int(age_hi), inclusive="both")]
    if sample_type:
        out = out[out["sample_type"] == sample_type]
    # Normalise filter values before comparison.  The df columns are already
    # uppercase-stripped at the data source (MockDataProvider.__init__,
    # see CHANGE_REQUEST_general_guidance_released_and_casing.md Task 2);
    # this block uppercases the FILTER value so the comparison is
    # case-insensitive end-to-end.  The sentinel tuples cover every "All / Not
    # specified" string used by any tab so this helper is reusable —
    # tab_general's _gen_val() converts "— Not specified —" to None upstream,
    # but defensive checking here protects future callers from the
    # Antibiogram Explorer / KPI tabs which use "All Wards" / "All Hospitals".
    # See CHANGE_REQUEST_general_guidance_released_and_casing.md Task 6.
    _HOSPITAL_SENTINELS = ("All", "All hospitals", "All Hospitals", "— Not specified —", "")
    _WARD_SENTINELS     = ("All", "All wards",     "All Wards",     "— Not specified —", "")
    if hospital and hospital not in _HOSPITAL_SENTINELS:
        hospital = hospital.strip().upper()
        out = out[out["hospital"] == hospital]
    if ward and ward not in _WARD_SENTINELS:
        ward = ward.strip().upper()
        out = out[out["ward"] == ward]
    return out


def _gen_top_organisms(
    filtered_df: pd.DataFrame,
    n: int = _GEN_TOP_ORGANISMS,
) -> "tuple[list[tuple[str, int]], int]":
    """Return ([(organism, isolate_count), ...], total_unique_isolates).

    Dedupes to one row per isolate before counting (so `n` reflects culture
    frequency, not antibiotic-result rows).
    """
    if filtered_df.empty:
        return [], 0
    deduped = _gen_dedupe_isolates(filtered_df)
    total_isolates = len(deduped)
    counts = deduped["organism"].dropna().value_counts().head(n)
    return list(counts.items()), total_isolates


def _gen_build_susceptibility_grid(
    org_abx_rates: list,   # [(organism, isolate_count, isolate_pct, rates_df), ...]
    top_k_cols: int = _GEN_TOP_COLS,
) -> pd.DataFrame:
    """Assemble the rows × cols %S grid from raw per-organism susceptibility rates.

    Rows   = organisms (labelled with isolate count + frequency %).
    Cols   = top K antibiotics by mean %S across rows; ordered left→right descending.
    Cells  = susceptibility % as float (NaN when the organism has no row for that
             antibiotic — i.e. fewer than the per-antibiotic sample-size minimum,
             or the pair is intrinsically resistant per `_INTRINSIC_RESISTANCE`).
    """
    if not org_abx_rates:
        return pd.DataFrame()

    per_org: "dict[str, dict[str, float]]" = {}
    abx_to_aware: "dict[str, str]"          = {}
    for organism, _, _, rates_df in org_abx_rates:
        susc_map: "dict[str, float]" = {}
        if rates_df is not None and not rates_df.empty:
            for _, row in rates_df.iterrows():
                abx = row["antibiotic"]
                # Skip intrinsically-resistant pairs so they don't waste a column slot.
                if organism in _INTRINSIC_RESISTANCE.get(abx, set()):
                    continue
                susc_map[abx] = float(row["pct_susceptible"])
                abx_to_aware.setdefault(
                    abx, row.get("aware_category") or "Not classified"
                )
        per_org[organism] = susc_map

    all_abx: set = set()
    for m in per_org.values():
        all_abx.update(m.keys())
    if not all_abx:
        return pd.DataFrame()

    mean_susc = {
        abx: sum(m[abx] for m in per_org.values() if abx in m)
             / max(1, sum(1 for m in per_org.values() if abx in m))
        for abx in all_abx
    }
    top_abx = [a for a, _ in sorted(mean_susc.items(), key=lambda kv: kv[1], reverse=True)[:top_k_cols]]

    def _col_label(abx: str) -> str:
        cat = abx_to_aware.get(abx, "Not classified")
        prefix = _GEN_AWARE_PREFIX.get(cat, _GEN_AWARE_PREFIX["Not classified"])
        return f"{prefix} {abx}"

    labels = [
        f"{org} (n={n_records:,} · {pct:.1f}%)"
        for org, n_records, pct, _ in org_abx_rates
    ]
    data = {
        _col_label(abx): [per_org[org].get(abx, float("nan")) for org, _, _, _ in org_abx_rates]
        for abx in top_abx
    }
    return pd.DataFrame(data, index=labels)


def _gen_resistance_alerts(org_abx_rates: list) -> "list[tuple[str, str]]":
    """Detect clinically significant resistance patterns from raw rates.

    Applies AND-logic gates (`%R >= threshold AND n_R >= count`) so small-cohort
    or single-isolate noise doesn't trigger an alert. Per organism, picks the
    worst (highest %R) carbapenem / 3GC row that meets the gate. Consolidates
    organisms into at most one banner per alert type.

    Returns [(level, msg), ...] where level is "error" or "warning".
    """
    carb_hits: "list[tuple[str, float, int, int]]" = []   # (organism, %R, n_R, n_tested)
    esbl_hits: "list[tuple[str, float, int, int]]" = []

    for organism, _, _, rates_df in org_abx_rates:
        if rates_df is None or rates_df.empty:
            continue
        rates_df = rates_df.copy()
        rates_df["_lc"] = rates_df["antibiotic"].astype(str).str.strip().str.lower()

        # Carbapenem alert — Gram-negatives only.
        if organism in _GEN_GRAM_NEG_ORGANISMS:
            carbs = rates_df[rates_df["_lc"].isin(_GEN_CARBAPENEMS_LC)]
            qualifying = carbs[
                (carbs["pct_resistant"] >= _GEN_CARBAPENEM_ALERT_PCT) &
                (carbs["n_resistant"]   >= _GEN_CARBAPENEM_ALERT_N)
            ]
            if not qualifying.empty:
                worst = qualifying.sort_values("pct_resistant", ascending=False).iloc[0]
                carb_hits.append((
                    organism,
                    float(worst["pct_resistant"]),
                    int(worst["n_resistant"]),
                    int(worst["n_tested"]),
                ))

        # ESBL alert — ESCAPPM only, on 3rd-gen cephalosporins.
        if organism in _GEN_ESCAPPM_ORGANISMS:
            cephs = rates_df[rates_df["_lc"].isin(_GEN_3GC_LC)]
            qualifying = cephs[
                (cephs["pct_resistant"] >= _GEN_ESBL_ALERT_PCT) &
                (cephs["n_resistant"]   >= _GEN_ESBL_ALERT_N)
            ]
            if not qualifying.empty:
                worst = qualifying.sort_values("pct_resistant", ascending=False).iloc[0]
                esbl_hits.append((
                    organism,
                    float(worst["pct_resistant"]),
                    int(worst["n_resistant"]),
                    int(worst["n_tested"]),
                ))

    alerts: "list[tuple[str, str]]" = []
    if carb_hits:
        if len(carb_hits) == 1:
            org, pct, n_r, n_t = carb_hits[0]
            msg = (
                f"🔴 Carbapenem resistance detected in: **{org}**\n\n"
                f"{pct:.1f}% resistant — {n_r} resistant isolates out of {n_t} tested. "
                f"Consider Reserve agents and notify Infection Control."
            )
        else:
            lines = "\n".join(
                f"- **{org}**: {pct:.1f}% resistant — {n_r} resistant isolates out of {n_t} tested"
                for org, pct, n_r, n_t in carb_hits
            )
            msg = (
                f"🔴 Carbapenem resistance detected in:\n\n{lines}\n\n"
                f"Consider Reserve agents and notify Infection Control."
            )
        alerts.append(("error", msg))

    if esbl_hits:
        if len(esbl_hits) == 1:
            org, pct, n_r, n_t = esbl_hits[0]
            msg = (
                f"⚠️ Possible ESBL pattern detected in: **{org}**\n\n"
                f"{pct:.1f}% resistant to 3rd-gen cephalosporins — "
                f"{n_r} resistant isolates out of {n_t} tested. "
                f"Carbapenem susceptibility preserved. Review empiric therapy."
            )
        else:
            lines = "\n".join(
                f"- **{org}**: {pct:.1f}% resistant — {n_r} resistant isolates out of {n_t} tested"
                for org, pct, n_r, n_t in esbl_hits
            )
            msg = (
                f"⚠️ Possible ESBL pattern detected (3rd-gen cephalosporin resistance) in:\n\n{lines}\n\n"
                f"Carbapenem susceptibility preserved. Review empiric therapy."
            )
        alerts.append(("warning", msg))

    return alerts


def _gen_render_organism_summaries(
    grid: pd.DataFrame,
    org_abx_rates: list,
) -> None:
    """Emit a `st.caption()` line per organism summarising the row of the grid.

    Stewardship-aligned wording: "X of Y antibiotics likely effective (≥85% S)" with an
    optional "Caution: ..." clause for antibiotics where %S < 50.
    """
    if grid.empty:
        return
    for i, (org, _, _, _) in enumerate(org_abx_rates):
        if i >= len(grid):
            break
        row = grid.iloc[i].dropna()
        total_with_model = len(row)
        if total_with_model == 0:
            st.caption(f"**{org}** — No susceptibility data available")
            continue

        effective = int((row >= 85).sum())
        cautions  = [_gen_strip_aware_prefix(c) for c, v in row.items() if v < 50]

        if effective == total_with_model:
            base = (
                f"**{org}** — All {total_with_model} antibiotics shown likely effective "
                "(≥85% susceptibility)"
            )
        else:
            base = (
                f"**{org}** — {effective} of {total_with_model} antibiotics likely effective "
                "(≥85% susceptibility)"
            )

        if cautions:
            st.caption(f"{base} · Caution (<50% susceptible): {', '.join(cautions)}")
        else:
            st.caption(base)


def _gen_style_susceptibility_grid(df: pd.DataFrame):
    """Heat-map style the %S grid using a neutral greyscale intensity scale.

    Cell colour encodes susceptibility only (dark = high %S, light = low %S).
    AWaRe category is already encoded in the column header emoji (🟢/🟡/🔴/⚪),
    so keeping cells greyscale avoids the visual contradiction of, e.g., a green
    cell under a red (Reserve) column header.
    """
    def _cell_style(val):
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return "background-color: #f0f0f0; color: #aaa;"
        if val >= 85:
            return "background-color: #404040; color: #ffffff; font-weight: 600;"
        if val >= 70:
            return "background-color: #707070; color: #ffffff;"
        if val >= 50:
            return "background-color: #a0a0a0; color: #ffffff;"
        return "background-color: #d8d8d8; color: #333333;"

    def _fmt(val):
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return "—"
        return f"{val:.0f}%"

    return df.style.applymap(_cell_style).format(_fmt)


def _gen_render_filtered_epi_table(
    rates_df: "pd.DataFrame | None",
    *,
    slice_n_isolates: "int | None" = None,
    min_per_abx_n: int = 30,
) -> None:
    """Render Antibiotic | AWaRe | N Tested | % Susceptible | % Resistant.

    Consumes the same `rates_df` used to build the recommendation, so the
    table and the rec list are derived from identical filtered data.

    When `rates_df` is empty AND `slice_n_isolates > 0`, the message
    distinguishes "no isolates at all" from "isolates exist but no antibiotic
    reached the per-antibiotic min N" (Bug 3 fix — avoids contradiction with
    the upstream "⚠️ Results based on only N isolates" warning).
    """
    if rates_df is None or rates_df.empty:
        if slice_n_isolates and slice_n_isolates > 0:
            st.caption(
                f"{slice_n_isolates} isolates match the selected filters, but no "
                f"single antibiotic was tested against ≥{min_per_abx_n} of them — "
                "below the minimum threshold for a reliable susceptibility rate "
                "(CLSI M39). Broaden filters (e.g., set Hospital or Ward to "
                "'Not specified') to see per-antibiotic rates."
            )
        else:
            st.caption("No local resistance data for this combination.")
        return
    display = (
        rates_df.sort_values(["aware_rank", "pct_susceptible"], ascending=[True, False])
        .assign(
            aware_label=lambda d: d["aware_category"].map(
                lambda c: f"{_GEN_AWARE_PREFIX.get(c, '⚪')} {c}"
            )
        )
        [["antibiotic", "aware_label", "n_tested", "pct_susceptible", "pct_resistant"]]
        .rename(columns={
            "antibiotic":      "Antibiotic",
            "aware_label":     "AWaRe",
            "n_tested":        "N Tested",
            "pct_susceptible": "% Susceptible",
            "pct_resistant":   "% Resistant",
        })
        .reset_index(drop=True)
    )
    st.dataframe(display, width="stretch", hide_index=True)


# Data flow: get_provider() → provider._df_long → _gen_filter_df_long(...) → _gen_compute_abx_rates(slice_df=...)
# Ward/hospital casing normalisation must be applied before this point
# (handled inside get_provider() — see CHANGE_REQUEST_ward_casing_general_guidance.md Task 1).
def _gen_compute_abx_rates(
    slice_df: pd.DataFrame,
    aware_df: pd.DataFrame,
    *,
    min_n: int = 30,
) -> pd.DataFrame:
    """Per-antibiotic raw susceptibility from a `_df_long` slice.

    Counts only released results (`result_clean` in {S, R, I}); pct_susceptible
    is `S / (S+R+I)`. Filters to antibiotics with `n_tested >= min_n` and joins
    the AWaRe tier (defaulting to "Not classified" / rank 99).
    """
    cols = [
        "antibiotic", "n_tested", "n_susceptible", "pct_susceptible",
        "n_resistant", "pct_resistant", "aware_category", "aware_rank",
    ]
    if slice_df is None or slice_df.empty:
        return pd.DataFrame(columns=cols)

    valid = slice_df[
        slice_df["released"]
        & slice_df["result_clean"].isin({"S", "R", "I"})
    ]
    if valid.empty:
        return pd.DataFrame(columns=cols)

    # Defensive dedup — pipeline already collapses alias collisions, but
    # this guarantees n_tested = unique isolates tested for this antibiotic
    # even if a downstream caller passes a slice that double-counts.
    if "samp_seq" in valid.columns:
        _known   = valid[valid["samp_seq"].notna()].drop_duplicates(
            subset=["samp_seq", "antibiotic"], keep="first"
        )
        _unknown = valid[valid["samp_seq"].isna()]
        valid = pd.concat([_known, _unknown], ignore_index=True)

    rates = (
        valid.groupby("antibiotic", dropna=True)
        .agg(
            n_tested      = ("result_clean", "size"),
            n_susceptible = ("result_clean", lambda s: (s == "S").sum()),
            n_resistant   = ("result_clean", lambda s: (s == "R").sum()),
        )
        .reset_index()
    )
    rates = rates[rates["n_tested"] >= min_n].copy()
    if rates.empty:
        return pd.DataFrame(columns=cols)

    rates["pct_susceptible"] = (rates["n_susceptible"] / rates["n_tested"] * 100.0).round(1)
    rates["pct_resistant"]   = (rates["n_resistant"]   / rates["n_tested"] * 100.0).round(1)

    _aw = aware_df[["antibiotic", "aware_category", "aware_rank"]].copy()
    _aw["_key"] = _aw["antibiotic"].astype(str).str.strip().str.lower()
    _aw_map = _aw.drop_duplicates("_key").set_index("_key")[["aware_category", "aware_rank"]]
    _key = rates["antibiotic"].astype(str).str.strip().str.lower()
    rates["aware_category"] = _key.map(_aw_map["aware_category"]).fillna("Not classified")
    rates["aware_rank"]     = _key.map(_aw_map["aware_rank"]).fillna(99).astype(int)

    return rates[cols].reset_index(drop=True)


def _gen_apply_aware_threshold(
    rates_df: pd.DataFrame,
    *,
    default_pct: float = 90.0,
    floor_pct: float   = 70.0,
    step_pct: float    = 5.0,
    top_n: int         = 3,
) -> "tuple[pd.DataFrame, float, bool]":
    """Descending-fallback threshold on pct_susceptible.

    Returns (passing_df, final_threshold_pct, relaxed). Sorted by aware_rank
    asc, then pct_susceptible desc.
    """
    if rates_df is None or rates_df.empty:
        return (rates_df.iloc[0:0].copy() if rates_df is not None else pd.DataFrame(),
                float(default_pct), False)

    threshold = float(default_pct)
    relaxed = False
    while True:
        passing = rates_df[rates_df["pct_susceptible"] >= threshold]
        if len(passing) >= top_n or threshold <= floor_pct:
            break
        threshold = round(threshold - step_pct, 2)
        relaxed = True

    passing = passing.sort_values(
        ["aware_rank", "pct_susceptible"], ascending=[True, False]
    ).reset_index(drop=True)
    return passing, float(threshold), relaxed


def _gen_render_raw_recommendation(
    ranked_df: pd.DataFrame,
    final_threshold: float,
    relaxed: bool,
) -> None:
    """Render AWaRe-grouped antibiotic list for raw-susceptibility General Guidance."""
    if ranked_df is None or ranked_df.empty:
        st.error(
            f"⚠️ No antibiotics met the minimum susceptibility threshold "
            f"({final_threshold:.0f}%). Consider specialist consultation."
        )
        return

    if relaxed:
        st.warning(
            f"Susceptibility threshold relaxed to {final_threshold:.0f}% — "
            "fewer high-susceptibility options were available."
        )

    _tier_order = ["Access", "Watch", "Reserve", "Not classified"]
    rank_idx = 1
    for _tier in _tier_order:
        _tier_rows = ranked_df[ranked_df["aware_category"] == _tier]
        if _tier_rows.empty:
            continue
        _emoji = _GEN_AWARE_PREFIX.get(_tier, "⚪")
        st.markdown(f"**{_emoji} {_tier}**")
        for _, _row in _tier_rows.iterrows():
            st.markdown(
                f"&nbsp;&nbsp;{rank_idx}. **{_row['antibiotic']}** — "
                f"{_row['pct_susceptible']:.1f}% susceptible "
                f"(n={int(_row['n_tested']):,})",
                unsafe_allow_html=True,
            )
            rank_idx += 1


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------
st.title("AMR Surveillance & Stewardship Dashboard")

patient_id = st.session_state.get("selected_patient_id")

# ---------------------------------------------------------------------------
# Top-level tab navigation
# ---------------------------------------------------------------------------
tab_data, tab_general, tab_personal = st.tabs([
    "Data Explorer",
    "General Antibiotic Guidance",
    "Personalised Antibiotic Guidance",
])

with tab_general:
    st.header("General Antibiotic Guidance")
    st.caption(
        "Quick, organism-optional guidance — no patient context required. "
        "Leave fields blank to see local trends for the most frequent organisms."
    )

    # Task 4 (CHANGE_REQUEST_ward_casing_general_guidance.md): no-op verified.
    # `_gen_df` is the same reference as `provider._df_long`, which Task 1
    # normalised to uppercase-stripped ward/hospital at cache-load time inside
    # get_provider().  Therefore .unique() below yields a single canonical
    # casing per physical location — no duplicate {GPR, Gpr} entries.
    _gen_df = provider._df_long
    _gen_all_organisms   = sorted(_gen_df["organism"].dropna().unique().tolist())
    _gen_all_sample_types = provider.get_available_sample_types()
    _gen_all_hospitals   = (
        sorted(_gen_df["hospital"].dropna().unique().tolist())
        if "hospital" in _gen_df.columns else []
    )
    _gen_all_wards       = sorted(_gen_df["ward"].dropna().unique().tolist())

    _NOT_SPECIFIED = "— Not specified —"

    def _gen_opt(label_list):
        return [_NOT_SPECIFIED] + list(label_list)

    def _gen_val(widget_val):
        """Translate selectbox value (with 'Not specified' sentinel) into a real string or None."""
        return None if widget_val == _NOT_SPECIFIED else (widget_val or None)

    # ---- Row 1: Organism | Sample Type | Hospital ----------------------
    _gen_r1c1, _gen_r1c2, _gen_r1c3 = st.columns(3)
    with _gen_r1c1:
        gen_organism = st.selectbox(
            "Organism",
            options=_gen_opt(_gen_all_organisms),
            index=0,
            key="gen_organism",
            help="Leave blank to see the most frequent organisms for the other filters.",
        )
    with _gen_r1c2:
        gen_sample_type = st.selectbox(
            "Sample Type",
            options=_gen_opt(_gen_all_sample_types),
            index=0,
            key="gen_sample_type",
        )
    with _gen_r1c3:
        gen_hospital = st.selectbox(
            "Hospital",
            options=_gen_opt(_gen_all_hospitals),
            index=0,
            key="gen_hospital",
        )

    # ---- Row 2: Age | Gender | Ward | Time Period ----------------------
    _gen_r2c1, _gen_r2c2, _gen_r2c3, _gen_r2c4 = st.columns(4)
    with _gen_r2c1:
        gen_age_group = st.selectbox(
            "Age Group",
            options=[_NOT_SPECIFIED] + list(_GEN_AGE_BANDS.keys()),
            index=0,
            key="gen_age_group",
            help="Filter isolates to patients within this age range.",
        )
    with _gen_r2c2:
        gen_gender = st.selectbox(
            "Gender",
            options=[_NOT_SPECIFIED, "Male", "Female"],
            index=0,
            key="gen_gender",
        )
    with _gen_r2c3:
        gen_ward = st.selectbox(
            "Ward",
            options=_gen_opt(_gen_all_wards),
            index=0,
            key="gen_ward",
        )
    with _gen_r2c4:
        _gen_period_keys = list(TIME_PERIOD_OPTIONS.keys())
        _gen_default_period_idx = (
            _gen_period_keys.index("Last 12 months")
            if "Last 12 months" in _gen_period_keys else 0
        )
        gen_time_period = st.selectbox(
            "Time Period",
            options=_gen_period_keys,
            index=_gen_default_period_idx,
            key="gen_time_period",
            help="Restrict results to isolates collected within this period.",
        )

    # Normalise widget values --------------------------------------------
    _gen_organism_v    = _gen_val(gen_organism)
    _gen_sample_type_v = _gen_val(gen_sample_type)
    _gen_hospital_v    = _gen_val(gen_hospital)
    _gen_ward_v        = _gen_val(gen_ward)
    _gen_gender_v      = _gen_val(gen_gender)
    _gen_sex_code      = {"Male": "M", "Female": "F"}.get(_gen_gender_v or "", None)
    _gen_sex_binary    = {"M": 1.0, "F": 0.0}.get(_gen_sex_code or "", None)
    if gen_age_group != _NOT_SPECIFIED:
        _gen_age_lo, _gen_age_hi = _GEN_AGE_BANDS[gen_age_group]
    else:
        _gen_age_lo = _gen_age_hi = None
    _gen_lookback_days = TIME_PERIOD_OPTIONS[gen_time_period]

    gen_run = st.button("Run General Guidance", key="gen_run_btn", type="primary")

    if gen_run:
        # ----------------------------------------------------------------
        # Branch 1 — organism specified: per-organism detail (rec_block + epi)
        # ----------------------------------------------------------------
        if _gen_organism_v:
            sts_to_run = (
                [_gen_sample_type_v] if _gen_sample_type_v
                else _gen_all_sample_types
            )
            any_rendered = False
            for _st_run in sts_to_run:
                # Filter slice for this sample_type + organism, applying user filters.
                _slice = _gen_df[
                    (_gen_df["sample_type"] == _st_run) &
                    (_gen_df["organism"]    == _gen_organism_v)
                ]
                _slice = _gen_filter_df_long(
                    _slice,
                    sex_code    = _gen_sex_code,
                    age_lo      = _gen_age_lo,
                    age_hi      = _gen_age_hi,
                    sample_type = None,
                    hospital    = _gen_hospital_v,
                    ward        = _gen_ward_v,
                )
                # Time-period cutoff — anchor depends on config:
                #   "data"  = max episode_date (PoC / static CSV)
                #   "today" = current date     (production / live LIS)
                if not _slice.empty:
                    _anchor_mode = str(
                        provider._cfg.get("recommendation", {}).get(
                            "cohort_lookback_anchor", "data"
                        )
                    ).strip().lower()
                    if _anchor_mode == "today":
                        _anchor = pd.Timestamp.today().normalize()
                    else:
                        _anchor = provider._df_long["episode_date"].max()
                    if pd.notna(_anchor):
                        _slice = _slice[
                            _slice["episode_date"]
                            >= _anchor - pd.Timedelta(days=_gen_lookback_days)
                        ]

                if _slice.empty:
                    continue

                _n_isolates = len(_gen_dedupe_isolates(_slice))

                # Visual separator between sample-type blocks (skip before the first one).
                if any_rendered:
                    st.divider()
                any_rendered = True

                st.subheader(f"📋 {_st_run} — {_gen_organism_v}")

                if _n_isolates < 10:
                    st.error(
                        f"❌ Fewer than 10 isolates ({_n_isolates}) match these "
                        "filters. Results suppressed — broaden your filters."
                    )
                    continue

                if _n_isolates < 30:
                    # Bug 2: surface the active filters so the user understands
                    # why the cohort is small (vs Personalised Guidance which
                    # broadens automatically when N<30 at the strict level).
                    _active_filters = []
                    if _gen_hospital_v: _active_filters.append(f"Hospital={_gen_hospital_v}")
                    if _gen_ward_v:     _active_filters.append(f"Ward={_gen_ward_v}")
                    if _gen_sex_code:
                        _active_filters.append(
                            f"Gender={'Male' if _gen_sex_code == 'M' else 'Female'}"
                        )
                    if _gen_age_lo is not None and _gen_age_hi is not None:
                        _active_filters.append(f"Age={_gen_age_lo}–{_gen_age_hi}")
                    _filter_hint = (
                        f" Filters narrowing the cohort: {', '.join(_active_filters)}. "
                        "Set any filter to 'Not specified' to see broader institution-wide rates."
                        if _active_filters else ""
                    )
                    st.warning(
                        f"⚠️ Results based on only {_n_isolates} isolates. "
                        "Interpret with caution." + _filter_hint
                    )

                _rates = _gen_compute_abx_rates(_slice, provider._aware_df)
                _ranked, _thr, _relaxed = _gen_apply_aware_threshold(_rates)

                # ---- Guidance Summary --------------------------------------
                st.markdown("#### Guidance Summary")
                st.markdown("##### Recommended Antibiotics")
                _gen_render_raw_recommendation(_ranked, _thr, _relaxed)

                st.divider()

                # ---- Local Resistance Rates --------------------------------
                st.markdown("#### Local Resistance Rates")
                _gen_render_filtered_epi_table(
                    _rates,
                    slice_n_isolates=_n_isolates,
                    min_per_abx_n=30,
                )
                st.caption(
                    f"Based on local susceptibility data for **{_gen_organism_v}** "
                    f"from **{_st_run}** samples. "
                    "Guidance is derived from filtered laboratory data and should "
                    "be interpreted alongside clinical context."
                )

            if not any_rendered:
                st.info("No recommendations available for the selected combination.")

        # ----------------------------------------------------------------
        # Branch 2 — organism blank: top-5 × top-10 susceptibility grid
        # ----------------------------------------------------------------
        else:
            if not _gen_sample_type_v:
                st.info("Select a **Sample Type** (or an Organism) to generate guidance.")
            else:
                filtered = _gen_filter_df_long(
                    _gen_df,
                    sex_code    = _gen_sex_code,
                    age_lo      = _gen_age_lo,
                    age_hi      = _gen_age_hi,
                    sample_type = _gen_sample_type_v,
                    hospital    = _gen_hospital_v,
                    ward        = _gen_ward_v,
                )
                # Time-period cutoff — anchor depends on config:
                #   "data"  = max episode_date (PoC / static CSV)
                #   "today" = current date     (production / live LIS)
                if not filtered.empty:
                    _anchor_mode = str(
                        provider._cfg.get("recommendation", {}).get(
                            "cohort_lookback_anchor", "data"
                        )
                    ).strip().lower()
                    if _anchor_mode == "today":
                        _anchor_dt = pd.Timestamp.today().normalize()
                    else:
                        _anchor_dt = provider._df_long["episode_date"].max()
                    if pd.notna(_anchor_dt):
                        _cutoff = _anchor_dt - pd.Timedelta(days=_gen_lookback_days)
                        filtered = filtered[filtered["episode_date"] >= _cutoff]
                top_orgs, total_isolates = _gen_top_organisms(filtered, n=_GEN_TOP_ORGANISMS)

                if not top_orgs:
                    st.info(
                        "No records match the selected filters. "
                        "Try widening age/site/ward — or clearing some fields."
                    )
                elif total_isolates < 10:
                    st.error(
                        f"❌ Fewer than 10 isolates ({total_isolates}) match these "
                        "filters. Results suppressed — broaden your filters."
                    )
                else:
                    if total_isolates < 30:
                        # Bug 2: same active-filter hint as the organism-specified branch.
                        _active_filters = []
                        if _gen_hospital_v: _active_filters.append(f"Hospital={_gen_hospital_v}")
                        if _gen_ward_v:     _active_filters.append(f"Ward={_gen_ward_v}")
                        if _gen_sex_code:
                            _active_filters.append(
                                f"Gender={'Male' if _gen_sex_code == 'M' else 'Female'}"
                            )
                        if _gen_age_lo is not None and _gen_age_hi is not None:
                            _active_filters.append(f"Age={_gen_age_lo}–{_gen_age_hi}")
                        _filter_hint = (
                            f" Filters narrowing the cohort: {', '.join(_active_filters)}. "
                            "Set any filter to 'Not specified' to see broader institution-wide rates."
                            if _active_filters else ""
                        )
                        st.warning(
                            f"⚠️ Results based on only {total_isolates} isolates. "
                            "Interpret with caution." + _filter_hint
                        )
                    # Summary strip
                    _gs1, _gs2, _gs3 = st.columns(3)
                    _gs1.metric("Matching isolates", f"{total_isolates:,}")
                    _gs2.metric("Organisms shown",   len(top_orgs))
                    _gs3.metric("Sample type",       _gen_sample_type_v)

                    org_abx_rates = []
                    for _org, _n in top_orgs:
                        _org_slice = filtered[filtered["organism"] == _org]
                        _rates = _gen_compute_abx_rates(_org_slice, provider._aware_df)
                        _pct = (int(_n) / total_isolates * 100.0) if total_isolates else 0.0
                        org_abx_rates.append((_org, int(_n), float(_pct), _rates))

                    # Resistance flag alerts — render BEFORE the grid so they catch the eye.
                    for _level, _msg in _gen_resistance_alerts(org_abx_rates):
                        if _level == "error":
                            st.error(_msg)
                        else:
                            st.warning(_msg)

                    grid = _gen_build_susceptibility_grid(
                        org_abx_rates,
                        top_k_cols=_GEN_TOP_COLS,
                    )
                    if grid.empty:
                        st.info(
                            "No antibiotic has enough samples (n≥30) for the top "
                            "organisms. Try a broader filter."
                        )
                    else:
                        st.subheader("Susceptibility (% S)")
                        st.dataframe(
                            _gen_style_susceptibility_grid(grid),
                            width="stretch",
                        )

                        # Per-organism summary lines
                        _gen_render_organism_summaries(grid, org_abx_rates)

                        # Footer caption: data source, date range, active filters, legend.
                        _dates = filtered["episode_date"].dropna()
                        if not _dates.empty:
                            _date_min = pd.to_datetime(_dates.min()).strftime("%d/%m/%Y")
                            _date_max = pd.to_datetime(_dates.max()).strftime("%d/%m/%Y")
                            _date_range = f"from {_date_min} to {_date_max}"
                        else:
                            _date_range = "across the available dataset"

                        _active_parts = []
                        if _gen_sample_type_v: _active_parts.append(f"Sample type={_gen_sample_type_v}")
                        if _gen_hospital_v:    _active_parts.append(f"Hospital={_gen_hospital_v}")
                        if _gen_ward_v:        _active_parts.append(f"Ward={_gen_ward_v}")
                        if _gen_gender_v:      _active_parts.append(f"Gender={_gen_gender_v}")
                        if gen_age_group != _NOT_SPECIFIED:
                            _active_parts.append(f"Age group={gen_age_group}")
                        _active_parts.append(f"Time period={gen_time_period}")
                        _active_str = ", ".join(_active_parts)

                        st.caption(
                            f"Based on {total_isolates:,} unique isolates {_date_range}, "
                            f"filtered by: {_active_str}.  \n"
                            f"Rows: top {len(org_abx_rates)} organisms by isolation frequency. "
                            f"Columns: top {len(grid.columns)} antibiotics by mean %S.  \n"
                            "Cell shading (greyscale): darker = higher susceptibility. "
                            "'—' = insufficient samples or intrinsic resistance.  \n"
                            "Column header AWaRe tier: 🟢 Access · 🟡 Watch · 🔴 Reserve · ⚪ Not classified."
                        )

with tab_personal:
    # ---------------------------------------------------------------------------
    # CHANGE 1 — Universal Live Search Bar
    # Searches patient_id, samp_seq (M#), episode_id, and episode_date on every
    # keystroke (Streamlit debounces ~300 ms naturally). Results appear inline
    # directly below the bar; clicking one populates all dashboard components.
    # ---------------------------------------------------------------------------
    _sb_col, _clr_col = st.columns([5, 1])
    with _sb_col:
        st.text_input(
            "universal_search",
            placeholder="Search by Patient Name, Sample ID (M#) or Episode",
            label_visibility="collapsed",
            key="search_bar_query",
        )
    with _clr_col:
        st.write("")   # vertical alignment
        if st.button("× Clear", help="Clear search and reset all components", use_container_width=True):
            _reset_on_patient_change()
            st.session_state["selected_patient_id"] = None
            st.session_state["search_bar_next_value"] = ""
            st.rerun()

    _sq = st.session_state.get("search_bar_query", "").strip()
    if _sq:
        _live_results = provider.search_records(_sq)
        if _live_results:
            st.markdown(
                "<p style='font-size:0.85em; color:#555; margin-bottom:4px;'>"
                "<b>Search Results</b> — click a row to select</p>",
                unsafe_allow_html=True,
            )
            for _r in _live_results:
                _sid  = _r.get("sample_id", "")
                _name = _r.get("patient_name", _r["patient_id"])
                _ed   = _r.get("episode_date", "")
                _st   = _r.get("sample_type", "")
                _btn_label = " · ".join(filter(None, [
                    f"[{_sid}]" if _sid else None,
                    _name,
                    _ed,
                    _st,
                ]))
                _btn_key = f"sr_{_r['patient_id']}_{_r.get('samp_seq', _r.get('episode_id', ''))}"
                if st.button(_btn_label, key=_btn_key):
                    if st.session_state.get("selected_patient_id") != _r["patient_id"]:
                        _reset_on_patient_change()
                    st.session_state["selected_patient_id"] = _r["patient_id"]
                    if _r.get("episode_id"):
                        st.session_state["selected_episode_id"] = _r["episode_id"]
                    if _r.get("samp_seq"):
                        st.session_state["selected_samp_seq"] = _r["samp_seq"]
                    _apply_prefill({
                        "sample_id":   _r.get("sample_id", ""),
                        "patient_id":  _r["patient_id"],
                        "age":         _r.get("age"),
                        "sex":         _r.get("sex", ""),
                        "ward":        _r.get("ward", ""),
                        "hospital":    _r.get("hospital", ""),
                        "sample_type": _r.get("sample_type", ""),
                        "site":        _r.get("site", ""),
                        "organism":    _r.get("organism", ""),
                    })
                    # Use the deferred-update key so we don't touch the widget
                    # key after it has already been rendered this run.
                    st.session_state["search_bar_next_value"] = (
                        f"{_r['patient_id']} — {_sid or _r.get('episode_id', '')}"
                    )
                    st.rerun()
        else:
            # Only show "no results" if no patient is already selected.
            # After selecting a patient, the search bar holds a formatted
            # identity string (e.g. "P001 — M123456") that won't match any
            # record — suppressing here prevents a confusing false negative.
            if not st.session_state.get("selected_patient_id"):
                st.caption("No matching records found.")

    # ---------------------------------------------------------------------------
    # CHANGE 2 — Patient Information card
    # Read-only 2×2 grid showing First Name | Surname / Age | Gender.
    # Shows a placeholder when no patient is selected yet.
    # ---------------------------------------------------------------------------
    st.header("Patient Information")
    _current_pid = st.session_state.get("selected_patient_id")
    if not _current_pid:
        st.markdown(
            "<p style='color: #888; font-style: italic;'>Select a patient to view details</p>",
            unsafe_allow_html=True,
        )
    else:
        _pinfo = provider.get_patient_info(_current_pid)
        _pi_c1, _pi_c2 = st.columns(2)
        with _pi_c1:
            st.metric("First Name", _pinfo.get("first_name") or "—")
            st.metric("Age",        _pinfo.get("age") if _pinfo.get("age") is not None else "—")
        with _pi_c2:
            st.metric("Surname",    _pinfo.get("surname") or "—")
            st.metric("Gender",     _pinfo.get("gender") or "—")


    if not patient_id:
        st.info(
            "Select a patient from the search bar above to view their "
            "episodes, pending samples and test results."
        )

    # ------------------------------------------------------------------
    # CHANGE 2 — "Episodes" (renamed, microbiology-only, clickable rows)
    # ------------------------------------------------------------------
    if patient_id:
        st.header("Episodes")
    _episodes = (
        provider.get_episodes(patient_id, microbiology_only=True)
        if patient_id
        else pd.DataFrame()
    )

    if _episodes.empty and patient_id:
        st.info("No microbiology episodes found for this patient.")
    elif not _episodes.empty:
        _ep_display = _episodes.copy()
        if "episode_date" in _ep_display.columns:
            _ep_display["episode_date"] = pd.to_datetime(
                _ep_display["episode_date"]
            ).dt.strftime("%d/%m/%Y")

        _ep_event = st.dataframe(
            _ep_display,
            width='stretch',
            on_select="rerun",
            selection_mode="single-row",
            key="episodes_table",
            hide_index=True,
            column_config={
                "episode_id":   st.column_config.TextColumn("Episode ID"),
                "episode_date": st.column_config.TextColumn("Date"),
                "hospital":     st.column_config.TextColumn("Hospital"),
                "ward":         st.column_config.TextColumn("Ward"),
                "sample_type":  st.column_config.TextColumn("Type"),
            },
        )
        _ep_sel = getattr(getattr(_ep_event, "selection", None), "rows", [])
        if _ep_sel:
            _clicked_ep = str(_episodes.iloc[_ep_sel[0]]["episode_id"])
            if st.session_state["selected_episode_id"] != _clicked_ep:
                st.session_state["selected_episode_id"] = _clicked_ep
                st.rerun()

    if st.session_state["selected_episode_id"]:
        st.caption(f"Filtered to Episode: **{st.session_state['selected_episode_id']}** — click another row to change, or reload to clear.")

    # ------------------------------------------------------------------
    # CHANGE 3 — Pending Samples (new component 3a)
    # ------------------------------------------------------------------
    if patient_id:
        st.header("Pending Samples")
        st.markdown(
            "Samples awaiting MALDI identification or Vitek AST results. "
            "Click a row to pre-fill the ML Recommendation panel."
        )

    _pending = (
        provider.get_pending_samples(
            patient_id=patient_id,
            episode_id=st.session_state.get("selected_episode_id"),
        )
        if patient_id is not None
        else pd.DataFrame()
    )

    if _pending.empty:
        if patient_id:
            st.info("No pending samples for this patient.")
    else:
        _STAT_COLS = {
            "Awaiting ID":  "#FF9800",
            "Awaiting AST": "#2196F3",
            "Ready":        "#4CAF50",
        }

        def _badge_html(status: str) -> str:
            bg = _STAT_COLS.get(status, "#9E9E9E")
            return (
                f"<span style='background:{bg}; color:#fff; padding:2px 8px; "
                f"border-radius:10px; font-size:0.82em; font-weight:600;'>{status}</span>"
            )

        _pend_display = _pending[
            ["samp_seq", "episode_date", "sample_type", "site", "organism", "status"]
        ].copy()
        if "episode_date" in _pend_display.columns:
            _pend_display["episode_date"] = pd.to_datetime(
                _pend_display["episode_date"]
            ).dt.strftime("%d/%m/%Y")

        _pend_event = st.dataframe(
            _pend_display,
            width='stretch',
            on_select="rerun",
            selection_mode="single-row",
            key="pending_table",
            hide_index=True,
            column_config={
                "samp_seq":     st.column_config.TextColumn("Sample ID"),
                "episode_date": st.column_config.TextColumn("Date Collected"),
                "sample_type":  st.column_config.TextColumn("Sample Type"),
                "site":         st.column_config.TextColumn("Site"),
                "organism":     st.column_config.TextColumn("Organism"),
                "status":       st.column_config.TextColumn("Status"),
            },
        )
        _pend_sel = getattr(getattr(_pend_event, "selection", None), "rows", [])
        if _pend_sel:
            _clicked = _pending.iloc[_pend_sel[0]]
            _new_samp_seq = str(_clicked.get("samp_seq", "") or "")
            # Only prefill + rerun when the selection actually changed to
            # prevent an infinite rerun loop (Streamlit preserves dataframe
            # selection state across reruns triggered by on_select="rerun").
            if _new_samp_seq != st.session_state.get("selected_samp_seq"):
                _org_for_prefill = (
                    ""
                    if str(_clicked.get("organism", "")) == "Pending ID"
                    else str(_clicked.get("organism", "") or "")
                )
                _apply_prefill({
                    "sample_id":    _new_samp_seq,
                    "patient_id":   str(_clicked.get("patient_id",   "") or ""),
                    "age":          _clicked.get("age"),
                    "sex":          str(_clicked.get("sex",          "") or ""),
                    "ward":         str(_clicked.get("ward",         "") or ""),
                    "hospital":     str(_clicked.get("hospital",     "") or ""),
                    "sample_type":  str(_clicked.get("sample_type",  "") or ""),
                    "site":         str(_clicked.get("site",         "") or ""),
                    "organism":     _org_for_prefill,
                    # Pass the sample's collection date so the prior-history
                    # lookback is anchored to when this sample was taken.
                    "episode_date": _clicked.get("episode_date"),
                })
                st.session_state["selected_samp_seq"] = _new_samp_seq
                st.rerun()

    # ------------------------------------------------------------------
    # Component 3 — Microbiology Results (filtered to episode when set)
    # ------------------------------------------------------------------
    if patient_id:
        st.header("Microbiology Results")
    _tests = (
        provider.get_patient_tests(
            patient_id,
            episode_id=st.session_state.get("selected_episode_id"),
        )
        if patient_id
        else pd.DataFrame()
    )

    def _style_results(df: pd.DataFrame) -> Styler:
        """Conditional formatting for the results table."""
        def _color_result(val):
            v = str(val).upper()
            if v == "R": return "background-color: #FFCDD2"
            if v == "S": return "background-color: #C8E6C9"
            if v == "I": return "background-color: #FFECB3"
            return "background-color: white"

        def _style_released(row):
            s = "font-weight: bold;" if row["released"] else "font-style: italic; color: grey;"
            return [s] * len(row)

        styler = df.style.apply(_style_released, axis=1)
        styler = styler.applymap(_color_result, subset=["result"])
        return styler

    if not _tests.empty:
        _tests_disp = _tests.copy()
        if "episode_date" in _tests_disp.columns:
            _tests_disp["episode_date"] = pd.to_datetime(
                _tests_disp["episode_date"]
            ).dt.strftime("%d/%m/%Y")
        # result_clean is an internal normalised value — redundant since capital
        # letters in 'result' already indicate released status (shown via 'released' col).
        _tests_disp = _tests_disp.drop(columns=["result_clean", "label"], errors="ignore")
        st.dataframe(_style_results(_tests_disp), width="stretch")
    elif patient_id:
        st.info("No test results found for this patient.")


    # ------------------------------------------------------------------
    # ANTIBIOTIC GUIDANCE — layered statistics engine (non-ML).
    # Layer 1: patient-history rule (prior R flags)
    # Layer 2: stratified cohort antibiogram with hierarchical fallback
    # The legacy render_manual_prediction is kept importable but no longer
    # called from this tab. See backend/cohort_recommendation.py for the
    # engine and utils/personalised_guidance.py for the UI.
    # ------------------------------------------------------------------
    st.header("Antibiotic Guidance")
    render_personalised_guidance(provider)


# ==========================================================================
# TAB 1 - Data Explorer: Antibiogram Explorer + AURA + Stewardship KPIs
# ==========================================================================
with tab_data:
    st.header("Antibiogram Explorer")
    st.markdown(
        "Interactive local antibiogram — filter by organism, sample type, site, "
        "ward and time period. Use the **Export as PDF** button to generate a "
        "report that replaces the hospital's static annual antibiogram."
    )

    _ae_cfg  = provider._cfg
    _ae_df   = provider._df_long
    _ae_aware = provider._aware_df
    _ae_threshold = float(
        _ae_cfg.get("workflow", {}).get("antibiogram_high_resistance_threshold", 20)
    )
    _ae_min_records = int(
        _ae_cfg.get("model", {}).get("organism_min_frequency", 50)
    )

    # ------------------------------------------------------------------
    # Filter row 1: Organism | Sample Type | Site | Ward
    # ------------------------------------------------------------------
    _ae_organisms = get_antibiogram_organisms(_ae_df, min_records=_ae_min_records)
    if not _ae_organisms:
        st.info("No organism data available. Ensure data has been loaded.")
    else:

        _ae_f1, _ae_f2, _ae_f3, _ae_f4 = st.columns(4)

        with _ae_f1:
            ae_organism = st.selectbox(
                "Organism",
                options=_ae_organisms,
                index=0,
                key="ae_organism",
                help=f"Organisms with ≥ {_ae_min_records} released results.",
            )

        with _ae_f2:
            _ae_sample_types = ["All"] + sorted(
                _ae_df["sample_type"].dropna().unique().tolist()
            )
            ae_sample_type = st.selectbox(
                "Sample Type",
                options=_ae_sample_types,
                index=0,
                key="ae_sample_type",
            )

        with _ae_f3:
            _ae_hospitals = ["All"] + (
                sorted(_ae_df["hospital"].dropna().unique().tolist())
                if "hospital" in _ae_df.columns
                else []
            )
            ae_hospital = st.selectbox(
                "Hospital",
                options=_ae_hospitals,
                index=0,
                key="ae_hospital",
                help="Leave as 'All' to include all hospitals.",
            )

        with _ae_f4:
            _ae_wards = ["All Wards"] + sorted(
                _ae_df["ward"].dropna().unique().tolist()
            )
            ae_ward = st.selectbox(
                "Ward",
                options=_ae_wards,
                index=0,
                key="ae_ward",
            )

        # ------------------------------------------------------------------
        # Filter row 2: Time period | Antibiotic multiselect
        # ------------------------------------------------------------------
        _ae_f5, _ae_f6 = st.columns([1, 3])

        with _ae_f5:
            ae_period_label = st.selectbox(
                "Time Period",
                options=list(TIME_PERIOD_OPTIONS.keys()),
                index=2,   # default: Last 12 months
                key="ae_period",
            )
            ae_lookback_days = TIME_PERIOD_OPTIONS[ae_period_label]

        with _ae_f6:
            # Dynamic antibiotic list for this organism + sample type + ward + hospital
            _ae_abx_opts = get_antibiogram_antibiotics(
                _ae_df,
                organism    = ae_organism,
                sample_type = ae_sample_type if ae_sample_type != "All" else None,
                site        = None,
                ward        = ae_ward if ae_ward != "All Wards" else None,
                hospital    = ae_hospital if ae_hospital != "All" else None,
            )

            # Select All / Clear All buttons
            _ae_btn1, _ae_btn2, _ae_abx_col = st.columns([1, 1, 8])
            with _ae_btn1:
                if st.button("Select All", key="ae_abx_select_all"):
                    st.session_state["ae_abx_selection"] = _ae_abx_opts
            with _ae_btn2:
                if st.button("Clear All", key="ae_abx_clear_all"):
                    st.session_state["ae_abx_selection"] = []

            # Initialise / reset selection when organism/sample type changes
            _ae_state_key = f"ae_abx_{ae_organism}_{ae_sample_type}"
            if st.session_state.get("_ae_last_key") != _ae_state_key:
                st.session_state["ae_abx_selection"] = _ae_abx_opts
                st.session_state["_ae_last_key"]     = _ae_state_key

            with _ae_abx_col:
                ae_abx_filter = st.multiselect(
                    "Antibiotics (leave empty = all)",
                    options  = _ae_abx_opts,
                    default  = st.session_state.get("ae_abx_selection", _ae_abx_opts),
                    key      = "ae_abx_widget",
                    help     = "Populated dynamically from organism + sample type combination.",
                )
            st.session_state["ae_abx_selection"] = ae_abx_filter

        # ------------------------------------------------------------------
        # Compute antibiogram
        # ------------------------------------------------------------------
        _ae_filter_final = ae_abx_filter if ae_abx_filter else None
        ae_data = compute_antibiogram(
            df_long                  = _ae_df,
            aware_df                 = _ae_aware,
            organism                 = ae_organism,
            sample_type              = ae_sample_type,
            lookback_days            = ae_lookback_days,
            site                     = None,
            ward                     = ae_ward if ae_ward != "All Wards" else None,
            hospital                 = ae_hospital if ae_hospital != "All" else None,
            antibiotic_filter        = _ae_filter_final,
            high_resistance_threshold= _ae_threshold,
        )

        if ae_data.empty:
            st.warning(
                "No data for the selected combination. "
                "Try broadening the filters (wider time period, different site/ward)."
            )
        else:
            # ------------------------------------------------------------------
            # Summary metrics strip
            # ------------------------------------------------------------------
            _ae_m1, _ae_m2, _ae_m3, _ae_m4 = st.columns(4)
            _ae_m1.metric("Antibiotics Shown",  len(ae_data))
            _ae_m2.metric("Total Tests",        f"{int(ae_data['n_tested'].sum()):,}")
            _ae_m3.metric(
                "High-Resistance Antibiotics",
                int(ae_data["high_resistance"].sum()),
                help=f"% Resistant > {_ae_threshold:.0f}%",
                delta_color="inverse" if ae_data["high_resistance"].any() else "off",
            )
            _ae_m4.metric(
                "Time Period",
                ae_period_label,
            )

            st.divider()

            # ------------------------------------------------------------------
            # Resistance table with conditional row highlighting
            # ------------------------------------------------------------------
            st.subheader("Resistance Summary Table")

            def _style_antibiogram(df: pd.DataFrame) -> pd.io.formats.style.Styler:
                _aware_text = {
                    "Access":         "#27ae60",
                    "Watch":          "#e67e22",
                    "Reserve":        "#e74c3c",
                    "Not classified": "#95a5a6",
                }

                def _row_style(row):
                    if row.get("high_resistance", False):
                        return ["background-color: #fdecea"] * len(row)
                    return [""] * len(row)

                def _aware_cell(val):
                    col = _aware_text.get(val, "#555")
                    return f"color: {col}; font-weight: bold;"

                def _pct_cell(val):
                    try:
                        if float(val) > _ae_threshold:
                            return "color: #c0392b; font-weight: bold;"
                    except (TypeError, ValueError):
                        pass
                    return ""

                return (
                    df.style
                    .apply(_row_style, axis=1)
                    .applymap(_aware_cell, subset=["AWaRe Category"])
                    .applymap(_pct_cell,  subset=["% Resistant"])
                )

            _ae_display = ae_data[[
                "antibiotic", "aware_category", "n_tested",
                "pct_resistant", "trend_direction",
            ]].rename(columns={
                "antibiotic":      "Antibiotic",
                "aware_category":  "AWaRe Category",
                "n_tested":        "Total Tested",
                "pct_resistant":   "% Resistant",
                "trend_direction": "Trend",
            })

            # Attach high_resistance for row colouring (hidden from display)
            _ae_display_styled = _ae_display.copy()
            _ae_display_styled["high_resistance"] = ae_data["high_resistance"].values

            st.dataframe(
                _style_antibiogram(_ae_display_styled).hide(axis="columns", subset=["high_resistance"]),
                width='stretch',
                hide_index=True,
            )

            # Inline PDF export — right-aligned action attached to the table above
            _, _pdf_action = st.columns([4, 1])
            with _pdf_action:
                _pdf_clicked = st.button("Export table as PDF", key="ae_pdf_btn")
            if _pdf_clicked:
                with st.spinner("Building PDF …"):
                    try:
                        _ae_pdf_bytes = build_antibiogram_pdf(
                            df                        = ae_data,
                            organism                  = ae_organism,
                            sample_type               = ae_sample_type,
                            hospital_id               = _ae_cfg.get("hospital_id", "HOSP"),
                            filters_meta              = {
                                "Ward":        ae_ward,
                                "Time period": ae_period_label,
                            },
                            high_resistance_threshold = _ae_threshold,
                        )
                        _ae_pdf_name = antibiogram_pdf_filename(ae_organism, ae_sample_type)
                        st.download_button(
                            label     = "⬇ Download PDF Antibiogram",
                            data      = _ae_pdf_bytes,
                            file_name = _ae_pdf_name,
                            mime      = "application/pdf",
                            key       = "ae_pdf_download",
                        )
                    except ImportError:
                        st.error(
                            "reportlab is required for PDF export. "
                            "Run: `pip install reportlab>=4.0.0`"
                        )
                    except Exception as _exc:
                        st.error(f"PDF generation failed: {_exc}")

            if ae_data["high_resistance"].any():
                st.caption(
                    f"🔴 Rows highlighted in red: % Resistant > {_ae_threshold:.0f}% "
                    "(threshold configurable in config.yaml → "
                    "workflow.antibiogram_high_resistance_threshold)."
                )

    st.divider()
    sub_kpi, sub_aware_ref, sub_aura = st.tabs([
        "Stewardship KPIs",
        "WHO AWaRe Reference",
        "AURA Surveillance Export",
    ])


with sub_kpi:
    # --- Component 7: AWaRe Usage KPI Panel ---
    _cfg = provider._cfg
    if not _cfg.get("app_features", {}).get("aware_kpi_dashboard", False):
        st.info("AWaRe KPI Dashboard is disabled. "
                "Set `app_features.aware_kpi_dashboard: true` in config.yaml to enable.")
    else:
        st.header("AWaRe Usage KPI Dashboard")
        st.markdown(
            "Monitoring AWaRe antibiotic usage supports **NSQHS Standard 3** compliance. "
            f"WHO target: ≥ {TARGET_ACCESS_PCT:.0f}% Access · "
            f"Reserve best practice: < {TARGET_RESERVE_PCT:.0f}%."
        )

        # ----------------------------------------------------------
        # Sample type still inherits from the Antibiogram Explorer.
        # Hospital, Ward, and Time Period have their own KPI-local widgets.
        # ----------------------------------------------------------
        _ae_st = st.session_state.get("ae_sample_type", "All")

        # ----------------------------------------------------------
        # KPI-local Hospital, Ward, and Time Period filters
        # ----------------------------------------------------------
        _kpi_hw1, _kpi_hw2, _kpi_hw3 = st.columns(3)
        with _kpi_hw1:
            _kpi_hosp_opts = ["All"] + (
                sorted(provider._df_long["hospital"].dropna().unique().tolist())
                if "hospital" in provider._df_long.columns else []
            )
            kpi_hospital = st.selectbox(
                "Hospital",
                options=_kpi_hosp_opts,
                index=0,
                key="kpi_hospital_filter",
                help="Filter KPIs to a specific hospital.",
            )
        with _kpi_hw2:
            _kpi_ward_opts = ["All Wards"] + sorted(
                provider._df_long["ward"].dropna().unique().tolist()
            )
            kpi_ward = st.selectbox(
                "Ward",
                options=_kpi_ward_opts,
                index=0,
                key="kpi_ward_filter",
                help="Filter KPIs to a specific ward (e.g. ICU).",
            )
        with _kpi_hw3:
            _kpi_period_keys = list(TIME_PERIOD_OPTIONS.keys())
            _kpi_default_period_idx = (
                _kpi_period_keys.index("Last 12 months")
                if "Last 12 months" in _kpi_period_keys else 0
            )
            kpi_time_period = st.selectbox(
                "Time Period",
                options=_kpi_period_keys,
                index=_kpi_default_period_idx,
                key="kpi_time_period",
                help="Restrict KPI metrics to events within this period.",
            )

        _lookback_days = TIME_PERIOD_OPTIONS[kpi_time_period]
        filter_hospital    = kpi_hospital if kpi_hospital != "All" else None
        filter_ward        = kpi_ward if kpi_ward != "All Wards" else None
        filter_sample_type = _ae_st  if _ae_st not in ("All", "") else None
        filter_organisms   = None

        # Active-filters caption — surfaces the active filter chain so users
        # understand why the metrics differ from defaults.
        _cap_parts = []
        if filter_sample_type: _cap_parts.append(f"sample={filter_sample_type}")
        if filter_ward:        _cap_parts.append(f"ward={filter_ward}")
        if filter_hospital:    _cap_parts.append(f"hospital={filter_hospital}")
        _cap_parts.append(f"window={kpi_time_period}")
        st.caption("Filtered cohort: " + " · ".join(_cap_parts))

        kpi_args = dict(
            df_long            = provider._df_long,
            aware_df           = provider._aware_df,
            filter_hospital    = filter_hospital,
            filter_ward        = filter_ward,
            filter_sample_type = filter_sample_type,
            filter_organisms   = None,
            filter_site        = None,
            filter_antibiotics = None,
            lookback_days      = _lookback_days,
        )

        # ----------------------------------------------------------
        # Compute KPIs
        # ----------------------------------------------------------
        kpis      = compute_aware_kpis(**kpi_args)
        breakdown = compute_aware_breakdown(**kpi_args)
        trend_df  = compute_monthly_access_trend(
            provider._df_long, provider._aware_df,
            months=24,
            filter_hospital    = filter_hospital,
            filter_ward        = filter_ward,
            filter_sample_type = filter_sample_type,
            filter_organisms   = None,
            filter_site        = None,
            filter_antibiotics = None,
        )

        st.divider()

        # ----------------------------------------------------------
        # Row 1: KPI cards
        # ----------------------------------------------------------
        kc1, kc2, kc3, kc4 = st.columns(4)

        access_colour  = "normal" if kpis["access_on_target"]  else "inverse"
        reserve_colour = "normal" if kpis["reserve_on_target"] else "inverse"

        kc1.metric(
            label = "Access Usage",
            value = f"{kpis['access_pct']:.1f}%",
            delta = f"{kpis['access_pct'] - kpis['access_target']:+.1f}% vs target",
            delta_color = access_colour,
            help = f"WHO / NSQHS target ≥ {TARGET_ACCESS_PCT:.0f}%",
        )
        kc2.metric(
            label = "Reserve Usage",
            value = f"{kpis['reserve_pct']:.1f}%",
            delta = f"{kpis['reserve_pct'] - kpis['reserve_target']:+.1f}% vs target",
            delta_color = reserve_colour,
            help = f"Best practice < {TARGET_RESERVE_PCT:.0f}%",
        )
        kc3.metric(
            label = "Access Trend (vs prior 12 mo)",
            value = kpis["trend"],
            delta = f"Prior: {kpis['prior_access_pct']:.1f}%",
            delta_color = "off",
        )
        kc4.metric(
            label = "Total Usage Events",
            value = f"{kpis['total_events']:,}",
            help  = "Released susceptibility results in the selected period",
        )

        # Coloured pass/fail banners
        if kpis["access_on_target"]:
            st.success(
                f"✔  Access target met: {kpis['access_pct']:.1f}% "
                f"(target ≥ {TARGET_ACCESS_PCT:.0f}%)"
            )
        else:
            st.error(
                f"✘  Access target NOT met: {kpis['access_pct']:.1f}% "
                f"(target ≥ {TARGET_ACCESS_PCT:.0f}%)"
            )

        st.divider()

        # ----------------------------------------------------------
        # Row 2: Donut chart + time-series chart side by side
        # ----------------------------------------------------------
        chart_left, chart_right = st.columns([1, 2])

        with chart_left:
            st.subheader("AWaRe Breakdown")
            # Filter to categories with at least 1 event for a clean donut
            donut_data = breakdown[breakdown["count"] > 0]
            if donut_data.empty:
                st.info("No data for selected filters.")
            else:
                donut_fig = go.Figure(go.Pie(
                    labels       = donut_data["aware_category"],
                    values       = donut_data["count"],
                    hole         = 0.52,
                    marker_colors= [COLOUR_MAP.get(c, "#cccccc")
                                     for c in donut_data["aware_category"]],
                    textinfo     = "label+percent",
                    hovertemplate = "%{label}<br>%{value:,} events (%{percent})<extra></extra>",
                ))
                donut_fig.update_layout(
                    margin      = dict(t=30, b=10, l=10, r=10),
                    showlegend  = False,
                    height      = 320,
                    annotations = [dict(
                        text      = f"<b>{kpis['access_pct']:.0f}%</b><br>Access",
                        x=0.5, y=0.5, font_size=16, showarrow=False,
                    )],
                )
                st.plotly_chart(donut_fig, use_container_width=True)

                st.dataframe(
                    breakdown.rename(columns={
                        "aware_category": "AWaRe Category",
                        "count": "Events",
                        "pct":   "% of Total",
                    }),
                    width='stretch',
                    hide_index=True,
                )

        with chart_right:
            st.subheader("Monthly Access% — Last 24 Months")
            if trend_df.empty or trend_df["access_pct"].isna().all():
                st.info("Insufficient data for trend chart.")
            else:
                line_fig = go.Figure()

                # Target reference line
                line_fig.add_hline(
                    y             = TARGET_ACCESS_PCT,
                    line_dash     = "dash",
                    line_color    = "#2ecc71",
                    annotation_text      = f"Target {TARGET_ACCESS_PCT:.0f}%",
                    annotation_position  = "top right",
                )

                # Monthly Access% line
                line_fig.add_trace(go.Scatter(
                    x    = trend_df["month_start"],
                    y    = trend_df["access_pct"],
                    mode = "lines+markers",
                    name = "Access %",
                    line = dict(color="#2980b9", width=2),
                    marker = dict(size=6),
                    hovertemplate = (
                        "%{x|%b %Y}<br>"
                        "Access: <b>%{y:.1f}%</b><br>"
                        "<extra></extra>"
                    ),
                ))

                # Shade below target in red, above in green
                line_fig.add_hrect(
                    y0=0, y1=TARGET_ACCESS_PCT,
                    fillcolor="rgba(231,76,60,0.07)", line_width=0,
                )
                line_fig.add_hrect(
                    y0=TARGET_ACCESS_PCT, y1=100,
                    fillcolor="rgba(46,204,113,0.07)", line_width=0,
                )

                line_fig.update_layout(
                    xaxis_title  = "Month",
                    yaxis_title  = "Access Usage (%)",
                    yaxis        = dict(range=[0, 105]),
                    height       = 380,
                    margin       = dict(t=20, b=40, l=50, r=20),
                    hovermode    = "x unified",
                    showlegend   = False,
                )
                st.plotly_chart(line_fig, use_container_width=True)


with sub_aware_ref:
    st.header("WHO AWaRe Antibiotic Classification")
    st.markdown(
        "Reference table of WHO AWaRe 2023 antibiotic classifications. "
        "Use the filters below to explore antibiotics by class, ATC code, or category."
    )

    # Load the WHO AWaRe classification CSV.
    # Encoding is latin-1 — the file ships with non-breaking spaces (0xa0)
    # in some antibiotic names, which the default utf-8 decoder rejects.
    _aware_ref_path = Path(__file__).parent / "data" / "WHO AWaRe classification.csv"
    try:
        _aware_ref_df = pd.read_csv(_aware_ref_path, encoding="latin-1")
    except FileNotFoundError:
        st.error(f"WHO AWaRe classification file not found at: {_aware_ref_path}")
        _aware_ref_df = None

    if _aware_ref_df is not None:
        # Normalise column names (strip whitespace)
        _aware_ref_df.columns = [c.strip() for c in _aware_ref_df.columns]

        # ------------------------------------------------------------------
        # Filter row: Antibiotic (text) | Class (multiselect) | Category (multiselect)
        # ------------------------------------------------------------------
        _wr_f1, _wr_f2, _wr_f3, _wr_f4 = st.columns([2, 2, 2, 1])

        with _wr_f1:
            wr_antibiotic = st.text_input(
                "Antibiotic",
                value="",
                key="wr_antibiotic",
                placeholder="e.g. Amoxicillin",
                help="Filter by antibiotic name (case-insensitive, partial match).",
            )

        with _wr_f2:
            _wr_all_classes = sorted(_aware_ref_df["Class"].dropna().unique().tolist())
            wr_classes = st.multiselect(
                "Class",
                options=_wr_all_classes,
                default=[],
                key="wr_class",
                help="Filter by antibiotic class. Leave empty to include all classes.",
            )

        with _wr_f3:
            _wr_all_atc = sorted(_aware_ref_df["ATC code"].dropna().unique().tolist())
            wr_atc = st.text_input(
                "ATC Code",
                value="",
                key="wr_atc",
                placeholder="e.g. J01CA04",
                help="Filter by ATC code (case-insensitive, partial match).",
            )

        with _wr_f4:
            wr_categories = st.multiselect(
                "Category",
                options=["Access", "Watch", "Reserve"],
                default=[],
                key="wr_category",
                help="Filter by WHO AWaRe category. Leave empty to include all categories.",
            )

        # ------------------------------------------------------------------
        # Apply filters
        # ------------------------------------------------------------------
        _wr_filtered = _aware_ref_df.copy()

        if wr_antibiotic.strip():
            _wr_filtered = _wr_filtered[
                _wr_filtered["Antibiotic"].str.contains(
                    wr_antibiotic.strip(), case=False, na=False
                )
            ]
        if wr_classes:
            _wr_filtered = _wr_filtered[_wr_filtered["Class"].isin(wr_classes)]
        if wr_atc.strip():
            _wr_filtered = _wr_filtered[
                _wr_filtered["ATC code"].str.contains(
                    wr_atc.strip(), case=False, na=False
                )
            ]
        if wr_categories:
            _wr_filtered = _wr_filtered[_wr_filtered["Category"].isin(wr_categories)]

        st.caption(f"Showing {len(_wr_filtered):,} of {len(_aware_ref_df):,} antibiotics.")

        # ------------------------------------------------------------------
        # Colour-code the Category column by AWaRe tier
        # ------------------------------------------------------------------
        _AWARE_COLOURS = {
            "Access":  "background-color: #d4edda; color: #155724;",
            "Watch":   "background-color: #fff3cd; color: #856404;",
            "Reserve": "background-color: #f8d7da; color: #721c24;",
        }

        def _style_aware_category(val):
            return _AWARE_COLOURS.get(val, "")

        _wr_styled = (
            _wr_filtered.reset_index(drop=True)
            .style
            .applymap(_style_aware_category, subset=["Category"])
        )

        st.dataframe(_wr_styled, use_container_width=True, hide_index=True)


with sub_aura:
    # ------------------------------------------------------------------
    # Feature A: AURA Export
    # ------------------------------------------------------------------
    _cfg = provider._cfg
    if _cfg.get("app_features", {}).get("aura_export", False):
        st.divider()
        st.subheader("AURA Surveillance Export")
        st.markdown(
            "Generate an **AURA-compatible antibiogram summary** for national AMR "
            "surveillance reporting. Covers released results only."
        )

        available_years = sorted(
            provider._df_long["episode_date"].dt.year.dropna().unique().tolist(),
            reverse=True,
        )
        col_yr, col_btn = st.columns([1, 3])
        with col_yr:
            selected_year = st.selectbox(
                "Reporting Year",
                options=available_years,
                index=0,
                key="aura_year",
            )
        with col_btn:
            st.write("")
            st.write("")
            do_preview = st.button("Preview AURA Report", key="aura_preview_btn")

        if do_preview:
            with st.spinner("Building AURA summary ..."):
                try:
                    aura_preview = get_aura_preview(
                        provider._df_long,
                        provider._aware_df,
                        _cfg,
                        year=int(selected_year),
                    )
                    st.success(
                        f"{len(aura_preview):,} rows · "
                        f"{aura_preview['organism'].nunique()} organisms · "
                        f"{aura_preview['antibiotic'].nunique()} antibiotics"
                    )
                    st.dataframe(aura_preview, use_container_width=True)

                    hospital_id = _cfg.get("hospital_id", "HOSP")
                    csv_bytes = aura_preview.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="⬇ Download AURA Export CSV",
                        data=csv_bytes,
                        file_name=f"AURA_export_{hospital_id}_{selected_year}.csv",
                        mime="text/csv",
                        key="aura_download_btn",
                    )
                except Exception as exc:
                    st.error(f"AURA export failed: {exc}")


# --- DE-ESCALATION TAB COMMENTED OUT ---
# with tab6:
#     # --- Component 6: De-escalation Opportunity List ---
#     st.header("De-escalation Opportunities")
#     st.markdown(
#         "Inpatients on Watch/Reserve antibiotics where an Access alternative is "
#         "predicted to be susceptible. Click **Run Analysis** to compute — this "
#         "scores every active patient and may take a moment."
#     )
#
#     if st.button("Run De-escalation Analysis", key="deesc_run_btn", type="primary"):
#         with st.spinner("Scoring active patients…"):
#             try:
#                 st.session_state["deescalation_data"] = provider.get_deescalation_opportunities()
#             except Exception as _de_err:
#                 st.error(f"De-escalation analysis failed: {_de_err}")
#                 st.session_state["deescalation_data"] = None
#
#     deescalation_data = st.session_state.get("deescalation_data")
#
#     if deescalation_data is None:
#         st.info("Click **Run De-escalation Analysis** above to load results.")
#     elif deescalation_data.empty:
#         st.info("No de-escalation opportunities identified.")
#     else:
#         st.dataframe(
#             deescalation_data.rename(columns={
#                 "patient_id": "Patient ID",
#                 "ward": "Ward",
#                 "current_antibiotic": "Current (Broad) Antibiotic",
#                 "current_aware_category": "AWaRe",
#                 "suggested_alternative": "Suggested (Narrow) Alternative",
#                 "predicted_susceptibility_pct": "Predicted Susceptibility (%)",
#                 "days_on_current_abx": "Days on Tx",
#                 "organism": "Organism",
#             }),
#             width='stretch',
#         )
#
#     # ------------------------------------------------------------------
#     # Feature C: NAPS Audit Export
#     # ------------------------------------------------------------------
#     _cfg = provider._cfg
#     if _cfg.get("app_features", {}).get("naps_export", False):
#         st.divider()
#         st.subheader("NAPS Prescribing Audit Export")
#         st.markdown(
#             "Pre-populate a **National Antimicrobial Prescribing Survey (NAPS)**"
#             "-style audit from the de-escalation opportunity list above."
#         )
#
#         if st.button("Build NAPS Audit", key="naps_build_btn"):
#             with st.spinner("Building NAPS audit ..."):
#                 try:
#                     audit_df = build_naps_audit(
#                         deescalation_data,
#                         provider._aware_df,
#                         provider._df_long,
#                     )
#                     summary = get_audit_summary(audit_df)
#
#                     # Summary metrics
#                     nc1, nc2, nc3, nc4 = st.columns(4)
#                     nc1.metric("Total Rows",                  summary["total"])
#                     nc2.metric("De-escalation Opportunities", summary["de_escalation"])
#                     nc3.metric("Appropriate",                 summary["appropriate"])
#                     nc4.metric("No Data Available",           summary["no_data"])
#
#                     # Colour-code audit_flag column
#                     flag_colours = {
#                         "De-escalation Opportunity": "background-color: #fff3cd",
#                         "Appropriate":               "background-color: #d4edda",
#                         "No Data Available":         "background-color: #f8d7da",
#                     }
#
#                     def _style_flag(val):
#                         return flag_colours.get(val, "")
#
#                     st.dataframe(
#                         audit_df.style.applymap(
#                             _style_flag, subset=["audit_flag"]
#                         ).format({"episode_date": str}),
#                         width='stretch',
#                     )
#
#                     # Download button
#                     hospital_id = _cfg.get("hospital_id", "HOSP")
#                     from datetime import date as _date
#                     date_str  = _date.today().strftime("%Y-%m-%d")
#                     csv_bytes = audit_df.to_csv(index=False).encode("utf-8")
#                     st.download_button(
#                         label     = "⬇ Download NAPS Audit CSV",
#                         data      = csv_bytes,
#                         file_name = f"NAPS_audit_{hospital_id}_{date_str}.csv",
#                         mime      = "text/csv",
#                         key       = "naps_download_btn",
#                     )
#                 except Exception as exc:
#                     st.error(f"NAPS export failed: {exc}")
# --- END DE-ESCALATION TAB COMMENTED OUT ---

