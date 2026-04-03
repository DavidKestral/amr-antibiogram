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
    build_resistance_bar_chart,
    compute_antibiogram,
    get_antibiogram_antibiotics,
    get_antibiogram_organisms,
)
from utils.aura_export import generate_aura_export, get_aura_preview
from utils.aware_kpi import (
    compute_aware_breakdown,
    compute_aware_kpis,
    compute_monthly_access_trend,
    get_filter_options,
    COLOUR_MAP,
    TARGET_ACCESS_PCT,
    TARGET_RESERVE_PCT,
)
from utils.manual_prediction import render_manual_prediction
from utils.quick_prediction import render_quick_prediction
from utils.naps_export import build_naps_audit, generate_naps_export, get_audit_summary
from utils.tester_notes import render_tester_notes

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


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------
st.title("AMR Clinical Decision Support")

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

patient_id = st.session_state.get("selected_patient_id")

# ---------------------------------------------------------------------------
# Two-column layout
# ---------------------------------------------------------------------------
col_left, col_right = st.columns([1, 1])

# ======================================================================
# LEFT COLUMN
# ======================================================================
with col_left:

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
        _tests_disp = _tests_disp.drop(columns=["result_clean"], errors="ignore")
        st.dataframe(_style_results(_tests_disp), use_container_width=True)
    elif patient_id:
        st.info("No test results found for this patient.")


# ======================================================================
# RIGHT COLUMN — CHANGE 4: Enhanced Component 4
# ======================================================================
with col_right:
    st.header("Antibiotic Guidance")

    # ---- Auto / Manual / Quick Prediction toggle ----
    _guidance_mode = st.radio(
        "Prediction Mode",
        options=["Auto (from selected patient)", "Quick Prediction", "Manual Input (Test Mode)"],
        horizontal=True,
        key="guidance_mode",
        label_visibility="collapsed",
        help=(
            "Auto: uses the patient selected in the left panel. "
            "Quick Prediction: fast, organism-first guidance — no full patient context required. "
            "Manual Input (Test Mode): enter all features manually for post-training validation."
        ),
    )

    # Variables consumed by Tab 5 (Epidemiology Summary) are set inside the
    # Auto branch. Initialise them here so Manual mode never causes a NameError.
    selected_sample_type = st.session_state.get("c4_sample_type", "")
    selected_organism    = st.session_state.get("c4_organism", "")

    # ------------------------------------------------------------------
    # AUTO MODE — existing behaviour, unchanged
    # ------------------------------------------------------------------
    if _guidance_mode == "Auto (from selected patient)":

        # Pre-filled banner
        if st.session_state.get("c4_auto_filled"):
            st.info(
                "Fields auto-populated from search or selected pending sample. "
                "Review all values before predicting."
            )

        # ---- Row 1: Sample ID | Patient ID | Age | Sex ----
        _r1c1, _r1c2, _r1c3, _r1c4 = st.columns(4)
        with _r1c1:
            st.text_input(
                "Sample ID",
                value=st.session_state.get("c4_sample_id", ""),
                placeholder="M999999",
                disabled=True,
                help="Auto-populated from a Sample ID search or Pending Sample click.",
            )
        with _r1c2:
            st.text_input("Patient ID", value=str(patient_id or "—"), disabled=True)
        with _r1c3:
            _age_val = st.session_state.get("c4_age")
            st.text_input(
                "Age",
                value=f"{int(_age_val)}" if _age_val is not None and pd.notna(_age_val) else "—",
                disabled=True,
            )
        with _r1c4:
            st.text_input(
                "Sex",
                value=st.session_state.get("c4_sex") or "—",
                disabled=True,
            )

        # ---- Row 2: Ward | Sample Type | Collection Site | Organism ----
        _ward_opts = sorted(provider._df_long["ward"].dropna().unique().tolist())
        _site_opts = (
            sorted(provider._df_long["site"].dropna().unique().tolist())
            if "site" in provider._df_long.columns
            else ["Urine", "Blood", "Faeces", "Fluid", "Swab", "CSF", "Other"]
        )
        _r2c1, _r2c2, _r2c3, _r2c4 = st.columns(4)

        with _r2c1:
            _ward_ss = st.session_state.get("c4_ward", "")
            selected_ward = st.selectbox(
                "Ward",
                options=_ward_opts,
                index=_ward_opts.index(_ward_ss) if _ward_ss in _ward_opts else 0,
            )
            st.session_state["c4_ward"] = selected_ward

        with _r2c2:
            _sample_types = provider.get_available_sample_types()
            _st_ss = st.session_state.get("c4_sample_type", "")
            _st_idx = (
                _sample_types.index(_st_ss)
                if _st_ss in _sample_types
                else (_sample_types.index("Urine") if "Urine" in _sample_types else 0)
            )
            selected_sample_type = st.selectbox(
                "Sample Type",
                options=_sample_types,
                index=_st_idx,
            )
            st.session_state["c4_sample_type"] = selected_sample_type

        with _r2c3:
            _site_ss = st.session_state.get("c4_site", "")
            selected_site = st.selectbox(
                "Collection Site",
                options=_site_opts,
                index=_site_opts.index(_site_ss) if _site_ss in _site_opts else 0,
            )
            st.session_state["c4_site"] = selected_site

        with _r2c4:
            _filtered_orgs = provider.get_available_organisms(selected_sample_type)
            _org_opts = [""] + _filtered_orgs
            _org_ss   = st.session_state.get("c4_organism", "")
            _org_idx  = _org_opts.index(_org_ss) if _org_ss in _org_opts else 0
            selected_organism = st.selectbox(
                "Organism",
                options=_org_opts,
                index=_org_idx,
                format_func=lambda x: x if x else "Organism not yet identified — select manually",
                help="Leave blank if MALDI result is not yet available.",
            )
            st.session_state["c4_organism"] = selected_organism

        # ---- Row 3: Days Since Last Culture | Prior Hospitalisations ----
        _r3c1, _r3c2, _r3c3 = st.columns([1, 1, 2])
        with _r3c1:
            _ref_date  = pd.Timestamp.now().normalize()
            _days_val  = provider.get_days_since_last_culture(patient_id, _ref_date)
            st.text_input(
                "Days Since Last Culture",
                value=str(_days_val) if _days_val is not None else "First episode",
                disabled=True,
                key="c4_days_culture",
                help="Days between today and the patient's most-recent prior culture date.",
            )
        with _r3c2:
            _prior_hosp = provider.get_prior_hospitalisation_count(patient_id)
            st.text_input(
                "Prior Hospitalisations",
                value=str(_prior_hosp),
                disabled=True,
                key="c4_prior_hosp",
                help="Number of distinct prior episode records for this patient.",
            )

        # ---- Predict button — disabled until Sample Type + Organism are set ----
        _can_predict = bool(selected_sample_type and selected_organism)
        if not _can_predict:
            st.warning("Select **Sample Type** and **Organism** to enable prediction.")

        if st.button("Get Recommendation", type="primary", disabled=not _can_predict):
            with st.spinner("Running models and generating explanations…"):
                # Use the pending sample's collection date as the episode_date
                # reference so prior-resistance lookback is anchored correctly.
                # Falls back to today (pd.Timestamp.now()) inside get_ml_prediction
                # when c4_episode_date is None (no pending sample clicked).
                rec_data = provider.get_ml_prediction(
                    patient_id, selected_sample_type, selected_organism,
                    episode_date=st.session_state.get("c4_episode_date"),
                    hospital=st.session_state.get("c4_hospital") or None,
                    ward=selected_ward or None,
                )

            if rec_data.get("warning"):
                st.warning(rec_data["warning"])

            if rec_data.get("recommendations"):
                st.subheader("Top Recommendations")
                if rec_data.get("threshold_relaxed"):
                    st.warning(
                        f"Confidence threshold relaxed to {rec_data['final_threshold']:.0%}"
                    )

                for _rec in rec_data["recommendations"]:
                    _aware_color = {
                        "Access":  "green",
                        "Watch":   "orange",
                        "Reserve": "red",
                    }.get(_rec["aware_category"], "grey")
                    st.markdown(
                        f"**{_rec['rank']}. {_rec['antibiotic']}** "
                        f"&nbsp;<span style='background-color:{_aware_color}; color:white; "
                        f"padding:2px 8px; border-radius:10px;'>"
                        f"{_rec['aware_category']}</span>",
                        unsafe_allow_html=True,
                    )
                    st.progress(
                        _rec["susceptible_probability"],
                        text=f"{_rec['susceptible_probability']:.0%} Predicted Susceptibility",
                    )

                    # Model confidence tier label based on training sample size
                    _n_train = _rec.get("n_train", 0)
                    _sparse_cfg = provider._cfg.get("recommendation", {})
                    _sparse_thresh = int(_sparse_cfg.get("sparse_sample_warning_threshold", 150))
                    if 100 <= _n_train < 200:
                        st.caption(
                            f":orange[Limited data] — model trained on {_n_train} results"
                        )
                    elif 200 <= _n_train < _sparse_thresh:
                        st.caption(
                            f":grey[Moderate data] — model trained on {_n_train} results"
                        )

                    # Sparse encoding warning (organism not seen during training)
                    if _rec.get("sparse_encoding_warning"):
                        st.warning(
                            "⚠️ Limited training data for this organism–antibiotic combination. "
                            "Interpret with caution."
                        )

                    # Local antibiogram high-resistance warning.
                    # Fires when the local resistance rate for this organism + antibiotic
                    # exceeds antibiogram_high_resistance_threshold (default 20 %).
                    if _rec.get("local_resistance_high_warning"):
                        _local_rate = _rec.get("local_resistance_rate", 0)
                        _hr_threshold = provider._cfg.get("workflow", {}).get(
                            "antibiogram_high_resistance_threshold", 20
                        )
                        st.error(
                            f"⚠️ High local resistance: **{_local_rate:.1f}%** of "
                            f"*{selected_organism}* isolates are resistant to "
                            f"**{_rec['antibiotic']}** in local data "
                            f"(threshold: {_hr_threshold}%). "
                            "Clinical review strongly recommended."
                        )

                    with st.expander("Show Reason Codes (SHAP)"):
                        for _sv in _rec["shap_explanations"]:
                            _dir = (
                                "▲ Increases resistance risk"
                                if _sv["direction"].startswith("increases")
                                else "▼ Decreases resistance risk"
                            )
                            _col = "red" if _dir.startswith("▲") else "green"
                            # Map feature to clinical explanation
                            feature_map = {
                                "Organism (resistance rate for this antibiotic)": "This organism is commonly susceptible to this antibiotic based on local laboratory results.",
                                "Organism frequency in dataset": "This organism is commonly isolated locally, with well-characterised susceptibility patterns.",
                                "Days since last culture": "No recent positive cultures, making an ongoing resistant infection less likely.",
                            }
                            if (
                                "Ward resistance rate" in _sv["feature"]
                                and _sv.get("feature_value") is not None
                            ):
                                _ward_name = _sv.get("ward_name", "This ward")
                                _rate_pct  = round(float(_sv["feature_value"]) * 100, 1)
                                explanation = (
                                    f"Ward **{_ward_name}** has a **{_rate_pct}%** local resistance rate "
                                    f"for this antibiotic. The model applies a more conservative estimate "
                                    f"based on local epidemiology, even if this patient has no prior resistant results."
                                )
                            else:
                                explanation = feature_map.get(_sv["feature"], _sv["feature"])
                            st.markdown(
                                f"<font color='{_col}'>{_dir}</font>: {explanation}",
                                unsafe_allow_html=True,
                            )

                # Prior-resistance exclusions
                _prior_excl = rec_data.get("prior_resistant_excluded", [])
                if _prior_excl:
                    st.info(
                        "**Excluded (prior resistance documented):** "
                        + ", ".join(_prior_excl)
                    )

                # AUC-suppressed models
                _suppressed = rec_data.get("suppressed_models", [])
                if _suppressed:
                    with st.expander("Suppressed models (insufficient confidence)"):
                        for _s in _suppressed:
                            st.markdown(
                                f"- **{_s['antibiotic']}** — *Insufficient model confidence — not shown* "
                                f"(model AUC: {_s['val_auc']:.2f})",
                                unsafe_allow_html=False,
                            )

                # Sparse-encoding–suppressed models
                _sparse_sup = rec_data.get("sparse_suppressed", [])
                if _sparse_sup:
                    with st.expander("Suppressed (organism not characterised by training data)"):
                        for _s in _sparse_sup:
                            st.markdown(
                                f"- **{_s['antibiotic']}** — {_s['reason']}",
                                unsafe_allow_html=False,
                            )

    # ------------------------------------------------------------------
    # QUICK PREDICTION MODE — organism-first, minimal input
    # ------------------------------------------------------------------
    elif _guidance_mode == "Quick Prediction":
        render_quick_prediction(provider)

    # ------------------------------------------------------------------
    # MANUAL INPUT (TEST MODE) — post-training validation
    # ------------------------------------------------------------------
    else:
        st.caption(
            "Enter patient demographics and episode features manually. "
            "Designed for post-training validation: look up a real M# in the LIS, "
            "enter the features here, and compare the prediction to the actual result."
        )
        _man_rec_data, _man_form_values = render_manual_prediction(provider)
        render_tester_notes(_man_rec_data, _man_form_values)


# --- Tabs for remaining components ---
tab5, tab6, tab7, tab8 = st.tabs(
    ["Epidemiology Summary", "De-escalation Opportunities", "Stewardship KPIs", "Antibiogram Explorer"]
)

with tab5:
    # --- Component 5: Epidemiology Summary ---
    st.header("Local Epidemiology Summary")

    # Independent filter controls — pre-filled from Component 4 but fully overridable
    _all_organisms   = sorted(provider._df_long["organism"].dropna().unique().tolist())
    _all_sample_types = sorted(provider._df_long["sample_type"].dropna().unique().tolist())
    _all_hospitals   = ["All"] + sorted(provider._df_long["hospital"].dropna().unique().tolist())
    _all_wards       = ["All"] + sorted(provider._df_long["ward"].dropna().unique().tolist())

    _epi_col1, _epi_col2, _epi_col3, _epi_col4 = st.columns(4)
    with _epi_col1:
        _epi_org_default = (
            _all_organisms.index(selected_organism)
            if selected_organism in _all_organisms else 0
        )
        epi_organism = st.selectbox(
            "Organism",
            options=_all_organisms,
            index=_epi_org_default,
            key="epi_organism",
        )
    with _epi_col2:
        _epi_st_default = (
            _all_sample_types.index(selected_sample_type)
            if selected_sample_type in _all_sample_types else 0
        )
        epi_sample_type = st.selectbox(
            "Sample Type",
            options=_all_sample_types,
            index=_epi_st_default,
            key="epi_sample_type",
        )
    with _epi_col3:
        epi_hospital = st.selectbox(
            "Hospital",
            options=_all_hospitals,
            index=0,
            key="epi_hospital",
        )
    with _epi_col4:
        epi_ward = st.selectbox(
            "Ward",
            options=_all_wards,
            index=0,
            key="epi_ward",
        )

    epi_search_clicked = st.button(
        "Epidemiology Search",
        key="epi_search_btn",
        type="primary",
    )

    if epi_search_clicked:
        st.session_state["epi_last_query"] = {
            "sample_type": epi_sample_type,
            "organism": epi_organism,
            "hospital": epi_hospital,
            "ward": epi_ward,
        }

    epi_query = st.session_state.get("epi_last_query")
    if not epi_query:
        st.info("Select filters and click **Epidemiology Search** to load results.")
    else:
        if (
            epi_query.get("sample_type") != epi_sample_type
            or epi_query.get("organism") != epi_organism
            or epi_query.get("hospital") != epi_hospital
            or epi_query.get("ward") != epi_ward
        ):
            st.caption("Filters changed. Click **Epidemiology Search** to refresh results.")

        _q_sample_type = epi_query.get("sample_type", epi_sample_type)
        _q_organism = epi_query.get("organism", epi_organism)
        _q_hospital = epi_query.get("hospital", "All")
        _q_ward = epi_query.get("ward", "All")

        epi_kwargs = {}
        epi_sig = inspect.signature(provider.get_epidemiology_summary)
        supports_ward = "ward" in epi_sig.parameters
        supports_hospital = "hospital" in epi_sig.parameters
        if supports_hospital and _q_hospital != "All":
            epi_kwargs["hospital"] = _q_hospital
        if supports_ward and _q_ward != "All":
            epi_kwargs["ward"] = _q_ward

        try:
            epi_data = provider.get_epidemiology_summary(
                _q_sample_type,
                _q_organism,
                **epi_kwargs,
            )
        except TypeError:
            epi_data = provider.get_epidemiology_summary(
                _q_sample_type,
                _q_organism,
            )
            supports_ward = False
            supports_hospital = False

        if _q_hospital != "All" and not supports_hospital:
            st.warning(
                "Hospital filtering is not supported by the current data provider. "
                "Showing all hospitals for the selected filters."
            )
        if _q_ward != "All" and not supports_ward:
            st.warning(
                "Ward filtering is not supported by the current data provider. "
                "Showing all wards for the selected organism and sample type."
            )

        # Last-updated timestamp (UI Change C)
        _epi_max_date = getattr(provider, "_df_long", None)
        if _epi_max_date is not None and "episode_date" in _epi_max_date.columns:
            _last_updated = pd.to_datetime(_epi_max_date["episode_date"]).max()
            if pd.notna(_last_updated):
                st.caption(f"Data last updated: {_last_updated.strftime('%d/%m/%Y')}")

        if not epi_data.empty:
            _desc_parts = [f"**{_q_organism}**", f"**{_q_sample_type}** samples"]
            if _q_hospital != "All" and supports_hospital:
                _desc_parts.append(f"Hospital **{_q_hospital}**")
            if _q_ward != "All" and supports_ward:
                _desc_parts.append(f"Ward **{_q_ward}**")
            st.markdown("Resistance rates for " + " · ".join(_desc_parts) + " (last 12 months).")
            st.dataframe(
                epi_data[[
                    "antibiotic", "aware_category", "n_tested",
                    "pct_resistant", "trend_direction"
                ]].rename(columns={
                    "antibiotic": "Antibiotic",
                    "aware_category": "AWaRe",
                    "n_tested": "N Tested",
                    "pct_resistant": "% Resistant",
                    "trend_direction": "Trend",
                }),
                width='stretch',
            )
        else:
            st.info("No epidemiology data available for this selection.")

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


with tab6:
    # --- Component 6: De-escalation Opportunity List ---
    st.header("De-escalation Opportunities")
    st.markdown(
        "Inpatients on Watch/Reserve antibiotics where an Access alternative is "
        "predicted to be susceptible. Click **Run Analysis** to compute — this "
        "scores every active patient and may take a moment."
    )

    if st.button("Run De-escalation Analysis", key="deesc_run_btn", type="primary"):
        with st.spinner("Scoring active patients…"):
            try:
                st.session_state["deescalation_data"] = provider.get_deescalation_opportunities()
            except Exception as _de_err:
                st.error(f"De-escalation analysis failed: {_de_err}")
                st.session_state["deescalation_data"] = None

    deescalation_data = st.session_state.get("deescalation_data")

    if deescalation_data is None:
        st.info("Click **Run De-escalation Analysis** above to load results.")
    elif deescalation_data.empty:
        st.info("No de-escalation opportunities identified.")
    else:
        st.dataframe(
            deescalation_data.rename(columns={
                "patient_id": "Patient ID",
                "ward": "Ward",
                "current_antibiotic": "Current (Broad) Antibiotic",
                "current_aware_category": "AWaRe",
                "suggested_alternative": "Suggested (Narrow) Alternative",
                "predicted_susceptibility_pct": "Predicted Susceptibility (%)",
                "days_on_current_abx": "Days on Tx",
                "organism": "Organism",
            }),
            width='stretch',
        )

    # ------------------------------------------------------------------
    # Feature C: NAPS Audit Export
    # ------------------------------------------------------------------
    _cfg = provider._cfg
    if _cfg.get("app_features", {}).get("naps_export", False):
        st.divider()
        st.subheader("NAPS Prescribing Audit Export")
        st.markdown(
            "Pre-populate a **National Antimicrobial Prescribing Survey (NAPS)**"
            "-style audit from the de-escalation opportunity list above."
        )

        if st.button("Build NAPS Audit", key="naps_build_btn"):
            with st.spinner("Building NAPS audit ..."):
                try:
                    audit_df = build_naps_audit(
                        deescalation_data,
                        provider._aware_df,
                        provider._df_long,
                    )
                    summary = get_audit_summary(audit_df)

                    # Summary metrics
                    nc1, nc2, nc3, nc4 = st.columns(4)
                    nc1.metric("Total Rows",                  summary["total"])
                    nc2.metric("De-escalation Opportunities", summary["de_escalation"])
                    nc3.metric("Appropriate",                 summary["appropriate"])
                    nc4.metric("No Data Available",           summary["no_data"])

                    # Colour-code audit_flag column
                    flag_colours = {
                        "De-escalation Opportunity": "background-color: #fff3cd",
                        "Appropriate":               "background-color: #d4edda",
                        "No Data Available":         "background-color: #f8d7da",
                    }

                    def _style_flag(val):
                        return flag_colours.get(val, "")

                    st.dataframe(
                        audit_df.style.applymap(
                            _style_flag, subset=["audit_flag"]
                        ).format({"episode_date": str}),
                        width='stretch',
                    )

                    # Download button
                    hospital_id = _cfg.get("hospital_id", "HOSP")
                    from datetime import date as _date
                    date_str  = _date.today().strftime("%Y-%m-%d")
                    csv_bytes = audit_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label     = "⬇ Download NAPS Audit CSV",
                        data      = csv_bytes,
                        file_name = f"NAPS_audit_{hospital_id}_{date_str}.csv",
                        mime      = "text/csv",
                        key       = "naps_download_btn",
                    )
                except Exception as exc:
                    st.error(f"NAPS export failed: {exc}")


with tab7:
    # --- Component 7: AWaRe Usage KPI Panel ---
    _cfg = provider._cfg
    if not _cfg.get("app_features", {}).get("aware_kpi_dashboard", False):
        st.info("AWaRe KPI Dashboard is disabled. "
                "Set `app_features.aware_kpi_dashboard: true` in config.yaml to enable.")
    else:
        st.header("7. AWaRe Usage KPI Dashboard")
        st.markdown(
            "Monitoring AWaRe antibiotic usage supports **NSQHS Standard 3** compliance. "
            f"WHO target: ≥ {TARGET_ACCESS_PCT:.0f}% Access · "
            f"Reserve best practice: < {TARGET_RESERVE_PCT:.0f}%."
        )

        # ----------------------------------------------------------
        # Filters
        # ----------------------------------------------------------
        filter_opts = get_filter_options(provider._df_long)
        f_col1, f_col2, f_col3, f_col4 = st.columns(4)
        with f_col1:
            kpi_hospital = st.selectbox(
                "Filter by Hospital", options=filter_opts.get("hospitals", ["All"]),
                index=0, key="kpi_hospital"
            )
        with f_col2:
            kpi_ward = st.selectbox(
                "Filter by Ward", options=filter_opts["wards"], index=0, key="kpi_ward"
            )
        with f_col3:
            kpi_sample = st.selectbox(
                "Filter by Sample Type", options=filter_opts["sample_types"],
                index=0, key="kpi_sample"
            )
        with f_col4:
            kpi_organism = st.selectbox(
                "Filter by Organism", options=filter_opts["organisms"],
                index=0, key="kpi_organism"
            )

        kpi_args = dict(
            df_long            = provider._df_long,
            aware_df           = provider._aware_df,
            filter_hospital    = kpi_hospital if kpi_hospital != "All" else None,
            filter_ward        = kpi_ward if kpi_ward != "All" else None,
            filter_sample_type = kpi_sample if kpi_sample != "All" else None,
            filter_organism    = kpi_organism if kpi_organism != "All" else None,
        )

        # ----------------------------------------------------------
        # Compute KPIs
        # ----------------------------------------------------------
        kpis      = compute_aware_kpis(**kpi_args)
        breakdown = compute_aware_breakdown(**kpi_args)
        trend_df  = compute_monthly_access_trend(
            provider._df_long, provider._aware_df,
            months=24,
            filter_hospital    = kpi_args["filter_hospital"],
            filter_ward        = kpi_args["filter_ward"],
            filter_sample_type = kpi_args["filter_sample_type"],
            filter_organism    = kpi_args["filter_organism"],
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


# ==========================================================================
# Tab 8 — Antibiogram Explorer (Feature E)
# ==========================================================================
with tab8:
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

        _ae_f1, _ae_f2, _ae_f3, _ae_f4, _ae_f5 = st.columns(5)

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
            _ae_sites = ["All"] + (
                sorted(_ae_df["site"].dropna().unique().tolist())
                if "site" in _ae_df.columns
                else []
            )
            ae_site = st.selectbox(
                "Site",
                options=_ae_sites,
                index=0,
                key="ae_site",
                help="Leave as 'All' to include all collection sites.",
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

        with _ae_f5:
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
            # Dynamic antibiotic list for this organism + sample type + site + ward
            _ae_abx_opts = get_antibiogram_antibiotics(
                _ae_df,
                organism    = ae_organism,
                sample_type = ae_sample_type if ae_sample_type != "All" else None,
                site        = ae_site if ae_site != "All" else None,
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
            site                     = ae_site if ae_site != "All" else None,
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

            if ae_data["high_resistance"].any():
                st.caption(
                    f"🔴 Rows highlighted in red: % Resistant > {_ae_threshold:.0f}% "
                    "(threshold configurable in config.yaml → "
                    "workflow.antibiogram_high_resistance_threshold)."
                )

            st.divider()

            # ------------------------------------------------------------------
            # Bar chart
            # ------------------------------------------------------------------
            st.subheader("Resistance Bar Chart")
            ae_chart = build_resistance_bar_chart(
                ae_data,
                high_resistance_threshold = _ae_threshold,
            )
            st.plotly_chart(ae_chart, use_container_width=True)

            st.divider()

            # ------------------------------------------------------------------
            # PDF Export
            # ------------------------------------------------------------------
            st.subheader("Export as PDF")
            st.markdown(
                "Generate a formatted antibiogram report for clinical distribution. "
                "This replaces the hospital's annual static PDF antibiogram."
            )

            if st.button("Generate PDF Report", key="ae_pdf_btn", type="primary"):
                with st.spinner("Building PDF …"):
                    try:
                        _ae_pdf_bytes = build_antibiogram_pdf(
                            df                        = ae_data,
                            organism                  = ae_organism,
                            sample_type               = ae_sample_type,
                            hospital_id               = _ae_cfg.get("hospital_id", "HOSP"),
                            filters_meta              = {
                                "Site":        ae_site,
                                "Ward":        ae_ward,
                                "Time period": ae_period_label,
                            },
                            high_resistance_threshold = _ae_threshold,
                        )
                        _ae_pdf_name = antibiogram_pdf_filename(ae_organism, ae_sample_type)
                        st.success(f"PDF ready: {_ae_pdf_name}")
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
