"""
utils/quick_prediction.py
==========================
Quick Prediction Mode — minimal, organism-first antibiotic guidance.

Purpose: predict antibiotic susceptibility based on organism alone.
All other inputs (patient, sample type) are optional.  Designed for
live clinical use when full patient context is unavailable.

Public API
----------
render_quick_prediction(provider) -> None
    Renders the Quick Prediction form and output panel in-place.

session_state keys (prefix: "qp_")
-----------------------------------
qp_search_query  str       — mini patient-search bar text
qp_patient_id    str|None  — patient selected via search (optional)
qp_pinfo         dict      — cached get_patient_info() result
qp_sample_type   str       — selected sample type ("All" = run all models)
qp_organism      str       — selected organism (only required field)
qp_rec_data      list|None — last results: [(sample_type_label, rec_dict), ...]
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import numpy as np
import pandas as pd
import streamlit as st

from backend.logging_utils import normalise_hospital_id
from backend.feature_engineering import build_feature_row as _canonical_build_feature_row

if TYPE_CHECKING:
    from backend.data_providers.base import DataProvider

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Session-state defaults
# ---------------------------------------------------------------------------

_QP_SS_DEFAULTS: dict = {
    "qp_search_query":   "",
    "qp_search_display": "",   # confirmation label after patient selected
    "qp_patient_id":     None,
    "qp_pinfo":          {},
    "qp_sample_type":    "All",
    "qp_organism":       "",
    "qp_hospital":       "",
    "qp_rec_data":       None,
}


def _init_ss() -> None:
    for k, v in _QP_SS_DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ---------------------------------------------------------------------------
# Patient search (optional, patient-level deduplication — Fix 1)
# ---------------------------------------------------------------------------

def _render_patient_search_qp(provider: "DataProvider") -> None:
    """
    Optional mini patient search.  Shows one result per patient (no episode
    or M# list).  On selection, immediately populates age + sex via
    get_patient_info() and renders them as read-only fields.
    """
    st.markdown("##### Patient *(optional — improves prediction)*")

    _c1, _c2 = st.columns([5, 1])
    with _c1:
        st.text_input(
            "qp_patient_search_lbl",
            placeholder="Search by patient name or ID (leave blank if unknown)",
            label_visibility="collapsed",
            key="qp_search_query",
        )
    with _c2:
        st.write("")
        if st.button("× Clear", key="qp_clear_btn", use_container_width=True,
                     help="Clear patient selection"):
            st.session_state["qp_patient_id"]    = None
            st.session_state["qp_pinfo"]         = {}
            st.session_state["qp_search_display"] = ""
            st.session_state["qp_search_query"]  = ""
            st.session_state["qp_hospital"]      = ""
            st.session_state["qp_rec_data"]      = None
            st.rerun()

    # If a patient is already selected, show a confirmation badge and skip
    # showing search results — avoids widget-key / session-state conflicts.
    if st.session_state.get("qp_patient_id"):
        pid   = st.session_state["qp_patient_id"]
        label = st.session_state.get("qp_search_display") or f"Patient {pid}"
        st.success(f"✓ Selected: {label}")
        if not st.session_state.get("qp_pinfo"):
            st.session_state["qp_pinfo"] = provider.get_patient_info(pid)
        return

    _sq = st.session_state.get("qp_search_query", "").strip()
    if not _sq:
        return

    _results = provider.search_records(_sq)
    if _results:
        # One button per patient — no episode or M# list
        _seen: set = set()
        _unique: list = []
        for _r in _results:
            if _r["patient_id"] not in _seen:
                _seen.add(_r["patient_id"])
                _unique.append(_r)

        st.markdown(
            "<p style='font-size:0.82em; color:#555; margin-bottom:2px;'>"
            "<b>Patients</b> — click to select</p>",
            unsafe_allow_html=True,
        )
        for _r in _unique:
            _name  = _r.get("patient_name", _r["patient_id"])
            _label = f"Patient {_r['patient_id']} — {_name}"
            if st.button(_label, key=f"qp_sr_{_r['patient_id']}"):
                # Write only to non-widget session-state keys — do NOT write
                # to 'qp_search_query' (widget-owned) before st.rerun().
                st.session_state["qp_patient_id"]    = _r["patient_id"]
                st.session_state["qp_search_display"] = _label
                st.session_state["qp_hospital"]      = ""   # reset so auto-fill fires
                st.session_state["qp_pinfo"] = provider.get_patient_info(
                    _r["patient_id"]
                )
                st.rerun()
    else:
        st.caption("No matching patients found.")


def _render_patient_age_sex_readonly(pinfo: dict) -> None:
    """
    Display age and sex as READ-ONLY fields immediately after patient selection.
    These are patient-level attributes, populated directly from get_patient_info().
    """
    _c1, _c2 = st.columns(2)
    _c1.text_input(
        "Age",
        value=str(int(pinfo["age"])) if pinfo.get("age") is not None else "—",
        disabled=True,
        key="qp_disp_age",
        help="Derived from patient record.",
    )
    _c2.text_input(
        "Sex",
        value=pinfo.get("gender") or "—",
        disabled=True,
        key="qp_disp_sex",
        help="Derived from patient record.",
    )


# ---------------------------------------------------------------------------
# Feature row builder
# ---------------------------------------------------------------------------

def _build_feature_row(
    pinfo: dict,
    organism: str,
    sample_type: str,
    provider: "DataProvider",
    hospital: str = "UNKNOWN",
) -> pd.Series:
    """
    Build the feature pd.Series for the model.  Delegates to build_feature_row()
    — the single canonical feature constructor.  Age and sex come from patient
    info (if a patient was selected); all prior-resistance features default to 0
    and continuous features default to NaN — the model handles missingness.
    """
    age_raw    = pinfo.get("age") if pinfo else None
    age        = float(age_raw) if age_raw is not None else None

    sex_raw    = str(pinfo.get("gender", "") or "").strip().upper() if pinfo else ""
    sex_binary: Optional[float] = (
        1.0 if sex_raw in ("M", "MALE") else
        (0.0 if sex_raw in ("F", "FEMALE") else None)
    )

    org_freq = provider.get_organism_frequency(organism) if organism else 0

    return _canonical_build_feature_row(
        organism         = organism,
        sample_type      = sample_type,
        antibiotic_lower = "",
        episode_date     = pd.Timestamp.now(),
        cfg              = provider._cfg,
        hospital_id      = hospital,
        age              = age,
        sex_binary       = sex_binary,
        organism_frequency = org_freq,
        # V2: prior_discordant_flag_1y removed — requires live DB with unreleased rows
    )


# ---------------------------------------------------------------------------
# Output rendering
# ---------------------------------------------------------------------------

def render_rec_block(rec_data: dict) -> None:
    """Render a single recommendation result block (same layout as Auto mode)."""
    if rec_data.get("warning"):
        st.warning(rec_data["warning"])

    excluded = rec_data.get("prior_resistant_excluded", [])
    if excluded:
        abx_list = ", ".join(f"**{a}**" for a in excluded)
        count = len(excluded)
        st.error(
            f"\u26a0\ufe0f {abx_list} "
            f"{'was' if count == 1 else 'were'} excluded from recommendations "
            "because this patient has a prior documented resistant result within "
            "the past 12 months."
        )

    recs = rec_data.get("recommendations", [])
    if not recs:
        st.info("No recommendations met the confidence threshold for this combination.")
        return

    if rec_data.get("threshold_relaxed"):
        st.warning(
            f"Confidence threshold relaxed to {rec_data['final_threshold']:.0%} — "
            "fewer high-confidence options were available."
        )

    for _rec in recs:
        _aware_color = {
            "Access":  "green",
            "Watch":   "orange",
            "Reserve": "red",
        }.get(_rec.get("aware_category", ""), "grey")

        st.markdown(
            f"**{_rec['rank']}. {_rec['antibiotic']}** "
            f"&nbsp;<span style='background-color:{_aware_color}; color:white; "
            f"padding:2px 8px; border-radius:10px;'>"
            f"{_rec.get('aware_category', 'Unknown')}</span>",
            unsafe_allow_html=True,
        )
        st.progress(
            _rec["susceptible_probability"],
            text=f"{_rec['susceptible_probability']:.0%} Predicted Susceptibility",
        )
        with st.expander("Show Reason Codes (SHAP)"):
            shap_expl = _rec.get("shap_explanations", [])
            if not shap_expl:
                st.caption("No SHAP explanations available for this model.")
            for _sv in shap_expl:
                _dir = (
                    "▲ Increases resistance risk"
                    if str(_sv.get("direction", "")).startswith("increases")
                    else "▼ Decreases resistance risk"
                )
                _col = "red" if _dir.startswith("▲") else "green"
                # Direction-aware clinical explanation
                feature_map = {
                    "Organism (resistance rate for this antibiotic)": {
                        "decreases": "This organism has a low local resistance rate to this antibiotic — susceptibility is likely.",
                        "increases": "This organism has a high local resistance rate to this antibiotic — resistance is likely.",
                    },
                    "Organism frequency in dataset": {
                        "decreases": "This organism is uncommonly isolated locally — susceptibility patterns are less certain.",
                        "increases": "This organism is commonly isolated locally with well-characterised resistance patterns.",
                    },
                    "Ward resistance rate (colonisation pressure)": {
                        "decreases": "The ward resistance rate for this antibiotic is low — colonisation pressure is minimal.",
                        "increases": "The ward resistance rate for this antibiotic is elevated — consider colonisation pressure.",
                    },
                    "Ward": {
                        "decreases": "This ward has a relatively low burden of resistance for this antibiotic.",
                        "increases": "This ward has a relatively high burden of resistance for this antibiotic.",
                    },
                    "Days since last culture": {
                        "decreases": "No recent positive cultures — an ongoing resistant infection is less likely.",
                        "increases": "A recent positive culture was recorded — ongoing resistant infection is possible.",
                    },
                }
                _direction = "increases" if str(_sv.get("direction", "")).startswith("increases") else "decreases"
                explanation = feature_map.get(_sv["feature"], {}).get(_direction, _sv["feature"])
                st.markdown(
                    f"<font color='{_col}'>{_dir}</font>: {explanation}",
                    unsafe_allow_html=True,
                )


def _render_results_grouped(results: list) -> None:
    """
    Render results grouped by sample type.
    results: list of (sample_type_label: str, rec_data: dict)
    Each sample type is shown in a collapsible section so users can
    focus on one sample type at a time.
    """
    single = len(results) == 1
    for sample_type_label, rec_data in results:
        with st.expander(f"📋 {sample_type_label}", expanded=single):
            render_rec_block(rec_data)

    st.caption(
        "_For professional use only. This tool does not replace clinical judgment. "
        "Results are predictive only and must be reviewed by a qualified clinician._"
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def render_quick_prediction(provider: "DataProvider") -> None:
    """
    Render the Quick Prediction Mode UI.

    Organism is the only truly required field; all other inputs are optional.
    Run button is enabled as soon as an organism is selected.
    """
    _init_ss()

    # ----------------------------------------------------------------
    # Section 1 — Optional patient search (Fix 1: patient-level, no episodes)
    # ----------------------------------------------------------------
    _render_patient_search_qp(provider)

    pinfo: dict = st.session_state.get("qp_pinfo", {})
    if pinfo:
        _render_patient_age_sex_readonly(pinfo)

    st.divider()

    # ----------------------------------------------------------------
    # Section 2 — Prediction parameters
    # ----------------------------------------------------------------
    st.markdown("##### Prediction Parameters")

    # Sample types: "All" + model-backed sample types
    model_sts = provider.get_model_sample_types()
    if not model_sts:
        model_sts = provider.get_available_sample_types()
    st_opts = ["All"] + model_sts

    _qp_st  = st.session_state.get("qp_sample_type", "All")
    _qp_org = st.session_state.get("qp_organism", "")

    _col1, _col2 = st.columns(2)

    with _col1:
        _st_idx      = st_opts.index(_qp_st) if _qp_st in st_opts else 0
        selected_st  = st.selectbox(
            "Sample Type",
            options=st_opts,
            index=_st_idx,
            key="qp_st_widget",
            help=(
                "Choose a specific sample type or leave as 'All' to run every "
                "available model for this organism. Results are grouped by sample type."
            ),
        )
        st.session_state["qp_sample_type"] = selected_st

    with _col2:
        # Organism list: filter by sample type if a specific one is chosen
        if selected_st and selected_st != "All":
            org_raw = provider.get_available_organisms(selected_st)
        else:
            org_raw = provider.get_available_organisms()

        # Only show organisms for which there is at least one trained model
        # (for the currently-relevant sample types)
        if model_sts:
            candidate_sts = [selected_st] if selected_st != "All" else model_sts
            model_orgs: set = set()
            for cst in candidate_sts:
                model_orgs.update(provider.get_available_organisms(cst))
            org_raw = [o for o in org_raw if o in model_orgs] or org_raw

        org_opts   = [""] + sorted(set(org_raw))
        _org_idx   = org_opts.index(_qp_org) if _qp_org in org_opts else 0
        selected_org = st.selectbox(
            "Organism ✱ *(required)*",
            options=org_opts,
            index=_org_idx,
            format_func=lambda x: x if x else "— Select organism —",
            key="qp_org_widget",
            help="Required. Organism identified from culture or MALDI.",
        )
        st.session_state["qp_organism"] = selected_org

    # Hospital — frequency-encoded model feature; affects prediction accuracy.
    # Auto-populated from patient info when a patient is selected.
    _hosp_opts = [""] + provider.get_distinct_hospitals()
    _qp_hosp = st.session_state.get("qp_hospital", "")
    # Auto-fill from patient if selected and hospital not yet manually overridden
    if pinfo.get("hospital") and not _qp_hosp:
        _qp_hosp = pinfo["hospital"]
        st.session_state["qp_hospital"] = _qp_hosp
    _hosp_idx = _hosp_opts.index(_qp_hosp) if _qp_hosp in _hosp_opts else 0
    selected_hospital = st.selectbox(
        "Hospital",
        options=_hosp_opts,
        index=_hosp_idx,
        format_func=lambda x: x if x else "— Select hospital (optional) —",
        key="qp_hosp_widget",
        help=(
            "Hospital is a model feature (frequency-encoded). Selecting the correct "
            "hospital improves prediction accuracy by capturing site-level resistance patterns."
        ),
    )
    st.session_state["qp_hospital"] = selected_hospital

    _can_predict = bool(selected_org)
    if not _can_predict:
        st.info("⬆  Select an **Organism** to enable prediction.")

    # ----------------------------------------------------------------
    # Section 3 — Run button
    # ----------------------------------------------------------------
    if st.button(
        "Run Quick Prediction",
        type="primary",
        disabled=not _can_predict,
        key="qp_run_btn",
        use_container_width=True,
    ):
        with st.spinner("Running models and generating explanations…"):
            try:
                run_sts = [selected_st] if selected_st != "All" else model_sts or provider.get_available_sample_types()
                results: list = []
                for st_run in run_sts:
                    try:
                        feat = _build_feature_row(
                            pinfo, selected_org, st_run, provider,
                            hospital=selected_hospital or "UNKNOWN",
                        )
                        rec  = provider.get_ml_prediction_from_features(
                            feature_row=feat,
                            sample_type=st_run,
                            organism=selected_org,
                            patient_id=st.session_state.get("qp_patient_id") or None,
                            episode_date=pd.Timestamp.now().normalize(),
                        )
                        # Only include if there's something to show
                        if rec.get("recommendations") or rec.get("warning"):
                            results.append((st_run, rec))
                    except Exception as exc:
                        # Skip sample types with no models — silently, as per spec
                        logger.debug(
                            f"Quick Prediction: no model for {st_run}/{selected_org}: {exc}"
                        )

                if not results:
                    results = [(
                        selected_org,
                        {
                            "recommendations": [],
                            "warning": (
                                "No trained models found for this organism"
                                f" {'across all sample types' if selected_st == 'All' else f'({selected_st})'}."
                                " Ensure models are trained and the organism is present in training data."
                            ),
                        },
                    )]
                st.session_state["qp_rec_data"] = results
            except Exception as exc:
                logger.exception("Quick Prediction failed")
                st.error(f"Prediction failed: {exc}")
                st.session_state["qp_rec_data"] = None

    # ----------------------------------------------------------------
    # Section 4 — Output (persists across reruns)
    # ----------------------------------------------------------------
    results_stored = st.session_state.get("qp_rec_data")
    if results_stored is not None:
        st.divider()
        st.subheader("Antibiotic Guidance")
        _render_results_grouped(results_stored)
