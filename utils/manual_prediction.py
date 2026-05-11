"""
utils/manual_prediction.py
==========================
Manual Prediction Mode UI component for the Antibiotic Guidance panel.

Renders a standalone form that allows a tester to manually enter patient
demographics and episode features, then run the ML prediction pipeline
without needing a patient in the database.  Used for post-training
validation against real LIS episodes that were not in the training set.

Public API
----------
render_manual_prediction(provider) -> tuple[dict | None, dict | None]
    Renders the full Manual Input form and prediction output.
    Returns (rec_data, form_values) when a prediction result exists,
    otherwise (None, None).

session_state keys (all prefixed with "man_" to avoid conflicts)
----------------------------------------------------------------
man_search_query      str   — current text in the mini patient-search bar
man_patient_id        str | None — patient selected via mini search
man_pinfo             dict  — cached get_patient_info() result for man_patient_id
man_sample_type       str   — selected Sample Type
man_organism          str   — selected Organism
man_ward              str   — selected Ward
man_days_culture      str   — text value for Days Since Last Culture ("" = NaN)
man_prior_hosp        str   — text value for Prior Hospitalisation Count ("" = NaN)
man_lis_ref           str   — LIS Reference / M# (tester note only, NOT a feature)
man_prior_R_90d       bool
man_prior_R_1y        bool
man_prior_class_R_1y  bool
man_prior_MDR         bool
# V2: man_prior_discordant removed — requires live DB with unreleased rows
man_rec_data          dict  — last prediction result from get_ml_prediction_from_features()
man_form_values       dict  — snapshot of all form inputs at prediction time (for test log)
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
# Session-state defaults for Manual Mode
# ---------------------------------------------------------------------------
_MAN_SS_DEFAULTS: dict = {
    "man_search_query":     "",
    "man_search_display":   "",   # shown in input after patient selected
    "man_patient_id":       None,
    "man_pinfo":            {},
    "man_sample_type":      "",
    "man_organism":         "",
    "man_hospital":         "",
    "man_ward":             "",
    "man_days_culture":     "",
    "man_prior_hosp":       "",
    "man_lis_ref":          "",
    "man_prior_R_90d":      False,
    "man_prior_R_1y":       False,
    "man_prior_class_R_1y": False,
    "man_prior_MDR":        False,
    # V2: "man_prior_discordant" removed — requires live DB with unreleased rows
    "man_rec_data":         None,
    "man_form_values":      None,
    "man_auto_filled":      False,   # set True when form is pre-filled from a pending sample
}


def _init_session_state() -> None:
    for k, v in _MAN_SS_DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_int(text: str) -> Optional[int]:
    """Return int from text, or None if blank / invalid."""
    t = str(text).strip()
    if not t:
        return None
    try:
        return max(0, int(float(t)))
    except ValueError:
        return None


def _build_feature_row(form_values: dict, provider: "DataProvider") -> pd.Series:
    """
    Construct the pd.Series expected by recommend() from tester-supplied form values.
    Delegates to build_feature_row() — the single canonical feature constructor.
    Any optional field left blank is encoded as NaN so the model handles missingness.
    """
    sex_raw = str(form_values.get("sex") or "").strip().upper()
    sex_binary = 1.0 if sex_raw in ("M", "MALE") else (0.0 if sex_raw in ("F", "FEMALE") else np.nan)

    age_raw = form_values.get("age")
    try:
        age = float(age_raw) if age_raw is not None else None
    except (ValueError, TypeError):
        age = None

    days = _safe_int(form_values.get("days_culture", ""))
    organism = form_values.get("organism", "")
    org_freq = provider.get_organism_frequency(organism) if organism else 0

    ward_val     = form_values.get("ward",     "") or ""
    hospital_val = form_values.get("hospital", "") or ""
    if ward_val     == "All wards":     ward_val     = None
    if hospital_val == "All hospitals": hospital_val = None

    return _canonical_build_feature_row(
        organism         = organism,
        sample_type      = form_values.get("sample_type", ""),
        antibiotic_lower = "",            # recommend() iterates per-antibiotic model
        episode_date     = pd.Timestamp.now(),
        cfg              = provider._cfg,
        hospital_id      = hospital_val,
        ward             = ward_val,
        age              = age,
        sex_binary       = float(sex_binary) if not np.isnan(sex_binary) else None,
        prior_R_90d      = int(form_values.get("prior_R_90d",      False)),
        prior_R_1y       = int(form_values.get("prior_R_1y",       False)),
        prior_class_R_1y = int(form_values.get("prior_class_R_1y", False)),
        prior_MDR_flag_1y= int(form_values.get("prior_MDR",        False)),
        # V2: prior_discordant_flag_1y removed — requires live DB with unreleased rows
        days_since_last_culture = float(days) if days is not None else None,
        organism_frequency      = org_freq,
    )


def _render_recommendation_output(rec_data: dict) -> None:
    """
    Render the prediction result panel — same visual layout as Auto mode.
    """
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

    recommendations = rec_data.get("recommendations", [])
    if not recommendations:
        st.info("No recommendations met the confidence threshold for this combination.")
        return

    st.subheader("Top Recommendations")

    if rec_data.get("threshold_relaxed"):
        st.warning(
            f"Confidence threshold relaxed to {rec_data['final_threshold']:.0%} — "
            "fewer high-confidence options were available."
        )

    for _rec in recommendations:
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
            shap_explanations = _rec.get("shap_explanations", [])
            if not shap_explanations:
                st.caption("No SHAP explanations available for this model.")
            for _sv in shap_explanations:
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

    st.caption(
        "_For professional use only. This tool does not replace clinical judgment. "
        "Results are predictive only and must be reviewed by a qualified clinician._"
    )


# ---------------------------------------------------------------------------
# Patient mini-search sub-component
# ---------------------------------------------------------------------------

def _render_patient_search(provider: "DataProvider") -> None:
    """
    Mini patient search bar used exclusively within Manual Prediction Mode.
    Searches via the same provider.search_records() as the main search bar
    but uses separate session_state keys so the two don't interfere.
    """
    st.markdown("##### Patient")

    _c_search, _c_clear = st.columns([5, 1])
    with _c_search:
        # Use a plain text_input whose value is NOT stored as man_patient_id.
        # We keep the widget key separate ('man_search_query') so Streamlit's
        # widget-ownership doesn't clobber the patient-level session state we
        # write in the button handler.
        st.text_input(
            "man_patient_search_label",
            placeholder="Search patient by name, M# or Episode ID",
            label_visibility="collapsed",
            key="man_search_query",
        )
    with _c_clear:
        st.write("")
        if st.button("× Clear", key="man_clear_patient_btn", use_container_width=True,
                     help="Clear patient selection"):
            st.session_state["man_patient_id"]          = None
            st.session_state["man_pinfo"]               = {}
            st.session_state["man_search_display"]      = ""
            st.session_state["man_last_selected_query"] = ""
            st.session_state["man_hospital"]            = ""
            # Delete the widget-owned key so Streamlit resets it on rerun
            # (direct assignment raises StreamlitAPIException for widget-bound keys)
            st.session_state.pop("man_search_query", None)
            st.session_state["man_rec_data"]            = None
            st.session_state["man_form_values"]         = None
            st.rerun()

    # If a patient is already selected, show a confirmation badge — UNLESS the
    # user has typed a new search query, in which case auto-clear the selection
    # so that new results can be shown.
    if st.session_state.get("man_patient_id"):
        _current_sq = st.session_state.get("man_search_query", "").strip()
        _selected_sq = st.session_state.get("man_last_selected_query", "")
        if _current_sq and _current_sq != _selected_sq:
            # User has typed a new query — clear the stale selection
            st.session_state["man_patient_id"]          = None
            st.session_state["man_pinfo"]               = {}
            st.session_state["man_search_display"]      = ""
            st.session_state["man_last_selected_query"] = ""
            st.session_state["man_rec_data"]            = None
            st.session_state["man_form_values"]         = None
            # Fall through to show new search results below
        else:
            pid   = st.session_state["man_patient_id"]
            label = st.session_state.get("man_search_display") or f"Patient {pid}"
            st.success(f"✓ Selected: {label}")
            # Hydrate pinfo if somehow empty
            if not st.session_state.get("man_pinfo"):
                st.session_state["man_pinfo"] = provider.get_patient_info(pid)
            return

    _sq = st.session_state.get("man_search_query", "").strip()
    if not _sq:
        return

    _results = provider.search_records(_sq)
    if _results:
        # Deduplicate by patient_id — no episode or M# list (Fix 1)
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
            if st.button(_label, key=f"man_sr_{_r['patient_id']}"):
                # Write ONLY to non-widget session-state keys here.
                # Do NOT write to 'man_search_query' (widget-owned key): doing
                # so and then calling st.rerun() causes Streamlit to overwrite
                # our value with the widget's DOM value on the next pass.
                st.session_state["man_patient_id"]          = _r["patient_id"]
                st.session_state["man_search_display"]      = _label
                st.session_state["man_last_selected_query"] = _sq
                st.session_state["man_hospital"]            = ""   # reset so auto-fill fires
                st.session_state["man_pinfo"] = provider.get_patient_info(
                    _r["patient_id"]
                )
                st.rerun()
    else:
        st.caption("No matching patients found.")


def _render_patient_demographics() -> None:
    """
    Read-only demographics display (populated from man_pinfo).
    Fix 1: age and sex are shown immediately after patient selection,
    derived directly from get_patient_info() — not from any episode or M#.
    """
    pinfo: dict = st.session_state.get("man_pinfo", {})

    # Row 1: name + DOB
    _dc1, _dc2, _dc3 = st.columns(3)
    _dc1.text_input("First Name",    value=pinfo.get("first_name") or "—",
                    disabled=True, key="man_disp_firstname")
    _dc2.text_input("Surname",       value=pinfo.get("surname") or "—",
                    disabled=True, key="man_disp_surname")
    _dc3.text_input("Date of Birth", value=pinfo.get("dob") or "—",
                    disabled=True, key="man_disp_dob")

    # Row 2: age + sex — READ-ONLY, patient-level attributes (Fix 1)
    _da1, _da2, _da3 = st.columns(3)
    _age_val = pinfo.get("age")
    _da1.text_input(
        "Age",
        value=str(int(_age_val)) if _age_val is not None else "—",
        disabled=True,
        key="man_disp_age",
        help="Derived directly from the patient record.",
    )
    _da2.text_input(
        "Sex / Gender",
        value=pinfo.get("gender") or "—",
        disabled=True,
        key="man_disp_gender",
        help="Derived directly from the patient record.",
    )

    st.caption(
        "Read-only. Age and sex are patient-level attributes loaded directly "
        "from the patient record and passed to the model as features."
    )


# ---------------------------------------------------------------------------
# Episode Details form
# ---------------------------------------------------------------------------

def _render_episode_form(provider: "DataProvider") -> dict:
    """
    Render all editable episode/feature fields and return current values as dict.
    """
    st.markdown("##### Episode Details")

    # ---- Required: Sample Type | Organism | Hospital | Ward ----
    _sample_types = provider.get_available_sample_types()
    _ward_opts    = provider.get_distinct_wards()
    _hosp_opts    = provider.get_distinct_hospitals()

    _st_ss   = st.session_state.get("man_sample_type", "")
    _org_ss  = st.session_state.get("man_organism", "")
    _hosp_ss = st.session_state.get("man_hospital", "")
    _wa_ss   = st.session_state.get("man_ward", "")

    # Auto-populate hospital from selected patient's most-recent episode
    pinfo: dict = st.session_state.get("man_pinfo", {})
    if pinfo.get("hospital") and not _hosp_ss:
        _hosp_ss = pinfo["hospital"]
        st.session_state["man_hospital"] = _hosp_ss

    _rc1, _rc2, _rc3, _rc4 = st.columns(4)

    with _rc1:
        selected_st = st.selectbox(
            "Sample Type *",
            options=_sample_types,
            key="man_st_widget",
            help="Required to enable prediction.",
        )
        st.session_state["man_sample_type"] = selected_st

    with _rc2:
        _organisms = (
            provider.get_organisms_for_manual_mode(selected_st)
            if selected_st
            else []
        )
        _org_opts  = [""] + _organisms
        _placeholder_label = (
            "Select sample type first" if not selected_st else "Select organism"
        )
        selected_org = st.selectbox(
            "Organism *",
            options=_org_opts,
            format_func=lambda x: x if x else _placeholder_label,
            key="man_org_widget",
            help="Required to enable prediction.",
        )
        st.session_state["man_organism"] = selected_org

    with _rc3:
        _ALL_HOSPITALS = "All hospitals"
        _hosp_opts_full = [_ALL_HOSPITALS] + _hosp_opts
        selected_hospital = st.selectbox(
            "Hospital",
            options=_hosp_opts_full,
            key="man_hosp_widget",
            help=(
                "Hospital is a frequency-encoded model feature that captures "
                "site-level resistance patterns. 'All hospitals' uses "
                "population-level averages."
            ),
        )
        st.session_state["man_hospital"] = selected_hospital

    with _rc4:
        _ALL_WARDS = "All wards"
        _ward_opts_full = [_ALL_WARDS] + _ward_opts
        selected_ward = st.selectbox(
            "Ward",
            options=_ward_opts_full,
            key="man_ward_widget",
            help="'All wards' uses population-level resistance averages.",
        ) if _ward_opts else st.text_input(
            "Ward",
            value=_wa_ss,
            key="man_ward_text",
            placeholder="Enter ward name",
        )
        st.session_state["man_ward"] = selected_ward

    # ---- Optional numeric fields ----
    st.markdown("**Optional fields** — leave blank if not known (model handles missing values)")

    _oc1, _oc2, _oc3 = st.columns(3)

    with _oc1:
        days_str = st.text_input(
            "Days Since Last Culture",
            value=st.session_state.get("man_days_culture", ""),
            placeholder="e.g. 45  (blank = unknown)",
            key="man_days_widget",
            help="Integer number of days between today and the patient's most-recent "
                 "prior culture. Leave blank if this is a first presentation.",
        )
        st.session_state["man_days_culture"] = days_str

    with _oc2:
        hosp_str = st.text_input(
            "Prior Hospitalisation Count",
            value=st.session_state.get("man_prior_hosp", ""),
            placeholder="e.g. 2  (blank = unknown)",
            key="man_prior_hosp_widget",
            help="Number of prior admission episodes for this patient. "
                 "Leave blank if unknown.",
        )
        st.session_state["man_prior_hosp"] = hosp_str

    with _oc3:
        # LIS Reference is a tester-only field — disabled: Test Mode
        # lis_ref = st.text_input(
        #     "LIS Reference (M# or Episode)",
        #     value=st.session_state.get("man_lis_ref", ""),
        #     placeholder="e.g. M123456",
        #     key="man_lis_ref_widget",
        #     help="Tester reference only — used to match against actual LIS result. "
        #          "NOT passed to the model.",
        # )
        # st.session_state["man_lis_ref"] = lis_ref
        lis_ref = ""

    # ---- Prior resistance toggles ----
    with st.expander("Prior Resistance History (optional — default: no prior resistance)"):
        st.caption(
            "Set these based on what you can see in the LIS for this patient. "
            "All default to False (no prior resistance)."
        )
        _tc1, _tc2 = st.columns(2)
        with _tc1:
            prior_R_90d = st.toggle(
                "Prior resistance to same antibiotic — last 90 days",
                value=st.session_state.get("man_prior_R_90d", False),
                key="man_prior_R_90d_widget",
                help="Tick if the patient had a resistant result for this same "
                     "antibiotic in the 90 days before this episode.",
            )
            prior_R_1y = st.toggle(
                "Prior resistance to same antibiotic — last 1 year",
                value=st.session_state.get("man_prior_R_1y", False),
                key="man_prior_R_1y_widget",
                help="Tick if the patient had a resistant result for this antibiotic "
                     "within the past 12 months.",
            )
            prior_class_R_1y = st.toggle(
                "Prior resistance to same antibiotic class — last 1 year",
                value=st.session_state.get("man_prior_class_R_1y", False),
                key="man_prior_class_widget",
                help="Tick if the patient had a resistant result for ANY antibiotic "
                     "in the same drug class (e.g. beta-lactam, fluoroquinolone) "
                     "within the past 12 months.",
            )
        with _tc2:
            prior_MDR = st.toggle(
                "Prior multi-drug resistance (MDR) flag — last 1 year",
                value=st.session_state.get("man_prior_MDR", False),
                key="man_prior_MDR_widget",
                help="Tick if the patient previously had an isolate resistant to 3 or "
                     "more antibiotic classes within the past 12 months (MDR organism).",
            )
        # V2: prior_discordant toggle removed — requires live DB with unreleased rows

        st.session_state["man_prior_R_90d"]      = prior_R_90d
        st.session_state["man_prior_R_1y"]        = prior_R_1y
        st.session_state["man_prior_class_R_1y"]  = prior_class_R_1y
        st.session_state["man_prior_MDR"]          = prior_MDR

    # Collect all form values for return
    # (pinfo is already fetched near the top of this function for hospital auto-fill)
    return {
        "patient_id":       st.session_state.get("man_patient_id"),
        "age":              pinfo.get("age"),
        "sex":              pinfo.get("gender"),         # e.g. "Male" / "Female"
        "sample_type":      selected_st,
        "organism":         selected_org,
        "hospital":         selected_hospital,
        "ward":             selected_ward,
        "days_culture":     days_str,
        "prior_hosp":       hosp_str,
        "lis_ref":          lis_ref,
        "prior_R_90d":      prior_R_90d,
        "prior_R_1y":       prior_R_1y,
        "prior_class_R_1y": prior_class_R_1y,
        "prior_MDR":        prior_MDR,
        # V2: "prior_discordant" removed — requires live DB with unreleased rows
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def render_manual_prediction(
    provider: "DataProvider",
) -> tuple:
    """
    Render the Manual Prediction Mode UI.

    Parameters
    ----------
    provider : DataProvider
        The active data provider (MockDataProvider or LiveDataProvider).

    Returns
    -------
    (rec_data, form_values) if a prediction result is stored in session_state,
    otherwise (None, None).  The caller passes these to render_tester_notes().
    """
    _init_session_state()

    # ----------------------------------------------------------------
    # Amber Test Mode banner — disabled
    # ----------------------------------------------------------------
    # st.markdown(
    #     "<div style='"
    #     "background-color: #FFF8E1;"
    #     "border: 1px solid #FFD54F;"
    #     "border-left: 4px solid #F9A825;"
    #     "border-radius: 4px;"
    #     "padding: 8px 12px;"
    #     "margin-bottom: 12px;"
    #     "font-size: 0.88em;"
    #     "color: #795548;"
    #     "'>"
    #     "⚠️ <b>Test mode</b> — for proof of concept only. "
    #     "Use <b>Quick Prediction</b> for clinical guidance."
    #     "</div>",
    #     unsafe_allow_html=True,
    # )

    # ----------------------------------------------------------------
    # Section 1 — Patient lookup — disabled: Test Mode
    # ----------------------------------------------------------------
    # _render_patient_search(provider)
    # _render_patient_demographics()
    # st.divider()

    if st.session_state.get("man_auto_filled"):
        st.caption("ℹ️ Fields auto-filled from selected sample. You may edit them before running.")

    # ----------------------------------------------------------------
    # Section 2 — Episode details form
    # ----------------------------------------------------------------
    form_values = _render_episode_form(provider)

    if (
        form_values.get("hospital") == "All hospitals"
        or form_values.get("ward") == "All wards"
    ):
        st.info(
            "Ward/Hospital set to 'All': resistance rates will use "
            "population-level averages."
        )

    st.divider()

    # ----------------------------------------------------------------
    # Section 3 — Run button
    # ----------------------------------------------------------------
    # Patient is OPTIONAL: age/sex default to NaN when absent (model handles
    # missingness).  Only Sample Type + Organism are required.
    _st_ok       = bool(form_values.get("sample_type"))
    _org_ok      = bool(form_values.get("organism"))
    _can_predict = _st_ok and _org_ok

    if not _can_predict:
        missing = []
        if not _st_ok:
            missing.append("Sample Type")
        if not _org_ok:
            missing.append("Organism")
        st.warning(f"To enable prediction, select: {', '.join(missing)}.")

    if st.button(
        "Run Antibiotic Guidance",
        type="primary",
        disabled=not _can_predict,
        key="man_run_btn",
        use_container_width=True,
    ):
        with st.spinner("Running models and generating explanations…"):
            try:
                feature_row = _build_feature_row(form_values, provider)
                # Pass patient_id + today as episode_date so that, when a real
                # patient is selected, get_ml_prediction_from_features can look
                # up their full resistance history from the DB instead of relying
                # on the manually entered toggles.
                rec_data    = provider.get_ml_prediction_from_features(
                    feature_row=feature_row,
                    sample_type=form_values["sample_type"],
                    organism=form_values["organism"],
                    patient_id=form_values.get("patient_id") or None,
                    episode_date=pd.Timestamp.now().normalize(),
                )
                st.session_state["man_rec_data"]    = rec_data
                st.session_state["man_form_values"] = form_values
                st.session_state["man_auto_filled"] = False
            except Exception as exc:  # noqa: BLE001
                logger.exception("Manual prediction failed")
                st.error(f"Prediction failed: {exc}")
                st.session_state["man_rec_data"]    = None
                st.session_state["man_form_values"] = None

    # ----------------------------------------------------------------
    # Section 4 — Prediction output (persists across reruns)
    # ----------------------------------------------------------------
    rec_data      = st.session_state.get("man_rec_data")
    form_snapshot = st.session_state.get("man_form_values")

    if rec_data is not None:
        st.divider()
        _render_recommendation_output(rec_data)

    return rec_data, form_snapshot
