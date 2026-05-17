"""
Personalised Antibiotic Guidance UI (tab_personal).

Renders a two-layer non-ML recommendation panel:
  Layer 1 — Patient history banner (prior resistance flags)
  Layer 2 — Stratified cohort antibiogram with hierarchical fallback

The form re-uses the existing ``man_*`` session-state keys so that the
existing `_apply_prefill()` / `_reset_on_patient_change()` plumbing in
dashboard.py continues to populate Episode Details automatically when a
pending sample is clicked. No widget keys are renamed.

NO ML, NO SHAP.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import pandas as pd
import streamlit as st

from backend.cohort_recommendation import recommend_personalised
from backend.feature_engineering import _strictly_prior_mask

if TYPE_CHECKING:
    from backend.data_providers.base import DataProvider

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Session-state defaults — uses the same man_* keys as the dormant
# manual_prediction module so _apply_prefill() keeps working unchanged.
# ---------------------------------------------------------------------------
_PG_SS_DEFAULTS: dict = {
    "man_sample_type":   "",
    "man_organism":      "",
    "man_hospital":      "",
    "man_ward":          "",
    "man_pinfo":         {},
    "man_rec_data":      None,
    "man_form_values":   None,
    "man_auto_filled":   False,
}


def _init_session_state() -> None:
    for k, v in _PG_SS_DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_AWARE_COLOURS = {
    "Access":         "#2E7D32",   # green
    "Watch":          "#F9A825",   # amber
    "Reserve":        "#C62828",   # red
    "Not classified": "#9E9E9E",   # grey
}

_STATUS_LABEL = {
    "recommended": ("Recommended", "#2E7D32"),
    "caution":     ("Caution",     "#F9A825"),
    "avoid":       ("Avoid",       "#C62828"),
}

# Internal-field-name → human-readable label used in cohort captions /
# stratification breadcrumbs.  Keep this as the single source of truth for
# display naming; the engine continues to use internal tokens.
_DISPLAY = {
    "organism":    "Organism",
    "sample":      "Sample Type",
    "sample_type": "Sample Type",
    "sex":         "Gender",
    "ward":        "Ward",
    "hospital":    "Hospital",
    "age":         "Age Group",
    "age_band":    "Age Group",
    "age_group":   "Age Group",
}


def _pretty_level_label(level_label: str) -> str:
    """Translate an engine level label (e.g. 'organism+sample+sex') to
    human-readable form (e.g. 'Organism + Sample Type + Gender')."""
    if not level_label:
        return ""
    tokens = [t.strip() for t in level_label.split("+") if t.strip()]
    return " + ".join(_DISPLAY.get(t, t.title()) for t in tokens)


def _aware_badge(category: str) -> str:
    colour = _AWARE_COLOURS.get(category, "#9E9E9E")
    return (
        f"<span style='background-color:{colour}; color:white; padding:2px 8px; "
        f"border-radius:10px; font-size:0.82em; font-weight:600;'>"
        f"{category}</span>"
    )


def _status_pill(status: str) -> str:
    label, colour = _STATUS_LABEL.get(status, ("—", "#9E9E9E"))
    return (
        f"<span style='background-color:{colour}; color:white; padding:2px 8px; "
        f"border-radius:10px; font-size:0.82em; font-weight:600;'>{label}</span>"
    )


def _format_strata(strata: dict) -> str:
    """Build the cohort breadcrumb caption from a strata_used dict."""
    parts = []
    if strata.get("organism"):    parts.append(strata["organism"])
    if strata.get("sample_type"): parts.append(strata["sample_type"])
    if strata.get("sex"):         parts.append("Male" if strata["sex"] == "M" else "Female")
    if strata.get("age_band"):    parts.append(strata["age_band"])
    if strata.get("ward"):        parts.append(f"Ward {strata['ward']}")
    if strata.get("hospital"):    parts.append(f"Hospital {strata['hospital']}")
    return " · ".join(parts)


# ---------------------------------------------------------------------------
# Episode Details form
# ---------------------------------------------------------------------------

def _render_episode_form(provider: "DataProvider") -> dict:
    """Render the simplified Episode Details form and return current values."""
    st.markdown("##### Episode Details")

    _sample_types = provider.get_available_sample_types()
    _ward_opts    = provider.get_distinct_wards()
    _hosp_opts    = provider.get_distinct_hospitals()

    _ALL_HOSPITALS = "All hospitals"
    _ALL_WARDS     = "All wards"

    _rc1, _rc2, _rc3, _rc4 = st.columns(4)

    with _rc1:
        selected_st = st.selectbox(
            "Sample Type *",
            options=_sample_types,
            key="man_st_widget",
            help="Required.",
        )
        st.session_state["man_sample_type"] = selected_st

    with _rc2:
        _organisms = (
            provider.get_organisms_for_manual_mode(selected_st)
            if selected_st
            else []
        )
        _org_opts  = [""] + _organisms
        _placeholder = "Select sample type first" if not selected_st else "Select organism"
        selected_org = st.selectbox(
            "Organism *",
            options=_org_opts,
            format_func=lambda x: x if x else _placeholder,
            key="man_org_widget",
            help="Required.",
        )
        st.session_state["man_organism"] = selected_org

    with _rc3:
        _hosp_opts_full = [_ALL_HOSPITALS] + _hosp_opts
        selected_hospital = st.selectbox(
            "Hospital",
            options=_hosp_opts_full,
            key="man_hosp_widget",
            help="'All hospitals' uses population-level rates.",
        )
        st.session_state["man_hospital"] = selected_hospital

    with _rc4:
        _ward_opts_full = [_ALL_WARDS] + _ward_opts
        selected_ward = st.selectbox(
            "Ward",
            options=_ward_opts_full,
            key="man_ward_widget",
            help="'All wards' uses population-level rates.",
        ) if _ward_opts else st.text_input(
            "Ward",
            value=st.session_state.get("man_ward", ""),
            key="man_ward_text",
            placeholder="Enter ward name",
        )
        st.session_state["man_ward"] = selected_ward

    # ----- Read-only patient demographics (age/sex/hospital from prefill) -----
    pinfo = st.session_state.get("man_pinfo") or {}
    if pinfo:
        _d1, _d2, _d3 = st.columns(3)
        age_disp = pinfo.get("age")
        sex_disp = pinfo.get("gender") or pinfo.get("sex") or ""
        with _d1:
            st.caption("**Age** (from patient record)")
            st.write(int(age_disp) if pd.notna(age_disp) and age_disp not in (None, "") else "—")
        with _d2:
            st.caption("**Sex** (from patient record)")
            st.write(str(sex_disp) if sex_disp else "—")
        with _d3:
            st.caption("**Source**")
            st.write("Pending sample" if st.session_state.get("man_auto_filled") else "Manual")

    return {
        "sample_type": selected_st,
        "organism":    selected_org,
        "hospital":    selected_hospital,
        "ward":        selected_ward,
        "age":         pinfo.get("age") if pinfo else None,
        "sex":         (pinfo.get("gender") or pinfo.get("sex")) if pinfo else None,
        "patient_id":  st.session_state.get("selected_patient_id"),
        "episode_date": st.session_state.get("c4_episode_date"),
    }


# ---------------------------------------------------------------------------
# Output renderers
# ---------------------------------------------------------------------------

def _render_history_panel(rec_data: dict, provider: "DataProvider", patient_id: Optional[str]) -> None:
    st.markdown("##### Patient History")
    summary = rec_data.get("patient_history_summary") or {}
    n_prior = int(summary.get("n_prior_episodes", 0) or 0)

    if not patient_id:
        st.info("ℹ No patient selected — recommendations are based on the cohort only.")
        return

    if n_prior == 0:
        st.info(
            "ℹ No prior episodes recorded for this patient — recommendations are "
            "cohort-based only. No prior-resistance flags to apply."
        )
        return

    abx_R_1y = summary.get("antibiotics_with_prior_R_1y") or []
    abx_R_90d = summary.get("antibiotics_with_prior_R_90d") or []
    abx_class = summary.get("antibiotics_with_prior_class_R_1y") or []
    burden = int(summary.get("prior_resistance_burden_1y", 0) or 0)
    mdr    = int(summary.get("prior_MDR_flag_1y", 0) or 0)

    _h1, _h2, _h3, _h4 = st.columns(4)
    _h1.metric("Prior episodes", n_prior)
    _h2.metric("Distinct R antibiotics (1y)", burden)
    _h3.metric("Prior R in last 90d", len(abx_R_90d))
    _h4.metric("MDR flag (1y)", "Yes" if mdr else "No")

    if abx_R_1y:
        st.error(
            "⚠ Documented prior resistance (≤12 months): "
            + ", ".join(f"**{a}**" for a in abx_R_1y)
        )
    # Extended caution: antibiotics with historical R beyond 12m but within
    # the class-specific caution window (e.g. fluoroquinolones 12–24m).
    abx_caution = summary.get("antibiotics_with_prior_R_caution") or []
    if abx_caution:
        st.warning(
            "⚠ Historical resistance in extended caution window for: "
            + ", ".join(f"**{a}**" for a in abx_caution)
            + ". Review prior results before recommending."
        )
    if abx_class and not abx_R_1y:
        st.warning(
            "⚠ Prior resistance in the same drug class (≤12 months) for: "
            + ", ".join(f"**{a}**" for a in abx_class)
        )

    with st.expander("Show prior microbiology results (released, before this episode)"):
        try:
            current_episode_id = st.session_state.get("selected_episode_id")
            current_episode_date = st.session_state.get("c4_episode_date")
            if not current_episode_id:
                # Fail CLOSED: without a current episode_id we cannot guarantee
                # exclusion of the current episode's own rows.  Showing nothing
                # is preferable to leaking same-episode results into a panel
                # labelled "before this episode".
                st.info(
                    "Select a pending sample to identify the current episode "
                    "before viewing prior microbiology results."
                )
            else:
                tests = provider.get_patient_tests(patient_id)
                if tests.empty:
                    st.caption("No prior released results found.")
                elif "episode_id" not in tests.columns:
                    # Defensive: provider schema should always include episode_id.
                    st.caption("Prior-microbiology display unavailable (schema missing episode_id).")
                else:
                    ref_date = (
                        pd.Timestamp(current_episode_date)
                        if current_episode_date is not None
                        else pd.Timestamp.now().normalize()
                    )
                    mask = _strictly_prior_mask(
                        tests,
                        patient_id=str(patient_id),
                        current_episode_id=str(current_episode_id),
                        current_episode_date=ref_date,
                    )
                    tests = tests[mask]
                    if tests.empty:
                        st.caption("No prior released results found.")
                    else:
                        disp_cols = [
                            c for c in ["episode_date", "samp_seq", "sample_type", "site",
                                        "organism", "antibiotic", "result"]
                            if c in tests.columns
                        ]
                        tests_disp = tests[disp_cols].copy()
                        if "episode_date" in tests_disp.columns:
                            tests_disp["episode_date"] = pd.to_datetime(
                                tests_disp["episode_date"]
                            ).dt.strftime("%d/%m/%Y")
                        st.dataframe(tests_disp, width="stretch", hide_index=True)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to render prior microbiology")
            st.caption(f"Could not load prior results: {exc}")


def _render_recommendations(rec_data: dict) -> None:
    recommendations = rec_data.get("recommendations") or []
    excluded        = rec_data.get("prior_resistant_excluded") or []
    insufficient    = rec_data.get("insufficient_data") or []
    thresholds      = rec_data.get("thresholds") or {}

    lookback_months = int(thresholds.get("lookback_months", 0) or 0)
    lookback_phrase = (
        f"last {lookback_months} months from today"
        if lookback_months > 0
        else "all available data"
    )

    st.markdown("##### Cohort-Based Recommendations")
    st.caption(
        f"Stratified by **{_pretty_level_label(rec_data.get('stratification_used',''))}** "
        f"(cohort N at strict level = {rec_data.get('cohort_total_n', 0)}, {lookback_phrase}). "
        f"Recommended ≥ {thresholds.get('recommend_pct', 80):.0f}% S, "
        f"Caution {thresholds.get('caution_pct', 50):.0f}–{thresholds.get('recommend_pct', 80):.0f}% S, "
        f"Avoid < {thresholds.get('caution_pct', 50):.0f}% S. "
        f"Hierarchical fallback below N={thresholds.get('min_cell_n', 30)}."
    )

    if not recommendations:
        st.info("No antibiotics passed the cohort-data requirements for this combination.")
    else:
        for r in recommendations:
            _c1, _c2 = st.columns([3, 1])
            with _c1:
                st.markdown(
                    f"**{r['antibiotic']}** &nbsp; {_aware_badge(r['aware_category'])} "
                    f"&nbsp; {_status_pill(r['status'])}",
                    unsafe_allow_html=True,
                )
                pct = float(r["pct_susceptible"]) / 100.0
                pct = max(0.0, min(1.0, pct))
                st.progress(
                    pct,
                    text=(
                        f"{r['pct_susceptible']:.1f}% S "
                        f"(Susceptible (n)={r['n_susceptible']}, "
                        f"Resistant (n)={r['n_resistant']}, "
                        f"Total (N)={r['n_tested']})"
                    ),
                )
                caption_parts = [
                    f"Cohort: {_format_strata(r['strata_used'])} "
                    f"({lookback_phrase}, N={r['n_tested']})"
                ]
                if r.get("broadened_from_strict"):
                    caption_parts.append(
                        f"⚠ Stratification broadened "
                        f"({_pretty_level_label(r['strata_used'].get('level_label',''))}) "
                        f"due to N<{thresholds.get('min_cell_n', 30)} at the strict level. "
                        f"Cohort: {lookback_phrase}."
                    )
                if r.get("prior_R_tier") == "caution":
                    caption_parts.append(
                        f"⚠ **Historical R recorded {r.get('prior_R_days', '?')}d ago** — "
                        f"within extended caution window. Review prior results."
                    )
                if r.get("prior_class_R_1y"):
                    caption_parts.append(
                        "⚠ Patient has prior resistance to **another drug in the same class** (≤12 months)."
                    )
                st.caption("  \n".join(caption_parts))
            with _c2:
                st.write("")  # vertical alignment

    if excluded:
        st.divider()
        st.markdown("##### Excluded due to prior documented resistance")
        st.caption(
            "These antibiotics have documented R for this patient within the "
            "hard-exclusion window and are excluded from ranked recommendations "
            "regardless of cohort %S."
        )
        for r in excluded:
            very_recent = r.get("very_recent", False)
            days = r.get("days_since_R")
            if very_recent and days is not None:
                window_label = f"⛔ Very recent R — {days}d ago"
            elif days is not None:
                window_label = f"Prior R — {days}d ago"
            else:
                window_label = "Prior R (≤12m)"  # fallback
            st.error(
                f"❌ **{r['antibiotic']}** &nbsp; {_aware_badge(r['aware_category'])} "
                f"&nbsp; — {window_label}. Cohort %S would have been "
                f"{r['pct_susceptible']:.1f}% (N={r['n_tested']}).",
                icon=None,
            )

    # Antibiotics that failed to reach min_cell_n at any organism-preserving
    # level are silently omitted (matches General Guidance grid behaviour).
    # The `insufficient_data` list in rec_data remains for telemetry consumers.

    st.caption(
        "_Output is computed directly from raw released laboratory results. "
        "No ML, no calibration. For professional use only — not a substitute "
        "for clinical judgment._"
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def render_personalised_guidance(provider: "DataProvider") -> None:
    """
    Render the Personalised Antibiotic Guidance panel for tab_personal.

    Uses the same man_* session keys as the legacy ML form so the existing
    `_apply_prefill()` / `_reset_on_patient_change()` plumbing in dashboard.py
    keeps working unchanged.
    """
    _init_session_state()

    if st.session_state.get("man_auto_filled"):
        st.caption(
            "ℹ️ Fields auto-filled from selected sample. "
            "You may edit them before running."
        )

    form_values = _render_episode_form(provider)

    if (
        form_values.get("hospital") == "All hospitals"
        or form_values.get("ward") == "All wards"
    ):
        st.info(
            "Ward/Hospital set to 'All': cohort %S will use the broader "
            "population (no ward/hospital filter)."
        )

    st.divider()

    _st_ok  = bool(form_values.get("sample_type"))
    _org_ok = bool(form_values.get("organism"))
    _can_run = _st_ok and _org_ok

    if not _can_run:
        missing = []
        if not _st_ok:  missing.append("Sample Type")
        if not _org_ok: missing.append("Organism")
        st.warning(f"To run guidance, select: {', '.join(missing)}.")

    if st.button(
        "Run Personalised Guidance",
        type="primary",
        disabled=not _can_run,
        key="man_run_btn",
    ):
        with st.spinner("Computing cohort statistics and patient-history flags…"):
            try:
                # Normalise ward/hospital casing before cohort filter.
                # Pass None (not empty string) when value is blank, 'All wards',
                # or 'All hospitals' — matches recommend_personalised() convention.
                # See CHANGE_REQUEST_ward_casing_general_guidance.md Task 3.
                hospital = (form_values.get("hospital") or "").strip().upper() or None
                ward     = (form_values.get("ward")     or "").strip().upper() or None
                if hospital == "ALL HOSPITALS": hospital = None
                if ward     == "ALL WARDS":     ward     = None

                # episode_date: prefer pending sample collection date,
                # fall back to today
                ep_raw = form_values.get("episode_date")
                episode_date = pd.Timestamp(ep_raw) if ep_raw is not None else pd.Timestamp.now().normalize()

                # current_episode_id: source from session state set by the
                # pending-sample click handler (dashboard.py).  Required by the
                # engine's strictly-prior boundary so same-day siblings are
                # counted as prior history and the current episode is excluded.
                current_episode_id = st.session_state.get("selected_episode_id")

                rec_data = recommend_personalised(
                    df_long=provider._df_long,
                    cfg=provider._cfg,
                    organism=form_values["organism"],
                    sample_type=form_values["sample_type"],
                    hospital=hospital,
                    ward=ward,
                    patient_id=form_values.get("patient_id"),
                    episode_date=episode_date,
                    age=form_values.get("age"),
                    sex=form_values.get("sex"),
                    current_episode_id=current_episode_id,
                )
                st.session_state["man_rec_data"]    = rec_data
                st.session_state["man_form_values"] = form_values
                st.session_state["man_auto_filled"] = False
            except Exception as exc:  # noqa: BLE001
                logger.exception("Personalised guidance failed")
                st.error(f"Guidance failed: {exc}")
                st.session_state["man_rec_data"]    = None
                st.session_state["man_form_values"] = None

    rec_data = st.session_state.get("man_rec_data")
    if rec_data is None:
        return

    if rec_data.get("warning"):
        st.warning(rec_data["warning"])

    st.divider()
    _render_history_panel(rec_data, provider, form_values.get("patient_id"))

    st.divider()
    _render_recommendations(rec_data)
