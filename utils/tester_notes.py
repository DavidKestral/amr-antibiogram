"""
utils/tester_notes.py
=====================
Tester Comparison Notes sub-component for Manual Prediction Mode.

Renders a collapsible section below the prediction output that lets the
tester record the actual LIS result and match quality, then append a
row to test_log.csv for later model performance analysis.

Public API
----------
render_tester_notes(rec_data: dict, form_values: dict) -> None
    Renders the "Actual Result (Tester Notes)" expander.
    rec_data     — dict returned by get_ml_prediction_from_features()
    form_values  — dict returned by render_manual_prediction()

test_log.csv columns
--------------------
timestamp, lis_reference, patient_id, age, sex, sample_type, organism,
ward, days_since_last_culture, prior_hosp_count,
prior_abx_R_90d, prior_abx_R_1y, prior_class_R_1y,
prior_MDR_flag, prior_discordant_flag,
predicted_top1, predicted_top1_prob,
predicted_top2, predicted_top2_prob,
predicted_top3, predicted_top3_prob,
actual_result_notes, match_indicator, tester_notes
"""

from __future__ import annotations

import csv
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import streamlit as st

logger = logging.getLogger(__name__)

# Path to the test log CSV (repo root)
_TEST_LOG_PATH = Path(__file__).parent.parent / "test_log.csv"

_CSV_COLUMNS = [
    "timestamp",
    "lis_reference",
    "patient_id",
    "age",
    "sex",
    "sample_type",
    "organism",
    "ward",
    "days_since_last_culture",
    "prior_hosp_count",
    "prior_abx_R_90d",
    "prior_abx_R_1y",
    "prior_class_R_1y",
    "prior_MDR_flag",
    "prior_discordant_flag",
    "predicted_top1",
    "predicted_top1_prob",
    "predicted_top2",
    "predicted_top2_prob",
    "predicted_top3",
    "predicted_top3_prob",
    "actual_result_notes",
    "match_indicator",
    "tester_notes",
]

_MATCH_OPTIONS = [
    "Prediction matched",
    "Partial match",
    "Prediction did not match",
]


def _ensure_log_file() -> None:
    """Create test_log.csv with headers if it does not exist."""
    if not _TEST_LOG_PATH.exists():
        _TEST_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _TEST_LOG_PATH.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=_CSV_COLUMNS)
            writer.writeheader()


def _extract_recs(rec_data: dict) -> tuple:
    """Extract top-3 antibiotic names and probabilities from rec_data."""
    recs = rec_data.get("recommendations", [])
    top = []
    for r in recs[:3]:
        top.append((r.get("antibiotic", ""), r.get("susceptible_probability", "")))
    # Pad to 3
    while len(top) < 3:
        top.append(("", ""))
    return tuple(top)


def _append_log_row(form_values: dict, rec_data: dict, notes_values: dict) -> None:
    """Append one row to test_log.csv."""
    _ensure_log_file()

    (top1, p1), (top2, p2), (top3, p3) = _extract_recs(rec_data)

    row = {
        "timestamp":              datetime.now().isoformat(timespec="seconds"),
        "lis_reference":          form_values.get("lis_ref", ""),
        "patient_id":             form_values.get("patient_id", ""),
        "age":                    form_values.get("age", ""),
        "sex":                    form_values.get("sex", ""),
        "sample_type":            form_values.get("sample_type", ""),
        "organism":               form_values.get("organism", ""),
        "ward":                   form_values.get("ward", ""),
        "days_since_last_culture": form_values.get("days_culture", ""),
        "prior_hosp_count":       form_values.get("prior_hosp", ""),
        "prior_abx_R_90d":        int(bool(form_values.get("prior_R_90d", False))),
        "prior_abx_R_1y":         int(bool(form_values.get("prior_R_1y", False))),
        "prior_class_R_1y":       int(bool(form_values.get("prior_class_R_1y", False))),
        "prior_MDR_flag":         int(bool(form_values.get("prior_MDR", False))),
        "prior_discordant_flag":   int(bool(form_values.get("prior_discordant", False))),
        "predicted_top1":         top1,
        "predicted_top1_prob":    f"{p1:.4f}" if isinstance(p1, float) else p1,
        "predicted_top2":         top2,
        "predicted_top2_prob":    f"{p2:.4f}" if isinstance(p2, float) else p2,
        "predicted_top3":         top3,
        "predicted_top3_prob":    f"{p3:.4f}" if isinstance(p3, float) else p3,
        "actual_result_notes":    notes_values.get("actual_result_notes", ""),
        "match_indicator":        notes_values.get("match_indicator", ""),
        "tester_notes":           notes_values.get("tester_notes", ""),
    }

    with _TEST_LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_COLUMNS)
        writer.writerow(row)

    logger.info(
        "Test record saved: %s | %s | %s | %s",
        row["timestamp"], row["lis_reference"], row["sample_type"], row["organism"],
    )


# ---------------------------------------------------------------------------
# Public render function
# ---------------------------------------------------------------------------

def render_tester_notes(
    rec_data: Optional[dict],
    form_values: Optional[dict],
) -> None:
    """
    Render the "Actual Result (Tester Notes)" collapsible section.

    Parameters
    ----------
    rec_data    : prediction result dict from get_ml_prediction_from_features(),
                  or None if no prediction has been run yet.
    form_values : form input snapshot from render_manual_prediction(),
                  or None if no prediction has been run yet.
    """
    if rec_data is None or form_values is None:
        return   # nothing to annotate yet

    with st.expander("Actual Result (Tester Notes)", expanded=False):
        st.markdown(
            "Record the actual LIS result for comparison against the prediction above. "
            "This data is saved locally to **test_log.csv** for offline model evaluation."
        )
        st.caption(
            f"LIS Reference: **{form_values.get('lis_ref') or '(not set)'}** · "
            f"Patient: **{form_values.get('patient_id', '—')}** · "
            f"Sample Type: **{form_values.get('sample_type', '—')}** · "
            f"Organism: **{form_values.get('organism', '—')}**"
        )

        actual_notes = st.text_area(
            "Paste or type actual LIS result here",
            placeholder=(
                "e.g. Ciprofloxacin R, Amoxicillin/Clavulanate S, Nitrofurantoin S …"
            ),
            key="tn_actual_notes",
            height=100,
        )

        match_indicator = st.radio(
            "Match with prediction",
            options=_MATCH_OPTIONS,
            horizontal=True,
            key="tn_match_radio",
        )

        tester_notes = st.text_area(
            "Notes",
            placeholder="Any additional observations or caveats …",
            key="tn_notes",
            height=80,
        )

        if st.button("Save Test Record", key="tn_save_btn", type="primary"):
            notes_values = {
                "actual_result_notes": actual_notes,
                "match_indicator":     match_indicator,
                "tester_notes":        tester_notes,
            }
            try:
                _append_log_row(form_values, rec_data, notes_values)
                st.toast("Test record saved ✓", icon="✅")
                st.success(
                    f"Saved to **{_TEST_LOG_PATH.name}** — "
                    f"{sum(1 for _ in _TEST_LOG_PATH.open()) - 1} records total."
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("Failed to save test record")
                st.error(f"Failed to save test record: {exc}")
