"""
backend/data_providers/base.py
==============================
Abstract DataProvider interface.

Implement MockDataProvider (CSV) and LiveDataProvider (c-treeACE ODBC)
against this interface. The Streamlit dashboard uses only these methods,
so the data source can be swapped without touching UI code.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import pandas as pd


class DataProvider(ABC):
    """
    Abstract interface for all AMR data sources.

    Implementations
    ---------------
    MockDataProvider  — reads from Microsens_all.Csv + lookup CSVs
    LiveDataProvider  — queries c-treeACE LIS via ODBC
    """

    # ------------------------------------------------------------------
    # Patient access
    # ------------------------------------------------------------------

    @abstractmethod
    def get_patient_info(self, patient_id: str) -> dict:
        """
        Return demographic display data for the Patient Information card.

        Returns
        -------
        {
            'first_name' : str | None,
            'surname'    : str | None,
            'age'        : int | None,
            'gender'     : str | None,   # 'Male' / 'Female' / 'Other'
            'dob'        : str | None,   # ISO-8601 date string 'YYYY-MM-DD'
        }
        """

    @abstractmethod
    def get_patient_list(self) -> pd.DataFrame:
        """
        Return a DataFrame of all known patients.

        Columns
        -------
        patient_id : str
        dob        : date
        sex        : str  ("M" / "F")
        """

    @abstractmethod
    def get_patient_episodes(self, patient_id: str) -> pd.DataFrame:
        """
        Return all episodes for a patient, sorted most-recent first.
        Kept for backward compatibility — delegates to get_episodes().

        Columns
        -------
        episode_id   : str
        episode_date : datetime
        hospital     : str
        ward         : str
        sample_type  : str   (Urine / Blood / Respiratory / Stool / Fluid / Wound / Other)
        """

    @abstractmethod
    def get_episodes(
        self,
        patient_id: str,
        microbiology_only: bool = True,
    ) -> pd.DataFrame:
        """
        Return episodes for a patient (Component 2 — "Episodes").

        Parameters
        ----------
        microbiology_only : if True, only return episodes that have at
            least one associated samp_seq (microbiology record).

        Columns
        -------
        episode_id   : str
        episode_date : datetime
        ward         : str
        sample_type  : str
        """

    @abstractmethod
    def get_patient_tests(
        self,
        patient_id: str,
        episode_id: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Return microbiology results for a patient (optionally filtered to one episode).

        Columns
        -------
        episode_date  : datetime
        episode_id    : str
        samp_seq      : str
        sample_type   : str
        site          : str
        organism      : str
        antibiotic    : str
        result        : str   (raw: R / r / S / s / I / i)
        result_clean  : str   (uppercase: R / S / I)
        released      : bool
        label         : int   (1=resistant, 0=susceptible)
        mic           : str   (empty in V1)
        """

    # ------------------------------------------------------------------
    # ML predictions
    # ------------------------------------------------------------------

    @abstractmethod
    def get_ml_prediction(
        self,
        patient_id: str,
        sample_type: str,
        organism: str,
        antibiotic_list: Optional[List[str]] = None,
        episode_date: Optional[pd.Timestamp] = None,
        hospital: Optional[str] = None,
    ) -> dict:
        """
        Run ML prediction + AWaRe recommendation for a patient.

        Returns the full recommendation dict from recommendation.recommend():
        {
            "recommendations":  [...],
            "threshold_relaxed": bool,
            "final_threshold":   float,
            "warning":           str | None,
            "organism":          str,
            "sample_type":       str,
            "disclaimer":        str,
        }
        """

    @abstractmethod
    def get_ml_prediction_from_features(
        self,
        feature_row: "pd.Series",
        sample_type: str,
        organism: str,
        antibiotic_list: Optional[List[str]] = None,
        patient_id: Optional[str] = None,
        episode_date: Optional[pd.Timestamp] = None,
    ) -> dict:
        """
        Run ML prediction using a manually constructed feature vector.

        Used by Manual Prediction Mode — bypasses patient history lookup and uses
        feature values provided directly by the tester.

        Parameters
        ----------
        feature_row    : pd.Series with keys matching the training feature schema:
                         prior_R_90d, prior_R_1y, prior_class_R_1y,
                         prior_MDR_flag_1y, prior_discordant_flag_1y,
                         days_since_last_culture, organism_frequency,
                         age, sex_binary, ward, organism, sample_type
        sample_type    : e.g. 'Urine', 'Blood'
        organism       : full organism name
        antibiotic_list: optional list of antibiotics to score (None = all models)

        Returns the same dict structure as get_ml_prediction().
        """

    def get_distinct_wards(self) -> List[str]:
        """
        Sorted list of distinct ward values seen in the dataset.
        Used to populate the Ward dropdown in Manual Prediction Mode.
        Default implementation returns an empty list; override in concrete providers.
        """
        return []

    def get_distinct_hospitals(self) -> List[str]:
        """
        Sorted list of distinct hospital values seen in the dataset.
        Used to populate the Hospital dropdown in Quick Prediction and Manual Input modes.
        Hospital is a frequency-encoded model feature; providing the correct value
        significantly improves prediction accuracy.
        Default implementation returns an empty list; override in concrete providers.
        """
        return []

    def get_organisms_for_manual_mode(
        self, sample_type: Optional[str] = None
    ) -> List[str]:
        """
        Organisms available in the data for the given sample type.
        Used to populate the Organism dropdown in Manual Prediction Mode.
        Default implementation returns an empty list; override in concrete providers.
        """
        return []

    def get_organism_frequency(self, organism: str) -> int:
        """
        Total released results for the given organism in the dataset.
        Used as the organism_frequency feature in manual prediction mode.
        Default implementation returns 0.
        """
        return 0

    def get_model_sample_types(self) -> List[str]:
        """
        Sorted list of sample types for which at least one trained model exists.
        Used by Quick Prediction to populate the Sample Type dropdown and to
        iterate when 'All' is selected.
        Default implementation returns an empty list; override in concrete providers.
        """
        return []

    # ------------------------------------------------------------------
    # Epidemiology
    # ------------------------------------------------------------------

    @abstractmethod
    def get_epidemiology_summary(
        self,
        sample_type: str,
        organism: str,
        hospital: Optional[str] = None,
        lookback_days: int = 365,
        ward: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Local resistance rates for selected organism + sample type.

        Columns
        -------
        antibiotic            : str
        n_tested              : int
        n_resistant           : int
        pct_resistant         : float  (0–100)
        trend_direction       : str    ("↑" / "↓" / "→")
        mdr_rate              : float
        aware_category        : str
        aware_rank            : int
        """

    # ------------------------------------------------------------------
    # De-escalation (Component 6)
    # ------------------------------------------------------------------

    @abstractmethod
    def get_deescalation_opportunities(
        self,
        susceptibility_threshold: float = 0.90,
    ) -> pd.DataFrame:
        """
        Daily list of inpatients on Watch/Reserve antibiotics where
        an Access alternative is predicted susceptible.

        Columns
        -------
        patient_id, ward, current_antibiotic, current_aware_category,
        suggested_alternative, predicted_susceptibility_pct,
        days_on_current_abx, organism
        """

    # ------------------------------------------------------------------
    # Search (Change 1 — Unified Search Bar)
    # ------------------------------------------------------------------

    @abstractmethod
    def search_records(self, query: str) -> List[dict]:
        """
        Live search across patient_name, sample_id, episode_id, and episode_date.

        Parameters
        ----------
        query : partial string typed by the user (case-insensitive)

        Returns
        -------
        List of up to 10 matching record dicts, each with:
        {
            'patient_id'   : str,
            'patient_name' : str,          # display name (first + surname or ID)
            'sample_id'    : str,          # samp_seq / M-number
            'episode_id'   : str,
            'episode_date' : str,          # formatted "DD/MM/YYYY"
            'sample_type'  : str,
            # prefill fields
            'samp_seq'     : str,
            'age'          : float | None,
            'sex'          : str,
            'ward'         : str,
            'site'         : str,
            'organism'     : str,
        }
        """

    @abstractmethod
    def search(self, query: str) -> dict:
        """
        Unified search across Patient ID, Episode ID, and Sample ID.

        Auto-detection rules
        --------------------
        - Starts with 'M' + 6 digits  → Sample ID search
        - Numeric only                 → Patient ID first, then Episode ID
        - Other                        → Patient name search

        Returns
        -------
        {
            'type'       : 'patient' | 'episode' | 'sample' | None,
            'patient_id' : str  | None,
            'episode_id' : str  | None,
            'samp_seq'   : str  | None,
            'prefill'    : {
                               'sample_id'          : str,
                               'patient_id'         : str,
                               'age'                : float,
                               'sex'                : str,
                               'ward'               : str,
                               'sample_type'        : str,
                               'site'               : str,
                               'organism'           : str,
                               'episode_date'       : datetime,
                           },
            'error'      : str | None,   # set when type is None
        }
        """

    # ------------------------------------------------------------------
    # Pending Samples (Change 3)
    # ------------------------------------------------------------------

    @abstractmethod
    def get_pending_samples(
        self,
        patient_id: Optional[str] = None,
        episode_id: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Samples collected but not yet fully released.

        A record is "pending" when:
          - episode_date is within the last pending_sample_window_days days, AND
          - no released result (R/S/I) exists for any antibiotic for that samp_seq
          - OR: organism known (MALDI done) but AST not yet released

        Parameters
        ----------
        patient_id  : optional filter — if provided, return only this patient's samples
        episode_id  : optional filter — if provided, return only this episode's samples

        Columns
        -------
        samp_seq       : str
        patient_id     : str
        episode_id     : str
        episode_date   : datetime
        sample_type    : str
        site           : str
        organism       : str  ("Pending ID" if MALDI not done)
        ward           : str
        age            : float | None
        sex            : str
        status         : str  ("Awaiting ID" | "Awaiting AST" | "Ready")
        """
