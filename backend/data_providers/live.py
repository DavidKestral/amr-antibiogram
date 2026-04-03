"""
backend/data_providers/live.py
================================
LiveDataProvider — queries c-treeACE LIS via ODBC.

STATUS: Stub implementation for V2.
        All methods raise NotImplementedError until the ODBC DSN and
        join key between PatientHistoric.csv and SampSeq are confirmed.

Connection requirements
-----------------------
  - c-treeACE ODBC driver installed on the server
  - DSN configured: e.g. "ClinicalLIS"
  - Windows ODBC Data Source Administrator → System DSN
  - Python: pip install pyodbc

Live DB schema (see data_spec/*.sql and CONTEXT.md §4.6):
  admin.vt_ant    — antibiotic reference (code → description)
  admin.vt_org    — organism reference (code → description)
  admin.vt_orgrs  — patient → result link (patientkey, resultkey)
  admin.vt_orgrq  — organism request / isolate (released bit, isfinal)
  admin.vt_orgat  — organism antibiotic test result (sensitivity tinyint, mic)
  admin.vt_audit  — audit trail of result edits
"""

import logging
from typing import Dict, List, Optional

import pandas as pd

from backend.data_providers.base import DataProvider

logger = logging.getLogger(__name__)

# Sensitivity tinyint encoding used by c-treeACE / Microsens
_SENSITIVITY_MAP = {
    1: "S",
    2: "I",
    3: "R",
}


class LiveDataProvider(DataProvider):
    """
    DataProvider backed by the live c-treeACE LIS database via ODBC.

    Parameters
    ----------
    dsn      : ODBC Data Source Name configured on the server
    cfg      : project config dict
    registry : pre-loaded model registry (model_training.load_registry)
    username : optional ODBC username (leave None if DSN uses Windows Auth)
    password : optional ODBC password
    """

    def __init__(
        self,
        dsn: str,
        cfg: Dict,
        registry: Optional[Dict] = None,
        username: Optional[str] = None,
        password: Optional[str] = None,
    ):
        self._dsn      = dsn
        self._cfg      = cfg
        self._registry = registry
        self._conn     = None

        self._connect(username, password)

    # ------------------------------------------------------------------
    # ODBC connection
    # ------------------------------------------------------------------

    def _connect(
        self,
        username: Optional[str] = None,
        password: Optional[str] = None,
    ) -> None:
        """Establish ODBC connection to c-treeACE."""
        try:
            import pyodbc
        except ImportError:
            raise ImportError(
                "pyodbc is required for LiveDataProvider. "
                "Install with: pip install pyodbc"
            )

        conn_str = f"DSN={self._dsn}"
        if username:
            conn_str += f";UID={username};PWD={password}"

        logger.info(f"Connecting to LIS via ODBC DSN='{self._dsn}' ...")
        self._conn = pyodbc.connect(conn_str, autocommit=True)
        logger.info("ODBC connection established.")

    def _query(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        """Execute a parameterised SQL query and return a DataFrame."""
        return pd.read_sql(sql, self._conn, params=params)

    def close(self) -> None:
        """Close the ODBC connection."""
        if self._conn:
            self._conn.close()
            self._conn = None

    # ------------------------------------------------------------------
    # Patient access
    # ------------------------------------------------------------------

    def get_patient_list(self) -> pd.DataFrame:
        """
        Returns all patients who have at least one organism result.

        NOTE: Patient demographics (DOB, sex) are stored in a patient
        table not yet mapped (not in data_spec). Adjust query once
        schema is confirmed.
        """
        raise NotImplementedError(
            "LiveDataProvider.get_patient_list() is not yet implemented. "
            "The patient demographics table schema needs to be confirmed."
        )

    def get_patient_info(self, patient_id: str) -> dict:
        """
        Return demographic display data (first_name, surname, age, gender).
        V2: query the patient demographics table once schema is confirmed.
        """
        raise NotImplementedError(
            "LiveDataProvider.get_patient_info() is not yet implemented. "
            "Requires confirmed patient demographics table and column mapping."
        )

    def get_patient_episodes(self, patient_id: str) -> pd.DataFrame:
        """Backward-compatible stub — delegates to get_episodes()."""
        return self.get_episodes(patient_id, microbiology_only=False)

    def get_episodes(
        self,
        patient_id: str,
        microbiology_only: bool = True,
    ) -> pd.DataFrame:
        """
        Fetch episodes for a patient from vt_orgrs, filtered to those
        with at least one microbiology record when microbiology_only=True.
        """
        raise NotImplementedError(
            "LiveDataProvider.get_episodes() not yet implemented. "
            "Requires mapping of result/episode date table joined to vt_orgrs."
        )

    def get_patient_tests(
        self,
        patient_id: str,
        episode_id: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Query vt_orgat (sensitivity results) joined to vt_orgrq (organism+released)
        and vt_ant (antibiotic name) for a given patient.

        Live notes
        ----------
        - vt_orgrq.released is a separate BIT field (unlike CSV case-encoding)
        - vt_orgat.sensitivity encodes R/S/I as tinyint: 1=S, 2=I, 3=R
        - mic comes from vt_orgat.mic (char field, e.g. '<=0.25')
        """
        raise NotImplementedError(
            "LiveDataProvider.get_patient_tests() requires confirmed join "
            "between vt_orgrs.resultkey and vt_orgrq.organismresultkey, "
            "and the episode date table."
        )

    # ------------------------------------------------------------------
    # ML predictions
    # ------------------------------------------------------------------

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
        Build feature row from live DB history and run ML recommendation.
        """
        raise NotImplementedError(
            "LiveDataProvider.get_ml_prediction() requires get_patient_tests() "
            "to be implemented first."
        )

    def get_ml_prediction_from_features(
        self,
        feature_row: "pd.DataFrame",
        sample_type: str,
        organism: str,
        antibiotic_list: Optional[List[str]] = None,
        patient_id: Optional[str] = None,
        episode_date: Optional[pd.Timestamp] = None,
    ) -> dict:
        """
        Run prediction from a manually constructed (or DB-derived) feature vector.
        V2: delegate to get_ml_prediction() when patient_id is provided.
        """
        raise NotImplementedError(
            "LiveDataProvider.get_ml_prediction_from_features() not yet implemented."
        )

    # ------------------------------------------------------------------
    # Epidemiology
    # ------------------------------------------------------------------

    def get_epidemiology_summary(
        self,
        sample_type: str,
        organism: str,
        hospital: Optional[str] = None,
        lookback_days: int = 365,
        ward: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Aggregate resistance rates from vt_orgat for the given organism
        and sample type over the past lookback_days.
        """
        raise NotImplementedError(
            "LiveDataProvider.get_epidemiology_summary() requires confirmed "
            "collection site column mapping and episode date join."
        )

    # ------------------------------------------------------------------
    # De-escalation
    # ------------------------------------------------------------------

    def get_deescalation_opportunities(
        self,
        susceptibility_threshold: float = 0.90,
    ) -> pd.DataFrame:
        """
        In V2: query current inpatient ward census + pharmacy system for
        current antibiotic prescriptions, then run ML scoring.
        """
        raise NotImplementedError(
            "LiveDataProvider.get_deescalation_opportunities() requires "
            "integration with the hospital pharmacy/prescribing system."
        )

    # ------------------------------------------------------------------
    # Search (Change 1 — Unified Search Bar)
    # ------------------------------------------------------------------

    def search(self, query: str) -> dict:
        """
        Unified search across Patient ID, Episode ID, and Sample ID.
        V2: query vt_orgrs / patient table for matching identifiers.
        """
        raise NotImplementedError(
            "LiveDataProvider.search() not yet implemented. "
            "Requires confirmed patient ID and episode ID column mapping."
        )

    def search_records(self, query: str) -> list:
        """
        Live search returning a list of matching record dicts.
        V2: query across patient_name, samp_seq, episode_id, episode_date.
        """
        raise NotImplementedError(
            "LiveDataProvider.search_records() not yet implemented. "
            "Requires confirmed patient name and identifier column mapping."
        )

    # ------------------------------------------------------------------
    # Pending Samples (Change 3)
    # ------------------------------------------------------------------

    def get_pending_samples(
        self,
        patient_id: Optional[str] = None,
        episode_id: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Return unreleased work orders from vt_orgrq (isfinal=0) that
        were collected within the pending_sample_window_days period.

        V2: join vt_orgrs → vt_orgrq filtering isfinal/released = False,
        grouped by samp_seq, compute status from MALDI/Vitek fields.
        """
        raise NotImplementedError(
            "LiveDataProvider.get_pending_samples() not yet implemented. "
            "Requires mapping of vt_orgrq.isfinal and organism ID date fields."
        )

    # ------------------------------------------------------------------
    # Audit trail helper (V2 discordance detection)
    # ------------------------------------------------------------------

    def get_audit_discordance(
        self,
        patient_id: str,
        lookback_days: int = 365,
    ) -> pd.DataFrame:
        """
        Query vt_audit for result edits that indicate discordance
        (e.g. old released S changed to unreleased r for same isolate+antibiotic).

        Used in V2 to populate prior_discordant_flag_1y from the live DB.

        vt_audit columns used:
          episodekey, resultkey, isolate, description,
          oldvalue, newvalue, name, auditaction
        """
        raise NotImplementedError(
            "Implemented in V2 once vt_audit join keys are confirmed."
        )
