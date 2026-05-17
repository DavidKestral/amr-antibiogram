"""
backend/data_providers/mock.py
===============================
MockDataProvider — reads from Microsens_all.Csv and lookup CSVs.

Used during MVP development before the live c-treeACE ODBC connection
is available. Identical interface to LiveDataProvider.

Usage
-----
    provider = MockDataProvider(cfg)
    patients = provider.get_patient_list()
    episodes = provider.get_patient_episodes("2671251")
    tests    = provider.get_patient_tests("2671251", episode_id="22P122356")
    pred     = provider.get_ml_prediction("2671251", "Urine", "Escherichia coli")
    epi      = provider.get_epidemiology_summary("Urine", "Escherichia coli")
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from backend.data_providers.base import DataProvider
from backend.data_pipeline import load_and_prepare
from backend.feature_engineering import compute_patient_features_for_prediction
from backend.model_training import load_registry
from backend.recommendation import recommend, epidemiology_summary, deescalation_opportunities
from backend.logging_utils import normalise_hospital_id

logger = logging.getLogger(__name__)


class MockDataProvider(DataProvider):
    """
    DataProvider backed by the Microsens CSV + local lookup files.

    Parameters
    ----------
    cfg      : project config dict (from data_pipeline.load_config)
    registry : pre-loaded model registry dict (from model_training.load_registry).
               Pass None to disable ML predictions (epidemiology + history still work).
    """

    def __init__(self, cfg: Dict, registry: Optional[Dict] = None):
        self._cfg = cfg
        self._registry = registry

        logger.info("MockDataProvider: loading and preparing data ...")
        self._df_long = load_and_prepare(cfg)

        # Normalise ward/hospital casing at the data source so every downstream
        # consumer (General Guidance, Personalised Guidance, Antibiogram Explorer,
        # Stewardship KPIs) sees a single canonical casing per physical location.
        # Hospital is already normalised once inside data_pipeline._derive_columns
        # but is repeated here defensively and to document the contract — both
        # operations are idempotent.
        # See CHANGE_REQUEST_general_guidance_released_and_casing.md Task 2.
        self._df_long["ward"]     = self._df_long["ward"].str.strip().str.upper()
        self._df_long["hospital"] = self._df_long["hospital"].str.strip().str.upper()

        # AWaRe mapping (for recommendation engine)
        self._aware_df = pd.read_csv(cfg["data"]["aware_mapping"])

        # Patient info (unique per patient_id)
        self._patients = (
            self._df_long[["patient_id", "dob", "sex"]]
            .drop_duplicates(subset=["patient_id"])
            .reset_index(drop=True)
        )

        logger.info(
            f"MockDataProvider ready: {len(self._patients)} patients, "
            f"{self._df_long['samp_seq'].nunique()} samp_seqs"
        )

        # ------------------------------------------------------------------
        # Simulate pending samples (Change 3)
        # Take the most-recent 10% of samp_seq records and flag as pending.
        # ------------------------------------------------------------------
        self._pending_df = self._build_pending_samples(cfg)

    # ------------------------------------------------------------------
    # Patient access
    # ------------------------------------------------------------------

    def get_patient_list(self) -> pd.DataFrame:
        return self._patients.copy()

    def get_patient_info(self, patient_id: str) -> dict:
        """
        Return demographic display data for the Patient Information card.
        first_name / surname are not available in the mock CSV data, so
        they are returned as None (rendered as '—' in the UI).
        Age is derived from the most-recent age value in the long dataset.
        Gender is expanded from the sex code (M→Male, F→Female).
        """
        pt = self._df_long[self._df_long["patient_id"] == str(patient_id)]
        if pt.empty:
            return {"first_name": None, "surname": None, "age": None, "gender": None, "dob": None}

        # Use most-recent row for age
        latest = pt.sort_values("episode_date", ascending=False).iloc[0]
        raw_age = latest.get("age")
        age = int(round(float(raw_age))) if pd.notna(raw_age) else None

        sex_code = str(latest.get("sex", "")).strip().upper()
        gender_map = {"M": "Male", "F": "Female"}
        gender = gender_map.get(sex_code, "Other" if sex_code else None)

        # DOB: derive from age and most-recent episode date as best-effort
        dob = None
        if "dob" in latest and pd.notna(latest["dob"]):
            try:
                dob = pd.Timestamp(latest["dob"]).strftime("%Y-%m-%d")
            except Exception:
                dob = None
        elif age is not None:
            try:
                approx_year = latest["episode_date"].year - age
                dob = f"{approx_year}-01-01 (approx)"
            except Exception:
                dob = None

        # Hospital: most-recent episode's hospital value
        hospital_val = str(latest.get("hospital", "") or "").strip() or None

        return {
            "first_name": None,   # not available in mock CSV
            "surname":    None,   # not available in mock CSV
            "age":        age,
            "gender":     gender,
            "dob":        dob,
            "hospital":   hospital_val,
        }

    def get_patient_episodes(self, patient_id: str) -> pd.DataFrame:
        """Backward-compatible — delegates to get_episodes()."""
        return self.get_episodes(patient_id, microbiology_only=False)

    def get_episodes(
        self,
        patient_id: str,
        microbiology_only: bool = True,
    ) -> pd.DataFrame:
        """
        All episodes for a patient, optionally filtered to those with
        at least one microbiology (samp_seq) record.
        """
        pt = self._df_long[self._df_long["patient_id"] == str(patient_id)]
        if pt.empty:
            return pd.DataFrame()

        if microbiology_only:
            # Keep only episodes that have at least one non-null samp_seq
            has_micro = (
                pt[pt["samp_seq"].notna()]["episode_id"]
                .unique()
                .tolist()
            )
            pt = pt[pt["episode_id"].isin(has_micro)]

        cols_available = [
            c for c in ["episode_id", "episode_date", "hospital", "ward", "sample_type"]
            if c in pt.columns
        ]
        episodes = (
            pt[cols_available]
            .drop_duplicates(subset=["episode_id"])
            .sort_values("episode_date", ascending=False)
            .reset_index(drop=True)
        )
        return episodes

    def get_patient_tests(
        self,
        patient_id: str,
        episode_id: Optional[str] = None,
    ) -> pd.DataFrame:
        pt = self._df_long[self._df_long["patient_id"] == str(patient_id)].copy()
        if episode_id is not None:
            pt = pt[pt["episode_id"] == str(episode_id)]
        if pt.empty:
            return pd.DataFrame()

        cols = [
            # patient_id is included so _strictly_prior_mask can run on this
            # frame without losing its patient-identity guarantee.  Display
            # call sites filter columns explicitly so this is not user-visible.
            "patient_id",
            "episode_date", "episode_id", "samp_seq",
            "sample_type", "site", "organism",
            "antibiotic", "result",
            "released", "label",
        ]
        tests = pt[[c for c in cols if c in pt.columns]].copy()
        tests["mic"] = ""   # placeholder — V1 has no MIC data
        tests = tests.sort_values("episode_date", ascending=False)
        return tests.reset_index(drop=True)

    # ------------------------------------------------------------------
    # ML predictions
    # ------------------------------------------------------------------

    def get_ml_prediction(self, patient_id: str, sample_type: str, organism: str,
                          antibiotic_list: Optional[List[str]] = None,
                          episode_date: Optional[pd.Timestamp] = None,
                          hospital: Optional[str] = None,
                          ward: Optional[str] = None) -> dict:
        if self._registry is None:
            return {
                "recommendations": [],
                "warning": "No models loaded. Run train_models.py first.",
                "disclaimer": (
                    "For professional use only. This tool does not replace clinical "
                    "judgment. Results are predictive only and must be reviewed by a "
                    "qualified clinician."
                ),
            }

        # Use the provided episode_date (e.g. pending sample collection date) or
        # fall back to today so that ALL historical results are eligible as prior data.
        if episode_date is None:
            ref_date = pd.Timestamp.now().normalize()
        else:
            ref_date = pd.Timestamp(episode_date).normalize()

        pt_data = self._df_long[self._df_long["patient_id"] == str(patient_id)]
        if pt_data.empty:
            return {"recommendations": [], "warning": f"Patient {patient_id} not found."}

        # Use the most-recent row for demographics (age/sex are patient-level)
        latest_demo = pt_data.sort_values("episode_date").iloc[-1]
        age      = float(latest_demo["age"]) if pd.notna(latest_demo.get("age")) else float("nan")
        sex_val  = latest_demo.get("sex", "")
        # Ward: prefer the caller-supplied value (from the UI form, which reflects
        # the pending sample's ward) so Auto mode and Manual mode agree.
        # Fall back to the patient's most-recent episode ward only if not provided.
        _db_ward = latest_demo.get("ward", "Unknown") if "ward" in latest_demo.index else "Unknown"
        ward_val = (
            str(ward).strip()
            if ward and str(ward).strip() not in ("", "Unknown", "UNKNOWN")
            else _db_ward
        )
        # Hospital: prefer the caller-supplied value (from pending sample click),
        # fall back to the patient's most-recent episode hospital.
        # normalise_hospital_id() ensures consistent uppercase (SVH / Svh / svh → SVH).
        _caller_hosp = normalise_hospital_id(hospital)
        _db_hosp     = normalise_hospital_id(str(latest_demo.get("hospital", "") or ""))
        hosp_val     = _caller_hosp or _db_hosp or "UNKNOWN"

        # For each candidate antibiotic, compute feature row
        feature_rows = {}
        candidate_abx = [
            b["antibiotic"] for b in self._registry.values()
            if b["sample_type"].strip().lower() == sample_type.strip().lower()
            and (antibiotic_list is None or b["antibiotic"] in antibiotic_list)
        ]

        for abx in set(candidate_abx):
            abx_lower = abx.strip().lower()
            feat = compute_patient_features_for_prediction(
                patient_id=patient_id,
                episode_date=ref_date,           # ← use ref_date, not latest_date
                sample_type=sample_type,
                organism=organism,
                antibiotic_lower=abx_lower,
                df_long=self._df_long,
                cfg=self._cfg,
                hospital=hosp_val,
            )
            feat["age"]        = age
            feat["sex_binary"] = 1.0 if str(sex_val).upper() == "M" else 0.0
            feat["ward"]       = ward_val
            feat["hospital"]   = hosp_val
            feat["organism"]   = organism
            feature_rows[abx] = feat

        if not feature_rows:
            return {"recommendations": [], "warning": "No feature rows built."}

        # Compute released result counts per antibiotic for this organism+sample_type
        # so that recommend() can exclude antibiotics with insufficient training data.
        # Filtered by sample_type so counts match what the Epidemiology/Antibiogram
        # tabs show (e.g. Flucloxacillin tested in Blood but not Urine → excluded for Urine).
        org_mask = (
            self._df_long["released"] &
            (self._df_long["organism"].str.lower() == organism.strip().lower()) &
            (self._df_long["sample_type"].str.lower() == sample_type.strip().lower())
        )
        _counts = self._df_long[org_mask].groupby("antibiotic")["result_clean"].count()
        organism_abx_counts = {k.strip().lower(): int(v) for k, v in _counts.items()}

        # Local resistance rates for the recommendation warning panel.
        local_resistance_rates = self._compute_local_resistance_rates(
            organism=organism,
            sample_type=sample_type,
            hospital=hosp_val,
        )

        # Pass every antibiotic's individual feature row so that recommend()
        # scores each antibiotic with its own prior_R_90d / prior_R_1y values.
        representative_row = next(iter(feature_rows.values()))

        return recommend(
            feature_row=representative_row,
            sample_type=sample_type,
            organism=organism,
            registry=self._registry,
            aware_df=self._aware_df,
            cfg=self._cfg,
            antibiotic_list=antibiotic_list,
            feature_row_map=feature_rows,
            organism_abx_counts=organism_abx_counts,
            local_resistance_rates=local_resistance_rates,
        )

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
        Run prediction from a feature vector (Manual Mode).

        When *patient_id* is provided and the patient exists in the dataset,
        prior-resistance features are computed from the DB using *episode_date*
        (defaults to today) so that actual resistance history is captured —
        exactly as Auto mode does.  The manually supplied age / sex_binary /
        ward from *feature_row* overlay the computed values.

        When *patient_id* is absent (anonymous manual entry), feature values
        come entirely from *feature_row* (the manual toggle/form values).
        """
        if self._registry is None:
            return {
                "recommendations": [],
                "warning": "No models loaded. Run train_models.py first.",
                "disclaimer": (
                    "For professional use only. This tool does not replace clinical "
                    "judgment. Results are predictive only and must be reviewed by a "
                    "qualified clinician."
                ),
            }

        # If a real patient was selected, compute per-antibiotic features from DB
        # history up to episode_date (today when called from Manual Mode).
        if patient_id and self._df_long is not None:
            ref_date = (
                pd.Timestamp(episode_date).normalize()
                if episode_date is not None
                else pd.Timestamp.now().normalize()
            )
            pt_data = self._df_long[self._df_long["patient_id"] == str(patient_id)]
            if not pt_data.empty:
                # Build per-antibiotic feature rows, same as get_ml_prediction, but
                # overlay demographics supplied by the manual form (age/sex/ward).
                candidate_abx = [
                    b["antibiotic"] for b in self._registry.values()
                    if b["sample_type"].strip().lower() == sample_type.strip().lower()
                    and (antibiotic_list is None or b["antibiotic"] in antibiotic_list)
                ]
                feature_rows = {}
                for abx in set(candidate_abx):
                    abx_lower = abx.strip().lower()
                    try:
                        feat = compute_patient_features_for_prediction(
                            patient_id=str(patient_id),
                            episode_date=ref_date,
                            sample_type=sample_type,
                            organism=organism,
                            antibiotic_lower=abx_lower,
                            df_long=self._df_long,
                            cfg=self._cfg,
                            hospital=normalise_hospital_id(
                                str(feature_row.get("hospital") or "")
                            ) or "UNKNOWN",
                        )
                    except Exception as exc:
                        logger.warning(f"History lookup failed for {abx}: {exc}")
                        feat = feature_row.copy()

                    # Overlay manually entered demographics
                    feat["age"]        = feature_row.get("age", float("nan"))
                    feat["sex_binary"] = feature_row.get("sex_binary", float("nan"))
                    feat["ward"]       = feature_row.get("ward")
                    feat["hospital"]   = normalise_hospital_id(
                        str(feature_row.get("hospital") or "")
                    ) or "UNKNOWN"
                    feat["organism"]   = organism
                    feat["sample_type"] = sample_type
                    feature_rows[abx] = feat

                if feature_rows:
                    org_mask = (
                        self._df_long["released"] &
                        (self._df_long["organism"].str.lower() == organism.strip().lower()) &
                        (self._df_long["sample_type"].str.lower() == sample_type.strip().lower())
                    )
                    _counts = self._df_long[org_mask].groupby("antibiotic")["result_clean"].count()
                    organism_abx_counts = {k.strip().lower(): int(v) for k, v in _counts.items()}

                    _hosp_for_rates = normalise_hospital_id(
                        str(feature_row.get("hospital") or "")
                    ) or None
                    local_resistance_rates = self._compute_local_resistance_rates(
                        organism=organism,
                        sample_type=sample_type,
                        hospital=_hosp_for_rates,
                    )

                    representative_row = next(iter(feature_rows.values()))
                    return recommend(
                        feature_row=representative_row,
                        sample_type=sample_type,
                        organism=organism,
                        registry=self._registry,
                        aware_df=self._aware_df,
                        cfg=self._cfg,
                        antibiotic_list=antibiotic_list,
                        feature_row_map=feature_rows,
                        organism_abx_counts=organism_abx_counts,
                        local_resistance_rates=local_resistance_rates,
                    )

        # No patient selected (or not found) — use the manually constructed feature_row.
        # Still apply the organism guardrail filtered by sample_type, so the antibiotic
        # list matches what the Epidemiology/Antibiogram tabs show for the same combination
        # (e.g. Flucloxacillin tested in Blood but not Urine → excluded for Urine).
        org_mask = (
            self._df_long["released"] &
            (self._df_long["organism"].str.lower() == organism.strip().lower()) &
            (self._df_long["sample_type"].str.lower() == sample_type.strip().lower())
        )
        _counts = self._df_long[org_mask].groupby("antibiotic")["result_clean"].count()
        organism_abx_counts = {k.strip().lower(): int(v) for k, v in _counts.items()}

        _hosp_anon = normalise_hospital_id(
            str(feature_row.get("hospital") or "")
        ) or None
        local_resistance_rates = self._compute_local_resistance_rates(
            organism=organism,
            sample_type=sample_type,
            hospital=_hosp_anon,
        )

        return recommend(
            feature_row=feature_row,
            sample_type=sample_type,
            organism=organism,
            registry=self._registry,
            aware_df=self._aware_df,
            cfg=self._cfg,
            antibiotic_list=antibiotic_list,
            organism_abx_counts=organism_abx_counts,
            local_resistance_rates=local_resistance_rates,
        )

    # ------------------------------------------------------------------
    # Local resistance rates helper (used by both prediction paths)
    # ------------------------------------------------------------------

    def _compute_local_resistance_rates(
        self,
        organism: str,
        sample_type: str,
        hospital: Optional[str] = None,
        lookback_days: int = 365,
    ) -> Dict[str, float]:
        """
        Per-antibiotic local resistance rates (0–100 %) for the given
        organism + sample_type, optionally filtered to a specific hospital,
        over the past *lookback_days* days.  Keys are lowercase antibiotic names.

        Used to surface a high-resistance warning in the recommendation panel
        when local data contradicts the ML prediction (e.g. STAU + Penicillin).
        """
        max_date = self._df_long["episode_date"].max()
        cutoff   = max_date - pd.Timedelta(days=lookback_days)

        mask = (
            self._df_long["released"] &
            (self._df_long["episode_date"] >= cutoff) &
            (self._df_long["organism"].str.lower() == organism.strip().lower()) &
            (self._df_long["sample_type"].str.lower() == sample_type.strip().lower())
        )
        if hospital:
            mask &= (self._df_long["hospital"].str.strip() == hospital.strip())

        subset = self._df_long[mask]
        if subset.empty:
            return {}

        agg = (
            subset.groupby("antibiotic")["result_clean"]
            .agg(
                n_tested="count",
                n_resistant=lambda x: (x == "R").sum(),
            )
        )
        agg["rate_pct"] = (agg["n_resistant"] / agg["n_tested"] * 100).round(1)
        return {k.strip().lower(): float(v) for k, v in agg["rate_pct"].items()}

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
        return epidemiology_summary(
            df_long=self._df_long,
            sample_type=sample_type,
            organism=organism,
            hospital=hospital,
            aware_df=self._aware_df,
            lookback_days=lookback_days,
            ward=ward,
        )

    # ------------------------------------------------------------------
    # De-escalation
    # ------------------------------------------------------------------

    def get_deescalation_opportunities(
        self,
        susceptibility_threshold: float = 0.90,
    ) -> pd.DataFrame:
        """
        In V1 Mock: synthesise a representative current-inpatient list
        from the most recent episode per patient.
        Real implementation should read from a live ward census / pharmacy system.
        """
        if self._registry is None:
            return pd.DataFrame()

        # Use most recent release per patient as proxy for "current inpatient"
        latest = (
            self._df_long[self._df_long["released"]]
            .sort_values("episode_date", ascending=False)
            .drop_duplicates(subset=["patient_id"])
            [["patient_id", "ward", "antibiotic", "sample_type", "organism", "episode_date"]]
            .rename(columns={
                "antibiotic":  "current_antibiotic",
                "episode_date": "admit_date",
            })
        )
        latest["days_on_abx"] = (
            self._df_long["episode_date"].max() - latest["admit_date"]
        ).dt.days

        # Compute features for all patients in latest
        feature_df = self._df_long[self._df_long["released"]].copy()

        return deescalation_opportunities(
            current_inpatients=latest,
            feature_df=feature_df,
            registry=self._registry,
            aware_df=self._aware_df,
            cfg=self._cfg,
            susceptibility_threshold=susceptibility_threshold,
        )

    # ------------------------------------------------------------------
    # Search — Change 1: Live search_records
    # ------------------------------------------------------------------

    def search_records(self, query: str) -> list:
        """
        Case-insensitive partial search across samp_seq, patient_id,
        episode_id, and episode_date string.

        Returns up to 10 matching records, deduplicated by samp_seq.
        Samp_seq prefix-match is preferred when the query looks like
        an M-number.
        """
        q = query.strip().lower()
        if not q:
            return []

        df = self._df_long.copy()

        # Vectorised match masks
        def _col_contains(col: str) -> "pd.Series":
            if col not in df.columns:
                return pd.Series(False, index=df.index)
            return df[col].astype(str).str.lower().str.contains(q, regex=False, na=False)

        is_m_prefix = q.startswith("m") and q[1:].isdigit()

        if is_m_prefix:
            # Prefix-match on samp_seq first
            mask = df["samp_seq"].astype(str).str.lower().str.startswith(q, na=False)
            if not mask.any():
                mask = _col_contains("samp_seq")
        else:
            mask = (
                _col_contains("patient_id")
                | _col_contains("samp_seq")
                | _col_contains("episode_id")
                | df["episode_date"].astype(str).str.contains(q, regex=False, na=False)
            )

        matched = df[mask].copy()
        if matched.empty:
            return []

        # Deduplicate: one result per samp_seq (pick most-recent row)
        matched = (
            matched.sort_values("episode_date", ascending=False)
            .drop_duplicates(subset=["samp_seq"])
            .head(10)
        )

        results = []
        for _, row in matched.iterrows():
            pid = str(row.get("patient_id", ""))
            ep_date_raw = row.get("episode_date")
            ep_date_str = (
                pd.Timestamp(ep_date_raw).strftime("%d/%m/%Y")
                if pd.notna(ep_date_raw)
                else ""
            )
            organism = str(row.get("organism", "") or "")

            results.append({
                "patient_id":   pid,
                "patient_name": f"Patient {pid}",   # no name field in mock CSV
                "sample_id":    str(row.get("samp_seq", "") or ""),
                "samp_seq":     str(row.get("samp_seq", "") or ""),
                "episode_id":   str(row.get("episode_id", "") or ""),
                "episode_date": ep_date_str,
                "sample_type":  str(row.get("sample_type", "") or ""),
                "age":          row.get("age"),
                "sex":          str(row.get("sex", "") or ""),
                "ward":         str(row.get("ward", "") or ""),
                "hospital":     str(row.get("hospital", "") or ""),
                "site":         str(row.get("site", "") or ""),
                "organism":     organism,
            })

        return results

    # ------------------------------------------------------------------
    # Search — Change 1: Unified Search Bar
    # ------------------------------------------------------------------

    def search(self, query: str) -> dict:
        """
        Auto-detect query type and return a result dict for the dashboard.

        Priority
        --------
        1. Sample ID  — M followed by exactly 6 digits
        2. Episode ID — numeric or starts with EP-
        3. Patient ID — numeric
        4. Patient name — fallback (name search not fully implemented in mock)
        """
        import re
        q = query.strip()

        _empty = dict(
            type=None, patient_id=None, episode_id=None,
            samp_seq=None, prefill={}, error=None,
        )

        if not q:
            return {**_empty, "error": "Empty search query."}

        # ---- 1. Sample ID: M + 6 digits --------------------------------
        if re.match(r'^[Mm]\d{6}$', q):
            return self._search_by_sample(q.upper())

        # ---- 2. Episode ID: starts with EP- ----------------------------
        if q.upper().startswith("EP-"):
            return self._search_by_episode(q)

        # ---- 3. Numeric → try patient first, then episode --------------
        if re.match(r'^\d+$', q):
            result = self._search_by_patient(q)
            if result["type"] is not None:
                return result
            return self._search_by_episode(q)

        # ---- 4. Name search (best-effort in mock) ----------------------
        return {**_empty, "error": f'No match found for "{q}". Try Patient ID, Episode ID, or Sample ID (e.g. M123456).'}

    def _search_by_sample(self, samp_seq: str) -> dict:
        """Look up a samp_seq and build a full prefill dict."""
        _empty = dict(
            type=None, patient_id=None, episode_id=None,
            samp_seq=None, prefill={}, error=None,
        )

        # Check pending samples first, then full df
        match = pd.DataFrame()
        if not self._pending_df.empty:
            match = self._pending_df[self._pending_df["samp_seq"] == samp_seq]

        if match.empty:
            rows = self._df_long[self._df_long["samp_seq"] == samp_seq]
            if rows.empty:
                return {**_empty, "error": f"Sample ID '{samp_seq}' not found."}
            row = rows.iloc[0]
            is_pending = False
        else:
            row = match.iloc[0]
            is_pending = True

        prefill = {
            "sample_id":    samp_seq,
            "patient_id":   str(row.get("patient_id", "")),
            "age":          row.get("age"),
            "sex":          str(row.get("sex", "")),
            "ward":         str(row.get("ward", "")),
            "sample_type":  str(row.get("sample_type", "")),
            "site":         str(row.get("site", "")),
            "organism":     str(row.get("organism", "")) if not is_pending or row.get("organism") != "Pending ID" else "",
            "episode_date": row.get("episode_date"),
        }
        return {
            "type":       "sample",
            "patient_id": prefill["patient_id"],
            "episode_id": str(row.get("episode_id", "")),
            "samp_seq":   samp_seq,
            "prefill":    prefill,
            "error":      None,
        }

    def _search_by_patient(self, patient_id: str) -> dict:
        """Look up by patient_id."""
        _empty = dict(
            type=None, patient_id=None, episode_id=None,
            samp_seq=None, prefill={}, error=None,
        )
        matches = self._df_long[self._df_long["patient_id"] == str(patient_id)]
        if matches.empty:
            return {**_empty, "error": f"Patient ID '{patient_id}' not found."}

        row = matches.iloc[0]
        return {
            "type":       "patient",
            "patient_id": str(patient_id),
            "episode_id": None,
            "samp_seq":   None,
            "prefill":    {
                "patient_id": str(patient_id),
                "age":        row.get("age"),
                "sex":        str(row.get("sex", "")),
            },
            "error":      None,
        }

    def _search_by_episode(self, episode_id: str) -> dict:
        """Look up by episode_id."""
        _empty = dict(
            type=None, patient_id=None, episode_id=None,
            samp_seq=None, prefill={}, error=None,
        )
        matches = self._df_long[
            self._df_long["episode_id"].astype(str) == str(episode_id)
        ]
        if matches.empty:
            return {**_empty, "error": f"Episode ID '{episode_id}' not found."}

        row = matches.iloc[0]
        return {
            "type":       "episode",
            "patient_id": str(row.get("patient_id", "")),
            "episode_id": str(episode_id),
            "samp_seq":   None,
            "prefill":    {
                "patient_id":  str(row.get("patient_id", "")),
                "age":         row.get("age"),
                "sex":         str(row.get("sex", "")),
                "ward":        str(row.get("ward", "")),
                "sample_type": str(row.get("sample_type", "")),
                "site":        str(row.get("site", "")),
            },
            "error":      None,
        }

    # ------------------------------------------------------------------
    # Pending Samples — Change 3
    # ------------------------------------------------------------------

    def get_pending_samples(
        self,
        patient_id: Optional[str] = None,
        episode_id: Optional[str] = None,
    ) -> pd.DataFrame:
        """Return pending sample records, optionally filtered by patient/episode."""
        df = self._pending_df.copy()
        if patient_id is not None:
            df = df[df["patient_id"] == str(patient_id)]
        if episode_id is not None:
            df = df[df["episode_id"].astype(str) == str(episode_id)]
        return df.reset_index(drop=True)

    def _build_pending_samples(self, cfg: dict) -> pd.DataFrame:
        """
        Simulate pending samples from the most-recent 10% of samp_seq records.
        In production, this would query LIS for unreleased work orders.
        """
        df = self._df_long
        if df.empty or "samp_seq" not in df.columns:
            return pd.DataFrame()

        # Get date ordering of samp_seqs
        seq_dates = (
            df[["samp_seq", "episode_date"]]
            .dropna(subset=["samp_seq", "episode_date"])
            .groupby("samp_seq")["episode_date"]
            .max()
            .sort_values(ascending=False)
        )
        n_pending = max(5, int(len(seq_dates) * 0.10))
        pending_seqs = set(seq_dates.index[:n_pending])

        window_days = cfg.get("workflow", {}).get("pending_sample_window_days", 7)

        rows = []
        for samp_seq, grp in df[df["samp_seq"].isin(pending_seqs)].groupby("samp_seq"):
            first = grp.iloc[0]
            organism_val = first.get("organism") if "organism" in grp.columns else None
            if pd.isna(organism_val) or str(organism_val).strip() in ("", "nan"):
                organism_str = "Pending ID"
                status = "Awaiting ID"
            elif not grp["released"].any():
                organism_str = str(organism_val)
                status = "Awaiting AST"
            else:
                organism_str = str(organism_val)
                status = "Ready"

            rows.append({
                "samp_seq":     samp_seq,
                "patient_id":   str(first.get("patient_id", "")),
                "episode_id":   str(first.get("episode_id", "")),
                "episode_date": first.get("episode_date"),
                "sample_type":  str(first.get("sample_type", "")),
                "site":         str(first.get("site", "")),
                "organism":     organism_str,
                "hospital":     str(first.get("hospital", "") or ""),
                "ward":         str(first.get("ward", "")),
                "age":          first.get("age"),
                "sex":          str(first.get("sex", "")),
                "status":       status,
            })

        return pd.DataFrame(rows).sort_values("episode_date", ascending=False).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Convenience helpers (not in abstract interface)
    # ------------------------------------------------------------------

    @property
    def df_long(self) -> pd.DataFrame:
        """Direct access to the full long-format dataset (for training scripts)."""
        return self._df_long

    def get_available_organisms(self, sample_type: Optional[str] = None) -> List[str]:
        df = self._df_long
        if sample_type:
            df = df[df["sample_type"].str.lower() == sample_type.strip().lower()]
        return sorted(df["organism"].dropna().unique().tolist())

    def get_organisms_for_manual_mode(
        self, sample_type: Optional[str] = None
    ) -> List[str]:
        """Organisms available in the dataset for the given sample type."""
        return self.get_available_organisms(sample_type)

    def get_distinct_wards(self) -> List[str]:
        """Sorted list of distinct ward values from the dataset."""
        return sorted(self._df_long["ward"].dropna().unique().tolist())

    def get_distinct_hospitals(self) -> List[str]:
        """Sorted list of distinct hospital values from the dataset."""
        return sorted(self._df_long["hospital"].dropna().unique().tolist())

    def get_organism_frequency(self, organism: str) -> int:
        """Total released results for this organism in the dataset."""
        return int(self._df_long[self._df_long["released"]]["organism"].eq(organism).sum())

    def get_available_sample_types(self) -> List[str]:
        return sorted(self._df_long["sample_type"].dropna().unique().tolist())

    def get_model_sample_types(self) -> List[str]:
        """Sample types for which at least one trained model exists in the registry."""
        if self._registry:
            return sorted(set(b["sample_type"] for b in self._registry.values()))
        return self.get_available_sample_types()

    def get_days_since_last_culture(
        self,
        patient_id: str,
        reference_date: pd.Timestamp,
    ) -> Optional[int]:
        """
        Days between reference_date and the patient's most-recent prior
        episode_date (excluding same day).
        Returns None if no prior culture exists.
        """
        prior = self._df_long[
            (self._df_long["patient_id"] == str(patient_id)) &
            (self._df_long["episode_date"] < reference_date)
        ]["episode_date"]
        if prior.empty:
            return None
        return int((reference_date - prior.max()).days)

    def get_prior_hospitalisation_count(self, patient_id: str) -> int:
        """Distinct episode_ids for this patient (proxy for prior hospitalisations)."""
        eps = self._df_long[
            self._df_long["patient_id"] == str(patient_id)
        ]["episode_id"].dropna().nunique()
        return max(0, eps - 1)  # subtract current episode
