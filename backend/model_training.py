"""
backend/model_training.py
=========================
Per-(sample_type, antibiotic) model training with three selectable backends:

  xgboost  (default)
    XGBClassifier + OrganismTargetEncoder + WardFrequencyEncoder +
    WardResistanceRateEncoder + Platt calibration.

  catboost  (Change #15)
    CatBoostClassifier with native ordered encoding for 'organism', 'ward'
    and 'hospital' — no manual encoders needed.

  ensemble  (Change #17)
    XGBoost + LightGBM base learners; OOF predictions as meta-features;
    LogisticRegression meta-learner.

Optional steps (all controlled by config.yaml):
  * Optuna hyperparameter tuning per model         (Change #16)
  * Walk-forward CV diagnostics for sparse models  (Change #18)

Model bundle schema
-------------------
  model_type        : str   — "xgboost" | "catboost" | "ensemble"
  model             : fitted classifier (XGB / CatBoost / StackedClassifier)
  calibrated_model  : CalibratedClassifierCV | None
  target_encoder    : OrganismTargetEncoder  | None (None for catboost)
  ward_encoder      : WardFrequencyEncoder   | None (None for catboost)
  ward_resist_enc   : WardResistanceRateEncoder | None
  feature_names     : List[str]
  cat_feature_indices : List[int] | None  (CatBoost only)
  antibiotic        : str
  sample_type       : str
  n_train / n_pos / n_neg : int
  val_auc           : float
  val_brier         : float
  threshold         : float   (F-beta β=2 optimal on val set)

All bundles are saved to cfg["data"]["models_dir"] / "{sample_type}__{antibiotic}.pkl"
"""

import datetime
import logging
import os
import re
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, fbeta_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

try:
    from sklearn.frozen import FrozenEstimator
except ImportError:
    FrozenEstimator = None

from backend.encoders import (
    HospitalFrequencyEncoder,
    OrganismTargetEncoder,
    WardFrequencyEncoder,
    WardResistanceRateEncoder,
)
from backend.logging_utils import emit_event   # Change #19

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Feature schema
# ------------------------------------------------------------------

# Features passed as numeric to XGBoost (NaN → XGBoost handles natively)
NUMERIC_FEATURES = [
    "age",
    "sex_binary",
    "prior_R_90d",
    "prior_R_1y",
    "prior_class_R_1y",
    "prior_MDR_flag_1y",
    "prior_discordant_flag_1y",
    "prior_resistance_burden_1y",  # Change #11 — distinct antibiotics resistant to (1y)
    "prior_R_decay_1y",            # Change #12 — exp-decay weighted resistance (1y)
    "days_since_last_culture",
    "organism_frequency",
    # Note: organism_encoded added dynamically below
    # Note: ward_freq_encoded added dynamically below
    # Note: ward_resist_encoded added dynamically below (Change #9)
]

# Required keys in every saved model bundle; used by _validate_bundle (Change #2)
_BUNDLE_REQUIRED_KEYS = {
    "model", "target_encoder", "ward_encoder",
    "feature_names", "antibiotic", "sample_type",
    "n_train", "n_pos", "n_neg", "val_auc",
}

# Change #15: Categorical column names for CatBoost native encoding.
# These are passed as raw strings; CatBoost handles encoding internally.
CATEGORICAL_FEATURES = ["organism", "ward", "hospital"]


# Encoder classes (OrganismTargetEncoder, WardFrequencyEncoder,
# WardResistanceRateEncoder) live in backend/encoders.py  (Change #13)


# ------------------------------------------------------------------
# Feature preparation
# ------------------------------------------------------------------

def _build_X(
    df: pd.DataFrame,
    target_encoder: OrganismTargetEncoder,
    ward_encoder: WardFrequencyEncoder,
    ward_resist_encoder: WardResistanceRateEncoder,
    hosp_encoder: HospitalFrequencyEncoder,
    fit_encoders: bool = False,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Build numeric feature matrix X from a features dataframe.

    Parameters
    ----------
    df                   : features dataframe (output of feature_engineering)
    ward_resist_encoder  : WardResistanceRateEncoder (Change #9, colonisation pressure)
    hosp_encoder         : HospitalFrequencyEncoder — encodes hospital as training frequency
    fit_encoders         : if True, fit on df (training set);
                           if False, transform only (val / test).

    Returns (X, feature_names).
    """
    df = df.copy()

    # Organism encoding
    if fit_encoders:
        df["organism_encoded"] = target_encoder.fit_transform(df)
    else:
        df["organism_encoded"] = target_encoder.transform(df["organism"])

    # Ward frequency encoding
    if "ward" not in df.columns:
        df["ward"] = "Unknown"
    df["ward"] = df["ward"].fillna("Unknown")
    if fit_encoders:
        df["ward_freq_encoded"] = ward_encoder.fit_transform(df["ward"])
    else:
        df["ward_freq_encoded"] = ward_encoder.transform(df["ward"])

    # Ward resistance rate  (Change #9 — colonisation pressure)
    if fit_encoders:
        df["ward_resist_encoded"] = ward_resist_encoder.fit_transform(df)
    else:
        df["ward_resist_encoded"] = ward_resist_encoder.transform(df["ward"])

    # Hospital frequency encoding — learn hospital-level resistance patterns
    if "hospital" not in df.columns:
        df["hospital"] = "UNKNOWN"
    df["hospital"] = df["hospital"].fillna("UNKNOWN")
    if fit_encoders:
        df["hospital_encoded"] = hosp_encoder.fit_transform(df["hospital"])
    else:
        df["hospital_encoded"] = hosp_encoder.transform(df["hospital"])

    feature_cols = NUMERIC_FEATURES + [
        "organism_encoded",
        "ward_freq_encoded",
        "ward_resist_encoded",  # Change #9
        "hospital_encoded",
    ]

    # Ensure all expected columns exist; fill missing with 0
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0.0

    X = df[feature_cols].astype(float)
    return X, feature_cols


# ------------------------------------------------------------------
# Change #15 — CatBoost feature preparation
# ------------------------------------------------------------------

def _build_X_catboost(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, List[str], List[int]]:
    """
    Build a feature matrix suitable for CatBoostClassifier.

    Numeric features are passed as float columns.
    Categorical features (organism, ward, hospital) are passed as string
    columns; CatBoost performs ordered target encoding internally, which
    prevents target leakage without any manual encoder.

    Returns (X, feature_names, cat_feature_indices)
    """
    df = df.copy()
    numeric_cols = NUMERIC_FEATURES[:]
    cat_cols     = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    missing_cats = [c for c in CATEGORICAL_FEATURES if c not in df.columns]
    if missing_cats:
        logger.debug(f"CatBoost: columns not in df, skipped: {missing_cats}")

    # Prepare numeric block
    for col in numeric_cols:
        if col not in df.columns:
            df[col] = 0.0
    numeric_df = df[numeric_cols].astype(float)

    # Prepare categorical block — strings, NaN → "Unknown"
    for col in cat_cols:
        df[col] = df[col].fillna("Unknown").astype(str).str.strip()
    cat_df = df[cat_cols].astype(str)

    X             = pd.concat([numeric_df, cat_df], axis=1)
    feature_names = numeric_cols + cat_cols
    cat_indices   = list(range(len(numeric_cols), len(feature_names)))
    return X, feature_names, cat_indices


# ------------------------------------------------------------------
# Change #17 — Stacked ensemble wrapper
# ------------------------------------------------------------------

class StackedClassifier:
    """
    Thin wrapper that combines XGBoost + LightGBM base learners with a
    LogisticRegression meta-learner.

    Trained via _train_stacked_model(); serialised as part of the bundle.
    predict_proba() returns meta-learner probabilities over base-model OOF.
    get_booster() delegates to XGBoost so SHAP can still be computed.
    """

    def __init__(
        self,
        xgb_model: Any,
        lgbm_model: Any,
        meta: LogisticRegression,
    ) -> None:
        self.xgb_model  = xgb_model
        self.lgbm_model = lgbm_model
        self.meta       = meta

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p_xgb  = self.xgb_model.predict_proba(X)[:, 1]
        p_lgbm = self.lgbm_model.predict_proba(X)[:, 1]
        meta_X = np.column_stack([p_xgb, p_lgbm])
        return self.meta.predict_proba(meta_X)

    def get_booster(self) -> Any:
        """Return XGBoost booster for SHAP (Change #17 — reuse XGB for explanations)."""
        return self.xgb_model.get_booster()


# ------------------------------------------------------------------
# Change #16 — Optuna hyperparameter tuning
# ------------------------------------------------------------------

def _tune_with_optuna(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    model_type: str,
    cfg: Dict,
) -> Dict[str, Any]:
    """
    Change #16: Run Optuna hyperparameter search and return best params dict.

    The search space covers the highest-impact parameters for XGBoost and
    CatBoost respectively.  The objective is val-set AUC.

    Parameters
    ----------
    model_type : "xgboost" | "catboost"  (ensemble uses xgboost search space)
    cfg        : project config (for random_state + optuna sub-section)

    Returns
    -------
    best_params : dict to be merged into the model constructor kwargs
                  (empty dict if Optuna is unavailable or errors out)
    """
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        logger.warning("Optuna not installed — skipping hyperparameter tuning.")
        return {}

    random_state  = cfg["model"].get("random_state", 42)
    n_trials      = cfg["model"].get("optuna", {}).get("n_trials", 30)
    timeout       = cfg["model"].get("optuna", {}).get("timeout_seconds", 120)
    n_pos         = int(y_train.sum())
    n_neg         = int(len(y_train) - n_pos)

    def _xgb_objective(trial: "optuna.Trial") -> float:
        from xgboost import XGBClassifier
        params = {
            "n_estimators":    trial.suggest_int("n_estimators", 100, 600),
            "max_depth":       trial.suggest_int("max_depth", 3, 8),
            "learning_rate":   trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample":       trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "scale_pos_weight": n_neg / max(n_pos, 1),
            "random_state":    random_state,
            "eval_metric":     "logloss",
            "verbosity":       0,
        }
        clf = XGBClassifier(**params)
        clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        preds = clf.predict_proba(X_val)[:, 1]
        return roc_auc_score(y_val, preds) if np.unique(y_val).size > 1 else 0.5

    def _catboost_objective(trial: "optuna.Trial") -> float:
        from catboost import CatBoostClassifier
        params = {
            "iterations":       trial.suggest_int("iterations", 100, 600),
            "depth":            trial.suggest_int("depth", 4, 10),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "l2_leaf_reg":      trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
            "scale_pos_weight": n_neg / max(n_pos, 1),
            "random_seed":      random_state,
            "verbose":          0,
        }
        cat_idx = [i for i, c in enumerate(X_train.columns)
                   if c in CATEGORICAL_FEATURES]
        clf = CatBoostClassifier(**params)
        clf.fit(
            X_train, y_train,
            cat_features=cat_idx,
            eval_set=(X_val, y_val),
            early_stopping_rounds=30,
        )
        preds = clf.predict_proba(X_val)[:, 1]
        return roc_auc_score(y_val, preds) if np.unique(y_val).size > 1 else 0.5

    objective = _catboost_objective if model_type == "catboost" else _xgb_objective

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study   = optuna.create_study(direction="maximize", sampler=sampler)
    try:
        study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)
        logger.info(
            f"  Optuna best AUC={study.best_value:.4f}  "
            f"params={study.best_params}"
        )
        return study.best_params
    except Exception as exc:
        logger.warning(f"  Optuna tuning failed ({exc}), using defaults.")
        return {}


# ------------------------------------------------------------------
# Change #18 — Walk-forward CV for sparse models
# ------------------------------------------------------------------

def _walk_forward_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    episode_dates: pd.Series,
    model_type: str,
    cfg: Dict,
    n_splits: int = 3,
) -> float:
    """
    Change #18: Walk-forward (temporal) cross-validation for models where
    n_train < cfg["model"]["sparse_threshold"].

    Uses sklearn TimeSeriesSplit so later folds always test on later dates.
    Returns mean AUC across folds (diagnostic only — does not change the
    final trained model).

    Parameters
    ----------
    episode_dates : pd.Series aligned with X/y, used to sort folds in time.
    """
    try:
        from xgboost import XGBClassifier
    except ImportError:
        return float("nan")

    random_state = cfg["model"].get("random_state", 42)
    xgb_params   = {k: v for k, v in cfg["model"]["xgb_params"].items()
                    if k != "early_stopping_rounds"}
    xgb_params.setdefault("verbosity", 0)

    sort_idx = episode_dates.argsort().values
    X_s      = X.iloc[sort_idx].reset_index(drop=True)
    y_s      = y[sort_idx]

    tscv  = TimeSeriesSplit(n_splits=n_splits)
    aucs: List[float] = []

    for fold, (tr_idx, va_idx) in enumerate(tscv.split(X_s)):
        X_tr, X_va = X_s.iloc[tr_idx], X_s.iloc[va_idx]
        y_tr, y_va = y_s[tr_idx],      y_s[va_idx]
        if np.unique(y_tr).size < 2 or np.unique(y_va).size < 2:
            continue
        n_neg_f = (y_tr == 0).sum()
        n_pos_f = (y_tr == 1).sum()
        fold_params = dict(xgb_params)
        fold_params.update({
            "scale_pos_weight": n_neg_f / max(n_pos_f, 1),
            "random_state": random_state,
        })
        clf = XGBClassifier(**fold_params)
        clf.fit(X_tr, y_tr, verbose=False)
        preds = clf.predict_proba(X_va)[:, 1]
        aucs.append(roc_auc_score(y_va, preds))

    mean_auc = float(np.mean(aucs)) if aucs else float("nan")
    logger.info(
        f"  [WalkForwardCV] folds={len(aucs)}  mean_AUC={mean_auc:.4f}  "
        f"(sparse model diagnostic)"
    )
    return mean_auc


# ------------------------------------------------------------------
# Change #15 — per-backend training helpers
# ------------------------------------------------------------------

def _train_xgb_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    n_pos: int,
    n_neg: int,
    cfg: Dict,
    extra_params: Dict[str, Any],
) -> Any:
    """Train an XGBClassifier; return the fitted model (uncalibrated)."""
    from xgboost import XGBClassifier

    random_state = cfg["model"].get("random_state", 42)
    xgb_params   = dict(cfg["model"]["xgb_params"])
    early_stop   = xgb_params.pop("early_stopping_rounds", 20)
    xgb_params.update(extra_params)   # Optuna overrides

    clf = XGBClassifier(
        **xgb_params,
        scale_pos_weight=n_neg / max(n_pos, 1),
        random_state=random_state,
        early_stopping_rounds=early_stop,
    )
    clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return clf


def _train_catboost_model(
    tr: pd.DataFrame,
    va: pd.DataFrame,
    y_train: np.ndarray,
    y_val: np.ndarray,
    n_pos: int,
    n_neg: int,
    cfg: Dict,
    extra_params: Dict[str, Any],
) -> Tuple[Any, pd.DataFrame, List[str], List[int], pd.DataFrame]:
    """
    Change #15: Train CatBoostClassifier with native categorical handling.

    Returns (clf, X_train, feature_names, cat_indices, X_val)
    """
    try:
        from catboost import CatBoostClassifier, Pool
    except ImportError:
        raise ImportError(
            "catboost is required for model.type='catboost'. "
            "Install with: pip install catboost"
        )

    random_state  = cfg["model"].get("random_state", 42)
    cat_params    = dict(cfg["model"].get("catboost_params", {
        "iterations": 300, "depth": 6, "learning_rate": 0.05,
        "l2_leaf_reg": 3, "early_stopping_rounds": 30, "verbose": 0,
    }))
    cat_params.update(extra_params)

    X_tr, feat_names, cat_idx = _build_X_catboost(tr)
    X_va, _,          _       = _build_X_catboost(va)

    pool_tr = Pool(X_tr, label=y_train, cat_features=cat_idx)
    pool_va = Pool(X_va, label=y_val,   cat_features=cat_idx)

    clf = CatBoostClassifier(
        **cat_params,
        scale_pos_weight=n_neg / max(n_pos, 1),
        random_seed=random_state,
    )
    clf.fit(pool_tr, eval_set=pool_va, use_best_model=True)

    return clf, X_tr, feat_names, cat_idx, X_va


def _train_stacked_model(
    tr: pd.DataFrame,
    va: pd.DataFrame,
    target_enc: OrganismTargetEncoder,
    ward_enc: WardFrequencyEncoder,
    ward_resist_enc: WardResistanceRateEncoder,
    y_train: np.ndarray,
    y_val: np.ndarray,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    n_pos: int,
    n_neg: int,
    cfg: Dict,
    extra_params: Dict[str, Any],
) -> Tuple[StackedClassifier, np.ndarray]:
    """
    Change #17: Train XGBoost + LightGBM via TimeSeriesSplit OOF, then fit
    a LogisticRegression meta-learner on stacked OOF predictions.

    Returns (StackedClassifier, val_predictions_from_meta).
    """
    try:
        from lightgbm import LGBMClassifier
    except ImportError:
        raise ImportError(
            "lightgbm is required for model.type='ensemble'. "
            "Install with: pip install lightgbm"
        )
    from xgboost import XGBClassifier

    random_state   = cfg["model"].get("random_state", 42)
    n_folds        = cfg["model"].get("ensemble", {}).get("n_cv_folds", 3)
    lgbm_params    = dict(cfg["model"].get("ensemble", {}).get("lgbm_params", {}))
    xgb_params_raw = dict(cfg["model"]["xgb_params"])
    xgb_params_raw.pop("early_stopping_rounds", None)
    xgb_params_raw.update({k: v for k, v in extra_params.items()})
    xgb_params_raw.setdefault("verbosity", 0)

    spw = n_neg / max(n_pos, 1)

    # --- OOF phase: collect meta-features on training data ---------
    tscv         = TimeSeriesSplit(n_splits=n_folds)
    oof_xgb      = np.zeros(len(X_train))
    oof_lgbm     = np.zeros(len(X_train))

    for tr_idx, va_idx in tscv.split(X_train):
        Xf_tr, Xf_va = X_train.iloc[tr_idx], X_train.iloc[va_idx]
        yf_tr, yf_va = y_train[tr_idx],      y_train[va_idx]
        if np.unique(yf_tr).size < 2:
            continue
        spw_f = (yf_tr == 0).sum() / max((yf_tr == 1).sum(), 1)

        fold_params = dict(xgb_params_raw)
        fold_params.update({
            "scale_pos_weight": spw_f,
            "random_state": random_state,
        })
        xgb_f = XGBClassifier(**fold_params)
        xgb_f.fit(Xf_tr, yf_tr, verbose=False)
        oof_xgb[va_idx] = xgb_f.predict_proba(Xf_va)[:, 1]

        lgbm_f = LGBMClassifier(
            **lgbm_params, scale_pos_weight=spw_f,
            random_state=random_state,
        )
        lgbm_f.fit(Xf_tr, yf_tr)
        oof_lgbm[va_idx] = lgbm_f.predict_proba(Xf_va)[:, 1]

    # --- Meta-learner on OOF predictions ---------------------------
    meta_X_train = np.column_stack([oof_xgb, oof_lgbm])
    meta         = LogisticRegression(C=1.0, max_iter=500, random_state=random_state)
    meta.fit(meta_X_train, y_train)

    # --- Final base models on ALL training data --------------------
    final_params = dict(xgb_params_raw)
    final_params.update({
        "scale_pos_weight": spw,
        "random_state": random_state,
    })
    xgb_final = XGBClassifier(**final_params)
    xgb_final.fit(X_train, y_train, verbose=False)

    lgbm_final = LGBMClassifier(
        **lgbm_params, scale_pos_weight=spw,
        random_state=random_state,
    )
    lgbm_final.fit(X_train, y_train)

    stacked = StackedClassifier(xgb_final, lgbm_final, meta)

    # Val predictions via meta-learner
    val_pred = stacked.predict_proba(X_val)[:, 1]

    return stacked, val_pred


def _fit_platt_calibrator(
    clf: Any,
    X_cal: pd.DataFrame,
    y_cal: np.ndarray,
) -> CalibratedClassifierCV:
    """
    Fit Platt calibrator for a pre-fitted classifier across sklearn versions.

    sklearn >= 1.6 uses FrozenEstimator for prefit calibration.
    Older versions use cv="prefit".
    """
    if FrozenEstimator is not None:
        calibrated = CalibratedClassifierCV(
            estimator=FrozenEstimator(clf),
            method="sigmoid",
        )
    else:
        calibrated = CalibratedClassifierCV(clf, cv="prefit", method="sigmoid")

    calibrated.fit(X_cal, y_cal)
    return calibrated


# ------------------------------------------------------------------
# Training entry point
# ------------------------------------------------------------------

def train_all_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cfg: Dict,
) -> Dict[str, dict]:
    """
    Train one model per (sample_type, antibiotic) pair.

    Backend is selected by cfg["model"]["type"]:
      "xgboost"  — XGBClassifier (default)
      "catboost"  — CatBoostClassifier with native categoricals  (Change #15)
      "ensemble"  — XGBoost + LightGBM + meta LR stacking        (Change #17)

    Optional per-model steps:
      Optuna tuning       if cfg["model"]["optuna"]["enabled"]     (Change #16)
      Walk-forward CV     if n_train < cfg["model"]["sparse_threshold"] (Change #18)

    Structured events emitted to logging_utils for monitoring.             (Change #19)
    """
    model_type    = cfg["model"].get("type", "xgboost")
    sparse_thresh = cfg["model"].get("sparse_threshold", 200)
    use_optuna    = cfg["model"].get("optuna", {}).get("enabled", False)
    min_results   = cfg["model"]["min_results_per_antibiotic"]
    random_state  = cfg["model"]["random_state"]
    models_dir    = Path(cfg["data"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    org_freq_thresh = cfg["model"]["organism_min_frequency"]
    org_smoothing   = cfg["model"]["organism_encoding_smoothing"]

    # Import XGBoost (always required; CatBoost/LightGBM are optional)
    try:
        from xgboost import XGBClassifier  # noqa: F401
    except ImportError:
        raise ImportError("xgboost is required. Install with: pip install xgboost")

    # Only use released rows as training labels
    train_released = train_df[train_df["released"]].copy()
    val_released   = val_df[val_df["released"]].copy()

    count_table = (
        train_released.groupby(["sample_type", "antibiotic"])["samp_seq"]
        .count()
        .reset_index()
        .rename(columns={"samp_seq": "n_released"})
    )
    eligible = count_table[count_table["n_released"] >= min_results]
    logger.info(
        f"Model backend: {model_type}  |  "
        f"Eligible (sample_type, antibiotic) pairs: {len(eligible)} "
        f"(min_results={min_results})"
    )

    registry: Dict[str, dict] = {}

    for _, row in eligible.iterrows():
        st  = row["sample_type"]
        abx = row["antibiotic"]
        key = _model_key(st, abx)

        logger.info(f"Training model: {key}  (n_train={int(row['n_released'])})")

        tr = train_released[
            (train_released["sample_type"] == st) &
            (train_released["antibiotic"]  == abx)
        ].copy()
        va = val_released[
            (val_released["sample_type"] == st) &
            (val_released["antibiotic"]  == abx)
        ].copy()

        if len(va) < 10:
            logger.warning(f"  Insufficient val rows ({len(va)}), skipping {key}")
            continue

        y_train = tr["label"].values
        y_val   = va["label"].values

        if np.unique(y_train).size < 2:
            logger.warning(f"  Only one class in train for {key}, skipping")
            continue

        n_neg = int((y_train == 0).sum())
        n_pos = int((y_train == 1).sum())

        # ---- Shared XGBoost encoders (used by xgboost + ensemble paths) ----
        target_enc      = OrganismTargetEncoder(org_freq_thresh, org_smoothing)
        ward_enc        = WardFrequencyEncoder()
        ward_resist_enc = WardResistanceRateEncoder()
        hosp_enc        = HospitalFrequencyEncoder()

        X_train, feat_names = _build_X(tr, target_enc, ward_enc, ward_resist_enc, hosp_enc, fit_encoders=True)
        X_val,   _          = _build_X(va, target_enc, ward_enc, ward_resist_enc, hosp_enc, fit_encoders=False)

        # ---- Change #18: Walk-forward CV diagnostics for sparse models -----
        if len(tr) < sparse_thresh and "episode_date" in tr.columns:
            _walk_forward_cv(X_train, y_train, tr["episode_date"], model_type, cfg)

        # ---- Change #16: Optional Optuna tuning ---------------------------
        extra_params: Dict[str, Any] = {}
        if use_optuna:
            extra_params = _tune_with_optuna(
                X_train, y_train, X_val, y_val, model_type, cfg
            )

        # ---- Backend routing ----------------------------------------------
        cat_feature_indices: Optional[List[int]] = None

        if model_type == "catboost":
            clf, X_train, feat_names, cat_feature_indices, X_val = (
                _train_catboost_model(
                    tr, va, y_train, y_val, n_pos, n_neg, cfg, extra_params
                )
            )
            # CatBoost probabilities are well-calibrated by default; skip Platt
            val_pred  = clf.predict_proba(X_val)[:, 1]
            calibrated = None
            # Null out XGBoost-specific encoders (not used by CatBoost)
            target_enc      = None
            ward_enc        = None
            ward_resist_enc = None
            hosp_enc        = None

        elif model_type == "ensemble":
            clf, val_pred = _train_stacked_model(
                tr, va,
                target_enc, ward_enc, ward_resist_enc,
                y_train, y_val,
                X_train, X_val,
                n_pos, n_neg, cfg, extra_params,
            )
            # Stacked output already a probability; Platt on top for consistency
            calibrated = _fit_platt_calibrator(clf, X_val, y_val)
            val_pred = calibrated.predict_proba(X_val)[:, 1]

        else:  # xgboost (default)
            clf = _train_xgb_model(
                X_train, y_train, X_val, y_val, n_pos, n_neg, cfg, extra_params
            )
            # Change #8: Platt calibration on val set
            calibrated = _fit_platt_calibrator(clf, X_val, y_val)
            val_pred = calibrated.predict_proba(X_val)[:, 1]

        # ---- Evaluate ------------------------------------------------------
        val_auc   = roc_auc_score(y_val, val_pred) if np.unique(y_val).size > 1 else float("nan")
        val_brier = brier_score_loss(y_val, val_pred) if np.unique(y_val).size > 1 else float("nan")
        val_ece   = _compute_ece(y_val, val_pred) if np.unique(y_val).size > 1 else float("nan")
        optimal_thresh = _optimal_threshold(y_val, val_pred) if np.unique(y_val).size > 1 else 0.5

        # Warn if ECE exceeds configured threshold
        _max_ece = float(cfg.get("recommendation", {}).get("max_ece_warning", 0.10))
        _ece_warn = not np.isnan(val_ece) and val_ece > _max_ece
        if _ece_warn:
            logger.warning(
                f"  ECE warning: {key} val_ece={val_ece:.3f} > max_ece_warning={_max_ece:.2f}",
                extra={"event": "amr.model.ece_warning", "key": key,
                       "val_ece": val_ece, "max_ece": _max_ece},
            )

        logger.info(
            f"  Val AUC={val_auc:.4f}  Brier={val_brier:.4f}  ECE={val_ece:.4f}  "
            f"OptThresh={optimal_thresh:.2f}  n_train={len(tr)}  n_val={len(va)}"
        )

        bundle = {
            "model_type":          model_type,
            "model":               clf,
            "calibrated_model":    calibrated,
            "target_encoder":      target_enc,
            "ward_encoder":        ward_enc,
            "ward_resist_encoder": ward_resist_enc,
            "hospital_encoder":    hosp_enc,
            "cat_feature_indices": cat_feature_indices,
            "feature_names":       feat_names,
            "antibiotic":          abx,
            "sample_type":         st,
            "n_train":             int(len(tr)),
            "n_pos":               n_pos,
            "n_neg":               n_neg,
            "val_auc":             float(val_auc),
            "val_brier":           float(val_brier),
            "val_ece":             float(val_ece),
            "ece_warning":         bool(_ece_warn),
            "threshold":           float(optimal_thresh),
        }

        bundle_path = models_dir / f"{key}.pkl"
        with open(bundle_path, "wb") as f:
            pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info(f"  Saved → {bundle_path}")

        _archive_bundle(bundle, key, models_dir)
        registry[key] = bundle

        # Change #19: structured event log
        emit_event("amr.model.trained", {
            "key":             key,
            "model_type":      model_type,
            "val_auc":         round(val_auc, 4),
            "val_brier":       round(val_brier, 4),
            "val_ece":         round(val_ece, 4),
            "ece_warning":     bool(_ece_warn),
            "threshold":       round(optimal_thresh, 2),
            "n_train":         int(len(tr)),
            "n_pos":           n_pos,
            "n_neg":           n_neg,
            "optuna_used":     use_optuna,
        }, logger)

    emit_event("amr.training.complete", {
        "n_models": len(registry),
        "model_type": model_type,
        "models_dir": str(models_dir),
    }, logger)

    logger.info(f"Training complete. {len(registry)} models saved to {models_dir}")
    return registry


# ------------------------------------------------------------------
# Model loading
# ------------------------------------------------------------------

def load_model(
    sample_type: str,
    antibiotic: str,
    models_dir: str | Path,
) -> Optional[dict]:
    """Load a model bundle from disk. Returns None if not found."""
    key  = _model_key(sample_type, antibiotic)
    path = Path(models_dir) / f"{key}.pkl"
    if not path.exists():
        logger.warning(f"No model found for {key} at {path}")
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def load_registry(models_dir: str | Path) -> Dict[str, dict]:
    """Load all model bundles from a directory.  Validates schema on load (Change #2)."""
    registry = {}
    for p in sorted(Path(models_dir).glob("*.pkl")):
        with open(p, "rb") as f:
            bundle = pickle.load(f)
        key = p.stem
        _validate_bundle(bundle, key)   # Change #2
        registry[key] = bundle
    logger.info(f"Loaded {len(registry)} models from {models_dir}")
    return registry


# ------------------------------------------------------------------
# Prediction + SHAP
# ------------------------------------------------------------------

def predict_with_shap(
    bundle: dict,
    feature_row: pd.Series,
    top_n_shap: int = 3,
) -> dict:
    """
    Run inference on a single feature row and compute SHAP explanations.

    Handles three bundle types controlled by bundle["model_type"]:
      "xgboost"  — calibrated XGB; XGBoost native pred_contribs for SHAP
      "catboost"  — CatBoost native SHAP via get_feature_importance()
      "ensemble"  — calibrated stacked; SHAP delegated to XGB base model

    Returns
    -------
    {
        "probability":  float,              # P(resistant)  (calibrated)
        "susceptible_probability": float,
        "shap_explanations": [...],
        "antibiotic":   str,
        "sample_type":  str,
        "val_auc":      float,
        "model_type":   str,
    }
    """
    model_type  = bundle.get("model_type", "xgboost")
    clf         = bundle["model"]
    calibrated  = bundle.get("calibrated_model")
    feat_names  = bundle["feature_names"]

    explanations: list = []
    _sparse_encoding: bool = False   # set True if OrganismTargetEncoder uses global mean

    # ----------------------------------------------------------------
    # CatBoost path  (Change #15)
    # ----------------------------------------------------------------
    if model_type == "catboost":
        try:
            from catboost import Pool
        except ImportError:
            raise ImportError("catboost is required for predictions from CatBoost bundles.")

        cat_idx = bundle.get("cat_feature_indices") or []

        # Build feature row aligned to feat_names
        row_df = pd.DataFrame([feature_row]).reindex(columns=feat_names)
        for col in feat_names:
            if col not in row_df.columns:
                row_df[col] = "Unknown" if col in CATEGORICAL_FEATURES else 0.0
        # Fill NaN: categoricals → "Unknown", numerics → 0
        for col in feat_names:
            if col in CATEGORICAL_FEATURES:
                row_df[col] = row_df[col].fillna("Unknown").astype(str)
            else:
                row_df[col] = row_df[col].fillna(0.0).astype(float)

        pool           = Pool(row_df, cat_features=cat_idx)
        prob_resistant = float(clf.predict_proba(pool)[0, 1])

        try:
            # CatBoost SHAP: returns (n_samples, n_features + 1) with bias last
            shap_vals   = clf.get_feature_importance(pool, type="ShapValues")
            sv          = shap_vals[0, :-1]
            shap_series = pd.Series(sv, index=feat_names)
            top_idx     = shap_series.abs().nlargest(top_n_shap).index
            for feat in top_idx:
                val = float(shap_series[feat])
                explanations.append({
                    "feature":       _feature_display_name(feat),
                    "direction":     "increases resistance risk" if val > 0
                                     else "decreases resistance risk",
                    "shap_value":    round(val, 4),
                    "feature_value": None,
                })
        except Exception as exc:
            logger.debug(f"CatBoost SHAP skipped: {exc}")

    # ----------------------------------------------------------------
    # XGBoost / Ensemble path  (default + Change #17)
    # ----------------------------------------------------------------
    else:
        target_enc      = bundle.get("target_encoder")
        ward_enc        = bundle.get("ward_encoder")
        ward_resist_enc = bundle.get("ward_resist_encoder")
        hosp_enc        = bundle.get("hospital_encoder")

        row = feature_row.copy()
        _sparse_encoding = False
        _sparse_reason: Optional[str] = None
        if target_enc is not None and "organism" in row.index:
            row["organism_encoded"] = target_enc.transform(
                pd.Series([row.get("organism", "OTHER")])
            ).iloc[0]
            # Sparse encoding: either the organism was completely unseen
            # (global-mean fallback) or was too rare in training and bucketed
            # to OTHER (which may be dominated by unrelated organisms).
            if getattr(target_enc, "fallback_keys_used", None):
                _sparse_encoding = True
                _sparse_reason = "Organism not seen during training for this antibiotic"
            elif getattr(target_enc, "other_bucketed_keys_used", None):
                _sparse_encoding = True
                _sparse_reason = (
                    "Organism was too rare in training data — bucketed to OTHER. "
                    "Resistance rate may not reflect this organism."
                )
        if ward_enc is not None and "ward" in row.index:
            row["ward_freq_encoded"] = ward_enc.transform(
                pd.Series([row.get("ward", "Unknown")])
            ).iloc[0]
            if ward_resist_enc is not None:
                row["ward_resist_encoded"] = ward_resist_enc.transform(
                    pd.Series([row.get("ward", "Unknown")])
                ).iloc[0]
        if hosp_enc is not None:
            row["hospital_encoded"] = hosp_enc.transform(
                pd.Series([row.get("hospital", "UNKNOWN")])
            ).iloc[0]

        X = pd.DataFrame([row]).reindex(columns=feat_names).astype(float)

        if calibrated is not None:
            prob_resistant = float(calibrated.predict_proba(X)[0, 1])
        else:
            prob_resistant = float(clf.predict_proba(X)[0, 1])

        # XGBoost native SHAP (works for both xgboost and ensemble via get_booster)
        try:
            import xgboost as xgb
            booster  = clf.get_booster()   # StackedClassifier delegates to XGB
            dmatrix  = xgb.DMatrix(X)
            contribs = booster.predict(dmatrix, pred_contribs=True)
            sv       = contribs[0, :-1]

            shap_series = pd.Series(sv, index=feat_names)
            top_idx     = shap_series.abs().nlargest(top_n_shap).index
            ward_val = str(feature_row.get("ward", "Unknown")).strip()
            for feat in top_idx:
                val = float(shap_series[feat])
                fv = float(X[feat].iloc[0]) if not pd.isna(X[feat].iloc[0]) else None
                entry = {
                    "feature":       _feature_display_name(feat),
                    "direction":     "increases resistance risk" if val > 0
                                     else "decreases resistance risk",
                    "shap_value":    round(val, 4),
                    "feature_value": fv,
                }
                if feat == "ward_resist_encoded":
                    # fv is already the encoded resistance rate (0–1 float).
                    # Add the ward name so the dashboard can render a human-readable sentence.
                    entry["ward_name"] = ward_val
                explanations.append(entry)
        except Exception as shap_exc:
            logger.debug(f"XGBoost SHAP skipped: {shap_exc}")

    return {
        "probability":              round(prob_resistant, 4),
        "susceptible_probability":  round(1 - prob_resistant, 4),
        "shap_explanations":        explanations,
        "antibiotic":               bundle["antibiotic"],
        "sample_type":              bundle["sample_type"],
        "val_auc":                  round(bundle["val_auc"], 4),
        "model_type":               model_type,
        "sparse_encoding_warning":  _sparse_encoding,
        "sparse_reason":            _sparse_reason,
    }


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

def _validate_bundle(bundle: dict, key: str) -> None:
    """
    Change #2: Validate a loaded model bundle against the required schema.
    Raises ValueError for missing keys.  Backfills optional fields added in
    newer versions so legacy bundles degrade gracefully without hard failures.
    """
    missing = _BUNDLE_REQUIRED_KEYS - bundle.keys()
    if missing:
        raise ValueError(
            f"Model bundle '{key}' is missing required keys: {missing}. "
            "Re-run train_models.py to rebuild outdated models."
        )
    # Backfill optional fields introduced in later schema versions
    bundle.setdefault("val_brier",           float("nan"))
    bundle.setdefault("val_ece",             float("nan"))
    bundle.setdefault("ece_warning",         False)
    bundle.setdefault("threshold",           0.90)
    bundle.setdefault("calibrated_model",    None)
    bundle.setdefault("ward_resist_encoder", None)
    bundle.setdefault("model_type",          "xgboost")  # Change #15
    bundle.setdefault("cat_feature_indices", None)        # Change #15


def _compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Expected Calibration Error (ECE) with equal-width bins.

    ECE = sum_b |bin_mean_predicted - bin_fraction_positive| * (|bin| / N)

    A perfectly calibrated model has ECE = 0. Values above max_ece_warning (0.10)
    indicate systematic over- or under-confidence that can invalidate the 0.90
    susceptibility threshold.

    Does not depend on sklearn.calibration_curve — implemented directly for
    minimal dependencies.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    if n == 0:
        return float("nan")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        if not mask.any():
            continue
        bin_n    = mask.sum()
        bin_pred = y_prob[mask].mean()
        bin_obs  = y_true[mask].mean()
        ece     += abs(bin_pred - bin_obs) * (bin_n / n)

    return float(round(ece, 6))


def _optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    beta: float = 2.0,
) -> float:
    """
    Change #10: Threshold that maximises F-beta on the val set.

    beta=2 weights recall twice as heavily as precision \u2014 minimising false
    negatives (predicting susceptible when actually resistant), which is the
    higher-risk clinical error.  Searches [0.05 \u2026 0.95] in 0.05 steps.
    """
    best_thresh = 0.5
    best_score  = -1.0
    for thresh in np.arange(0.05, 0.96, 0.05):
        preds = (y_prob >= thresh).astype(int)
        score = fbeta_score(y_true, preds, beta=beta, zero_division=0)
        if score > best_score:
            best_score  = score
            best_thresh = float(thresh)
    return best_thresh


def _archive_bundle(bundle: dict, key: str, models_dir: Path) -> None:
    """
    Change #14: Copy the bundle to models_dir/archive/{key}_{timestamp}.pkl
    so that every retrain is recoverable without an external model registry.
    """
    archive_dir = models_dir / "archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = archive_dir / f"{key}_{ts}.pkl"
    with open(path, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info(f"  Archived \u2192 {path}")


def _model_key(sample_type: str, antibiotic: str) -> str:
    """Create a filesystem-safe model key."""
    def _safe(s: str) -> str:
        return re.sub(r"[^\w\-]", "_", s.strip().lower())
    return f"{_safe(sample_type)}__{_safe(antibiotic)}"


def _feature_display_name(feat: str) -> str:
    """Convert internal feature name to a human-readable phrase."""
    mapping = {
        "prior_R_90d":                  "Prior resistance (same antibiotic, last 90 days)",
        "prior_R_1y":                   "Prior resistance (same antibiotic, last 1 year)",
        "prior_class_R_1y":             "Prior resistance (same drug class, last 1 year)",
        "prior_MDR_flag_1y":            "Multi-drug resistance in prior episode (last 1 year)",
        # V2: prior_discordant_flag_1y — requires live DB with unreleased rows
        "prior_resistance_burden_1y":   "Prior resistance burden (# distinct antibiotics, 1 year)",
        "prior_R_decay_1y":             "Prior resistance decay-weighted score (1 year)",
        "days_since_last_culture":      "Days since last culture",
        "age":                          "Patient age",
        "sex_binary":                   "Patient sex",
        "organism_frequency":           "Organism frequency in dataset",
        "organism_encoded":             "Organism (resistance rate for this antibiotic)",
        "ward_freq_encoded":            "Ward",
        "ward_resist_encoded":          "Ward resistance rate (colonisation pressure)",
        "hospital_freq_encoded":        "Hospital",
    }
    return mapping.get(feat, feat.replace("_", " ").title())
