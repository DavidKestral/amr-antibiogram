"""
train_models.py
===============
Main entry point for the AMR prediction model training pipeline.

Usage
-----
    python train_models.py
    python train_models.py --config config.yaml
    python train_models.py --config config.yaml --log-level DEBUG

Steps
-----
  1. Load config
  2. Load and prepare data (data_pipeline)
  3. Temporal train / val / test split
  4. Compute features on full dataset (feature_engineering)
     — fit-only steps are applied on train; transform-only on val/test
  5. Train one XGBoost model per (sample_type, antibiotic) (model_training)
  6. Evaluate and log val AUC per model
  7. Save model registry to models/trained/

Rerun this script whenever the source data is updated.
"""

import argparse
import logging
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Ensure repo root is on sys.path when running from any working directory
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent))

from backend.data_pipeline import load_config, load_and_prepare, temporal_split
from backend.feature_engineering import compute_features
from backend.logging_utils import configure_json_logging, emit_event  # Change #19
from backend.model_training import train_all_models, load_registry


def _seed_everything(seed: int) -> None:
    """
    Change #7: Pin all sources of randomness for reproducible training runs.
    Sets Python random, NumPy, and PYTHONHASHSEED.
    XGBoost/CatBoost/LightGBM random_state is passed explicitly via cfg.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train AMR susceptibility prediction models."
    )
    p.add_argument(
        "--config", "-c",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    p.add_argument(
        "--log-level", "-l",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)",
    )
    p.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip model training (useful for testing the data pipeline alone)",
    )
    p.add_argument(
        "--model-type", "-m",
        default=None,
        choices=["xgboost", "catboost", "ensemble"],
        help="Override cfg model.type (Change #15/#17)",
    )
    p.add_argument(
        "--tune",
        action="store_true",
        help="Enable Optuna hyperparameter tuning (overrides cfg optuna.enabled) (Change #16)",
    )
    p.add_argument(
        "--json-logs",
        action="store_true",
        help="Emit structured JSON log records (Change #19)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger = logging.getLogger("train_models")

    # Change #19: structured JSON logging
    if args.json_logs:
        log_dir = Path("logs")
        configure_json_logging(log_dir=log_dir)
        logger.info(f"JSON logging enabled — events written to {log_dir / 'events.jsonl'}")

    t0 = time.time()
    logger.info("=" * 70)
    logger.info("AMR CDS — Model Training Pipeline")
    logger.info("=" * 70)

    # Change #7: seed everything before any data/model operations
    cfg_early = load_config(args.config)
    _seed = cfg_early.get("model", {}).get("random_state", 42)
    _seed_everything(_seed)
    logger.info(f"Global random seed: {_seed}  (PYTHONHASHSEED + random + numpy)")

    # ------------------------------------------------------------------ #
    # 1. Config
    # ------------------------------------------------------------------ #
    cfg = load_config(args.config)

    # CLI overrides (Change #15, #16)
    if args.model_type is not None:
        cfg["model"]["type"] = args.model_type
        logger.info(f"CLI override: model.type = {args.model_type}")
    if args.tune:
        cfg.setdefault("model", {}).setdefault("optuna", {})["enabled"] = True
        logger.info("CLI override: optuna.enabled = true")
    logger.info(f"Config loaded from: {args.config}")
    logger.info(
        f"  raw_file:              {cfg['data']['raw_file']}\n"
        f"  models_dir:            {cfg['data']['models_dir']}\n"
        f"  min_results_per_abx:   {cfg['model']['min_results_per_antibiotic']}\n"
        f"  organism_min_freq:     {cfg['model']['organism_min_frequency']}\n"
        f"  cutoff_val:            {cfg['split']['cutoff_val']}\n"
        f"  cutoff_test:           {cfg['split']['cutoff_test']}"
    )

    # ------------------------------------------------------------------ #
    # 2. Load + prepare data
    # ------------------------------------------------------------------ #
    logger.info("\n[Step 1/4] Loading and preparing raw data ...")
    df_long = load_and_prepare(cfg)
    logger.info(
        f"  Rows: {len(df_long):,}  "
        f"Patients: {df_long['patient_id'].nunique():,}  "
        f"SampSeqs: {df_long['samp_seq'].nunique():,}  "
        f"Released: {df_long['released'].sum():,}"
    )

    # ------------------------------------------------------------------ #
    # 3. Temporal split on raw long data (before feature engineering)
    # ------------------------------------------------------------------ #
    logger.info("\n[Step 2/4] Temporal train / val / test split ...")
    train_raw, val_raw, test_raw = temporal_split(df_long, cfg)

    # ------------------------------------------------------------------ #
    # 4. Feature engineering
    #    - All lookback features are computed using the FULL df_long as
    #      the history pool, but each target row only looks at dates
    #      strictly BEFORE its own episode_date (no leakage).
    # ------------------------------------------------------------------ #
    logger.info("\n[Step 3/4] Computing features ...")

    # Pass the FULL df_long as history pool (all prior data, not just train).
    # This is safe because feature computation uses episode_date < current_date.
    # The train/val/test split is by TARGET row only.

    logger.info("  Computing features for train set ...")
    train_feats = compute_features(train_raw, cfg)

    logger.info("  Computing features for val set ...")
    val_feats = compute_features(val_raw, cfg)

    logger.info("  Computing features for test set ...")
    test_feats = compute_features(test_raw, cfg)

    logger.info(
        f"  Feature dimensions  "
        f"train={train_feats.shape}  "
        f"val={val_feats.shape}  "
        f"test={test_feats.shape}"
    )

    # Optionally save feature tables for inspection
    feat_dir = Path(cfg["data"]["models_dir"]).parent / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    train_feats.to_parquet(feat_dir / "train_features.parquet", index=False)
    val_feats.to_parquet(feat_dir / "val_features.parquet",   index=False)
    test_feats.to_parquet(feat_dir / "test_features.parquet", index=False)
    logger.info(f"  Feature tables saved to {feat_dir}")

    if args.skip_training:
        logger.info("\n--skip-training flag set. Skipping model training.")
        logger.info(f"Done in {time.time() - t0:.1f}s")
        return

    # ------------------------------------------------------------------ #
    # 5. Train models
    # ------------------------------------------------------------------ #
    logger.info("\n[Step 4/4] Training per-(sample_type, antibiotic) models ...")
    registry = train_all_models(train_feats, val_feats, cfg)

    # ------------------------------------------------------------------ #
    # 6. Summary
    # ------------------------------------------------------------------ #
    logger.info("\n" + "=" * 70)
    logger.info(f"Training complete. {len(registry)} models saved.")
    logger.info("\nModel summary (val AUC):")
    rows = []
    for key, bundle in sorted(registry.items()):
        rows.append({
            "model":       key,
            "sample_type": bundle["sample_type"],
            "antibiotic":  bundle["antibiotic"],
            "model_type":  bundle.get("model_type", "xgboost"),
            "n_train":     bundle["n_train"],
            "n_pos":       bundle["n_pos"],
            "n_neg":       bundle["n_neg"],
            "val_auc":     round(bundle["val_auc"], 4),
            "val_brier":   round(bundle.get("val_brier", float("nan")), 4),
            "val_ece":     round(bundle.get("val_ece",   float("nan")), 4),
            "ece_warning": bundle.get("ece_warning", False),
            "threshold":   round(bundle.get("threshold", 0.90), 2),
        })
    summary_df = pd.DataFrame(rows).sort_values("val_auc", ascending=False)
    logger.info("\n" + summary_df.to_string(index=False))

    # Save summary CSV
    summary_path = Path(cfg["data"]["models_dir"]) / "model_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info(f"\nModel summary saved to: {summary_path}")
    logger.info(f"Total time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
