"""
drift_simulation.py
===================
DIAGNOSTIC ONLY — does not modify any model or config.

Validates the 5% AUC drift alert threshold by simulating how each trained
model's AUC degrades month-by-month over the validation + test period.

Usage
-----
    python drift_simulation.py
    python drift_simulation.py --config config.yaml
    python drift_simulation.py --alert-threshold 0.05

Output
------
  drift_simulation_results.csv  — per-model, per-month AUC and delta vs baseline
  Printed table showing models that degrade fastest and which month triggers alert.

# TODO: Run drift_simulation.py on full dataset and record findings here.
#       Expected: models for antibiotics with fast-evolving resistance (e.g.
#       Fluoroquinolones) should degrade faster than narrow-spectrum agents.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))

from backend.data_pipeline import load_config
from backend.model_training import load_registry

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core simulation
# ---------------------------------------------------------------------------

def run_drift_simulation(
    registry: dict,
    features_dir: Path,
    alert_threshold: float = 0.05,
) -> pd.DataFrame:
    """
    For each trained model, evaluate AUC on each calendar month of the
    val + test feature data.

    Parameters
    ----------
    registry        : loaded model registry (from load_registry)
    features_dir    : directory containing val_features.parquet / test_features.parquet
    alert_threshold : AUC drop (absolute) that would trigger a drift alert

    Returns
    -------
    DataFrame with columns:
        model_key, sample_type, antibiotic, month, month_n_rows,
        month_auc, baseline_auc, auc_delta, alert_triggered
    """
    # Load val + test feature tables
    records = []
    for split in ("val", "test"):
        path = features_dir / f"{split}_features.parquet"
        if not path.exists():
            logger.warning(f"  {path} not found — skipping {split} split")
            continue
        df = pd.read_parquet(path)
        df["_split"] = split
        records.append(df)

    if not records:
        logger.error("No feature parquet files found. Run train_models.py first.")
        return pd.DataFrame()

    eval_df = pd.concat(records, ignore_index=True)

    if "episode_date" not in eval_df.columns:
        logger.error("Feature tables missing 'episode_date' column.")
        return pd.DataFrame()

    eval_df["episode_date"] = pd.to_datetime(eval_df["episode_date"])
    eval_df["year_month"]   = eval_df["episode_date"].dt.to_period("M")

    months_sorted = sorted(eval_df["year_month"].unique())
    logger.info(f"Evaluating drift over {len(months_sorted)} calendar months "
                f"({months_sorted[0]} → {months_sorted[-1]})")

    results = []
    for key, bundle in sorted(registry.items()):
        abx         = bundle["antibiotic"]
        st          = bundle["sample_type"]
        baseline    = float(bundle.get("val_auc", float("nan")))
        feat_names  = bundle["feature_names"]

        # Filter eval data to this model's antibiotic + sample_type
        mask = (
            (eval_df["antibiotic"].str.lower() == abx.strip().lower()) &
            (eval_df["sample_type"].str.lower() == st.strip().lower()) &
            eval_df["label"].notna()
        )
        model_df = eval_df[mask].copy()
        if model_df.empty:
            continue

        for month in months_sorted:
            month_df = model_df[model_df["year_month"] == month]
            if len(month_df) < 10:
                continue  # not enough rows for reliable AUC estimate

            y_true = month_df["label"].values.astype(float)
            if np.unique(y_true).size < 2:
                continue  # need both classes

            # Align features, fill missing columns with 0
            X = month_df.reindex(columns=feat_names).fillna(0.0)

            try:
                clf = bundle.get("calibrated_model") or bundle["model"]
                y_prob = clf.predict_proba(X)[:, 1]
                month_auc = float(roc_auc_score(y_true, y_prob))
            except Exception as exc:
                logger.debug(f"  {key} {month}: prediction failed — {exc}")
                continue

            delta = month_auc - baseline
            results.append({
                "model_key":        key,
                "sample_type":      st,
                "antibiotic":       abx,
                "month":            str(month),
                "month_n_rows":     len(month_df),
                "baseline_auc":     round(baseline, 4),
                "month_auc":        round(month_auc, 4),
                "auc_delta":        round(delta, 4),
                "alert_triggered":  delta < -alert_threshold,
            })

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_summary(df: pd.DataFrame, alert_threshold: float) -> None:
    """Print a console table showing drift alerts and fastest-degrading models."""
    if df.empty:
        print("No drift results to display.")
        return

    print("\n" + "=" * 72)
    print("DRIFT SIMULATION SUMMARY")
    print(f"Alert threshold: AUC drop > {alert_threshold:.0%}")
    print("=" * 72)

    alerts = df[df["alert_triggered"]].copy()
    if alerts.empty:
        print("No models triggered the drift alert in any month.")
    else:
        # First month each model triggers an alert
        first_alert = (
            alerts.sort_values("month")
            .groupby("model_key")
            .first()
            .reset_index()[["model_key", "antibiotic", "sample_type",
                             "baseline_auc", "month", "month_auc", "auc_delta"]]
            .sort_values("auc_delta")
        )
        print(f"\n{len(first_alert)} model(s) triggered the {alert_threshold:.0%} drift alert:\n")
        print(first_alert.to_string(index=False))

    # Worst overall AUC drop per model (across all months)
    worst = (
        df.groupby("model_key")["auc_delta"]
        .min()
        .reset_index()
        .rename(columns={"auc_delta": "worst_delta"})
        .sort_values("worst_delta")
        .head(10)
    )
    print(f"\nTop 10 fastest-degrading models (worst single-month AUC delta):\n")
    print(worst.to_string(index=False))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--alert-threshold", type=float, default=0.05,
        help="Absolute AUC drop that triggers a drift alert (default: 0.05)",
    )
    args = parser.parse_args()

    cfg          = load_config(args.config)
    models_dir   = Path(cfg["data"]["models_dir"])
    features_dir = models_dir.parent / "features"

    logger.info("Loading model registry...")
    registry = load_registry(models_dir)
    logger.info(f"  {len(registry)} models loaded.")

    logger.info("Running drift simulation...")
    results = run_drift_simulation(
        registry,
        features_dir,
        alert_threshold=args.alert_threshold,
    )

    if results.empty:
        logger.warning("No results produced — check feature parquet files exist.")
        sys.exit(1)

    out_path = Path("drift_simulation_results.csv")
    results.to_csv(out_path, index=False)
    logger.info(f"\nResults saved to: {out_path}  ({len(results)} rows)")

    print_summary(results, args.alert_threshold)


if __name__ == "__main__":
    main()
