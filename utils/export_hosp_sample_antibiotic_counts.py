"""
Export grouped counts by hospital, homologated sample_type, and antibiotic.

Usage (from repo root):
    python utils/export_hosp_sample_antibiotic_counts.py
    python utils/export_hosp_sample_antibiotic_counts.py --output data/my_counts.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

# Ensure repo root is importable when script is executed directly
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from backend.data_pipeline import load_and_prepare, load_config


def build_grouped_counts(config_path: str | Path) -> pd.DataFrame:
    """Return counts grouped by Hosp, sample_type, antibiotic."""
    cfg = load_config(config_path)
    df_long = load_and_prepare(cfg)

    counts = (
        df_long.groupby(["hospital", "sample_type", "antibiotic"], dropna=False)
        .size()
        .reset_index(name="n")
        .rename(columns={"hospital": "Hosp"})
        .sort_values(["Hosp", "sample_type", "n"], ascending=[True, True, False])
        .reset_index(drop=True)
    )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate all tested results by hospital, homologated sample_type, "
            "and antibiotic."
        )
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    parser.add_argument(
        "--output",
        default="data/hosp_sample_type_antibiotic_counts.csv",
        help=(
            "Output CSV path "
            "(default: data/hosp_sample_type_antibiotic_counts.csv)"
        ),
    )
    args = parser.parse_args()

    counts = build_grouped_counts(args.config)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts.to_csv(output_path, index=False)

    print(f"Saved grouped counts: {output_path}")
    print(f"Rows: {len(counts)}")
    print(f"Total grouped observations: {int(counts['n'].sum())}")


if __name__ == "__main__":
    main()
