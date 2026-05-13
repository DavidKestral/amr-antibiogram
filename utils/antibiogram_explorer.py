"""
utils/antibiogram_explorer.py
==============================
Core logic for the Interactive Antibiogram Explorer (Feature E).

Public API
----------
get_antibiogram_organisms(df_long, min_records)
    → sorted list of organisms with ≥ min_records released results

get_antibiogram_antibiotics(df_long, organism, sample_type, site, ward)
    → sorted list of antibiotics available for those filters

compute_antibiogram(df_long, aware_df, organism, sample_type,
                    lookback_days, site, ward, antibiotic_filter,
                    high_resistance_threshold)
    → DataFrame ready for display + styling

build_resistance_bar_chart(df, aware_colour_map, high_resistance_threshold)
    → plotly Figure (bar chart colour-coded by AWaRe)

build_antibiogram_pdf(df, organism, sample_type, hospital_id, filters_meta)
    → bytes  (PDF content; write to file or serve via st.download_button)
"""

from __future__ import annotations

import io
import logging
from datetime import date as _date
from typing import List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# AWaRe colour map (matches aware_kpi.py convention)
# ---------------------------------------------------------------------------
_AWARE_COLOURS: dict[str, str] = {
    "Access":         "#27ae60",   # green
    "Watch":          "#e67e22",   # amber/orange
    "Reserve":        "#e74c3c",   # red
    "Not classified": "#95a5a6",   # grey
}

# Time-period options exposed to the dashboard
TIME_PERIOD_OPTIONS: dict[str, int] = {
    "Last 3 months":  90,
    "Last 6 months":  182,
    "Last 12 months": 365,
    "Last 24 months": 730,
}

# ---------------------------------------------------------------------------
# Filter helpers
# ---------------------------------------------------------------------------

def get_antibiogram_organisms(
    df_long: pd.DataFrame,
    min_records: int = 50,
) -> List[str]:
    """
    Return organisms that appear in ≥ min_records released results,
    sorted alphabetically.
    """
    if df_long.empty or "organism" not in df_long.columns:
        return []
    counts = (
        df_long[df_long["released"]]
        .groupby("organism")["samp_seq"]
        .count()
    )
    return sorted(counts[counts >= min_records].index.tolist())


def get_antibiogram_antibiotics(
    df_long: pd.DataFrame,
    organism: Optional[str] = None,
    sample_type: Optional[str] = None,
    site: Optional[str] = None,
    ward: Optional[str] = None,
    hospital: Optional[str] = None,
) -> List[str]:
    """
    Return antibiotics available for the given organism/sample_type/site/ward/hospital
    combination (released results only), sorted alphabetically.
    """
    df = df_long[df_long["released"]].copy()
    if organism:
        df = df[df["organism"].str.lower() == organism.strip().lower()]
    if sample_type and sample_type != "All":
        df = df[df["sample_type"].str.lower() == sample_type.strip().lower()]
    if site and site != "All":
        df = df[df["site"].str.lower() == site.strip().lower()]
    if ward and ward != "All Wards":
        df = df[df["ward"] == ward]
    if hospital and hospital != "All" and "hospital" in df.columns:
        df = df[df["hospital"].str.upper() == hospital.strip().upper()]
    return sorted(df["antibiotic"].dropna().unique().tolist())


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------

def compute_antibiogram(
    df_long: pd.DataFrame,
    aware_df: pd.DataFrame,
    organism: str,
    sample_type: str,
    lookback_days: int = 365,
    site: Optional[str] = None,
    ward: Optional[str] = None,
    hospital: Optional[str] = None,
    antibiotic_filter: Optional[List[str]] = None,
    high_resistance_threshold: float = 20.0,
) -> pd.DataFrame:
    """
    Compute resistance rates for the selected combination.

    Returns DataFrame with columns:
        antibiotic, aware_category, aware_rank,
        n_tested, n_resistant, pct_resistant,
        pct_resistant_prior, trend_direction,
        high_resistance   (bool — pct_resistant > threshold)

    Rows are sorted by aware_rank ASC, then antibiotic name ASC.
    """
    # ---- AWaRe lookup ------------------------------------------------
    _aware = (
        aware_df
        .assign(abx_lower=aware_df["antibiotic"].str.strip().str.lower())
        .drop_duplicates(subset="abx_lower", keep="first")
        .set_index("abx_lower")[["aware_category", "aware_rank"]]
        .to_dict("index")
    )

    # ---- Base filter (released only) ---------------------------------
    # Released-only filtering is applied here AND in get_antibiogram_organisms
    # (line ~72) AND in get_antibiogram_antibiotics (line ~91).  Task 4 of
    # CHANGE_REQUEST_general_guidance_released_and_casing.md verified: no
    # additional filter required.
    base = df_long[df_long["released"]].copy()
    base["abx_lower"] = base["antibiotic"].str.strip().str.lower()

    if organism:
        base = base[base["organism"].str.lower() == organism.strip().lower()]
    if sample_type and sample_type != "All":
        base = base[base["sample_type"].str.lower() == sample_type.strip().lower()]
    if site and site != "All":
        base = base[base["site"].str.lower() == site.strip().lower()]
    if ward and ward != "All Wards":
        base = base[base["ward"] == ward]
    if hospital and hospital != "All" and "hospital" in base.columns:
        base = base[base["hospital"].str.upper() == hospital.strip().upper()]

    if base.empty:
        return pd.DataFrame()

    # ---- Date windows ------------------------------------------------
    max_date  = base["episode_date"].max()
    cutoff    = max_date - pd.Timedelta(days=lookback_days)
    cutoff_2  = max_date - pd.Timedelta(days=lookback_days * 2)

    current  = base[base["episode_date"] >= cutoff]
    prior    = base[(base["episode_date"] >= cutoff_2) & (base["episode_date"] < cutoff)]

    if antibiotic_filter is not None:
        abx_lower_filter = {a.strip().lower() for a in antibiotic_filter}
        current = current[current["abx_lower"].isin(abx_lower_filter)]
        prior   = prior[prior["abx_lower"].isin(abx_lower_filter)]

    if current.empty:
        return pd.DataFrame()

    # ---- Aggregate current period ------------------------------------
    def _agg(df: pd.DataFrame) -> pd.DataFrame:
        return (
            df.groupby("antibiotic")["result_clean"]
            .agg(n_tested="count", n_resistant=lambda x: (x == "R").sum())
            .reset_index()
        )

    curr_agg = _agg(current)
    curr_agg["pct_resistant"] = (
        curr_agg["n_resistant"] / curr_agg["n_tested"] * 100
    ).round(1)

    prior_agg = _agg(prior)
    prior_agg["pct_resistant_prior"] = (
        prior_agg["n_resistant"] / prior_agg["n_tested"] * 100
    ).round(1)

    summary = curr_agg.merge(
        prior_agg[["antibiotic", "pct_resistant_prior"]],
        on="antibiotic",
        how="left",
    )

    # ---- Trend direction ---------------------------------------------
    def _trend(row: pd.Series) -> str:
        if pd.isna(row.get("pct_resistant_prior")):
            return "→"
        delta = row["pct_resistant"] - row["pct_resistant_prior"]
        if delta > 2:
            return "↑"
        if delta < -2:
            return "↓"
        return "→"

    summary["trend_direction"] = summary.apply(_trend, axis=1)

    # ---- AWaRe mapping -----------------------------------------------
    summary["abx_lower"] = summary["antibiotic"].str.strip().str.lower()
    summary["aware_category"] = summary["abx_lower"].map(
        lambda x: _aware.get(x, {}).get("aware_category", "Not classified")
    )
    summary["aware_rank"] = summary["abx_lower"].map(
        lambda x: _aware.get(x, {}).get("aware_rank", 99)
    )

    # ---- High-resistance flag ----------------------------------------
    summary["high_resistance"] = summary["pct_resistant"] > high_resistance_threshold

    # ---- Final sort & column order -----------------------------------
    summary = (
        summary
        .sort_values(["aware_rank", "antibiotic"])
        .reset_index(drop=True)
        [[
            "antibiotic", "aware_category", "aware_rank",
            "n_tested", "n_resistant", "pct_resistant",
            "pct_resistant_prior", "trend_direction", "high_resistance",
        ]]
    )
    return summary


# ---------------------------------------------------------------------------
# Bar chart
# ---------------------------------------------------------------------------

def build_resistance_bar_chart(
    df: pd.DataFrame,
    high_resistance_threshold: float = 20.0,
    aware_colour_map: Optional[dict] = None,
) -> go.Figure:
    """
    Horizontal bar chart: % Resistant per antibiotic,
    colour-coded by AWaRe category.
    High-resistance bars get a red edge outline.
    """
    if df.empty:
        return go.Figure()

    colour_map = aware_colour_map or _AWARE_COLOURS
    bar_colours = [
        colour_map.get(cat, "#95a5a6")
        for cat in df["aware_category"]
    ]
    border_colours = [
        "#c0392b" if hr else "rgba(0,0,0,0)"
        for hr in df["high_resistance"]
    ]
    border_widths = [3 if hr else 0 for hr in df["high_resistance"]]

    fig = go.Figure(go.Bar(
        y          = df["antibiotic"],
        x          = df["pct_resistant"],
        orientation= "h",
        marker     = dict(
            color      = bar_colours,
            line       = dict(color=border_colours, width=border_widths),
        ),
        text       = df["pct_resistant"].apply(lambda v: f"{v:.1f}%"),
        textposition = "outside",
        customdata = df[["aware_category", "n_tested", "trend_direction"]].values,
        hovertemplate = (
            "<b>%{y}</b><br>"
            "AWaRe: %{customdata[0]}<br>"
            "Resistant: <b>%{x:.1f}%</b><br>"
            "N tested: %{customdata[1]}<br>"
            "Trend: %{customdata[2]}<extra></extra>"
        ),
    ))

    # Threshold reference line
    fig.add_vline(
        x             = high_resistance_threshold,
        line_dash     = "dash",
        line_color    = "#e74c3c",
        annotation_text       = f"Alert threshold ({high_resistance_threshold:.0f}%)",
        annotation_position   = "top right",
        annotation_font_color = "#e74c3c",
    )

    fig.update_layout(
        xaxis_title  = "% Resistant",
        yaxis_title  = "",
        yaxis        = dict(autorange="reversed"),
        xaxis        = dict(range=[0, max(df["pct_resistant"].max() * 1.2, high_resistance_threshold * 1.5, 30)]),
        height       = max(300, len(df) * 32 + 80),
        margin       = dict(t=30, b=50, l=180, r=80),
        showlegend   = False,
        plot_bgcolor = "#fafafa",
    )
    return fig


# ---------------------------------------------------------------------------
# PDF export
# ---------------------------------------------------------------------------

def build_antibiogram_pdf(
    df: pd.DataFrame,
    organism: str,
    sample_type: str,
    hospital_id: str = "HOSP",
    filters_meta: Optional[dict] = None,
    high_resistance_threshold: float = 20.0,
) -> bytes:
    """
    Generate a formatted PDF antibiogram report.

    Returns raw PDF bytes (pass to st.download_button with mime='application/pdf').

    Requires reportlab.  Install with: pip install reportlab>=4.0.0
    """
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.platypus import (
            Paragraph, Spacer, Table, TableStyle, SimpleDocTemplate, HRFlowable,
        )
    except ImportError as exc:
        raise ImportError(
            "reportlab is required for PDF export. "
            "Install with: pip install reportlab>=4.0.0"
        ) from exc

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize   = A4,
        topMargin  = 2 * cm,
        bottomMargin = 2 * cm,
        leftMargin = 2 * cm,
        rightMargin  = 2 * cm,
    )

    styles = getSampleStyleSheet()
    style_title = ParagraphStyle(
        "Title2",
        parent    = styles["Title"],
        fontSize  = 16,
        spaceAfter= 4,
    )
    style_sub = ParagraphStyle(
        "Sub",
        parent    = styles["Normal"],
        fontSize  = 10,
        textColor = colors.grey,
        spaceAfter= 2,
    )
    style_body = styles["Normal"]
    style_small = ParagraphStyle(
        "Small",
        parent   = styles["Normal"],
        fontSize = 7,
        textColor= colors.grey,
    )

    # ---- AWaRe colour helpers ----------------------------------------
    _rl_colours = {
        "Access":         colors.HexColor("#27ae60"),
        "Watch":          colors.HexColor("#e67e22"),
        "Reserve":        colors.HexColor("#e74c3c"),
        "Not classified": colors.HexColor("#95a5a6"),
    }

    # ---- Build flowables ---------------------------------------------
    story = []

    # Header
    story.append(Paragraph(
        f"Local Antibiogram Report — {hospital_id}",
        style_title,
    ))
    story.append(Paragraph(
        f"Organism: <b>{organism}</b> &nbsp;|&nbsp; "
        f"Sample type: <b>{sample_type}</b> &nbsp;|&nbsp; "
        f"Generated: <b>{_date.today().strftime('%d %b %Y')}</b>",
        style_sub,
    ))

    if filters_meta:
        meta_parts = []
        for k, v in filters_meta.items():
            if v and v not in ("All", "All Wards", "All Sites"):
                meta_parts.append(f"{k}: <b>{v}</b>")
        if meta_parts:
            story.append(Paragraph("Filters applied: " + " | ".join(meta_parts), style_sub))

    story.append(HRFlowable(width="100%", thickness=1, color=colors.lightgrey, spaceAfter=8))

    # ---- Table -------------------------------------------------------
    headers = ["Antibiotic", "AWaRe", "N Tested", "% Resistant", "Trend"]
    table_data = [headers]

    for _, row in df.iterrows():
        table_data.append([
            row["antibiotic"],
            row["aware_category"],
            str(int(row["n_tested"])),
            f"{row['pct_resistant']:.1f}%",
            row["trend_direction"],
        ])

    col_widths = [6 * cm, 3 * cm, 2.5 * cm, 3 * cm, 1.8 * cm]
    tbl = Table(table_data, colWidths=col_widths, repeatRows=1)

    # Base style
    tbl_style = [
        # Header row
        ("BACKGROUND",  (0, 0), (-1, 0),   colors.HexColor("#2c3e50")),
        ("TEXTCOLOR",   (0, 0), (-1, 0),   colors.white),
        ("FONTNAME",    (0, 0), (-1, 0),   "Helvetica-Bold"),
        ("FONTSIZE",    (0, 0), (-1, 0),   9),
        ("ALIGN",       (0, 0), (-1, 0),   "CENTER"),
        ("BOTTOMPADDING",(0, 0),(-1, 0),   6),
        # Data rows
        ("FONTSIZE",    (0, 1), (-1, -1),  8),
        ("ROWBACKGROUNDS",(0, 1),(-1, -1), [colors.white, colors.HexColor("#f9f9f9")]),
        ("ALIGN",       (2, 1), (-1, -1),  "CENTER"),
        ("GRID",        (0, 0), (-1, -1),  0.25, colors.HexColor("#dddddd")),
        ("LEFTPADDING", (0, 0), (-1, -1),  5),
        ("RIGHTPADDING",(0, 0), (-1, -1),  5),
    ]

    # AWaRe category cell colouring + high-resistance row highlight
    for i, (_, row) in enumerate(df.iterrows(), start=1):
        aware_cat = row["aware_category"]
        col = _rl_colours.get(aware_cat, colors.HexColor("#95a5a6"))
        # Colour the AWaRe cell text
        tbl_style.append(("TEXTCOLOR", (1, i), (1, i), col))
        tbl_style.append(("FONTNAME",  (1, i), (1, i), "Helvetica-Bold"))
        # High-resistance: tint entire row pale red
        if row["high_resistance"]:
            tbl_style.append(
                ("BACKGROUND", (0, i), (-1, i), colors.HexColor("#fdecea"))
            )
            tbl_style.append(
                ("TEXTCOLOR", (3, i), (3, i), colors.HexColor("#c0392b"))
            )
            tbl_style.append(
                ("FONTNAME", (3, i), (3, i), "Helvetica-Bold")
            )

    tbl.setStyle(TableStyle(tbl_style))
    story.append(tbl)
    story.append(Spacer(1, 0.4 * cm))

    # ---- Legend & footer ---------------------------------------------
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.lightgrey))
    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph(
        f"<b>Colour coding:</b> "
        f"<font color='#27ae60'>■ Access</font> &nbsp; "
        f"<font color='#e67e22'>■ Watch</font> &nbsp; "
        f"<font color='#e74c3c'>■ Reserve</font>",
        style_body,
    ))
    story.append(Paragraph(
        f"Rows highlighted in red: % Resistant > {high_resistance_threshold:.0f}% "
        f"(configurable threshold).",
        style_small,
    ))
    story.append(Spacer(1, 0.15 * cm))
    story.append(Paragraph(
        "Trends: ↑ increased resistance vs prior period &nbsp;|&nbsp; "
        "↓ decreased &nbsp;|&nbsp; → stable (±2 pp).",
        style_small,
    ))
    story.append(Spacer(1, 0.15 * cm))
    story.append(Paragraph(
        "<b>Disclaimer:</b> For professional use only. This tool does not replace "
        "clinical judgment. Results are predictive only and must be reviewed by a "
        "qualified clinician.",
        style_small,
    ))

    doc.build(story)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Filename helper
# ---------------------------------------------------------------------------

def antibiogram_pdf_filename(
    organism: str,
    sample_type: str,
) -> str:
    """Return a sanitised PDF filename."""
    def _slug(s: str) -> str:
        return s.strip().replace(" ", "_").replace("/", "-")

    today = _date.today().strftime("%Y-%m-%d")
    return f"Antibiogram_{_slug(organism)}_{_slug(sample_type)}_{today}.pdf"
