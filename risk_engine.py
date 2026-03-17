"""
risk_engine.py
--------------
Risk assessment and blight detection for the Syracuse Blight Detection system.

The engine assigns each property a composite **blight risk score** (0–100)
derived from weighted sub-scores covering:

  - Structural condition
  - Code violations
  - Tax delinquency
  - Vacancy status
  - Building age
  - Inspection recency
  - Community complaints

Properties are then labelled with one of four risk tiers:
  Low | Moderate | High | Critical
"""

import logging
import os

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REPORTS_DIR = os.path.join(os.path.dirname(__file__), "Reports")

# ---------------------------------------------------------------------------
# Sub-score weights (must sum to 1.0)
# ---------------------------------------------------------------------------
WEIGHTS = {
    "structural_damage_score_scaled": 0.25,
    "code_violations_scaled": 0.20,
    "tax_delinquency_score": 0.15,
    "vacant": 0.15,
    "building_age_scaled": 0.10,
    "inspection_lag_cat_norm": 0.08,
    "complaints_12mo_scaled": 0.07,
}

# ---------------------------------------------------------------------------
# Risk tier thresholds
# ---------------------------------------------------------------------------
RISK_TIERS = [
    (75, "Critical"),
    (50, "High"),
    (25, "Moderate"),
    (0,  "Low"),
]


def _compute_tax_delinquency_score(df: pd.DataFrame) -> pd.Series:
    """Combine the binary flag and years-delinquent into a single [0,1] score."""
    years_norm = df["years_delinquent_scaled"] if "years_delinquent_scaled" in df.columns else (
        df["years_delinquent"] / df["years_delinquent"].max().clip(lower=1)
    )
    # Weighted blend: flag contributes 50 %, years of delinquency 50 %
    score = 0.5 * df["tax_delinquent"] + 0.5 * years_norm
    return score.clip(0, 1)


def _assign_risk_tier(score: float) -> str:
    for threshold, label in RISK_TIERS:
        if score >= threshold:
            return label
    return "Low"


def compute_risk_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate blight risk scores for every property in *df*.

    Parameters
    ----------
    df : pd.DataFrame
        Processed dataset returned by :func:`data_processing.process_data`.

    Returns
    -------
    pd.DataFrame
        Input DataFrame enriched with:
        - ``tax_delinquency_score``       combined delinquency sub-score [0,1]
        - ``inspection_lag_cat_norm``     normalised inspection-lag category [0,1]
        - ``risk_score``                  composite score 0–100
        - ``risk_tier``                   Low / Moderate / High / Critical
    """
    df = df.copy()

    # Derived sub-scores not already present from processing
    df["tax_delinquency_score"] = _compute_tax_delinquency_score(df)
    df["inspection_lag_cat_norm"] = df["inspection_lag_cat"] / 2.0  # categories 0/1/2 → 0/0.5/1

    # Composite risk score (0–100)
    raw_score = sum(
        df[col] * weight for col, weight in WEIGHTS.items() if col in df.columns
    )
    df["risk_score"] = (raw_score * 100).clip(0, 100)

    # Risk tier label
    df["risk_tier"] = df["risk_score"].apply(_assign_risk_tier)

    logger.info(
        "Risk scores computed. Tier distribution:\n%s",
        df["risk_tier"].value_counts().to_string(),
    )
    return df


def summarise_by_neighborhood(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate risk metrics by neighborhood.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with risk scores (output of :func:`compute_risk_scores`).

    Returns
    -------
    pd.DataFrame
        One row per neighborhood with mean risk score, counts by tier, and
        the proportion of high/critical properties.
    """
    agg = (
        df.groupby("neighborhood")
        .agg(
            n_properties=("parcel_id", "count"),
            mean_risk_score=("risk_score", "mean"),
            median_risk_score=("risk_score", "median"),
            n_vacant=("vacant", "sum"),
            n_tax_delinquent=("tax_delinquent", "sum"),
            n_code_violations=("code_violations", "sum"),
        )
        .reset_index()
    )

    # Proportion of High + Critical properties
    high_crit = df[df["risk_tier"].isin(["High", "Critical"])]
    hc_counts = high_crit.groupby("neighborhood").size().rename("n_high_critical")
    agg = agg.merge(hc_counts, on="neighborhood", how="left").fillna({"n_high_critical": 0})
    agg["pct_high_critical"] = (agg["n_high_critical"] / agg["n_properties"] * 100).round(1)
    agg = agg.sort_values("mean_risk_score", ascending=False).reset_index(drop=True)
    return agg


def generate_report(df: pd.DataFrame, summary: pd.DataFrame) -> str:
    """Write a plain-text summary report and return its file path.

    Parameters
    ----------
    df : pd.DataFrame
        Full property-level dataset with risk scores.
    summary : pd.DataFrame
        Neighborhood-level summary table.

    Returns
    -------
    str
        Path to the saved report file.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    report_path = os.path.join(REPORTS_DIR, "blight_risk_summary.txt")

    total = len(df)
    tier_counts = df["risk_tier"].value_counts()

    lines = [
        "=" * 60,
        "  SYRACUSE BLIGHT DETECTION — RISK SUMMARY REPORT",
        "=" * 60,
        "",
        f"Total properties analysed : {total}",
        f"Mean risk score           : {df['risk_score'].mean():.1f} / 100",
        "",
        "Risk Tier Distribution:",
    ]
    for tier in ["Critical", "High", "Moderate", "Low"]:
        count = tier_counts.get(tier, 0)
        pct = count / total * 100
        lines.append(f"  {tier:<10} {count:>5}  ({pct:.1f}%)")

    lines += [
        "",
        "Top 5 Highest-Risk Neighborhoods:",
        "-" * 40,
    ]
    for _, row in summary.head(5).iterrows():
        lines.append(
            f"  {row['neighborhood']:<20} avg score={row['mean_risk_score']:.1f}"
            f"  high/critical={row['pct_high_critical']:.1f}%"
        )

    lines += [
        "",
        "Neighborhood Summary (all):",
        summary.to_string(index=False),
        "",
        "=" * 60,
    ]

    report_text = "\n".join(lines)
    with open(report_path, "w") as fh:
        fh.write(report_text)

    logger.info("Report saved to %s", report_path)
    return report_path


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    sys.path.insert(0, os.path.dirname(__file__))
    from data_ingestion import load_data
    from data_processing import process_data

    raw = load_data()
    processed = process_data(raw, save=True)
    scored = compute_risk_scores(processed)
    summary = summarise_by_neighborhood(scored)
    report_path = generate_report(scored, summary)
    print(f"\nReport written to: {report_path}")
    print(scored[["parcel_id", "neighborhood", "risk_score", "risk_tier"]].head(10))
