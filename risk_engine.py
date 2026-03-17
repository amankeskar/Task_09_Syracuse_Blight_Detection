"""
Syracuse Blight Radar — Risk Engine

Computes a **Blight Risk Score** (0.0 – 1.0) for every property that
appears in the Code Violations dataset.

Score components
----------------
1. **Open violation count**  (weight 0.4)
   Normalised against the maximum observed count across all properties.

2. **Age of oldest open violation** in days  (weight 0.3)
   Normalised against the maximum observed age.

3. **Structural keyword flag**  (weight 0.3)
   1.0 if *any* open violation description contains a structural
   keyword, 0.0 otherwise.

The final score is the weighted sum, clamped to [0.0, 1.0].
"""

from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

# ── Configurable constants ───────────────────────────────────────────────────

WEIGHTS = {
    "open_violation_count": 0.4,
    "oldest_violation_age": 0.3,
    "structural_flag": 0.3,
}

# Keywords (case-insensitive) that indicate structural deterioration
STRUCTURAL_KEYWORDS: list[str] = [
    "structural",
    "foundation",
    "roof",
    "collapse",
    "collapsing",
    "load-bearing",
    "load bearing",
    "unsafe structure",
    "deteriorat",          # catches deteriorated / deteriorating
    "condemned",
    "demolition",
    "hazardous building",
    "wall crack",
    "bearing wall",
    "fire damage",
    "fire escape",
]

# Pre-compile a single regex for speed
_STRUCTURAL_RE = re.compile(
    "|".join(re.escape(kw) for kw in STRUCTURAL_KEYWORDS),
    flags=re.IGNORECASE,
)

OUTPUT_DIR = Path("data")
TOP_N = 100


# ── Helper functions ─────────────────────────────────────────────────────────

def _has_structural_keyword(text: str | None) -> bool:
    """Return True if *text* contains any structural keyword."""
    if not text or not isinstance(text, str):
        return False
    return bool(_STRUCTURAL_RE.search(text))


def _safe_parse_date(date_str: str | None) -> datetime | None:
    """Best-effort parse of a date string coming from the SODA API."""
    if not date_str or not isinstance(date_str, str):
        return None
    # SODA dates typically arrive as ISO-8601 or "YYYY-MM-DDTHH:MM:SS.000"
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(date_str.strip(), fmt)
        except ValueError:
            continue
    return None


# ── Core scoring logic ───────────────────────────────────────────────────────

def compute_blight_scores(merged_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-property Blight Risk Scores from a merged violations
    DataFrame (output of ``data_processing.merge_violations_with_vacant``).

    Parameters
    ----------
    merged_df : pd.DataFrame
        Must contain at least:
        ``address_clean``, ``sbl_clean``, ``status_type_name``,
        ``open_date``, ``violation``.

    Returns
    -------
    pd.DataFrame
        One row per property with columns:
        ``address_clean``, ``sbl_clean``, ``Neighborhood``,
        ``is_vacant``, ``open_violation_count``,
        ``oldest_violation_days``, ``has_structural``,
        ``blight_risk_score``.
    """
    df = merged_df.copy()

    # ── 1. Filter to OPEN violations only ────────────────────────────────
    df["_is_open"] = df["status_type_name"].str.strip().str.upper() == "OPEN"

    # ── 2. Parse open_date → days since today ────────────────────────────
    now = datetime.now()
    df["_open_dt"] = df["open_date"].apply(_safe_parse_date)
    df["_age_days"] = df["_open_dt"].apply(
        lambda dt: (now - dt).days if dt is not None else 0
    )

    # ── 3. Structural keyword flag per row ───────────────────────────────
    df["_structural"] = df["violation"].apply(_has_structural_keyword)

    # ── 4. Aggregate to property level ───────────────────────────────────
    #    Group by the composite key (sbl_clean + address_clean).
    open_only = df[df["_is_open"]]

    property_agg = (
        open_only
        .groupby(["sbl_clean", "address_clean"], dropna=False)
        .agg(
            open_violation_count=("_is_open", "sum"),
            oldest_violation_days=("_age_days", "max"),
            has_structural=("_structural", "any"),
        )
        .reset_index()
    )

    # Bring along useful contextual columns from the first occurrence
    context_cols = ["sbl_clean", "address_clean", "Neighborhood", "is_vacant",
                    "Latitude", "Longitude"]
    context_cols = [c for c in context_cols if c in df.columns]
    context = df.drop_duplicates(subset=["sbl_clean", "address_clean"])[context_cols]
    property_agg = property_agg.merge(context, on=["sbl_clean", "address_clean"], how="left")

    # ── 5. Normalise each component to [0, 1] ───────────────────────────
    max_count = property_agg["open_violation_count"].max()
    max_age = property_agg["oldest_violation_days"].max()

    property_agg["_norm_count"] = (
        property_agg["open_violation_count"] / max_count if max_count > 0 else 0.0
    )
    property_agg["_norm_age"] = (
        property_agg["oldest_violation_days"] / max_age if max_age > 0 else 0.0
    )
    property_agg["_norm_structural"] = property_agg["has_structural"].astype(float)

    # ── 6. Weighted sum → Blight Risk Score ──────────────────────────────
    property_agg["blight_risk_score"] = (
        WEIGHTS["open_violation_count"] * property_agg["_norm_count"]
        + WEIGHTS["oldest_violation_age"] * property_agg["_norm_age"]
        + WEIGHTS["structural_flag"] * property_agg["_norm_structural"]
    ).clip(0.0, 1.0).round(4)

    # Drop internal columns
    property_agg.drop(
        columns=[c for c in property_agg.columns if c.startswith("_")],
        inplace=True,
    )

    return property_agg.sort_values("blight_risk_score", ascending=False).reset_index(drop=True)


# ── CSV export ───────────────────────────────────────────────────────────────

def export_top_properties(
    scored_df: pd.DataFrame,
    top_n: int = TOP_N,
    output_dir: Path | str = OUTPUT_DIR,
    filename: str = "top_blight_risk_properties.csv",
) -> Path:
    """
    Write the top-*n* highest-risk properties to a CSV file.

    Parameters
    ----------
    scored_df : pd.DataFrame
        Output of :func:`compute_blight_scores`.
    top_n : int
        Number of rows to export (default 100).
    output_dir : Path or str
        Directory for the CSV (created automatically).
    filename : str
        Name of the output CSV file.

    Returns
    -------
    Path
        Absolute path to the written CSV.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / filename

    top = scored_df.head(top_n)
    top.to_csv(out_path, index=False)
    print(f"📄 Exported {len(top)} properties → {out_path.resolve()}")
    return out_path


# ── Quick smoke test ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    from data_ingestion import SyracuseDataClient
    from data_processing import merge_violations_with_vacant

    # Fetch data
    with SyracuseDataClient() as syr:
        violations_raw = syr.get_code_violations()
        vacant_raw = syr.get_vacant_properties()

    # Clean & merge
    merged = merge_violations_with_vacant(violations_raw, vacant_raw)

    # Score
    scored = compute_blight_scores(merged)
    print(f"\nScored {len(scored):,} properties.")
    print(scored[["address_clean", "open_violation_count",
                   "oldest_violation_days", "has_structural",
                   "blight_risk_score"]].head(15))

    # Export
    csv_path = export_top_properties(scored)
    print(f"\n✅ Done — see {csv_path}")
