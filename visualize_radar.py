"""
visualize_radar.py
------------------
Visualization and reporting for the Syracuse Blight Detection system.

Generates:
1. Radar (spider) chart  – mean risk sub-factor scores per neighborhood
2. Geospatial map        – property-level choropleth (HTML, via Folium)
3. Bar chart             – neighborhood risk score ranking
4. Risk tier pie chart   – citywide distribution

All outputs are saved to the Reports/ directory.
"""

import logging
import os
import warnings

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for file output

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
import folium
from folium.plugins import MarkerCluster

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

REPORTS_DIR = os.path.join(os.path.dirname(__file__), "Reports")

# Color palette for risk tiers
TIER_COLORS = {
    "Critical": "#d73027",
    "High":     "#fc8d59",
    "Moderate": "#fee08b",
    "Low":      "#91cf60",
}

# Sub-factor columns used in the radar chart (must exist in scored DataFrame)
RADAR_FACTORS = {
    "Structural\nDamage":   "structural_damage_score_scaled",
    "Code\nViolations":     "code_violations_scaled",
    "Tax\nDelinquency":     "tax_delinquency_score",
    "Vacancy":              "vacant",
    "Building\nAge":        "building_age_scaled",
    "Inspection\nLag":      "inspection_lag_cat_norm",
    "Complaints":           "complaints_12mo_scaled",
}


# ---------------------------------------------------------------------------
# Radar chart
# ---------------------------------------------------------------------------

def plot_radar_chart(scored_df: pd.DataFrame, top_n: int = 5) -> str:
    """Create a radar/spider chart comparing the top *top_n* neighborhoods.

    Parameters
    ----------
    scored_df : pd.DataFrame
        Property-level dataset with risk sub-scores.
    top_n : int
        Number of highest-risk neighborhoods to include.

    Returns
    -------
    str
        File path of the saved PNG.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)

    # Average sub-factor scores per neighborhood
    factor_cols = list(RADAR_FACTORS.values())
    available = [c for c in factor_cols if c in scored_df.columns]
    factor_labels = [lbl for lbl, col in RADAR_FACTORS.items() if col in available]

    neighborhood_means = (
        scored_df.groupby("neighborhood")[available + ["risk_score"]]
        .mean()
        .reset_index()
        .sort_values("risk_score", ascending=False)
        .head(top_n)
    )

    n_factors = len(available)
    angles = np.linspace(0, 2 * np.pi, n_factors, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw={"polar": True})
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    colors = plt.cm.tab10(np.linspace(0, 1, len(neighborhood_means)))

    for (_, row), color in zip(neighborhood_means.iterrows(), colors):
        values = [row[col] for col in available]
        values += values[:1]
        ax.plot(angles, values, linewidth=2, color=color, label=row["neighborhood"])
        ax.fill(angles, values, alpha=0.15, color=color)

    # Gridlines and labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(factor_labels, color="white", fontsize=10)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], color="#aaaaaa", fontsize=8)
    ax.set_ylim(0, 1)
    ax.spines["polar"].set_color("#333366")
    ax.grid(color="#333366", linewidth=0.8)

    legend = ax.legend(
        loc="upper right",
        bbox_to_anchor=(1.35, 1.15),
        framealpha=0.3,
        labelcolor="white",
        fontsize=9,
    )
    legend.get_frame().set_edgecolor("#555555")

    ax.set_title(
        "Blight Risk Factors by Neighborhood\n(Top Neighborhoods)",
        color="white",
        fontsize=14,
        pad=20,
    )

    out_path = os.path.join(REPORTS_DIR, "radar_chart.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Radar chart saved to %s", out_path)
    return out_path


# ---------------------------------------------------------------------------
# Geospatial map
# ---------------------------------------------------------------------------

def plot_geospatial_map(scored_df: pd.DataFrame) -> str:
    """Create an interactive Folium map with property-level risk markers.

    Parameters
    ----------
    scored_df : pd.DataFrame
        Property-level dataset that includes ``latitude``, ``longitude``,
        ``risk_score``, and ``risk_tier`` columns.

    Returns
    -------
    str
        File path of the saved HTML map.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)

    center_lat = scored_df["latitude"].mean()
    center_lon = scored_df["longitude"].mean()

    m = folium.Map(location=[center_lat, center_lon], zoom_start=13, tiles="CartoDB dark_matter")

    cluster = MarkerCluster(name="Properties").add_to(m)

    for _, row in scored_df.iterrows():
        color = TIER_COLORS.get(row["risk_tier"], "#888888")
        popup_html = (
            f"<b>Parcel:</b> {row['parcel_id']}<br>"
            f"<b>Neighborhood:</b> {row['neighborhood']}<br>"
            f"<b>Type:</b> {row['property_type']}<br>"
            f"<b>Risk Score:</b> {row['risk_score']:.1f}<br>"
            f"<b>Risk Tier:</b> {row['risk_tier']}<br>"
            f"<b>Vacant:</b> {'Yes' if row['vacant'] else 'No'}<br>"
            f"<b>Tax Delinquent:</b> {'Yes' if row['tax_delinquent'] else 'No'}"
        )
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=5,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.8,
            popup=folium.Popup(popup_html, max_width=250),
        ).add_to(cluster)

    # Legend
    legend_html = """
    <div style="position: fixed; bottom: 30px; left: 30px; z-index: 1000;
                background-color: rgba(0,0,0,0.75); padding: 12px;
                border-radius: 8px; color: white; font-size: 13px;">
      <b>Blight Risk Tier</b><br>
      <span style="color:#d73027;">&#9679;</span> Critical<br>
      <span style="color:#fc8d59;">&#9679;</span> High<br>
      <span style="color:#fee08b;">&#9679;</span> Moderate<br>
      <span style="color:#91cf60;">&#9679;</span> Low
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    out_path = os.path.join(REPORTS_DIR, "geospatial_map.html")
    m.save(out_path)
    logger.info("Geospatial map saved to %s", out_path)
    return out_path


# ---------------------------------------------------------------------------
# Bar chart – neighborhood ranking
# ---------------------------------------------------------------------------

def plot_neighborhood_bar(summary_df: pd.DataFrame) -> str:
    """Horizontal bar chart of mean risk scores by neighborhood.

    Parameters
    ----------
    summary_df : pd.DataFrame
        Neighborhood summary from :func:`risk_engine.summarise_by_neighborhood`.

    Returns
    -------
    str
        File path of the saved PNG.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)

    df = summary_df.sort_values("mean_risk_score")
    colors = [
        TIER_COLORS["Critical"] if s >= 75 else
        TIER_COLORS["High"] if s >= 50 else
        TIER_COLORS["Moderate"] if s >= 25 else
        TIER_COLORS["Low"]
        for s in df["mean_risk_score"]
    ]

    fig, ax = plt.subplots(figsize=(10, max(4, len(df) * 0.55)))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    bars = ax.barh(df["neighborhood"], df["mean_risk_score"], color=colors, edgecolor="none", height=0.7)

    # Value labels
    for bar in bars:
        w = bar.get_width()
        ax.text(
            w + 0.5, bar.get_y() + bar.get_height() / 2,
            f"{w:.1f}",
            va="center", ha="left", color="white", fontsize=9,
        )

    ax.set_xlim(0, 105)
    ax.set_xlabel("Mean Risk Score (0–100)", color="white")
    ax.set_title("Neighborhood Blight Risk Ranking", color="white", fontsize=13)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444466")
    ax.axvline(75, color=TIER_COLORS["Critical"], linewidth=0.8, linestyle="--", alpha=0.6)
    ax.axvline(50, color=TIER_COLORS["High"],     linewidth=0.8, linestyle="--", alpha=0.6)
    ax.axvline(25, color=TIER_COLORS["Moderate"], linewidth=0.8, linestyle="--", alpha=0.6)

    plt.tight_layout()
    out_path = os.path.join(REPORTS_DIR, "neighborhood_risk_bar.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Neighborhood bar chart saved to %s", out_path)
    return out_path


# ---------------------------------------------------------------------------
# Pie chart – risk tier distribution
# ---------------------------------------------------------------------------

def plot_risk_tier_pie(scored_df: pd.DataFrame) -> str:
    """Pie chart of citywide risk-tier distribution.

    Parameters
    ----------
    scored_df : pd.DataFrame
        Property-level dataset with a ``risk_tier`` column.

    Returns
    -------
    str
        File path of the saved PNG.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)

    tier_counts = scored_df["risk_tier"].value_counts()
    ordered = ["Critical", "High", "Moderate", "Low"]
    counts = [tier_counts.get(t, 0) for t in ordered]
    colors = [TIER_COLORS[t] for t in ordered]
    explode = [0.05 if t in ("Critical", "High") else 0 for t in ordered]

    fig, ax = plt.subplots(figsize=(7, 7))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#1a1a2e")

    wedges, texts, autotexts = ax.pie(
        counts,
        labels=ordered,
        colors=colors,
        explode=explode,
        autopct="%1.1f%%",
        startangle=140,
        textprops={"color": "white"},
    )
    for at in autotexts:
        at.set_color("black")
        at.set_fontsize(10)

    ax.set_title("Citywide Blight Risk Tier Distribution", color="white", fontsize=13)

    out_path = os.path.join(REPORTS_DIR, "risk_tier_pie.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Risk tier pie chart saved to %s", out_path)
    return out_path


# ---------------------------------------------------------------------------
# Orchestration helper
# ---------------------------------------------------------------------------

def generate_all_visualizations(scored_df: pd.DataFrame, summary_df: pd.DataFrame) -> list[str]:
    """Generate all charts and the geospatial map.

    Returns
    -------
    list[str]
        Paths to every generated file.
    """
    outputs = []
    outputs.append(plot_radar_chart(scored_df))
    outputs.append(plot_geospatial_map(scored_df))
    outputs.append(plot_neighborhood_bar(summary_df))
    outputs.append(plot_risk_tier_pie(scored_df))
    return outputs


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    sys.path.insert(0, os.path.dirname(__file__))
    from data_ingestion import load_data
    from data_processing import process_data
    from risk_engine import compute_risk_scores, summarise_by_neighborhood

    raw = load_data()
    processed = process_data(raw, save=True)
    scored = compute_risk_scores(processed)
    summary = summarise_by_neighborhood(scored)

    outputs = generate_all_visualizations(scored, summary)
    print("\nGenerated visualizations:")
    for path in outputs:
        print(f"  {path}")
