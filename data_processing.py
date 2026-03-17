"""
data_processing.py
------------------
Data cleaning and transformation for the Syracuse Blight Detection system.

Responsibilities:
- Impute or drop missing values
- Normalise numeric features to [0, 1]
- Engineer derived risk-factor columns used by the risk engine
"""

import logging
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)

PROCESSED_DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "processed")
PROCESSED_DATA_FILE = os.path.join(PROCESSED_DATA_DIR, "property_data_processed.csv")

# Columns that must be present in the raw dataset
REQUIRED_COLUMNS = [
    "parcel_id",
    "neighborhood",
    "property_type",
    "latitude",
    "longitude",
    "year_built",
    "assessed_value_usd",
    "code_violations",
    "tax_delinquent",
    "years_delinquent",
    "vacant",
    "days_since_inspection",
    "structural_damage_score",
    "complaints_12mo",
    "owner_occupied",
]

# Numeric columns that will be scaled to [0, 1]
NUMERIC_FEATURES = [
    "building_age",
    "assessed_value_usd",
    "code_violations",
    "years_delinquent",
    "days_since_inspection",
    "structural_damage_score",
    "complaints_12mo",
]


def _validate_columns(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Raw dataset is missing required columns: {missing}")


def _impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill or drop missing values."""
    df = df.copy()

    # Numeric: fill with column median
    for col in NUMERIC_FEATURES + ["year_built"]:
        if col in df.columns and df[col].isnull().any():
            median_val = df[col].median()
            n_missing = df[col].isnull().sum()
            df[col] = df[col].fillna(median_val)
            logger.debug("Imputed %d nulls in '%s' with median %.2f", n_missing, col, median_val)

    # Drop any remaining rows with null geographic coordinates
    before = len(df)
    df = df.dropna(subset=["latitude", "longitude"])
    dropped = before - len(df)
    if dropped:
        logger.warning("Dropped %d rows with missing coordinates.", dropped)

    return df


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived columns used by the risk engine."""
    df = df.copy()
    current_year = 2025

    # Age of building in years
    df["building_age"] = current_year - df["year_built"]

    # Inspection lag category (0=recent, 1=moderate, 2=overdue)
    df["inspection_lag_cat"] = pd.cut(
        df["days_since_inspection"],
        bins=[-1, 180, 730, np.inf],
        labels=[0, 1, 2],
    ).astype(int)

    # Composite stress indicator: tax delinquency AND vacancy
    df["high_stress"] = ((df["tax_delinquent"] == 1) & (df["vacant"] == 1)).astype(int)

    return df


def _scale_features(df: pd.DataFrame) -> pd.DataFrame:
    """Min-max scale selected numeric features to [0, 1]."""
    df = df.copy()
    scaler = MinMaxScaler()
    cols_to_scale = [c for c in NUMERIC_FEATURES if c in df.columns]
    scaled_col_names = [f"{c}_scaled" for c in cols_to_scale]
    df[scaled_col_names] = scaler.fit_transform(df[cols_to_scale])
    return df


def process_data(df: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    """Clean, engineer, and scale property data.

    Parameters
    ----------
    df : pd.DataFrame
        Raw property dataset returned by :func:`data_ingestion.load_data`.
    save : bool
        If *True*, persist the processed DataFrame to disk.

    Returns
    -------
    pd.DataFrame
        Cleaned and feature-enriched dataset ready for risk scoring.
    """
    logger.info("Processing %d rows of raw data …", len(df))

    _validate_columns(df)
    df = _impute_missing(df)
    df = _engineer_features(df)
    df = _scale_features(df)

    logger.info("Processing complete: %d rows × %d columns", *df.shape)

    if save:
        os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
        df.to_csv(PROCESSED_DATA_FILE, index=False)
        logger.info("Processed data saved to %s", PROCESSED_DATA_FILE)

    return df


if __name__ == "__main__":
    from data_ingestion import load_data

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raw = load_data()
    processed = process_data(raw)
    print(processed[["parcel_id", "building_age", "inspection_lag_cat", "high_stress"]].head())
