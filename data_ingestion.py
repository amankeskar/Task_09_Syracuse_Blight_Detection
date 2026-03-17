"""
data_ingestion.py
-----------------
Data collection and loading for the Syracuse Blight Detection system.

Provides utilities to:
- Generate or load synthetic/real property datasets for Syracuse, NY
- Persist raw data to the local filesystem for downstream processing
"""

import os
import logging
import random
from typing import Optional

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

RAW_DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "raw")
RAW_DATA_FILE = os.path.join(RAW_DATA_DIR, "property_data.csv")

# Syracuse, NY approximate bounding box
LAT_MIN, LAT_MAX = 43.01, 43.09
LON_MIN, LON_MAX = -76.22, -76.08

NEIGHBORHOODS = [
    "Near Westside",
    "Near Eastside",
    "Northside",
    "Southside",
    "Southwest",
    "University Hill",
    "Brighton",
    "Valley",
    "Far Eastside",
    "Skunk City",
]

PROPERTY_TYPES = ["Single Family", "Multi Family", "Commercial", "Vacant Land", "Mixed Use"]


# ---------------------------------------------------------------------------
# Synthetic data generator
# ---------------------------------------------------------------------------

def _generate_synthetic_dataset(n_records: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic property dataset for Syracuse, NY.

    Parameters
    ----------
    n_records : int
        Number of property records to generate.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Synthetic property dataset.
    """
    rng = np.random.default_rng(seed)
    random.seed(seed)

    parcel_ids = [f"SYR-{str(i).zfill(6)}" for i in range(1, n_records + 1)]
    neighborhoods = rng.choice(NEIGHBORHOODS, size=n_records)
    property_types = rng.choice(PROPERTY_TYPES, size=n_records, p=[0.45, 0.25, 0.1, 0.1, 0.1])

    latitudes = rng.uniform(LAT_MIN, LAT_MAX, size=n_records)
    longitudes = rng.uniform(LON_MIN, LON_MAX, size=n_records)

    # Year built: older buildings more likely to be blighted
    year_built = rng.integers(1900, 2020, size=n_records)

    # Assessed value ($k)
    assessed_value = rng.uniform(20, 300, size=n_records)

    # Number of code violations (0-15)
    code_violations = rng.integers(0, 16, size=n_records)

    # Tax delinquency flag
    tax_delinquent = rng.choice([0, 1], size=n_records, p=[0.7, 0.3])

    # Years of tax delinquency
    years_delinquent = np.where(tax_delinquent, rng.integers(1, 10, size=n_records), 0)

    # Vacancy flag
    vacant = rng.choice([0, 1], size=n_records, p=[0.75, 0.25])

    # Days since last inspection
    days_since_inspection = rng.integers(0, 1825, size=n_records)

    # Structural damage score (0-10)
    structural_damage = rng.uniform(0, 10, size=n_records)

    # Number of 311 complaints in the last 12 months
    complaints_12mo = rng.integers(0, 20, size=n_records)

    # Owner-occupied flag
    owner_occupied = rng.choice([0, 1], size=n_records, p=[0.4, 0.6])

    # Introduce a few nulls to simulate real-world messiness
    # Convert integer arrays to float so they can hold NaN
    days_since_inspection = days_since_inspection.astype(float)
    for col_data in [structural_damage, assessed_value, days_since_inspection]:
        null_idx = rng.choice(n_records, size=int(0.05 * n_records), replace=False)
        col_data[null_idx] = np.nan

    df = pd.DataFrame(
        {
            "parcel_id": parcel_ids,
            "neighborhood": neighborhoods,
            "property_type": property_types,
            "latitude": latitudes,
            "longitude": longitudes,
            "year_built": year_built,
            "assessed_value_usd": assessed_value * 1_000,
            "code_violations": code_violations,
            "tax_delinquent": tax_delinquent,
            "years_delinquent": years_delinquent,
            "vacant": vacant,
            "days_since_inspection": days_since_inspection,
            "structural_damage_score": structural_damage,
            "complaints_12mo": complaints_12mo,
            "owner_occupied": owner_occupied,
        }
    )
    return df


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_data(
    source: Optional[str] = None,
    n_records: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """Load property data for Syracuse.

    If *source* is the path to an existing CSV file, it is read directly.
    Otherwise a synthetic dataset is generated and cached locally so that
    subsequent calls without a *source* argument reuse the same file.

    Parameters
    ----------
    source : str, optional
        Path to a CSV file. When *None* the function either reads the cached
        synthetic file or generates a new one.
    n_records : int
        Number of records to generate when creating a synthetic dataset.
    seed : int
        Random seed used for synthetic data generation.

    Returns
    -------
    pd.DataFrame
        Raw property dataset.
    """
    if source and os.path.exists(source):
        logger.info("Loading data from %s", source)
        df = pd.read_csv(source)
    elif os.path.exists(RAW_DATA_FILE):
        logger.info("Loading cached raw data from %s", RAW_DATA_FILE)
        df = pd.read_csv(RAW_DATA_FILE)
    else:
        logger.info("Generating synthetic dataset with %d records (seed=%d)", n_records, seed)
        df = _generate_synthetic_dataset(n_records=n_records, seed=seed)
        os.makedirs(RAW_DATA_DIR, exist_ok=True)
        df.to_csv(RAW_DATA_FILE, index=False)
        logger.info("Synthetic dataset saved to %s", RAW_DATA_FILE)

    logger.info("Dataset loaded: %d rows × %d columns", *df.shape)
    return df


if __name__ == "__main__":
    data = load_data()
    print(data.head())
    print(data.dtypes)
