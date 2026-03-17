"""
Syracuse Blight Radar — Data Ingestion Module

Fetches Code Violations and Vacant Property Registry data from the
City of Syracuse Open Data portal (data.syr.gov) using the SODA API.
"""

import os

import pandas as pd
from dotenv import load_dotenv
from sodapy import Socrata

# Load environment variables from .env
load_dotenv()

# ── Socrata / SODA API configuration ─────────────────────────────────────────
DOMAIN = "data.syr.gov"

# Dataset identifiers (ArcGIS Hub SODA-compatible IDs)
DATASETS = {
    "code_violations": "107745f070b049feb38273a7ab200487_0",
    "vacant_properties": "c23882a4f7904747ab7a4cab637d912d_0",
}

DEFAULT_LIMIT = 50_000  # max rows per request (adjust to stay within API caps)


class SyracuseDataClient:
    """Client for pulling open data from data.syr.gov via the SODA API."""

    def __init__(self, app_token: str | None = None, timeout: int = 30):
        """
        Parameters
        ----------
        app_token : str, optional
            Socrata application token.  Falls back to the APP_TOKEN
            environment variable loaded from .env.
        timeout : int
            Request timeout in seconds.
        """
        self.app_token = app_token or os.getenv("APP_TOKEN")
        if not self.app_token:
            raise EnvironmentError(
                "APP_TOKEN is not set. Add it to your .env file or pass it directly."
            )
        self.client = Socrata(DOMAIN, self.app_token, timeout=timeout)

    # ── core fetch method ────────────────────────────────────────────────────
    def fetch_dataset(
        self,
        dataset_key: str,
        limit: int = DEFAULT_LIMIT,
        where: str | None = None,
        order: str | None = None,
    ) -> pd.DataFrame:
        """
        Fetch records from a named dataset and return a DataFrame.

        Parameters
        ----------
        dataset_key : str
            A key from the DATASETS dict (e.g. "code_violations").
        limit : int
            Maximum number of rows to retrieve (controls API pagination).
        where : str, optional
            SoQL WHERE clause for server-side filtering,
            e.g. "status_type_name='Open'".
        order : str, optional
            SoQL ORDER BY clause, e.g. "open_date DESC".

        Returns
        -------
        pd.DataFrame
        """
        dataset_id = DATASETS.get(dataset_key)
        if dataset_id is None:
            raise ValueError(
                f"Unknown dataset key '{dataset_key}'. "
                f"Available keys: {list(DATASETS.keys())}"
            )

        kwargs: dict = {"limit": limit}
        if where:
            kwargs["where"] = where
        if order:
            kwargs["order"] = order

        print(f"⏳ Fetching up to {limit:,} rows from '{dataset_key}' …")
        records = self.client.get(dataset_id, **kwargs)
        df = pd.DataFrame.from_records(records)
        print(f"✅ Retrieved {len(df):,} rows from '{dataset_key}'.")
        return df

    # ── convenience wrappers ─────────────────────────────────────────────────
    def get_code_violations(self, limit: int = DEFAULT_LIMIT, **kwargs) -> pd.DataFrame:
        """Fetch Code Violations data."""
        return self.fetch_dataset("code_violations", limit=limit, **kwargs)

    def get_vacant_properties(self, limit: int = DEFAULT_LIMIT, **kwargs) -> pd.DataFrame:
        """Fetch Vacant Property Registry data."""
        return self.fetch_dataset("vacant_properties", limit=limit, **kwargs)

    # ── cleanup ──────────────────────────────────────────────────────────────
    def close(self):
        """Close the underlying Socrata connection."""
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


# ── Quick smoke test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    with SyracuseDataClient() as syr:
        violations_df = syr.get_code_violations(limit=10)
        print(violations_df.head())

        vacant_df = syr.get_vacant_properties(limit=10)
        print(vacant_df.head())
