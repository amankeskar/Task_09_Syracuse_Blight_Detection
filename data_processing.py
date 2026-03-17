"""
Syracuse Blight Radar — Data Processing Module

Cleans and joins the Code Violations and Vacant Property Registry
datasets.  The join uses both the SBL (Section-Block-Lot) parcel ID
and a standardised property address so matches are found even when
one key is missing or inconsistent.
"""

from __future__ import annotations

import re

import pandas as pd


# ── Address standardisation ──────────────────────────────────────────────────

def standardize_address(address: str | None) -> str:
    """
    Normalise an address string for reliable matching.

    • Convert to uppercase
    • Collapse multiple spaces / tabs into a single space
    • Strip leading and trailing whitespace
    """
    if not address or not isinstance(address, str):
        return ""
    address = address.upper().strip()
    address = re.sub(r"\s+", " ", address)
    return address


def standardize_sbl(sbl: str | None) -> str:
    """
    Normalise an SBL (Section-Block-Lot) code.

    • Strip whitespace
    • Uppercase (in case of stray alpha characters)
    """
    if not sbl or not isinstance(sbl, str):
        return ""
    return sbl.strip().upper()


# ── Column-level cleaning ────────────────────────────────────────────────────

def clean_violations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw Code Violations DataFrame.

    Returns a copy with standardised key columns:
      • sbl_clean        – normalised SBL
      • address_clean     – normalised complaint_address
    """
    df = df.copy()

    # Normalise join keys
    df["sbl_clean"] = df["SBL"].apply(standardize_sbl)
    df["address_clean"] = df["complaint_address"].apply(standardize_address)

    return df


def clean_vacant_properties(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw Vacant Properties DataFrame.

    Returns a copy with standardised key columns:
      • sbl_clean        – normalised SBL
      • address_clean     – normalised PropertyAddress
    """
    df = df.copy()

    # Normalise join keys
    df["sbl_clean"] = df["SBL"].apply(standardize_sbl)
    df["address_clean"] = df["PropertyAddress"].apply(standardize_address)

    return df


# ── Join logic ───────────────────────────────────────────────────────────────

def merge_violations_with_vacant(
    violations_df: pd.DataFrame,
    vacant_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Join Code Violations with the Vacant Property Registry.

    Strategy
    --------
    1. Build a lookup set of vacant properties keyed by *both* SBL and
       standardised address.
    2. A violation row is flagged ``is_vacant = True`` if its SBL **or**
       its address appears in the vacant-property lookup.  This two-key
       approach is more resilient to data-entry inconsistencies.

    Parameters
    ----------
    violations_df : pd.DataFrame
        Raw (or pre-cleaned) Code Violations data.
    vacant_df : pd.DataFrame
        Raw (or pre-cleaned) Vacant Properties data.

    Returns
    -------
    pd.DataFrame
        The violations table enriched with an ``is_vacant`` boolean column
        and selected vacant-property fields where a match was found.
    """
    # ── 1. Clean both sides ──────────────────────────────────────────────
    viol = clean_violations(violations_df)
    vac = clean_vacant_properties(vacant_df)

    # ── 2. Build vacant-property lookup sets ─────────────────────────────
    vacant_sbls = set(vac.loc[vac["sbl_clean"] != "", "sbl_clean"])
    vacant_addrs = set(vac.loc[vac["address_clean"] != "", "address_clean"])

    # ── 3. Flag each violation row ───────────────────────────────────────
    viol["is_vacant"] = viol.apply(
        lambda row: (
            (row["sbl_clean"] != "" and row["sbl_clean"] in vacant_sbls)
            or (row["address_clean"] != "" and row["address_clean"] in vacant_addrs)
        ),
        axis=1,
    )

    # ── 4. Left-join to pull in selected vacant-registry columns ─────────
    # Prefer SBL join; fall back to address join for rows without SBL match.
    vac_cols = ["sbl_clean", "address_clean", "Owner", "VPR_result", "VPR_valid"]
    # Keep only columns that actually exist in the vacant data
    vac_cols = [c for c in vac_cols if c in vac.columns]

    vac_deduped = vac.drop_duplicates(subset=["sbl_clean", "address_clean"])

    merged = viol.merge(
        vac_deduped[vac_cols].rename(
            columns={c: f"vacant_{c}" for c in vac_cols if c not in ("sbl_clean", "address_clean")}
        ),
        on=["sbl_clean", "address_clean"],
        how="left",
        suffixes=("", "_vacant"),
    )

    return merged


# ── Quick smoke test ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    from data_ingestion import SyracuseDataClient

    with SyracuseDataClient() as syr:
        violations_raw = syr.get_code_violations(limit=500)
        vacant_raw = syr.get_vacant_properties(limit=500)

    result = merge_violations_with_vacant(violations_raw, vacant_raw)

    print(f"\nMerged shape : {result.shape}")
    print(f"Vacant count : {result['is_vacant'].sum()}")
    print(f"\nSample rows:\n{result[['address_clean', 'sbl_clean', 'is_vacant']].head(10)}")
