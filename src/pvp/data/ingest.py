"""Load the raw extracts and harmonise three decades of schema drift.

Every raw file is read as *text*. Letting pandas infer dtypes on government
extracts is how ``"$425,000"`` silently becomes ``NaN`` and how a zip column
loses its leading zero - so inference is deferred to :mod:`pvp.data.clean`,
which does it explicitly and keeps a record of what failed.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from pvp.config import RAW_DIR

# Canonical name -> every on-disk spelling seen across eras A/B/C.
_ALIASES: dict[str, tuple[str, ...]] = {
    "parcel_id": ("parcelid", "parcelno", "parcelnumber", "apn", "accountnumber"),
    "sale_date": ("saledt", "saledate", "dateofsale", "recordingdate", "transferdate"),
    "sale_price": ("saleamt", "saleprice", "considerationamount", "transferamount", "amount"),
    "zip": ("zip", "zipcode", "zip5", "postalcode", "postcode", "reportingzip"),
    "metro": ("msaname", "metroarea", "metro", "metrostatisticalarea", "cbsaname"),
    "neighborhood": ("nbhd", "neighborhood", "neighborhoodname", "neighborhooddesc", "subdivision"),
    "living_area_sqft": (
        "sqft",
        "livingarea",
        "livingareasqft",
        "buildingarea",
        "grossarea",
        "finishedarea",
    ),
    "area_unit": ("areaunit", "areauom", "unitofmeasure", "uom"),
    "bedrooms": ("bedrms", "bedrooms", "bedroomcount", "beds", "nbedrooms"),
    "bathrooms": ("bathrms", "bathrooms", "bathroomcount", "baths", "nbathrooms"),
    "year_built": ("yrblt", "yearbuilt", "yearconstructed", "constructionyear"),
    "days_on_market": ("dom", "daysonmarket", "marketdays", "dayslisted"),
    "property_type": ("propclass", "propertytype", "usecode", "propertyclass", "landuse"),
}

_LOOKUP: dict[str, str] = {
    alias: canonical for canonical, aliases in _ALIASES.items() for alias in aliases
}

TRANSACTION_COLUMNS: tuple[str, ...] = tuple(_ALIASES)


def _normalise_header(name: str) -> str:
    """``"Sale Price ($)"`` -> ``"saleprice"`` so aliasing is punctuation-proof."""
    return re.sub(r"[^a-z0-9]", "", str(name).strip().lower())


def harmonise_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Rename recognised columns to canonical names; report the rest.

    Unrecognised columns are returned rather than dropped silently - a new
    vendor column showing up is a fact the data-quality report should surface.
    """
    mapping: dict[str, str] = {}
    unmapped: list[str] = []
    for col in df.columns:
        canonical = _LOOKUP.get(_normalise_header(col))
        if canonical and canonical not in mapping.values():
            mapping[col] = canonical
        else:
            unmapped.append(str(col))
    return df.rename(columns=mapping), unmapped


def _read_text_csv(path: Path) -> pd.DataFrame:
    """Read a CSV entirely as strings, preserving the blank/whitespace signal."""
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,  # we decide what "missing" means, in clean.py
        na_filter=False,
        encoding="utf-8-sig",  # tolerate a BOM
        low_memory=False,
    )


def load_raw_transactions(raw_dir: Path | None = None) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Concatenate every ``sales_*.csv`` into one canonical frame.

    Returns the frame plus a ``{file: [unmapped columns]}`` audit dict.
    """
    raw_dir = Path(raw_dir or RAW_DIR)
    paths = sorted(raw_dir.glob("sales_*.csv"))
    if not paths:
        raise FileNotFoundError(f"No sales_*.csv found in {raw_dir}. Run `pvp generate` first.")

    frames: list[pd.DataFrame] = []
    unmapped: dict[str, list[str]] = {}
    for path in paths:
        raw = _read_text_csv(path)
        harmonised, extra = harmonise_columns(raw)
        if extra:
            unmapped[path.name] = extra
        harmonised = harmonised.reindex(columns=list(TRANSACTION_COLUMNS))
        harmonised["source_file"] = path.name
        # sales_<era>_<year>.csv - the era tells the cleaner which quirks to expect.
        harmonised["source_era"] = path.stem.split("_")[1].upper()
        frames.append(harmonised)

    combined = pd.concat(frames, ignore_index=True)
    return combined, unmapped


def load_crime(raw_dir: Path | None = None) -> pd.DataFrame:
    path = Path(raw_dir or RAW_DIR) / "crime_incidents_by_zip.csv"
    df = _read_text_csv(path)
    df, _ = harmonise_columns(df)
    return df.rename(columns={"year": "year", "qtr": "qtr"})


def load_schools(raw_dir: Path | None = None) -> pd.DataFrame:
    path = Path(raw_dir or RAW_DIR) / "school_ratings.csv"
    df = _read_text_csv(path)
    df, _ = harmonise_columns(df)
    return df


def load_macro(raw_dir: Path | None = None) -> pd.DataFrame:
    path = Path(raw_dir or RAW_DIR) / "macro_indicators.csv"
    return _read_text_csv(path)


def load_permits(raw_dir: Path | None = None) -> pd.DataFrame:
    path = Path(raw_dir or RAW_DIR) / "building_permits.csv"
    df = _read_text_csv(path)
    df, _ = harmonise_columns(df)
    return df


__all__ = [
    "TRANSACTION_COLUMNS",
    "harmonise_columns",
    "load_crime",
    "load_macro",
    "load_permits",
    "load_raw_transactions",
    "load_schools",
]
