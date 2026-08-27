"""Turn messy government records into a trustworthy transaction table.

The cleaning contract, in order:

1. **Tokens** - every flavour of "no value" (``""``, ``NA``, ``UNKNOWN``, ``.``,
   ``NOT REPORTED``) collapses to a single missing marker.
2. **Coercion** - money, dates and numerics are parsed with explicit formats,
   and *failures are counted* rather than swallowed.
3. **Sentinels** - ``-999``/``9999``/``0`` are only nulls in the columns where
   they cannot be real values, decided per column, never globally.
4. **Units** - era-C files mix square feet and square metres; the declared unit
   wins, and where it is blank a magnitude heuristic fills in.
5. **Geography** - zips are re-padded to five digits, text is canonicalised.
6. **Duplicates** - byte-identical re-filings, then same deed/date/price
   filings, keeping the most complete record.
7. **Arms-length filter** - $1 quitclaims, bulk portfolio sales and 10x typos
   are removed using a robust (MAD) bound computed *within* metro-quarter, so a
   genuine market-wide crash is never mistaken for an outlier.
8. **Missing data** - two strategies side by side: leave the gap and let
   XGBoost route it natively, or fill it with a grouped median *plus an
   ``_imputed`` indicator column* so the model can learn that the gap itself
   carries information.

Every step appends to a :class:`DataQualityReport`, which the dashboard renders
as an auditable trail from raw row count to final row count.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from pvp.config import CLEAN_TRANSACTIONS, QUALITY_REPORT, ensure_dirs
from pvp.data import ingest

# ------------------------------------------------------------------- vocabulary

#: Case-insensitive strings that mean "no value" in a public-records extract.
NULL_TOKENS: frozenset[str] = frozenset(
    {
        "",
        "na",
        "n/a",
        "n.a.",
        "null",
        "none",
        "nan",
        "nil",
        "unknown",
        "unk",
        "not reported",
        "not available",
        "notreported",
        "nr",
        ".",
        "-",
        "--",
        "?",
        "***",
        "#n/a",
        "redacted",
        "withheld",
    }
)

#: Suppressed-small-count marker used by crime reporting agencies.
SUPPRESSED_TOKEN = "<5"

_DATE_FORMATS: tuple[str, ...] = (
    "%Y-%m-%d",
    "%Y%m%d",
    "%m/%d/%Y",
    "%d-%b-%y",
    "%Y-%m-%dT%H:%M:%S",
    "%m/%d/%y",
    "%d/%m/%Y",
    "%b %d, %Y",
    "%Y/%m/%d",
)

#: Numeric codes that appear in date columns and are never real dates.
DATE_SENTINELS: frozenset[str] = frozenset({"-999", "9999", "-1", "0", "99999999"})

_SQFT_PER_SQM = 10.7639
_SQM_UNIT_TOKENS = frozenset({"sqm", "sq m", "sqmeters", "squaremeters", "m2", "m²", "sm"})
_SQFT_UNIT_TOKENS = frozenset({"sf", "sqft", "sq ft", "squarefeet", "ft2", "ft²"})


@dataclass(frozen=True)
class NumericSpec:
    """How to parse one numeric column, and what values are impossible in it.

    ``sentinels`` are *per column* on purpose: ``0`` is a nonsense sale price
    but a perfectly good permit count, so a global sentinel list would quietly
    destroy real data.
    """

    name: str
    sentinels: tuple[float, ...] = ()
    valid_min: float | None = None
    valid_max: float | None = None
    integer: bool = False


NUMERIC_SPECS: tuple[NumericSpec, ...] = (
    NumericSpec("sale_price", (-999, -1, 0, 9999, 99999999), 10_000, 25_000_000),
    NumericSpec("living_area_sqft", (-999, -1, 0, 9999), 200, 20_000),
    NumericSpec("bedrooms", (-999, -1, 0, 9999), 1, 12, integer=True),
    NumericSpec("bathrooms", (-999, -1, 0, 9999), 0.5, 9),
    NumericSpec("year_built", (-999, -1, 0, 9999), 1800, 2030, integer=True),
    NumericSpec("days_on_market", (-999, -1, 9999), 0, 1095),
)

#: Columns a row cannot survive without - no price, date or geography, no row.
REQUIRED_COLUMNS: tuple[str, ...] = ("sale_price", "sale_date", "zip")


# ----------------------------------------------------------------- audit trail


@dataclass
class StepRecord:
    step: str
    rows_in: int
    rows_out: int
    detail: dict = field(default_factory=dict)

    @property
    def dropped(self) -> int:
        return self.rows_in - self.rows_out


@dataclass
class DataQualityReport:
    """Auditable record of what cleaning did to the data."""

    steps: list[StepRecord] = field(default_factory=list)
    missingness_before: dict[str, float] = field(default_factory=dict)
    missingness_after: dict[str, float] = field(default_factory=dict)
    coercion_failures: dict[str, int] = field(default_factory=dict)
    sentinels_removed: dict[str, int] = field(default_factory=dict)
    out_of_range: dict[str, int] = field(default_factory=dict)
    imputed_counts: dict[str, int] = field(default_factory=dict)
    unmapped_columns: dict[str, list[str]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def record(self, step: str, rows_in: int, rows_out: int, **detail) -> None:
        self.steps.append(StepRecord(step, int(rows_in), int(rows_out), detail))

    @property
    def rows_raw(self) -> int:
        return self.steps[0].rows_in if self.steps else 0

    @property
    def rows_final(self) -> int:
        return self.steps[-1].rows_out if self.steps else 0

    @property
    def retention(self) -> float:
        return self.rows_final / self.rows_raw if self.rows_raw else 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["steps"] = [{**asdict(s), "dropped": s.dropped} for s in self.steps]
        d["summary"] = {
            "rows_raw": self.rows_raw,
            "rows_final": self.rows_final,
            "retention": round(self.retention, 4),
        }
        return d

    def save(self, path: Path | None = None) -> Path:
        path = Path(path or QUALITY_REPORT)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path

    @classmethod
    def load(cls, path: Path | None = None) -> dict:
        return json.loads(Path(path or QUALITY_REPORT).read_text())


def missingness(df: pd.DataFrame, columns: list[str] | None = None) -> dict[str, float]:
    """Fraction missing per column, rounded for reporting."""
    cols = columns or [c for c in df.columns if not c.startswith("source_")]
    n = max(len(df), 1)
    return {c: round(float(df[c].isna().sum()) / n, 4) for c in cols if c in df.columns}


# ------------------------------------------------------------------- coercers


def normalise_tokens(s: pd.Series) -> pd.Series:
    """Strip whitespace and map every null-ish token to ``pd.NA``."""
    text = s.astype("string").str.strip()
    lowered = text.str.lower()
    return text.mask(lowered.isin(NULL_TOKENS) | text.isna(), pd.NA)


def coerce_money(s: pd.Series) -> pd.Series:
    """Parse ``$425,000.00`` / ``425000`` / ``4.2500E+05`` / ``(1200)`` to float."""
    text = normalise_tokens(s)
    # Accounting negatives: (1200) means -1200.
    negative = text.str.startswith("(", na=False) & text.str.endswith(")", na=False)
    stripped = text.str.replace(r"[^0-9eE.+-]", "", regex=True)
    # A lone sign or stray punctuation is not a number.
    stripped = stripped.mask(~stripped.str.contains(r"\d", na=False), pd.NA)
    # float64 throughout: pandas would otherwise hand back nullable Int64 for
    # integer-looking columns, which then refuses a float median on fillna.
    values = pd.to_numeric(stripped, errors="coerce").astype("float64")
    return values.where(~negative, -values)


def coerce_numeric(s: pd.Series) -> pd.Series:
    """Parse a plain numeric column, tolerating thousands separators and units."""
    text = normalise_tokens(s)
    stripped = text.str.replace(r"[^0-9eE.+-]", "", regex=True)
    stripped = stripped.mask(~stripped.str.contains(r"\d", na=False), pd.NA)
    return pd.to_numeric(stripped, errors="coerce").astype("float64")


def coerce_dates(s: pd.Series) -> pd.Series:
    """Try each known format in turn; anything left over stays ``NaT``.

    Explicit formats beat ``to_datetime``'s inference because inference happily
    reads ``03/14/2019`` as a *day*-first date for part of a file and
    month-first for the rest, silently shuffling the panel.
    """
    text = normalise_tokens(s)
    # Numeric sentinels are not dates, whatever strptime might make of them.
    text = text.mask(text.isin(DATE_SENTINELS), pd.NA)

    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    for fmt in _DATE_FORMATS:
        pending = out.isna() & text.notna()
        if not pending.any():
            break
        parsed = pd.to_datetime(text[pending], format=fmt, errors="coerce")
        hit = parsed.notna()
        if hit.any():
            out.loc[parsed.index[hit]] = parsed[hit]

    # Anything still unparsed gets one inference pass as a last resort.
    pending = out.isna() & text.notna()
    if pending.any():
        parsed = pd.to_datetime(text[pending], errors="coerce", format="mixed")
        hit = parsed.notna()
        if hit.any():
            out.loc[parsed.index[hit]] = parsed[hit]

    # Plausibility window: a recorder's file should not contain 1902 or 2087.
    too_early = out < pd.Timestamp("1980-01-01")
    too_late = out > pd.Timestamp.today().normalize() + pd.DateOffset(years=1)
    return out.mask(too_early | too_late, pd.NaT)


def coerce_suppressed_counts(s: pd.Series, midpoint: float = 2.0) -> tuple[pd.Series, pd.Series]:
    """Handle ``<5``-style privacy suppression.

    Dropping suppressed cells biases crime rates *downward* exactly in the
    safest neighbourhoods. Substituting the interval midpoint keeps the row and
    the returned flag lets a model know the value was inferred.
    """
    text = normalise_tokens(s)
    suppressed = text.str.replace(" ", "", regex=False).str.startswith("<", na=False)
    bounds = coerce_numeric(text.where(suppressed))
    values = coerce_numeric(text.where(~suppressed))
    # "<5" -> midpoint of [0, 5)
    filled = values.where(~suppressed, bounds / 2.0).fillna(
        pd.Series(midpoint, index=s.index).where(suppressed)
    )
    return filled, suppressed


def normalise_zip(s: pd.Series) -> pd.Series:
    """Recover zips a spreadsheet mangled, and reject everything else.

    Only a *four*-digit value is zero-padded, because that is the one real
    failure mode: a leading-zero zip like ``02134`` read as the integer 2134.
    Blind ``zfill(5)`` is actively dangerous here - it turns the sentinel codes
    ``-999`` and ``0`` into the perfectly well-formed zips ``00999`` and
    ``00000``, inventing neighbourhoods that then acquire their own rows,
    price history and predictions.
    """
    text = normalise_tokens(s)
    # Sentinels are not geography, and must die before any padding happens.
    text = text.mask(text.isin(DATE_SENTINELS), pd.NA)
    digits = text.str.replace(r"[^0-9]", "", regex=True)
    digits = digits.mask(digits.str.len().eq(0), pd.NA)

    length = digits.str.len()
    out = pd.Series(pd.NA, index=s.index, dtype="string")
    out = out.mask(length == 5, digits)
    out = out.mask(length == 4, digits.str.zfill(5))
    # A 9-digit ZIP+4 keeps its 5-digit prefix.
    out = out.mask(length == 9, digits.str.slice(0, 5))
    return out


def normalise_label(s: pd.Series) -> pd.Series:
    """Canonicalise free text: collapse whitespace, drop trailing punctuation."""
    text = normalise_tokens(s)
    text = text.str.replace(r"\s+", " ", regex=True).str.strip()
    text = text.str.replace(r"[.,;:]+$", "", regex=True).str.strip()
    return text.str.title().mask(text.isna(), pd.NA)


_PROPERTY_TYPE_MAP = {
    "single family": "Single Family",
    "singlefamily": "Single Family",
    "sfr": "Single Family",
    "condo": "Condo",
    "condominium": "Condo",
    "townhouse": "Townhouse",
    "townhome": "Townhouse",
    "duplex": "Duplex",
    "two family": "Duplex",
}


def normalise_property_type(s: pd.Series) -> pd.Series:
    text = normalise_label(s).str.lower()
    mapped = text.map(_PROPERTY_TYPE_MAP)
    return mapped.where(mapped.notna(), normalise_label(s))


# --------------------------------------------------------------- clean stages


def _stage_coerce(df: pd.DataFrame, report: DataQualityReport) -> pd.DataFrame:
    """Coerce every column to its real dtype, counting each kind of failure."""
    out = df.copy()
    rows_in = len(out)

    # -- dates ------------------------------------------------------------
    # Sentinel codes are accounted for separately: a "-999" in a date column is
    # a suppressed value, not a string the parser failed on.
    tokens = normalise_tokens(out["sale_date"])
    date_sentinels = tokens.isin(DATE_SENTINELS)
    report.sentinels_removed["sale_date"] = int(date_sentinels.sum())
    parseable = int((tokens.notna() & ~date_sentinels).sum())
    out["sale_date"] = coerce_dates(out["sale_date"])
    report.coercion_failures["sale_date"] = parseable - int(out["sale_date"].notna().sum())

    # -- money ------------------------------------------------------------
    present = normalise_tokens(out["sale_price"]).notna().sum()
    out["sale_price"] = coerce_money(out["sale_price"])
    report.coercion_failures["sale_price"] = int(present - out["sale_price"].notna().sum())

    # -- plain numerics ---------------------------------------------------
    for spec in NUMERIC_SPECS:
        if spec.name == "sale_price":
            parsed = out["sale_price"]
        else:
            present = normalise_tokens(out[spec.name]).notna().sum()
            parsed = coerce_numeric(out[spec.name])
            report.coercion_failures[spec.name] = int(present - parsed.notna().sum())
        out[spec.name] = parsed

    # -- geography and text ----------------------------------------------
    out["zip"] = normalise_zip(out["zip"])
    out["metro"] = normalise_label(out["metro"])
    out["neighborhood"] = normalise_label(out["neighborhood"])
    out["property_type"] = normalise_property_type(out["property_type"])
    if "area_unit" in out.columns:
        out["area_unit"] = normalise_tokens(out["area_unit"]).str.lower().str.strip()

    report.record("coerce_types", rows_in, len(out), failures=report.coercion_failures)
    return out


def _stage_units(df: pd.DataFrame, report: DataQualityReport) -> pd.DataFrame:
    """Reconcile square feet vs square metres in the era-C files."""
    out = df.copy()
    area = out["living_area_sqft"]
    unit = out.get("area_unit", pd.Series(pd.NA, index=out.index, dtype="string"))
    unit = unit.fillna("").str.replace(".", "", regex=False)

    declared_sqm = unit.isin(_SQM_UNIT_TOKENS)
    declared_sqft = unit.isin(_SQFT_UNIT_TOKENS)
    # Blank unit + implausibly small floor area == metres, not feet. A 90 sq ft
    # detached house does not exist; a 90 sq m one is a normal apartment.
    inferred_sqm = (~declared_sqm) & (~declared_sqft) & area.notna() & (area < 400)

    converted = declared_sqm | inferred_sqm
    out["living_area_sqft"] = area.where(~converted, area * _SQFT_PER_SQM).round(1)
    out["area_unit_inferred"] = inferred_sqm

    report.record(
        "reconcile_area_units",
        len(df),
        len(out),
        declared_sqm=int(declared_sqm.sum()),
        inferred_sqm=int(inferred_sqm.sum()),
    )
    return out


def _stage_sentinels(df: pd.DataFrame, report: DataQualityReport) -> pd.DataFrame:
    """Null out per-column sentinel codes.

    This runs *before* unit reconciliation. Otherwise a ``-999`` in an era-C
    area column looks like a suspiciously small floor area and gets "converted"
    from square metres, turning a known-missing marker into a plausible number.
    """
    out = df.copy()
    for spec in NUMERIC_SPECS:
        if not spec.sentinels:
            continue
        col = out[spec.name]
        mask = col.isin(list(spec.sentinels))
        report.sentinels_removed[spec.name] = int(mask.sum())
        out[spec.name] = col.mask(mask, np.nan)

    report.record("strip_sentinels", len(df), len(out), sentinels=report.sentinels_removed)
    return out


def _stage_ranges(df: pd.DataFrame, report: DataQualityReport) -> pd.DataFrame:
    """Void physically impossible magnitudes, after units are comparable."""
    out = df.copy()
    for spec in NUMERIC_SPECS:
        col = out[spec.name]
        mask = pd.Series(False, index=out.index)
        if spec.valid_min is not None:
            mask |= col < spec.valid_min
        if spec.valid_max is not None:
            mask |= col > spec.valid_max
        mask &= col.notna()
        report.out_of_range[spec.name] = int(mask.sum())
        out[spec.name] = col.mask(mask, np.nan)

    report.record("validate_ranges", len(df), len(out), out_of_range=report.out_of_range)
    return out


def _stage_required(df: pd.DataFrame, report: DataQualityReport) -> pd.DataFrame:
    """Drop rows that cannot be placed in the panel at all."""
    rows_in = len(df)
    reasons = {c: int(df[c].isna().sum()) for c in REQUIRED_COLUMNS}
    out = df.dropna(subset=list(REQUIRED_COLUMNS)).copy()
    out["quarter"] = pd.PeriodIndex(out["sale_date"], freq="Q-DEC").astype(str)
    report.record("drop_unusable_rows", rows_in, len(out), missing_by_column=reasons)
    return out


def _stage_dedupe(df: pd.DataFrame, report: DataQualityReport) -> pd.DataFrame:
    """Remove re-recorded deeds, keeping the most complete copy of each."""
    rows_in = len(df)

    payload = [c for c in df.columns if not c.startswith("source_")]
    exact = df.duplicated(subset=payload, keep="first")
    out = df.loc[~exact].copy()
    n_exact = int(exact.sum())

    # Same parcel, same day, same money = one sale filed more than once.
    key = ["parcel_id", "sale_date", "sale_price"]
    out["_completeness"] = out[payload].notna().sum(axis=1)
    out = (
        out.sort_values("_completeness", ascending=False)
        .drop_duplicates(subset=key, keep="first")
        .drop(columns="_completeness")
        .sort_index()
    )
    n_keyed = rows_in - n_exact - len(out)

    report.record(
        "deduplicate", rows_in, len(out), exact_duplicates=n_exact, same_deed_refilings=int(n_keyed)
    )
    return out


def _robust_bounds(values: pd.Series, n_mad: float = 5.0) -> tuple[pd.Series, pd.Series]:
    """Median +- n * scaled MAD, computed on log values."""
    med = values.median()
    mad = (values - med).abs().median()
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale == 0:
        scale = values.std(ddof=0)
    if not np.isfinite(scale) or scale == 0:
        scale = 1.0
    return med - n_mad * scale, med + n_mad * scale


def _stage_arms_length(df: pd.DataFrame, report: DataQualityReport) -> pd.DataFrame:
    """Keep only plausible open-market sales.

    The robust bound is computed *within metro-quarter*. That matters: a
    market-wide 30% fall in 2009 shifts the whole group's median, so real crash
    prices stay inside the bound while a $1 family transfer does not. A global
    bound would have deleted the crash - the very signal the model needs.
    """
    rows_in = len(df)
    out = df.copy()

    ppsf = out["sale_price"] / out["living_area_sqft"]
    log_ppsf = np.log(ppsf.where(ppsf > 0))
    log_price = np.log(out["sale_price"].where(out["sale_price"] > 0))

    group = out["metro"].fillna("UNKNOWN").astype(str) + "|" + out["quarter"].astype(str)

    flags = pd.Series(False, index=out.index)
    detail: dict[str, int] = {}

    for label, series in (("price_per_sqft", log_ppsf), ("price", log_price)):
        lo = series.groupby(group).transform(lambda v: _robust_bounds(v.dropna())[0])
        hi = series.groupby(group).transform(lambda v: _robust_bounds(v.dropna())[1])
        mask = series.notna() & ((series < lo) | (series > hi))
        detail[f"outliers_{label}"] = int(mask.sum())
        flags |= mask

    out["is_arms_length"] = ~flags
    kept = out.loc[~flags].copy()
    report.record("arms_length_filter", rows_in, len(kept), **detail)
    return kept


def _stage_impute(df: pd.DataFrame, report: DataQualityReport) -> pd.DataFrame:
    """Fill hedonic gaps with grouped medians and *flag every fill*.

    Two philosophies coexist here on purpose:

    * ``living_area_sqft`` etc. keep their ``NaN`` - XGBoost learns a default
      direction for missing values, which beats any guess we could make.
    * ``*_filled`` columns carry a grouped-median imputation for the linear
      baseline (and for the price-per-sqft display), always paired with a
      ``*_imputed`` boolean so "we guessed" is itself a feature.
    """
    out = df.copy()
    targets = ["living_area_sqft", "bedrooms", "bathrooms", "year_built", "days_on_market"]

    for col in targets:
        flag = out[col].isna()
        out[f"{col}_imputed"] = flag
        report.imputed_counts[col] = int(flag.sum())

        filled = out[col]
        # Narrow to wide: zip-quarter -> zip -> metro -> global.
        for keys in (["zip", "quarter"], ["zip"], ["metro"]):
            if filled.isna().any():
                filled = filled.fillna(out.groupby(keys, observed=True)[col].transform("median"))
        out[f"{col}_filled"] = filled.fillna(out[col].median())

    report.record("impute_hedonics", len(df), len(out), filled=report.imputed_counts)
    return out


# ---------------------------------------------------------------- entry point


def clean_transactions(
    raw: pd.DataFrame | None = None,
    unmapped: dict[str, list[str]] | None = None,
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Run the full cleaning pipeline over the raw transaction frame."""
    report = DataQualityReport()
    if raw is None:
        raw, unmapped = ingest.load_raw_transactions()
    report.unmapped_columns = unmapped or {}
    if report.unmapped_columns:
        report.notes.append(
            "Unrecognised source columns were preserved in the audit rather than dropped silently."
        )

    tracked = [c for c in ingest.TRANSACTION_COLUMNS if c in raw.columns]
    # Pre-coercion missingness has to measure *tokens*, not dtypes.
    token_view = raw[tracked].apply(normalise_tokens)
    report.missingness_before = missingness(token_view, tracked)

    df = raw.copy()
    report.record("load_raw", len(df), len(df), files=int(df["source_file"].nunique()))
    df = _stage_coerce(df, report)
    df = _stage_sentinels(df, report)
    df = _stage_units(df, report)
    df = _stage_ranges(df, report)
    df = _stage_required(df, report)
    df = _stage_dedupe(df, report)
    df = _stage_arms_length(df, report)
    df = _stage_impute(df, report)

    report.missingness_after = missingness(df, tracked)
    df = df.sort_values(["zip", "sale_date"]).reset_index(drop=True)
    return df, report


def run(save: bool = True) -> tuple[pd.DataFrame, DataQualityReport]:
    """Clean the raw extracts and persist both table and quality report."""
    ensure_dirs()
    df, report = clean_transactions()
    if save:
        df.to_parquet(CLEAN_TRANSACTIONS, index=False)
        report.save()
    return df, report


__all__ = [
    "NULL_TOKENS",
    "DATE_SENTINELS",
    "NUMERIC_SPECS",
    "REQUIRED_COLUMNS",
    "DataQualityReport",
    "NumericSpec",
    "StepRecord",
    "clean_transactions",
    "coerce_dates",
    "coerce_money",
    "coerce_numeric",
    "coerce_suppressed_counts",
    "missingness",
    "normalise_label",
    "normalise_property_type",
    "normalise_tokens",
    "normalise_zip",
    "run",
]
