"""Cleaning is the highest-risk code here, so it gets the most tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pvp.data import clean


class TestMoney:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("$425,000", 425_000.0),
            ("425000.00", 425_000.0),
            ("425,000", 425_000.0),
            ("$353,604.00", 353_604.0),
            ("4.2500E+05", 425_000.0),
            ("  1200  ", 1200.0),
            ("(1200)", -1200.0),
            ("425000 USD", 425_000.0),
        ],
    )
    def test_formats_recovered(self, raw, expected):
        got = clean.coerce_money(pd.Series([raw])).iloc[0]
        assert got == pytest.approx(expected)

    @pytest.mark.parametrize("raw", ["", "NA", "N/A", "UNKNOWN", ".", "-", "null", "  "])
    def test_null_tokens(self, raw):
        assert pd.isna(clean.coerce_money(pd.Series([raw])).iloc[0])

    def test_returns_float_not_nullable_int(self):
        """Nullable Int64 would refuse a float median during imputation."""
        assert clean.coerce_money(pd.Series(["100000", "200000"])).dtype == np.dtype("float64")


class TestDates:
    @pytest.mark.parametrize(
        ("raw", "iso"),
        [
            ("20060730", "2006-07-30"),
            ("2013-01-30", "2013-01-30"),
            ("01/22/2021", "2021-01-22"),
            ("14-Mar-13", "2013-03-14"),
            ("2021-09-19T00:00:00", "2021-09-19"),
        ],
    )
    def test_every_era_format(self, raw, iso):
        assert clean.coerce_dates(pd.Series([raw])).iloc[0] == pd.Timestamp(iso)

    @pytest.mark.parametrize("raw", ["-999", "9999", "0", "NOT REPORTED", ""])
    def test_sentinels_are_not_dates(self, raw):
        assert pd.isna(clean.coerce_dates(pd.Series([raw])).iloc[0])

    def test_implausible_dates_rejected(self):
        got = clean.coerce_dates(pd.Series(["1902-01-01", "2099-01-01"]))
        assert got.isna().all()


class TestZip:
    def test_four_digit_zip_is_repadded(self):
        assert clean.normalise_zip(pd.Series(["2134"])).iloc[0] == "02134"

    @pytest.mark.parametrize("sentinel", ["-999", "0", "9999", "-1", "99999999"])
    def test_sentinels_never_become_zips(self, sentinel):
        """Regression: blind zfill(5) turned -999 into the valid zip 00999."""
        assert pd.isna(clean.normalise_zip(pd.Series([sentinel])).iloc[0])

    def test_zip_plus_four_truncates(self):
        assert clean.normalise_zip(pd.Series(["30046-1234"])).iloc[0] == "30046"

    def test_junk_rejected(self):
        assert clean.normalise_zip(pd.Series(["abc", "12", ""])).isna().all()


class TestSuppressedCounts:
    def test_interval_midpoint_substituted(self):
        values, flags = clean.coerce_suppressed_counts(pd.Series(["<5", "12", "NA"]))
        assert values.iloc[0] == pytest.approx(2.5)
        assert values.iloc[1] == 12.0
        assert pd.isna(values.iloc[2])
        assert list(flags) == [True, False, False]

    def test_suppression_is_flagged_not_dropped(self):
        """Dropping <5 biases crime *down* in the quietest neighbourhoods."""
        values, _ = clean.coerce_suppressed_counts(pd.Series(["<5"]))
        assert values.notna().all()


class TestLabels:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("  North Crossing ", "North Crossing"),
            ("OLD TERRACE", "Old Terrace"),
            ("South Point.", "South Point"),
        ],
    )
    def test_casing_and_punctuation(self, raw, expected):
        assert clean.normalise_label(pd.Series([raw])).iloc[0] == expected

    def test_property_type_canonicalised(self):
        got = clean.normalise_property_type(
            pd.Series(["single family", "SINGLE FAMILY", "Condo.", "  Townhouse "])
        )
        assert list(got) == ["Single Family", "Single Family", "Condo", "Townhouse"]


class TestPipeline:
    @staticmethod
    @pytest.fixture(scope="class")
    def cleaned(raw_transactions):
        tx, _, _ = raw_transactions
        raw = tx.copy()
        raw["sale_date"] = raw["sale_date"].astype(str)
        raw["sale_price"] = raw["sale_price"].astype(str)
        raw["area_unit"] = ""
        raw["source_file"] = "sales_b_test.csv"
        raw["source_era"] = "B"
        return clean.clean_transactions(raw, {})

    def test_dtypes_are_modelling_ready(self, cleaned):
        df, _ = cleaned
        assert df["sale_price"].dtype == np.dtype("float64")
        assert pd.api.types.is_datetime64_any_dtype(df["sale_date"])

    def test_required_columns_never_null(self, cleaned):
        df, _ = cleaned
        for col in clean.REQUIRED_COLUMNS:
            assert df[col].notna().all()

    def test_no_duplicate_deeds_survive(self, cleaned):
        df, _ = cleaned
        assert not df.duplicated(subset=["parcel_id", "sale_date", "sale_price"]).any()

    def test_imputation_always_carries_a_flag(self, cleaned):
        df, _ = cleaned
        for col in ("living_area_sqft", "bedrooms", "days_on_market"):
            assert f"{col}_imputed" in df.columns
            assert f"{col}_filled" in df.columns
            assert df[f"{col}_filled"].notna().all()
            # The flag must agree with where the original was actually missing.
            assert (df[f"{col}_imputed"] == df[col].isna()).all()

    def test_report_accounts_for_every_row(self, cleaned):
        _, report = cleaned
        for step in report.steps:
            assert step.rows_out <= step.rows_in
        # Each stage starts where the previous one ended.
        for prev, nxt in zip(report.steps, report.steps[1:], strict=False):
            assert nxt.rows_in == prev.rows_out

    def test_arms_length_filter_keeps_market_wide_falls(self, raw_transactions):
        """A crash must not be mistaken for a field of outliers."""
        tx, _, _ = raw_transactions
        raw = tx.copy()
        # Halve every price in one quarter: a market event, not bad data.
        crash_q = "2009Q1"
        mask = raw["quarter"] == crash_q
        assert mask.any()
        raw.loc[mask, "sale_price"] = raw.loc[mask, "sale_price"] * 0.5
        raw["sale_date"] = raw["sale_date"].astype(str)
        raw["sale_price"] = raw["sale_price"].astype(str)
        raw["area_unit"] = ""
        raw["source_file"] = "sales_b_test.csv"
        raw["source_era"] = "B"

        df, _ = clean.clean_transactions(raw, {})
        survived = (df["quarter"] == crash_q).sum()
        assert survived / mask.sum() > 0.9, "the arms-length filter deleted a real crash"


class TestUnits:
    def test_declared_square_metres_converted(self):
        raw = pd.DataFrame(
            {
                "parcel_id": ["a", "b"],
                "sale_date": ["2020-01-01", "2020-01-01"],
                "sale_price": ["400000", "400000"],
                "zip": ["30046", "30046"],
                "metro": ["X", "X"],
                "neighborhood": ["N", "N"],
                "living_area_sqft": ["150", "1615"],
                "area_unit": ["sq m", "SF"],
                "bedrooms": ["3", "3"],
                "bathrooms": ["2", "2"],
                "year_built": ["1990", "1990"],
                "days_on_market": ["30", "30"],
                "property_type": ["Condo", "Condo"],
                "source_file": ["f.csv", "f.csv"],
                "source_era": ["C", "C"],
            }
        )
        df, _ = clean.clean_transactions(raw, {})
        areas = sorted(df["living_area_sqft"].dropna())
        # 150 sq m -> ~1615 sq ft, so both rows should land in the same ballpark.
        assert areas[0] == pytest.approx(1614.6, rel=0.01)
        assert areas[1] == pytest.approx(1615.0, rel=0.01)

    def test_sentinel_is_not_treated_as_small_area(self):
        """-999 must be nulled before the sq-m magnitude heuristic sees it."""
        raw = pd.DataFrame(
            {
                "parcel_id": ["a"],
                "sale_date": ["2020-01-01"],
                "sale_price": ["400000"],
                "zip": ["30046"],
                "metro": ["X"],
                "neighborhood": ["N"],
                "living_area_sqft": ["-999"],
                "area_unit": [""],
                "bedrooms": ["3"],
                "bathrooms": ["2"],
                "year_built": ["1990"],
                "days_on_market": ["30"],
                "property_type": ["Condo"],
                "source_file": ["f.csv"],
                "source_era": ["C"],
            }
        )
        df, _ = clean.clean_transactions(raw, {})
        assert df["living_area_sqft"].isna().all()
        assert not df["area_unit_inferred"].any()
