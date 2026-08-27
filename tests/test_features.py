"""Panel geometry and the leakage rules that make the targets meaningful."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pvp.config import CFG
from pvp.features import build as feats


class TestScenarioColumnIsolation:
    def test_scenario_never_a_regression_feature(self):
        """market_fwd_delta is forward-looking; in FEATURE_COLUMNS it is a leak."""
        assert feats.SCENARIO_COLUMN not in feats.FEATURE_COLUMNS

    def test_scenario_is_a_classifier_input(self):
        assert feats.SCENARIO_COLUMN in feats.CLASSIFIER_COLUMNS
        assert len(feats.CLASSIFIER_COLUMNS) == len(feats.FEATURE_COLUMNS) + 1

    def test_no_target_leaks_into_features(self):
        assert not [c for c in feats.FEATURE_COLUMNS if c.startswith("target_")]


class TestTargets:
    @pytest.fixture(scope="class")
    @staticmethod
    def panel():
        """Two zips in one metro with a known, hand-built price path."""
        quarters = [f"20{y:02d}Q{q}" for y in range(10, 20) for q in (1, 2, 3, 4)]
        rows = []
        for zip_code, start in (("00001", 100.0), ("00002", 200.0)):
            for i, q in enumerate(quarters):
                rows.append(
                    {
                        "zip": zip_code,
                        "quarter": q,
                        "metro": "M",
                        "log_real_ppsf": np.log(start * (1.02**i)),
                        "qindex": i,
                    }
                )
        return pd.DataFrame(rows)

    def test_forward_return_matches_hand_calculation(self, panel):
        out = feats.add_targets(panel, CFG.features)
        h = CFG.features.horizon
        first = out.loc[out["zip"] == "00001"].sort_values("quarter").iloc[0]
        # 2% per quarter compounded over the horizon.
        assert first["target_fwd_return"] == pytest.approx(1.02**h - 1, rel=1e-9)

    def test_last_h_quarters_have_no_label(self, panel):
        out = feats.add_targets(panel, CFG.features)
        h = CFG.features.horizon
        tail = out.sort_values(["zip", "quarter"]).groupby("zip").tail(h)
        assert tail["target_fwd_log_ppsf"].isna().all()

    def test_decomposition_is_exact(self, panel):
        out = feats.add_targets(panel, CFG.features)
        ok = out["target_abs_delta"].notna()
        recomposed = out.loc[ok, "market_fwd_delta"] + out.loc[ok, "target_rel_delta"]
        assert np.allclose(recomposed, out.loc[ok, "target_abs_delta"])

    def test_identical_zips_have_zero_alpha(self, panel):
        """Both zips grow at the same rate, so neither beats the metro."""
        out = feats.add_targets(panel, CFG.features)
        ok = out["target_rel_delta"].notna()
        assert np.allclose(out.loc[ok, "target_rel_delta"], 0.0, atol=1e-12)

    def test_drop_label_agrees_with_threshold(self, panel):
        out = feats.add_targets(panel, CFG.features)
        ok = out["target_fwd_return"].notna()
        expected = (out.loc[ok, "target_fwd_return"] < -CFG.features.drop_threshold).astype(float)
        assert (out.loc[ok, "target_drop"] == expected).all()


class TestBuiltPanel:
    @pytest.fixture(scope="class")
    @staticmethod
    def table(pipeline):
        from pvp.config import Config  # noqa: F401

        return pd.read_parquet(pipeline["PVP_ROOT"] + "/data/processed/features.parquet")

    def test_grid_is_complete_per_zip(self, pipeline):
        """Every zip needs a row per quarter or lags stop meaning 'one quarter'."""
        panel = pd.read_parquet(pipeline["PVP_ROOT"] + "/data/processed/panel.parquet")
        counts = panel.groupby("zip")["quarter"].nunique()
        assert counts.nunique() == 1, "ragged panel: lags would silently shift"

    def test_one_row_per_zip_quarter(self, table):
        assert not table.duplicated(subset=["zip", "quarter"]).any()

    def test_every_declared_feature_exists(self, table):
        missing = [c for c in feats.FEATURE_COLUMNS if c not in table.columns]
        assert not missing, f"declared but not built: {missing}"

    def test_features_are_numeric(self, table):
        for col in feats.FEATURE_COLUMNS:
            assert pd.api.types.is_numeric_dtype(table[col]), col

    def test_no_infinities_survive(self, table):
        block = table[list(feats.FEATURE_COLUMNS)].to_numpy(dtype="float64")
        assert not np.isinf(block).any()

    def test_qindex_is_contiguous_and_ordered(self, table):
        by_quarter = table.groupby("quarter")["qindex"].nunique()
        assert (by_quarter == 1).all()
        ordered = table[["quarter", "qindex"]].drop_duplicates().sort_values("qindex")
        assert list(ordered["quarter"]) == sorted(ordered["quarter"])

    def test_zip_count_matches_the_generator(self, table):
        """Regression: sentinel zips used to inflate this count."""
        assert table["zip"].nunique() == 24

    def test_prices_are_plausible(self, table):
        assert table["real_ppsf"].dropna().between(5, 5000).all()
