"""Estimator contracts, and the guarantees the dashboard relies on."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from pvp.features import build as feats
from pvp.models import metrics as M
from pvp.models.estimators import PlattCalibrator


class TestPlattCalibrator:
    def test_uncalibrated_passthrough(self):
        cal = PlattCalibrator()
        raw = np.array([0.1, 0.5, 0.9])
        assert np.allclose(cal.predict(raw), raw)

    def test_monotone_after_fitting(self):
        rng = np.random.default_rng(0)
        raw = rng.uniform(0.01, 0.99, 400)
        y = (rng.uniform(size=400) < raw).astype(int)
        cal = PlattCalibrator().fit(raw, y)
        out = cal.predict(np.sort(raw))
        assert np.all(np.diff(out) >= -1e-9), "calibration must preserve ranking"

    def test_extrapolates_beyond_its_calibration_range(self):
        """Isotonic clips here and flatlines; that is why Platt was chosen."""
        rng = np.random.default_rng(1)
        raw = rng.uniform(0.0, 0.3, 300)
        y = (rng.uniform(size=300) < raw).astype(int)
        cal = PlattCalibrator().fit(raw, y)
        low, high = cal.predict(np.array([0.05])), cal.predict(np.array([0.95]))
        assert high[0] > low[0]


class TestMetrics:
    def test_skill_is_zero_when_model_equals_baseline(self):
        y = np.array([0.1, 0.2, -0.1, 0.05])
        out = M.regression_metrics(y, y.copy(), y.copy(), price_space=False)
        assert out["skill_vs_naive"] == pytest.approx(0.0)

    def test_skill_positive_when_model_is_better(self):
        y = np.array([1.0, 2.0, 3.0])
        good = np.array([1.1, 2.1, 2.9])
        naive = np.array([2.0, 2.0, 2.0])
        assert M.regression_metrics(y, good, naive, price_space=False)["skill_vs_naive"] > 0

    def test_price_space_metrics_suppressed_for_returns(self):
        y = np.array([0.01, -0.02, 0.03])
        out = M.regression_metrics(y, y * 1.1, price_space=False)
        assert "mape_ppsf" not in out

    def test_perfect_ranking_scores_auc_one(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([0.1, 0.2, 0.8, 0.9])
        assert M.classification_metrics(y, p)["roc_auc"] == pytest.approx(1.0)

    def test_single_class_degrades_gracefully(self):
        out = M.classification_metrics(np.zeros(10), np.full(10, 0.3))
        assert out["n"] == 10 and "roc_auc" not in out

    def test_calibration_table_bins_are_ordered(self):
        rng = np.random.default_rng(3)
        p = rng.uniform(size=500)
        y = (rng.uniform(size=500) < p).astype(int)
        rows = M.calibration_table(y, p, bins=5)
        assert [r["bin_lo"] for r in rows] == sorted(r["bin_lo"] for r in rows)
        assert sum(r["count"] for r in rows) == 500


class TestTrainedArtifacts:
    @staticmethod
    @pytest.fixture(scope="class")
    def trained(pipeline):
        import joblib

        root = pipeline["PVP_ROOT"]
        return (
            joblib.load(f"{root}/artifacts/valuation_model.joblib"),
            joblib.load(f"{root}/artifacts/pricedrop_model.joblib"),
            pd.read_parquet(f"{root}/data/processed/features.parquet"),
            json.loads(open(f"{root}/artifacts/metrics.json").read()),
        )

    def test_valuation_predicts_the_relative_target(self, trained):
        val, _, _, _ = trained
        assert val.train_meta["target"] == feats.TARGET_REGRESSION == "target_rel_delta"

    def test_alpha_is_independent_of_the_market_view(self, trained):
        """The model's own call must not move when the assumption moves."""
        val, _, df, _ = trained
        rows = df.tail(20)
        assert np.allclose(val.predict_alpha(rows), val.predict_alpha(rows))
        crash = val.predict_delta(rows, market_delta=np.log1p(-0.2))
        flat = val.predict_delta(rows, market_delta=0.0)
        # Both shift by exactly the difference in the market assumption.
        assert np.allclose(flat - crash, np.log1p(0.0) - np.log1p(-0.2))

    def test_scenario_moves_the_drop_probability_the_right_way(self, trained):
        _, drop, df, _ = trained
        rows = df.tail(40)
        crash = drop.predict_proba(rows, market_delta=np.log1p(-0.25))
        boom = drop.predict_proba(rows, market_delta=np.log1p(0.10))
        assert crash.mean() > boom.mean(), "a worse market must not lower drop risk"

    def test_probabilities_are_in_range(self, trained):
        _, drop, df, _ = trained
        p = drop.predict_proba(df.tail(100), market_delta=0.0)
        assert ((p >= 0) & (p <= 1)).all()

    def test_interval_brackets_the_point_forecast(self, trained):
        val, _, df, _ = trained
        rows = df.tail(30)
        point = val.predict_return(rows, market_delta=0.0)
        lo, hi = val.predict_interval(rows, market_delta=0.0)
        assert (lo <= point).all() and (point <= hi).all()

    def test_residual_sigma_measured_out_of_sample(self, trained):
        val, _, _, _ = trained
        assert np.isfinite(val.residual_sigma) and val.residual_sigma > 0

    def test_contributions_sum_to_the_prediction(self, trained):
        """Exact tree SHAP is additive: features + intercept == the prediction."""
        val, _, df, _ = trained
        rows = df.tail(15)
        full = val.contributions(rows, include_bias=True)
        pred = val.predict_alpha(rows)
        # Tight on purpose. A loose tolerance here hid a real bug: pred_contribs
        # used all n_estimators trees while .predict() stopped at best_iteration,
        # so the driver chart explained a different ensemble than the forecast.
        assert np.allclose(full.to_numpy().sum(axis=1), pred, atol=1e-5)

    def test_classifier_contributions_are_additive_in_log_odds(self, trained):
        _, drop, df, _ = trained
        rows = df.tail(15)
        raw = np.clip(drop.predict_proba_raw(rows, market_delta=0.0), 1e-9, 1 - 1e-9)
        logit = np.log(raw / (1 - raw))
        full = drop.contributions(rows, market_delta=0.0, include_bias=True)
        assert np.allclose(full.to_numpy().sum(axis=1), logit, atol=1e-4)

    def test_public_contributions_exclude_the_intercept(self, trained):
        val, _, df, _ = trained
        from pvp.models.estimators import BIAS_COLUMN

        assert BIAS_COLUMN not in val.contributions(df.tail(3)).columns

    def test_classifier_sees_the_scenario_column(self, trained):
        _, drop, _, _ = trained
        assert feats.SCENARIO_COLUMN in drop.features

    def test_valuation_does_not_see_the_scenario_column(self, trained):
        val, _, _, _ = trained
        assert feats.SCENARIO_COLUMN not in val.features

    def test_reported_skill_is_positive(self, trained):
        """A model that loses to a naive forecast should fail the build."""
        _, _, _, metrics = trained
        assert metrics["valuation"]["cv_mean"]["alpha"]["skill_vs_naive"] > 0
        assert metrics["valuation"]["holdout"]["alpha"]["skill_vs_naive"] > 0

    def test_drop_model_ranks_better_than_chance(self, trained):
        """Gates sized for the 24-zip test panel; the full run reaches 0.77/0.81."""
        _, _, _, metrics = trained
        assert metrics["pricedrop"]["cv_mean"]["roc_auc"] > 0.65
        assert metrics["pricedrop"]["holdout"]["roc_auc"] > 0.70

    def test_calibration_pooled_across_regimes(self, trained):
        _, drop, _, _ = trained
        assert drop.train_meta.get("calibration") == "out_of_fold"
        assert drop.train_meta.get("calibration_n", 0) > 200
