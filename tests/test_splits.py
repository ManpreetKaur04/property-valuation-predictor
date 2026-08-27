"""The embargo is the only thing standing between this project and a fake score."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pvp.models import splits as S


@pytest.fixture
def qindex() -> pd.Series:
    # 40 quarters x 10 zips.
    return pd.Series(np.repeat(np.arange(40), 10))


class TestWalkForward:
    def test_folds_move_forward_in_time(self, qindex):
        folds = S.walk_forward_splits(qindex, n_splits=3, embargo=4, test_quarters=8)
        for f in folds:
            assert f.train_quarters[1] < f.test_quarters[0]
        starts = [f.test_quarters[0] for f in folds]
        assert starts == sorted(starts)

    def test_training_window_expands(self, qindex):
        folds = S.walk_forward_splits(qindex, n_splits=3, embargo=4, test_quarters=8)
        sizes = [len(f.train_idx) for f in folds]
        assert sizes == sorted(sizes)

    def test_embargo_gap_is_respected(self, qindex):
        embargo = 4
        for f in S.walk_forward_splits(qindex, n_splits=3, embargo=embargo, test_quarters=8):
            assert f.test_quarters[0] - f.train_quarters[1] > embargo

    def test_holdout_block_is_excluded_from_cv(self, qindex):
        test_quarters = 8
        folds = S.walk_forward_splits(qindex, 3, 4, test_quarters)
        holdout_start = 40 - test_quarters
        for f in folds:
            assert f.test_quarters[1] < holdout_start

    def test_train_and_test_never_share_a_row(self, qindex):
        for f in S.walk_forward_splits(qindex, 3, 4, 8):
            assert not set(f.train_idx) & set(f.test_idx)

    def test_refuses_impossible_geometry(self):
        with pytest.raises(ValueError, match="cannot support"):
            S.walk_forward_splits(pd.Series(np.arange(10)), n_splits=6, embargo=4, test_quarters=2)


class TestHoldout:
    def test_last_n_quarters_held_out(self, qindex):
        _, test_idx, start = S.holdout_split(qindex, test_quarters=8, embargo=4)
        assert start == 32
        assert set(np.asarray(qindex)[test_idx]) == set(range(32, 40))

    def test_gap_prevents_label_overlap(self, qindex):
        """Regression: train_end was test_start - embargo, one quarter too late."""
        horizon = 4
        train_idx, test_idx, _ = S.holdout_split(qindex, test_quarters=8, embargo=horizon)
        S.assert_no_target_overlap(qindex, train_idx, test_idx, horizon)

    def test_refuses_when_history_too_short(self):
        with pytest.raises(ValueError, match="Need more than"):
            S.holdout_split(pd.Series(np.arange(10)), test_quarters=8, embargo=4)


class TestLeakGuard:
    def test_detects_overlap(self, qindex):
        q = np.asarray(qindex)
        train_idx = np.flatnonzero(q <= 20)
        test_idx = np.flatnonzero(q >= 22)  # only a 2-quarter gap
        with pytest.raises(AssertionError, match="Target leak"):
            S.assert_no_target_overlap(qindex, train_idx, test_idx, horizon=4)

    def test_passes_with_adequate_gap(self, qindex):
        q = np.asarray(qindex)
        train_idx = np.flatnonzero(q <= 20)
        test_idx = np.flatnonzero(q >= 25)
        S.assert_no_target_overlap(qindex, train_idx, test_idx, horizon=4)

    def test_empty_split_is_a_no_op(self, qindex):
        S.assert_no_target_overlap(qindex, np.array([], dtype=int), np.array([1]), horizon=4)
