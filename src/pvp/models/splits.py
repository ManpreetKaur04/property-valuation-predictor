"""Time-aware validation for a panel with forward-looking targets.

Random k-fold on this dataset would be meaningless. Two leaks have to be shut:

1. **Chronology.** Training on 2022 to predict 2009 is not forecasting.
2. **Target overlap.** The label at quarter *t* is built from the price at
   *t + horizon*. A training row from 2019Q4 with a 4-quarter horizon already
   contains 2020Q4 information, so validating on 2020Q4 would score the model
   on data it was fitted with. The fix is an **embargo**: leave at least
   ``horizon`` quarters unused between the end of training and the start of
   validation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Split:
    """One walk-forward fold, expressed as positional indices."""

    name: str
    train_idx: np.ndarray
    test_idx: np.ndarray
    train_quarters: tuple[int, int]
    test_quarters: tuple[int, int]

    def __repr__(self) -> str:  # pragma: no cover - display only
        return (
            f"Split({self.name}: train q{self.train_quarters[0]}-{self.train_quarters[1]}"
            f" n={len(self.train_idx)} | test q{self.test_quarters[0]}-{self.test_quarters[1]}"
            f" n={len(self.test_idx)})"
        )


def holdout_split(
    qindex: pd.Series, test_quarters: int, embargo: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """Final out-of-sample block: the most recent ``test_quarters`` quarters.

    Returns ``(train_idx, test_idx, first_test_quarter)``. Training stops
    ``embargo`` quarters before the test block begins.

    Note the ``- 1``: the last training quarter is ``test_start - embargo - 1``,
    not ``test_start - embargo``. With ``embargo == horizon`` the latter's label
    lands *exactly* on the first test quarter, which is a one-quarter leak that
    ``assert_no_target_overlap`` will (and did) catch.
    """
    q = np.asarray(qindex, dtype=float)
    quarters = np.unique(q[~np.isnan(q)])
    if len(quarters) <= test_quarters + embargo + 1:
        raise ValueError(
            f"Need more than {test_quarters + embargo + 1} quarters to hold out "
            f"{test_quarters} with an embargo of {embargo}; got {len(quarters)}."
        )
    test_start = quarters[-test_quarters]
    train_end = test_start - embargo - 1
    return (
        np.flatnonzero(q <= train_end),
        np.flatnonzero(q >= test_start),
        int(test_start),
    )


def walk_forward_splits(
    qindex: pd.Series,
    n_splits: int = 4,
    embargo: int = 4,
    test_quarters: int = 12,
) -> list[Split]:
    """Expanding-window folds over everything before the final holdout block.

    Each fold trains on all history up to a cut, skips ``embargo`` quarters,
    then validates on the next slice. The final holdout block is excluded
    entirely so it stays genuinely untouched until the end.
    """
    q = np.asarray(qindex, dtype=float)
    quarters = np.unique(q[~np.isnan(q)])
    dev = quarters[:-test_quarters] if test_quarters else quarters

    usable = len(dev) - embargo
    if usable < 2 * n_splits:
        raise ValueError(
            f"{len(dev)} development quarters cannot support {n_splits} folds "
            f"with an embargo of {embargo}."
        )

    block = usable // (n_splits + 1)
    splits: list[Split] = []
    for k in range(1, n_splits + 1):
        train_end = dev[block * k - 1]
        val_lo = train_end + embargo + 1
        val_hi = val_lo + block - 1
        train_idx = np.flatnonzero(q <= train_end)
        test_idx = np.flatnonzero((q >= val_lo) & (q <= val_hi))
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue
        splits.append(
            Split(
                name=f"fold{k}",
                train_idx=train_idx,
                test_idx=test_idx,
                train_quarters=(int(dev[0]), int(train_end)),
                test_quarters=(int(val_lo), int(val_hi)),
            )
        )
    if not splits:  # pragma: no cover - guarded by the check above
        raise ValueError("No usable walk-forward folds were produced.")
    return splits


def assert_no_target_overlap(
    qindex: pd.Series, train_idx: np.ndarray, test_idx: np.ndarray, horizon: int
) -> None:
    """Raise if any training label reaches into the test window.

    Cheap to run and worth running: a silently leaking split produces
    beautiful metrics and a worthless model.
    """
    q = np.asarray(qindex, dtype=float)
    if len(train_idx) == 0 or len(test_idx) == 0:
        return
    last_train_label = q[train_idx].max() + horizon
    first_test = q[test_idx].min()
    if last_train_label >= first_test:
        raise AssertionError(
            f"Target leak: training labels reach quarter {last_train_label:.0f} "
            f"but the test window opens at {first_test:.0f}. "
            f"Increase the embargo to at least {horizon}."
        )


__all__ = ["Split", "assert_no_target_overlap", "holdout_split", "walk_forward_splits"]
