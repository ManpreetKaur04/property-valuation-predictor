"""Train, walk-forward validate and persist both models.

Per model: score across expanding-window folds, score once on a final holdout
block it has never touched, then refit on all labelled data and ship that. The
metrics come from the folds and the holdout; the shipped model is the one that
saw the most history.

The valuation model is scored three ways on purpose, because a single number
would be misleading:

``alpha``
    Can it pick which neighbourhood beats its metro? This is what the model is
    actually fitted on, and where the skill is.
``level_market_known``
    Given a correct market view, how accurate is the price level? This is the
    number that matters when a user drives the scenario controls.
``level_flat_market``
    With no market view at all (real prices assumed flat), how does it compare
    to the naive forecast? Reported so the honest unconditional answer is on
    the record next to the flattering conditional one.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from pvp.config import (
    CFG,
    FEATURE_TABLE,
    METRICS,
    PRICEDROP_MODEL,
    VALUATION_MODEL,
    Config,
    ensure_dirs,
)
from pvp.features import build as feats
from pvp.models import metrics as M
from pvp.models import splits as S
from pvp.models.estimators import PriceDropModel, ValuationModel


def load_feature_table(path: Path | None = None) -> pd.DataFrame:
    path = Path(path or FEATURE_TABLE)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `pvp features` first.")
    return pd.read_parquet(path)


def labelled(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Rows whose forward label exists - the tail of the panel has none yet."""
    return df.loc[df[target].notna()].reset_index(drop=True)


def _quarter_label(df: pd.DataFrame, qindex: int) -> str:
    match = df.loc[df["qindex"] == qindex, "quarter"]
    return str(match.iloc[0]) if len(match) else f"q{qindex}"


def _window(data: pd.DataFrame, split: S.Split) -> dict[str, str]:
    return {
        "fold": split.name,
        "train_to": _quarter_label(data, split.train_quarters[1]),
        "test_from": _quarter_label(data, split.test_quarters[0]),
        "test_to": _quarter_label(data, split.test_quarters[1]),
    }


# ------------------------------------------------------------------ valuation


def _score_valuation(model: ValuationModel, te: pd.DataFrame, target: str) -> dict:
    """The three views described in the module docstring."""
    y_alpha = te[target].to_numpy(dtype=float)
    y_level = te["target_fwd_log_ppsf"].to_numpy(dtype=float)
    naive_level = te["baseline_fwd_log_ppsf"].to_numpy(dtype=float)

    alpha = M.regression_metrics(
        y_alpha, model.predict_alpha(te), np.zeros(len(te)), price_space=False
    )
    alpha["ridge_mae_log"] = M.regression_metrics(
        y_alpha, model.predict_alpha_baseline(te), price_space=False
    )["mae_log"]

    return {
        "alpha": alpha,
        # market_delta=None picks up the realised metro move on the frame.
        "level_market_known": M.regression_metrics(
            y_level, model.predict(te, market_delta=None), naive_level
        ),
        "level_flat_market": M.regression_metrics(
            y_level, model.predict(te, market_delta=0.0), naive_level
        ),
    }


def train_valuation(df: pd.DataFrame, cfg: Config | None = None) -> tuple[ValuationModel, dict]:
    cfg = cfg or CFG
    features = list(feats.FEATURE_COLUMNS)
    target = feats.TARGET_REGRESSION
    data = labelled(df, target)

    folds = S.walk_forward_splits(
        data["qindex"], cfg.model.n_splits, cfg.model.embargo, cfg.model.test_quarters
    )

    fold_scores: list[dict] = []
    for split in folds:
        S.assert_no_target_overlap(
            data["qindex"], split.train_idx, split.test_idx, cfg.features.horizon
        )
        tr, te = data.iloc[split.train_idx], data.iloc[split.test_idx]
        tr_fit, tr_val = _inner_split(tr, cfg.model.calib_quarters)
        model = ValuationModel(features, cfg.features.horizon).fit(tr_fit, target, valid=tr_val)
        fold_scores.append({**_window(data, split), **_score_valuation(model, te, target)})

    # ---- untouched holdout ----
    tr_idx, te_idx, test_start = S.holdout_split(
        data["qindex"], cfg.model.test_quarters, cfg.model.embargo
    )
    S.assert_no_target_overlap(data["qindex"], tr_idx, te_idx, cfg.features.horizon)
    tr, te = data.iloc[tr_idx], data.iloc[te_idx]
    tr_fit, tr_val = _inner_split(tr, cfg.model.calib_quarters)
    holdout_model = ValuationModel(features, cfg.features.horizon).fit(tr_fit, target, valid=tr_val)
    holdout = {
        "test_from": _quarter_label(data, test_start),
        "test_to": str(data["quarter"].max()),
        **_score_valuation(holdout_model, te, target),
    }

    # ---- ship a model trained on everything labelled ----
    fit_all, val_all = _inner_split(data, cfg.model.calib_quarters)
    final = ValuationModel(features, cfg.features.horizon).fit(fit_all, target, valid=val_all)

    report = {
        "target": target,
        "folds": fold_scores,
        "cv_mean": {
            "alpha": _mean_of(
                [f["alpha"] for f in fold_scores],
                ("mae_log", "rmse_log", "skill_vs_naive", "ridge_mae_log"),
            ),
            "level_market_known": _mean_of(
                [f["level_market_known"] for f in fold_scores],
                ("mae_log", "mape_ppsf", "median_ape_ppsf", "skill_vs_naive"),
            ),
            "level_flat_market": _mean_of(
                [f["level_flat_market"] for f in fold_scores],
                ("mae_log", "mape_ppsf", "skill_vs_naive"),
            ),
        },
        "holdout": holdout,
        "train_meta": final.train_meta,
        "residual_sigma": final.residual_sigma,
        "importances": final.importances().head(25).to_dict("records"),
        "n_features": len(features),
        "horizon_quarters": cfg.features.horizon,
    }
    return final, report


# ------------------------------------------------------------------ price drop


def train_pricedrop(df: pd.DataFrame, cfg: Config | None = None) -> tuple[PriceDropModel, dict]:
    cfg = cfg or CFG
    features = list(feats.CLASSIFIER_COLUMNS)
    target = feats.TARGET_CLASSIFICATION
    data = labelled(df, target)

    folds = S.walk_forward_splits(
        data["qindex"], cfg.model.n_splits, cfg.model.embargo, cfg.model.test_quarters
    )

    fold_scores: list[dict] = []
    for split in folds:
        S.assert_no_target_overlap(
            data["qindex"], split.train_idx, split.test_idx, cfg.features.horizon
        )
        tr, te = data.iloc[split.train_idx], data.iloc[split.test_idx]
        tr_fit, tr_val = _inner_split(tr, cfg.model.calib_quarters)
        model = PriceDropModel(features, cfg.features.horizon, cfg.features.drop_threshold).fit(
            tr_fit, target, valid=tr_val
        )
        model.calibrate_out_of_fold(tr, target, _inner_folds(tr, cfg))
        score = M.classification_metrics(te[target].to_numpy(dtype=float), model.predict_proba(te))
        fold_scores.append({**_window(data, split), **score})

    tr_idx, te_idx, test_start = S.holdout_split(
        data["qindex"], cfg.model.test_quarters, cfg.model.embargo
    )
    S.assert_no_target_overlap(data["qindex"], tr_idx, te_idx, cfg.features.horizon)
    tr, te = data.iloc[tr_idx], data.iloc[te_idx]
    tr_fit, tr_val = _inner_split(tr, cfg.model.calib_quarters)
    holdout_model = PriceDropModel(features, cfg.features.horizon, cfg.features.drop_threshold).fit(
        tr_fit, target, valid=tr_val
    )
    holdout_model.calibrate_out_of_fold(tr, target, _inner_folds(tr, cfg))
    probs = holdout_model.predict_proba(te)
    holdout = {
        "test_from": _quarter_label(data, test_start),
        "test_to": str(data["quarter"].max()),
        **M.classification_metrics(te[target].to_numpy(dtype=float), probs),
    }
    calibration = M.calibration_table(te[target].to_numpy(dtype=float), probs)

    fit_all, val_all = _inner_split(data, cfg.model.calib_quarters)
    final = PriceDropModel(features, cfg.features.horizon, cfg.features.drop_threshold).fit(
        fit_all, target, valid=val_all
    )
    final.calibrate_out_of_fold(data, target, _inner_folds(data, cfg))

    report = {
        "target": target,
        "folds": fold_scores,
        "cv_mean": _mean_of(
            fold_scores,
            (
                "roc_auc",
                "pr_auc",
                "brier",
                "log_loss",
                "lift_top_decile",
                "precision_top_decile",
                "base_rate",
            ),
        ),
        "holdout": holdout,
        "calibration": calibration,
        "train_meta": final.train_meta,
        "importances": final.importances().head(25).to_dict("records"),
        "drop_threshold": cfg.features.drop_threshold,
        "horizon_quarters": cfg.features.horizon,
        "scenario_column": feats.SCENARIO_COLUMN,
    }
    return final, report


# --------------------------------------------------------------------- shared


def _inner_folds(train: pd.DataFrame, cfg: Config) -> list[S.Split]:
    """Walk-forward folds *inside* a training window, for OOF calibration.

    ``test_quarters=0`` because the outer holdout is already excluded from
    ``train``; these folds may use all of what is left.
    """
    try:
        return S.walk_forward_splits(
            train["qindex"], n_splits=3, embargo=cfg.model.embargo, test_quarters=0
        )
    except ValueError:
        # Early folds can be too short to subdivide; the tail-block calibrator
        # fitted in .fit() stays in place.
        return []


def _inner_split(train: pd.DataFrame, width: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carve an early-stopping / calibration block off the end of training.

    The block is the final ``width`` quarters of the training window. It sits
    strictly before any test window, so using it costs nothing in leakage terms
    and buys early stopping, probability calibration and a residual-spread
    estimate that is not measured on the fit itself.
    """
    quarters = np.sort(train["qindex"].unique())
    if len(quarters) <= width + 2:
        return train, train.iloc[0:0]
    cut = quarters[-width]
    return train.loc[train["qindex"] < cut], train.loc[train["qindex"] >= cut]


def _mean_of(scores: list[dict], keys: tuple[str, ...]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in keys:
        vals = [s[k] for s in scores if isinstance(s.get(k), int | float)]
        if vals:
            out[k] = float(np.mean(vals))
    return out


def run(save: bool = True, cfg: Config | None = None) -> dict:
    """Train both models end to end and write artefacts plus a metrics file."""
    cfg = cfg or CFG
    if cfg.model.embargo < cfg.features.horizon:
        raise ValueError(
            f"embargo ({cfg.model.embargo}) must be at least the target horizon "
            f"({cfg.features.horizon}) or training labels leak into validation."
        )
    ensure_dirs()
    df = load_feature_table()

    valuation, val_report = train_valuation(df, cfg)
    pricedrop, drop_report = train_pricedrop(df, cfg)

    report = {
        "config": {"features": asdict(cfg.features), "model": asdict(cfg.model)},
        "data": {
            "rows": int(len(df)),
            "zips": int(df["zip"].nunique()),
            "quarters": [str(df["quarter"].min()), str(df["quarter"].max())],
            "labelled_rows": int(df[feats.TARGET_REGRESSION].notna().sum()),
        },
        "valuation": val_report,
        "pricedrop": drop_report,
    }

    if save:
        joblib.dump(valuation, VALUATION_MODEL)
        joblib.dump(pricedrop, PRICEDROP_MODEL)
        Path(METRICS).write_text(json.dumps(report, indent=2, default=str))
    return report


__all__ = ["labelled", "load_feature_table", "run", "train_pricedrop", "train_valuation"]
