"""The two estimators, and the design decisions baked into them.

Both are built on one empirical finding (see :func:`pvp.features.build.add_targets`):
a zip's forward move is *market + alpha*, and only alpha is predictable from
this data. So the market move is never predicted - it is an explicit scenario
the caller supplies - and the models handle the parts that are learnable.

**ValuationModel** regresses metro-relative alpha. Measured on walk-forward
folds it removes ~17% of the naive forecast's error, stably, in every fold.
Aimed at the absolute return instead, the identical model scores between -74%
and +22%: it spends its capacity memorising the training window's average
market move and then applies it to a window where that average is different.

**PriceDropModel** classifies the *absolute* drop - which is what a land buyer
asked about - but takes the market scenario as an input feature. That single
change lifts holdout ROC-AUC from 0.61 to 0.82 and Brier from 0.29 to 0.17,
because the question stops being "will the market fall?" (unanswerable) and
becomes "if the market falls like this, does *this* zip fall further?"
(answerable, and the actual decision).

Both keep ``NaN`` intact: XGBoost learns a default branch direction for missing
values, which beats imputing a guess on this data. The linear baseline cannot,
so it gets median imputation plus scaling - and the comparison is reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from pvp.config import CFG, ModelConfig


def as_matrix(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Coerce the feature block to plain float64, preserving ``NaN``."""
    out = df.reindex(columns=features).astype("float64")
    return out.replace([np.inf, -np.inf], np.nan)


class PlattCalibrator:
    """Logistic (Platt) rescaling of a raw score into a probability.

    Chosen over isotonic regression deliberately. Isotonic is a step function
    clipped to the range of its calibration set, so a calibrator fitted on a
    calm stretch can never emit a high probability afterwards - it flatlines
    during the one regime the dashboard exists to warn about. Platt scaling is
    a two-parameter monotone squash, so it degrades smoothly instead.
    """

    def __init__(self) -> None:
        self._lr = LogisticRegression(C=1.0, solver="lbfgs")
        self.fitted = False

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, raw: np.ndarray, y: np.ndarray) -> PlattCalibrator:
        self._lr.fit(self._logit(raw), np.asarray(y, dtype=int))
        self.fitted = True
        return self

    def predict(self, raw: np.ndarray) -> np.ndarray:
        if not self.fitted:
            return np.asarray(raw, dtype=float)
        return self._lr.predict_proba(self._logit(raw))[:, 1]


def build_linear_baseline() -> Pipeline:
    """Median-impute + scale + Ridge. Deliberately simple, and it must be beaten."""
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            ("ridge", Ridge(alpha=3.0)),
        ]
    )


def _resolve_market_delta(
    df: pd.DataFrame, market_delta: float | np.ndarray | None, column: str
) -> np.ndarray:
    """Turn a scenario argument into a per-row array of market log moves.

    ``None`` falls back to the column already on the frame if present (during
    training and back-testing that is the realised metro move), and otherwise
    to zero - "real prices hold flat", the honest default assumption.
    """
    if market_delta is None:
        if column in df.columns:
            return df[column].to_numpy(dtype=float)
        return np.zeros(len(df), dtype=float)
    if np.isscalar(market_delta):
        return np.full(len(df), float(market_delta))
    arr = np.asarray(market_delta, dtype=float)
    if arr.shape != (len(df),):
        raise ValueError(f"market_delta must be scalar or length {len(df)}, got {arr.shape}.")
    return arr


# ------------------------------------------------------------------ valuation


@dataclass
class ValuationModel:
    """Forecasts metro-relative alpha, and rebuilds a price level from it."""

    features: list[str]
    horizon: int
    params: dict = field(default_factory=dict)
    model: XGBRegressor | None = None
    baseline: Pipeline | None = None
    #: Std-dev of validation residuals, used for the dashboard's error band.
    residual_sigma: float = float("nan")
    scenario_column: str = "market_fwd_delta"
    train_meta: dict = field(default_factory=dict)

    def fit(
        self,
        train: pd.DataFrame,
        target_col: str,
        valid: pd.DataFrame | None = None,
        fit_baseline: bool = True,
    ) -> ValuationModel:
        params = {**CFG.model.xgb_regressor, **self.params}
        x = as_matrix(train, self.features)
        y = train[target_col].to_numpy(dtype=float)

        eval_set = None
        if valid is not None and len(valid):
            eval_set = [(as_matrix(valid, self.features), valid[target_col].to_numpy(dtype=float))]
        else:
            params.pop("early_stopping_rounds", None)

        self.model = XGBRegressor(**params)
        self.model.fit(x, y, eval_set=eval_set, verbose=False)

        if fit_baseline:
            self.baseline = build_linear_baseline().fit(x, y)

        # Residual spread comes from held-out rows, never from the fit itself -
        # in-sample residuals would make the error band look half its true width.
        if valid is not None and len(valid) > 5:
            resid = valid[target_col].to_numpy(dtype=float) - self.predict_alpha(valid)
            self.residual_sigma = float(np.nanstd(resid, ddof=1))

        self.train_meta = {
            "n_train": int(len(train)),
            "n_valid": int(len(valid)) if valid is not None else 0,
            "best_iteration": int(getattr(self.model, "best_iteration", -1) or -1),
            "residual_sigma": self.residual_sigma,
            "target": target_col,
        }
        return self

    # -- the quantity actually modelled ----------------------------------
    def predict_alpha(self, df: pd.DataFrame) -> np.ndarray:
        """Expected out/under-performance vs the metro, in log points."""
        if self.model is None:
            raise RuntimeError("ValuationModel is not fitted.")
        return self.model.predict(as_matrix(df, self.features))

    def predict_alpha_baseline(self, df: pd.DataFrame) -> np.ndarray:
        if self.baseline is None:
            raise RuntimeError("Linear baseline is not fitted.")
        return self.baseline.predict(as_matrix(df, self.features))

    # -- reconstruction under a market assumption ------------------------
    def predict_delta(
        self, df: pd.DataFrame, market_delta: float | np.ndarray | None = None
    ) -> np.ndarray:
        """Total forward log move = market scenario + predicted alpha."""
        return _resolve_market_delta(df, market_delta, self.scenario_column) + self.predict_alpha(
            df
        )

    def predict(
        self,
        df: pd.DataFrame,
        market_delta: float | np.ndarray | None = None,
        anchor_col: str = "log_real_ppsf",
    ) -> np.ndarray:
        """Forward log real price per square foot."""
        return df[anchor_col].to_numpy(dtype=float) + self.predict_delta(df, market_delta)

    def predict_return(
        self, df: pd.DataFrame, market_delta: float | np.ndarray | None = None
    ) -> np.ndarray:
        """Forward simple return - the number the dashboard shows."""
        return np.expm1(self.predict_delta(df, market_delta))

    def predict_interval(
        self,
        df: pd.DataFrame,
        market_delta: float | np.ndarray | None = None,
        z: float = 1.28,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Symmetric band around the forward return (default ~80%).

        The band comes from held-out residual spread, so it widens the forecast
        honestly rather than implying precision the model does not have.
        """
        delta = self.predict_delta(df, market_delta)
        sigma = 0.0 if not np.isfinite(self.residual_sigma) else self.residual_sigma
        return np.expm1(delta - z * sigma), np.expm1(delta + z * sigma)

    def predict_baseline(
        self,
        df: pd.DataFrame,
        market_delta: float | np.ndarray | None = None,
        anchor_col: str = "log_real_ppsf",
    ) -> np.ndarray:
        return (
            df[anchor_col].to_numpy(dtype=float)
            + _resolve_market_delta(df, market_delta, self.scenario_column)
            + self.predict_alpha_baseline(df)
        )

    def importances(self, kind: str = "gain") -> pd.DataFrame:
        return _importances(self.model, self.features, kind)

    def contributions(self, df: pd.DataFrame, include_bias: bool = False) -> pd.DataFrame:
        """Per-row feature contributions to predicted alpha, in log points."""
        return _contributions(self.model, as_matrix(df, self.features), self.features, include_bias)


# ------------------------------------------------------------------ price drop


@dataclass
class PriceDropModel:
    """Calibrated ``P(real price falls > threshold)`` under a market scenario."""

    features: list[str]
    horizon: int
    drop_threshold: float
    params: dict = field(default_factory=dict)
    model: XGBClassifier | None = None
    calibrator: PlattCalibrator | None = None
    scenario_column: str = "market_fwd_delta"
    train_meta: dict = field(default_factory=dict)

    def _design(self, df: pd.DataFrame, market_delta: float | np.ndarray | None) -> pd.DataFrame:
        """Feature block with the scenario column overridden as requested."""
        x = as_matrix(df, self.features)
        if self.scenario_column in x.columns:
            x[self.scenario_column] = _resolve_market_delta(df, market_delta, self.scenario_column)
        return x

    def fit(
        self, train: pd.DataFrame, target_col: str, valid: pd.DataFrame | None = None
    ) -> PriceDropModel:
        params = {**CFG.model.xgb_classifier, **self.params}
        x = self._design(train, None)
        y = train[target_col].to_numpy(dtype=float)

        # Downturn quarters are the minority; weight them back up so the model
        # does not settle on "prices always rise" - true ~70% of the time and
        # useless in exactly the 30% that matters.
        positive = max(y.sum(), 1.0)
        params.setdefault("scale_pos_weight", float((len(y) - positive) / positive))

        usable_valid = valid is not None and len(valid) > 0 and valid[target_col].nunique() > 1
        eval_set = None
        if usable_valid:
            eval_set = [(self._design(valid, None), valid[target_col].to_numpy(dtype=float))]
        else:
            params.pop("early_stopping_rounds", None)

        self.model = XGBClassifier(**params)
        self.model.fit(x, y, eval_set=eval_set, verbose=False)

        # Calibrate on held-back rows, never on the training rows -
        # self-calibration is indistinguishable from overconfidence.
        if usable_valid:
            raw = self.model.predict_proba(self._design(valid, None))[:, 1]
            self.calibrator = PlattCalibrator().fit(raw, valid[target_col].to_numpy(dtype=float))

        self.train_meta = {
            "n_train": int(len(train)),
            "n_valid": int(len(valid)) if valid is not None else 0,
            "base_rate": float(y.mean()),
            "scale_pos_weight": float(params["scale_pos_weight"]),
            "calibrated": self.calibrator is not None,
            "calibration": "tail_block",
            "best_iteration": int(getattr(self.model, "best_iteration", -1) or -1),
            "target": target_col,
        }
        return self

    def calibrate_out_of_fold(
        self,
        train: pd.DataFrame,
        target_col: str,
        folds: list,
        pooled_min: int = 200,
    ) -> PriceDropModel:
        """Refit the calibrator on out-of-fold scores pooled across regimes.

        Calibrating on the tail of the training window is leakage-free but
        fragile: with this panel the final eight quarters before the holdout are
        the calmest stretch in twenty years (a ~1% drop rate), so a calibrator
        fitted there learns "drops basically do not happen" and caps the
        dashboard's probabilities well below what a correction actually delivers.

        Out-of-fold scores fix that without touching the test window. Each
        internal fold trains on its own past and scores its own future; pooling
        those predictions yields a calibration set that spans the 2008 crash,
        the recovery and the surge, so the mapping from score to probability is
        anchored on more than one regime.
        """
        if self.model is None:
            raise RuntimeError("Fit the booster before calibrating it.")
        params = {**CFG.model.xgb_classifier, **self.params}
        params.pop("early_stopping_rounds", None)

        raws: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        for split in folds:
            sub_tr = train.iloc[split.train_idx]
            sub_te = train.iloc[split.test_idx]
            if sub_tr[target_col].nunique() < 2 or not len(sub_te):
                continue
            y_tr = sub_tr[target_col].to_numpy(dtype=float)
            positive = max(y_tr.sum(), 1.0)
            fold_params = {
                **params,
                "scale_pos_weight": float((len(y_tr) - positive) / positive),
            }
            booster = XGBClassifier(**fold_params)
            booster.fit(self._design(sub_tr, None), y_tr, verbose=False)
            raws.append(booster.predict_proba(self._design(sub_te, None))[:, 1])
            ys.append(sub_te[target_col].to_numpy(dtype=float))

        if not raws:
            return self
        raw = np.concatenate(raws)
        y = np.concatenate(ys)
        if len(raw) < pooled_min or len(np.unique(y)) < 2:
            return self

        self.calibrator = PlattCalibrator().fit(raw, y)
        self.train_meta["calibration"] = "out_of_fold"
        self.train_meta["calibration_n"] = int(len(raw))
        self.train_meta["calibration_base_rate"] = float(y.mean())
        return self

    def predict_proba_raw(
        self, df: pd.DataFrame, market_delta: float | np.ndarray | None = None
    ) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("PriceDropModel is not fitted.")
        return self.model.predict_proba(self._design(df, market_delta))[:, 1]

    def predict_proba(
        self, df: pd.DataFrame, market_delta: float | np.ndarray | None = None
    ) -> np.ndarray:
        raw = self.predict_proba_raw(df, market_delta)
        if self.calibrator is None:
            return raw
        return np.clip(self.calibrator.predict(raw), 0.0, 1.0)

    def importances(self, kind: str = "gain") -> pd.DataFrame:
        return _importances(self.model, self.features, kind)

    def contributions(
        self,
        df: pd.DataFrame,
        market_delta: float | np.ndarray | None = None,
        include_bias: bool = False,
    ) -> pd.DataFrame:
        """Per-row contributions to the drop log-odds, under a given scenario."""
        return _contributions(
            self.model, self._design(df, market_delta), self.features, include_bias
        )


#: Name of the intercept column when contributions are returned with the bias.
BIAS_COLUMN = "_bias"


def _contributions(
    model, x: pd.DataFrame, features: list[str], include_bias: bool = False
) -> pd.DataFrame:
    """Exact per-row SHAP contributions, straight from the booster.

    ``pred_contribs=True`` gives tree SHAP values without the ``shap`` package -
    one less dependency for something XGBoost already computes exactly. Values
    are in the model's output space (log-odds for the classifier), and the final
    column is the intercept. Set ``include_bias`` to keep it, in which case the
    row sum reconstructs the raw prediction exactly (to float32 precision).
    """
    import xgboost as xgb

    booster = model.get_booster()
    # Must mirror the tree subset .predict() uses. With early stopping the
    # sklearn wrapper predicts from trees 0..best_iteration, while the raw
    # booster would happily use all n_estimators of them - so contributions
    # would explain a larger ensemble than the one making the forecast.
    best = getattr(model, "best_iteration", None)
    iteration_range = (0, int(best) + 1) if best is not None and int(best) >= 0 else None
    raw = booster.predict(
        xgb.DMatrix(x, feature_names=features),
        pred_contribs=True,
        iteration_range=iteration_range,
    )
    columns = [*features, BIAS_COLUMN] if include_bias else features
    values = raw if include_bias else raw[:, :-1]
    return pd.DataFrame(values, columns=columns, index=x.index)


def _importances(model, features: list[str], kind: str) -> pd.DataFrame:
    if model is None:
        raise RuntimeError("Model is not fitted.")
    scores = model.get_booster().get_score(importance_type=kind)
    rows = [{"feature": f, "importance": float(scores.get(f, 0.0))} for f in features]
    out = pd.DataFrame(rows).sort_values("importance", ascending=False)
    total = out["importance"].sum()
    out["share"] = out["importance"] / total if total else 0.0
    return out.reset_index(drop=True)


def default_model_config() -> ModelConfig:
    return CFG.model


__all__ = [
    "BIAS_COLUMN",
    "PlattCalibrator",
    "PriceDropModel",
    "ValuationModel",
    "as_matrix",
    "build_linear_baseline",
    "default_model_config",
]
