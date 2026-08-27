"""Scoring layer: turn fitted models into the numbers the dashboard shows.

Every forecast here is conditional on a **market scenario** - an assumed
metro-wide real move over the horizon. That is not a modelling shortcut; it is
the honest shape of the problem. Cross-sectional skill is real and measured
(~+17% over naive, stable across folds); market-timing skill from ~70 quarters
of history is not. Making the market view an explicit input keeps the two
separate instead of blending a solid answer with a fabricated one.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from pvp.config import CFG, FEATURE_TABLE, PRICEDROP_MODEL, VALUATION_MODEL
from pvp.features import build as feats
from pvp.models.estimators import PriceDropModel, ValuationModel


@dataclass(frozen=True)
class Scenario:
    """A market view, expressed as a real log move over the horizon."""

    key: str
    label: str
    market_delta: float
    note: str


#: Preset market views. The percentages are grounded in the panel's own history:
#: the 2008-11 crash and the 2022-23 rate shock are the two worst metro-level
#: four-quarter real moves in the data.
SCENARIOS: tuple[Scenario, ...] = (
    Scenario("surge", "Continued surge (+8%)", np.log1p(0.08), "Repeat of the 2020-22 run-up."),
    Scenario(
        "flat", "Flat real prices (0%)", 0.0, "Nominal prices track inflation. The neutral default."
    ),
    Scenario("mild", "Mild correction (-5%)", np.log1p(-0.05), "An ordinary cyclical pause."),
    Scenario(
        "rate_shock",
        "Rate-shock correction (-12%)",
        np.log1p(-0.12),
        "Comparable to the 2022-23 repricing.",
    ),
    Scenario(
        "crash", "Severe crash (-22%)", np.log1p(-0.22), "Comparable to the worst year of 2008-11."
    ),
)

SCENARIOS_BY_KEY: dict[str, Scenario] = {s.key: s for s in SCENARIOS}
DEFAULT_SCENARIO = "flat"

#: Probability cuts for the risk label shown in the UI.
RISK_BANDS: tuple[tuple[float, str], ...] = (
    (0.10, "Low"),
    (0.25, "Moderate"),
    (0.45, "Elevated"),
    (1.01, "High"),
)


def risk_band(prob: float) -> str:
    for cut, label in RISK_BANDS:
        if prob < cut:
            return label
    return "High"


@dataclass
class Bundle:
    """Everything needed to score: both models plus the feature panel."""

    valuation: ValuationModel
    pricedrop: PriceDropModel
    features: pd.DataFrame

    @property
    def latest_quarter(self) -> str:
        return str(self.features["quarter"].max())


def load_bundle(
    valuation_path: Path | None = None,
    pricedrop_path: Path | None = None,
    features_path: Path | None = None,
) -> Bundle:
    """Load artefacts from disk, with an actionable error if they are missing."""
    paths = {
        "valuation model": Path(valuation_path or VALUATION_MODEL),
        "price-drop model": Path(pricedrop_path or PRICEDROP_MODEL),
        "feature table": Path(features_path or FEATURE_TABLE),
    }
    missing = [f"{name} ({path})" for name, path in paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing artefacts: " + "; ".join(missing) + ". Run `pvp all` first."
        )
    return Bundle(
        valuation=joblib.load(paths["valuation model"]),
        pricedrop=joblib.load(paths["price-drop model"]),
        features=pd.read_parquet(paths["feature table"]),
    )


def snapshot(df: pd.DataFrame, quarter: str | None = None) -> pd.DataFrame:
    """One row per zip for the requested quarter (default: the most recent)."""
    quarter = quarter or str(df["quarter"].max())
    out = df.loc[df["quarter"] == quarter].copy()
    if out.empty:
        raise ValueError(f"No panel rows for quarter {quarter!r}.")
    return out.reset_index(drop=True)


def score(
    bundle: Bundle,
    rows: pd.DataFrame,
    scenario: str | float = DEFAULT_SCENARIO,
    interval_z: float = 1.28,
) -> pd.DataFrame:
    """Forecast value and drop risk for each row under one market scenario."""
    market_delta = (
        SCENARIOS_BY_KEY[scenario].market_delta if isinstance(scenario, str) else float(scenario)
    )
    horizon = CFG.features.horizon

    alpha = bundle.valuation.predict_alpha(rows)
    exp_return = bundle.valuation.predict_return(rows, market_delta=market_delta)
    lo, hi = bundle.valuation.predict_interval(rows, market_delta=market_delta, z=interval_z)
    prob = bundle.pricedrop.predict_proba(rows, market_delta=market_delta)

    current = rows["real_ppsf"].to_numpy(dtype=float)
    out = pd.DataFrame(
        {
            "zip": rows["zip"].to_numpy(),
            "neighborhood": rows["neighborhood"].to_numpy(),
            "metro": rows["metro"].to_numpy(),
            "quarter": rows["quarter"].to_numpy(),
            "current_ppsf": current,
            "median_price": rows["real_median_price"].to_numpy(dtype=float),
            "n_sales": rows["n_sales"].to_numpy(dtype=float),
            "alpha_log": alpha,
            "alpha_pct": np.expm1(alpha),
            "expected_return": exp_return,
            "return_lo": lo,
            "return_hi": hi,
            "forecast_ppsf": current * (1.0 + exp_return),
            "forecast_ppsf_lo": current * (1.0 + lo),
            "forecast_ppsf_hi": current * (1.0 + hi),
            "drop_probability": prob,
            "violent_per_1k": rows["violent_per_1k"].to_numpy(dtype=float),
            "school_rating": rows["school_rating"].to_numpy(dtype=float),
            "thin_market": rows["thin_market"].to_numpy(dtype=float),
            "price_interpolated": rows["price_interpolated"].to_numpy(dtype=float),
        }
    )
    out["risk_band"] = [risk_band(p) for p in prob]
    out["horizon_quarters"] = horizon
    out["market_delta"] = market_delta
    out["market_return"] = np.expm1(market_delta)
    return out.sort_values("drop_probability", ascending=False).reset_index(drop=True)


def score_all_scenarios(bundle: Bundle, rows: pd.DataFrame) -> pd.DataFrame:
    """Long-format scores across every preset scenario, for the tornado view."""
    frames = []
    for sc in SCENARIOS:
        part = score(bundle, rows, sc.key)
        part["scenario"] = sc.key
        part["scenario_label"] = sc.label
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def drivers(
    bundle: Bundle,
    rows: pd.DataFrame,
    which: str = "valuation",
    scenario: str | float = DEFAULT_SCENARIO,
    top: int = 10,
) -> pd.DataFrame:
    """Signed per-feature contributions for a single row.

    Uses exact tree SHAP from the booster, so the numbers add up to the
    prediction rather than approximating it.
    """
    if len(rows) != 1:
        raise ValueError(f"drivers() explains exactly one row; got {len(rows)}.")
    if which == "valuation":
        contrib = bundle.valuation.contributions(rows)
        unit = "log points of alpha"
    else:
        market_delta = (
            SCENARIOS_BY_KEY[scenario].market_delta
            if isinstance(scenario, str)
            else float(scenario)
        )
        contrib = bundle.pricedrop.contributions(rows, market_delta=market_delta)
        unit = "log-odds of a drop"

    series = contrib.iloc[0]
    out = (
        pd.DataFrame({"feature": series.index, "contribution": series.to_numpy(dtype=float)})
        .assign(magnitude=lambda d: d["contribution"].abs())
        .sort_values("magnitude", ascending=False)
        .head(top)
        .drop(columns="magnitude")
        .reset_index(drop=True)
    )
    out["value"] = [rows.iloc[0].get(f, np.nan) for f in out["feature"]]
    out["unit"] = unit
    return out


def backtest_series(bundle: Bundle, zip_code: str) -> pd.DataFrame:
    """Realised vs predicted forward price for one zip, across its history.

    Predictions use the *realised* metro move, so the chart isolates the
    model's cross-sectional call rather than mixing in a market forecast the
    model was never asked to make.
    """
    rows = bundle.features.loc[bundle.features["zip"] == zip_code].sort_values("quarter")
    if rows.empty:
        raise ValueError(f"Unknown zip {zip_code!r}.")

    labelled = rows.loc[rows[feats.TARGET_REGRESSION].notna()]
    out = pd.DataFrame(
        {
            "quarter": rows["quarter"].to_numpy(),
            "real_ppsf": rows["real_ppsf"].to_numpy(dtype=float),
            "n_sales": rows["n_sales"].to_numpy(dtype=float),
            "price_interpolated": rows["price_interpolated"].to_numpy(dtype=float),
        }
    )
    if labelled.empty:
        return out

    horizon = CFG.features.horizon
    origin = pd.PeriodIndex(labelled["quarter"], freq="Q-DEC")

    # The forecast belongs at the quarter it is *about*, not the quarter it was
    # made in. Plotting a 4-quarter-ahead call against its origin quarter makes
    # any trending market look like a systematic model bias, because the line is
    # simply shifted four quarters left of the price it is predicting.
    forecast = pd.DataFrame(
        {
            "quarter": (origin + horizon).astype(str),
            "forecast_ppsf": np.exp(bundle.valuation.predict(labelled, market_delta=None)),
            "forecast_made_in": labelled["quarter"].to_numpy(),
        }
    )

    # Risk, by contrast, is an assessment *as of* its origin quarter, and the
    # realised label belongs there too - so this one is not shifted.
    risk = pd.DataFrame(
        {
            "quarter": labelled["quarter"].to_numpy(),
            "drop_probability": bundle.pricedrop.predict_proba(labelled, market_delta=None),
            "actual_drop": labelled[feats.TARGET_CLASSIFICATION].to_numpy(dtype=float),
        }
    )
    return out.merge(forecast, on="quarter", how="left").merge(risk, on="quarter", how="left")


__all__ = [
    "DEFAULT_SCENARIO",
    "RISK_BANDS",
    "SCENARIOS",
    "SCENARIOS_BY_KEY",
    "Bundle",
    "Scenario",
    "backtest_series",
    "drivers",
    "load_bundle",
    "risk_band",
    "score",
    "score_all_scenarios",
    "snapshot",
]
