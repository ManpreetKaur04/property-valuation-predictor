"""Central configuration: filesystem layout, panel geometry and modelling knobs.

Everything downstream reads from :data:`CFG` so a single edit (or one
``PVP_*`` environment variable) reshapes the whole pipeline.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------- filesystem

# src/pvp/config.py -> src/pvp -> src -> <project root>
PROJECT_ROOT = Path(os.environ.get("PVP_ROOT", Path(__file__).resolve().parents[2]))

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
REPORT_DIR = PROJECT_ROOT / "reports"

# Canonical outputs. Parquet for the wide tables, JSON for the audit trail.
CLEAN_TRANSACTIONS = INTERIM_DIR / "transactions_clean.parquet"
QUALITY_REPORT = REPORT_DIR / "data_quality.json"
PANEL = PROCESSED_DIR / "panel.parquet"
FEATURE_TABLE = PROCESSED_DIR / "features.parquet"
VALUATION_MODEL = ARTIFACT_DIR / "valuation_model.joblib"
PRICEDROP_MODEL = ARTIFACT_DIR / "pricedrop_model.joblib"
METRICS = ARTIFACT_DIR / "metrics.json"


def ensure_dirs() -> None:
    """Create every directory the pipeline writes into."""
    for d in (RAW_DIR, INTERIM_DIR, PROCESSED_DIR, ARTIFACT_DIR, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------- config


@dataclass(frozen=True)
class SynthConfig:
    """Shape of the simulated government record set.

    The generator is deliberately grubby: real assessor and recorder-of-deeds
    extracts arrive with schema drift, privacy suppression and sentinel codes,
    and the cleaning layer has to survive all of it.
    """

    # Env-overridable so the test suite can drive a small, fast pipeline
    # through the real code paths rather than a parallel fake.
    n_zips: int = int(os.environ.get("PVP_N_ZIPS", "60"))
    start_quarter: str = os.environ.get("PVP_START_QUARTER", "2005Q1")
    end_quarter: str = os.environ.get("PVP_END_QUARTER", "2025Q2")
    avg_sales_per_zip_quarter: float = float(os.environ.get("PVP_AVG_SALES", "22"))
    seed: int = int(os.environ.get("PVP_SEED", "20260827"))

    # Fraction of cells corrupted, per corruption family.
    missing_rate: float = 0.11
    sentinel_rate: float = 0.04
    duplicate_rate: float = 0.025
    outlier_rate: float = 0.006
    metro_names: tuple[str, ...] = ("Ravensford", "Lake Almira", "Cedar Junction", "Portsend")


@dataclass(frozen=True)
class FeatureConfig:
    """Panel geometry and the leakage rules that govern it."""

    # Quarters ahead that every target looks. 4 == one year.
    horizon: int = 4
    # A "price drop" is a real (inflation-adjusted) fall of at least this much.
    drop_threshold: float = 0.05
    # Autoregressive lags of the quarterly return, in quarters.
    return_lags: tuple[int, ...] = (1, 2, 3, 4, 8)
    # Rolling windows for volatility / momentum, in quarters.
    roll_windows: tuple[int, ...] = (4, 8, 12)
    # A zip-quarter needs this many arms-length sales to yield a trusted median.
    min_sales_for_median: int = 5
    # Quarters of history a zip needs before it enters the training frame.
    min_history: int = 12


@dataclass(frozen=True)
class ModelConfig:
    """Estimator hyper-parameters and the walk-forward validation scheme."""

    n_splits: int = 4
    # Quarters held out between train and validation so that a horizon-H
    # target can never overlap the validation window. Must be >= horizon.
    embargo: int = 4
    test_quarters: int = 12
    # Quarters carved off the end of training for early stopping and probability
    # calibration. Wider than the embargo on purpose: a 4-quarter calibration
    # set drawn from one regime teaches the calibrator that regime's base rate
    # and nothing else.
    calib_quarters: int = 8

    xgb_regressor: dict = field(
        default_factory=lambda: {
            # Shallow and heavily regularised. There are only ~2.5k training
            # rows and the signal is close to linear in the differenced
            # features, so depth buys overfitting rather than accuracy.
            "n_estimators": 700,
            "learning_rate": 0.03,
            "max_depth": 3,
            "min_child_weight": 12.0,
            "subsample": 0.8,
            "colsample_bytree": 0.6,
            "reg_lambda": 6.0,
            "reg_alpha": 0.5,
            "objective": "reg:squarederror",
            "early_stopping_rounds": 60,
            "n_jobs": -1,
        }
    )
    xgb_classifier: dict = field(
        default_factory=lambda: {
            "n_estimators": 600,
            "learning_rate": 0.035,
            "max_depth": 3,
            "min_child_weight": 12.0,
            "subsample": 0.8,
            "colsample_bytree": 0.6,
            "reg_lambda": 6.0,
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "early_stopping_rounds": 60,
            "n_jobs": -1,
        }
    )


@dataclass(frozen=True)
class Config:
    synth: SynthConfig = field(default_factory=SynthConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    random_state: int = 20260827


CFG = Config()

__all__ = [
    "ARTIFACT_DIR",
    "CFG",
    "CLEAN_TRANSACTIONS",
    "DATA_DIR",
    "FEATURE_TABLE",
    "INTERIM_DIR",
    "METRICS",
    "PANEL",
    "PRICEDROP_MODEL",
    "PROCESSED_DIR",
    "PROJECT_ROOT",
    "QUALITY_REPORT",
    "RAW_DIR",
    "REPORT_DIR",
    "VALUATION_MODEL",
    "Config",
    "FeatureConfig",
    "ModelConfig",
    "SynthConfig",
    "ensure_dirs",
]
