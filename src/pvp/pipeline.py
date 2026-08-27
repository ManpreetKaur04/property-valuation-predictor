"""End-to-end orchestration: raw records in, trained models out."""

from __future__ import annotations

import time
from typing import Any

from pvp.config import CFG, ensure_dirs
from pvp.data import clean as clean_mod
from pvp.data import generate_raw
from pvp.features import build as build_mod
from pvp.models import train as train_mod


def _timed(label: str, fn, verbose: bool) -> tuple[Any, float]:
    start = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - start
    if verbose:
        print(f"  {label:<12} {elapsed:6.2f}s")
    return result, elapsed


def run_all(regenerate: bool = True, verbose: bool = True) -> dict:
    """Run generate -> clean -> features -> train and summarise the result."""
    ensure_dirs()
    summary: dict[str, Any] = {"timings": {}}

    if verbose:
        print("Property Valuation & Price-Drop Predictor - full pipeline")

    if regenerate:
        manifest, t = _timed("generate", lambda: generate_raw.generate(CFG.synth), verbose)
        summary["generate"] = manifest
        summary["timings"]["generate"] = round(t, 2)

    (_, report), t = _timed("clean", clean_mod.run, verbose)
    summary["clean"] = {
        "rows_raw": report.rows_raw,
        "rows_final": report.rows_final,
        "retention": round(report.retention, 4),
        "steps": [
            {"step": s.step, "rows_in": s.rows_in, "rows_out": s.rows_out, "dropped": s.dropped}
            for s in report.steps
        ],
    }
    summary["timings"]["clean"] = round(t, 2)

    features, t = _timed("features", build_mod.run, verbose)
    summary["features"] = {
        "rows": int(len(features)),
        "zips": int(features["zip"].nunique()),
        "quarters": [str(features["quarter"].min()), str(features["quarter"].max())],
        "n_features": len(build_mod.FEATURE_COLUMNS),
    }
    summary["timings"]["features"] = round(t, 2)

    metrics, t = _timed("train", train_mod.run, verbose)
    summary["train"] = {
        "valuation_alpha_skill_cv": metrics["valuation"]["cv_mean"]["alpha"].get("skill_vs_naive"),
        "valuation_alpha_skill_holdout": metrics["valuation"]["holdout"]["alpha"].get(
            "skill_vs_naive"
        ),
        "valuation_mape_market_known": metrics["valuation"]["holdout"]["level_market_known"].get(
            "mape_ppsf"
        ),
        "pricedrop_roc_auc_cv": metrics["pricedrop"]["cv_mean"].get("roc_auc"),
        "pricedrop_roc_auc_holdout": metrics["pricedrop"]["holdout"].get("roc_auc"),
        "pricedrop_pr_auc_holdout": metrics["pricedrop"]["holdout"].get("pr_auc"),
    }
    summary["timings"]["train"] = round(t, 2)

    if verbose:
        t = summary["train"]
        print(
            f"\n  alpha skill vs naive : {t['valuation_alpha_skill_cv']:+.1%} cv, "
            f"{t['valuation_alpha_skill_holdout']:+.1%} holdout"
        )
        print(f"  price MAPE (market known): {t['valuation_mape_market_known']:.1%}")
        print(
            f"  drop-risk ROC-AUC    : {t['pricedrop_roc_auc_cv']:.3f} cv, "
            f"{t['pricedrop_roc_auc_holdout']:.3f} holdout"
        )
        print("\n  Launch the dashboard:  streamlit run app/streamlit_app.py")
    return summary


__all__ = ["run_all"]
