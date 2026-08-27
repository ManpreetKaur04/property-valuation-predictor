"""Scoring, including the baselines that keep the numbers honest."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)


def _finite(*arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    mask = np.ones(len(arrays[0]), dtype=bool)
    for a in arrays:
        mask &= np.isfinite(np.asarray(a, dtype=float))
    return tuple(np.asarray(a, dtype=float)[mask] for a in arrays)


def regression_metrics(
    y_true_log: np.ndarray,
    y_pred_log: np.ndarray,
    y_baseline_log: np.ndarray | None = None,
    price_space: bool = True,
) -> dict[str, float]:
    """Score a log-space forecast, optionally also in dollar space.

    ``skill_vs_naive`` is the headline number: the fraction of the naive
    forecast's error that the model removes. Positive means the model earns its
    complexity; <= 0 means it does not, whatever R2 says. R2 on a price *level*
    is nearly always >0.95 here simply because expensive zips stay expensive,
    so it is reported but should not be read as evidence of anything.

    Set ``price_space=False`` when scoring a log *return* rather than a log
    level - exponentiating a return and calling the result a price would put
    meaningless MAPE numbers in the report.
    """
    if y_baseline_log is None:
        y_true, y_pred = _finite(y_true_log, y_pred_log)
        base = None
    else:
        y_true, y_pred, base = _finite(y_true_log, y_pred_log, y_baseline_log)

    if len(y_true) == 0:
        return {"n": 0}

    out = {
        "n": int(len(y_true)),
        "mae_log": float(mean_absolute_error(y_true, y_pred)),
        "rmse_log": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "r2_log": float(r2_score(y_true, y_pred)),
    }
    if price_space:
        price_true, price_pred = np.exp(y_true), np.exp(y_pred)
        out["mae_ppsf"] = float(mean_absolute_error(price_true, price_pred))
        out["mape_ppsf"] = float(np.mean(np.abs(price_pred - price_true) / price_true))
        out["median_ape_ppsf"] = float(np.median(np.abs(price_pred - price_true) / price_true))
    if base is not None and len(base):
        base_mae = float(mean_absolute_error(y_true, base))
        out["mae_log_naive"] = base_mae
        out["skill_vs_naive"] = float(1.0 - out["mae_log"] / base_mae) if base_mae else 0.0
    return out


def classification_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    """Score price-drop probabilities.

    ``pr_auc`` and ``brier`` matter more than accuracy here: the class is
    imbalanced and the dashboard shows a *probability*, so calibration is part
    of the product, not a detail.
    """
    y, p = _finite(y_true, y_prob)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return {"n": int(len(y)), "base_rate": float(y.mean()) if len(y) else 0.0}

    pred = (p >= threshold).astype(int)
    tp = float(((pred == 1) & (y == 1)).sum())
    fp = float(((pred == 1) & (y == 0)).sum())
    fn = float(((pred == 0) & (y == 1)).sum())

    order = np.argsort(-p)
    top = order[: max(1, len(p) // 10)]
    base_rate = float(y.mean())

    return {
        "n": int(len(y)),
        "base_rate": base_rate,
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
        "threshold": float(threshold),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "flagged_share": float((p >= threshold).mean()),
        # How concentrated the risk is in the riskiest 10% of zip-quarters. This
        # is the number that matters operationally: a buyer screens a shortlist,
        # they do not act on a 0.5 cutoff.
        "precision_top_decile": float(y[top].mean()),
        "lift_top_decile": float(y[top].mean() / base_rate) if base_rate else 0.0,
        "mean_prob": float(p.mean()),
        "max_prob": float(p.max()),
    }


def calibration_table(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10) -> list[dict]:
    """Predicted vs observed drop frequency, for the reliability chart."""
    y, p = _finite(y_true, y_prob)
    if len(y) == 0:
        return []
    edges = np.linspace(0, 1, bins + 1)
    slot = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        m = slot == b
        if not m.any():
            continue
        rows.append(
            {
                "bin_lo": float(edges[b]),
                "bin_hi": float(edges[b + 1]),
                "predicted": float(p[m].mean()),
                "observed": float(y[m].mean()),
                "count": int(m.sum()),
            }
        )
    return rows


__all__ = ["calibration_table", "classification_metrics", "regression_metrics"]
