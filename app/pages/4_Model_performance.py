"""Validation evidence: folds, holdout, calibration and feature importance."""

from __future__ import annotations

import _common as C
import pandas as pd
import streamlit as st

from pvp import dashboard as viz

C.page_setup(
    "Model performance",
    "Walk-forward validation with an embargo, plus a holdout block neither model saw.",
)

m = C.metrics()
if not m:
    st.error("No metrics file found. Run `pvp train` first.")
    st.stop()

val, drop = m["valuation"], m["pricedrop"]
cfg = m.get("config", {})
data = m.get("data", {})

st.caption(
    f"Panel: {data.get('rows', 0):,} zip-quarters · {data.get('zips', 0)} zips · "
    f"{data.get('quarters', ['', ''])[0]}–{data.get('quarters', ['', ''])[1]} · "
    f"{val.get('n_features', 0)} features · horizon "
    f"{cfg.get('features', {}).get('horizon', 4)} quarters · embargo "
    f"{cfg.get('model', {}).get('embargo', 4)} quarters"
)

tab_val, tab_drop, tab_method = st.tabs(
    ["Valuation model", "Price-drop model", "How it was validated"]
)

# ------------------------------------------------------------------- valuation
with tab_val:
    alpha_cv = val["cv_mean"]["alpha"]
    alpha_ho = val["holdout"]["alpha"]
    known = val["holdout"]["level_market_known"]
    flat = val["holdout"]["level_flat_market"]

    C.kpi_row(
        [
            (
                "Alpha skill vs naive (CV)",
                f"{alpha_cv.get('skill_vs_naive', 0):+.1%}",
                "Share of a naive forecast's error removed, averaged over folds.",
            ),
            (
                "Alpha skill vs naive (holdout)",
                f"{alpha_ho.get('skill_vs_naive', 0):+.1%}",
                "On the block held out entirely from training.",
            ),
            ("Price MAPE, market view correct", f"{known.get('mape_ppsf', 0):.1%}", None),
            (
                "Price MAPE, flat-market assumption",
                f"{flat.get('mape_ppsf', 0):.1%}",
                "No market view at all — the honest unconditional number.",
            ),
        ]
    )

    st.info(
        "The model is fitted on **metro-relative** return, and that is where the skill "
        f"lives: **{alpha_ho.get('skill_vs_naive', 0):+.1%}** on the holdout against a "
        f"Ridge baseline at MAE {alpha_ho.get('ridge_mae_log', 0):.4f} versus the "
        f"booster's {alpha_ho.get('mae_log', 0):.4f}. Aimed at the absolute return "
        "instead, the same model swung between −74% and +22% skill fold to fold."
    )

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Alpha skill by validation window")
        folds = [{**f, **f["alpha"]} for f in val["folds"]]
        C.chart(viz.fold_bar(folds, "skill_vs_naive", "Skill vs naive"), key="val_folds")
    with right:
        st.subheader("What drives the forecast")
        C.chart(viz.importance_bar(val["importances"]), key="val_imp")

    rows = []
    for f in val["folds"]:
        rows.append(
            {
                "Fold": f["fold"],
                "Trained through": f["train_to"],
                "Tested on": f"{f['test_from']}–{f['test_to']}",
                "n": f["alpha"]["n"],
                "MAE (alpha)": round(f["alpha"]["mae_log"], 4),
                "Naive MAE": round(f["alpha"].get("mae_log_naive", float("nan")), 4),
                "Skill": round(f["alpha"]["skill_vs_naive"], 4),
                "Ridge MAE": round(f["alpha"]["ridge_mae_log"], 4),
                "Price MAPE": round(f["level_market_known"].get("mape_ppsf", float("nan")), 4),
            }
        )
    C.table_view(pd.DataFrame(rows), "Table view — every fold")

# ------------------------------------------------------------------ price drop
with tab_drop:
    cv, ho = drop["cv_mean"], drop["holdout"]
    C.kpi_row(
        [
            (
                "ROC-AUC (CV / holdout)",
                f"{cv.get('roc_auc', 0):.3f} / {ho.get('roc_auc', 0):.3f}",
                "Ranking quality. 0.5 is a coin flip.",
            ),
            (
                "PR-AUC (holdout)",
                f"{ho.get('pr_auc', 0):.3f}",
                f"Base rate in that window: {ho.get('base_rate', 0):.1%}",
            ),
            (
                "Riskiest decile that fell",
                f"{ho.get('precision_top_decile', 0):.0%}",
                f"{ho.get('lift_top_decile', 0):.1f}x the base rate.",
            ),
            (
                "Brier score (holdout)",
                f"{ho.get('brier', 0):.3f}",
                "Lower is better. Calibration, not ranking.",
            ),
        ]
    )

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Reliability")
        st.caption(
            "Predicted probability against what actually happened. Points below the "
            "diagonal mean the model is over-confident; above it, under-confident."
        )
        C.chart(viz.reliability_chart(drop.get("calibration", [])), key="reliability")
        C.table_view(
            pd.DataFrame(drop.get("calibration", [])).rename(
                columns={
                    "bin_lo": "Bin from",
                    "bin_hi": "Bin to",
                    "predicted": "Mean predicted",
                    "observed": "Observed rate",
                    "count": "Zip-quarters",
                }
            ),
            "Table view — reliability",
        )
        st.warning(
            "**Known limitation.** Every point sits *above* the diagonal on this "
            "holdout: the window is a severe correction with a "
            f"{ho.get('base_rate', 0):.0%} drop rate, and the model reads roughly "
            f"{ho.get('mean_prob', 0):.0%} on average. Calibrating on out-of-fold "
            "predictions pooled across the 2008 crash, the recovery and the surge "
            "improved this materially (Brier 0.27 → "
            f"{ho.get('brier', 0):.2f}) but does not remove it. The ordering is "
            "trustworthy — every bin is monotone — so read the ranking as the signal "
            "and the probability as a floor."
        )
    with right:
        st.subheader("What drives the risk")
        C.chart(viz.importance_bar(drop["importances"]), key="drop_imp")
        st.caption(
            f"`{drop.get('scenario_column', 'market_fwd_delta')}` is the market "
            "scenario input. Its high importance is the point: the model's job is to "
            "translate a market assumption into per-neighbourhood consequences."
        )
        st.subheader("ROC-AUC by validation window")
        C.chart(viz.fold_bar(drop["folds"], "roc_auc", "ROC-AUC"), key="drop_folds")

    C.table_view(
        pd.DataFrame(
            [
                {
                    "Fold": f["fold"],
                    "Tested on": f"{f['test_from']}–{f['test_to']}",
                    "n": f.get("n"),
                    "Base rate": round(f.get("base_rate", 0), 4),
                    "ROC-AUC": round(f.get("roc_auc", 0), 4),
                    "PR-AUC": round(f.get("pr_auc", 0), 4),
                    "Brier": round(f.get("brier", 0), 4),
                    "Top-decile lift": round(f.get("lift_top_decile", 0), 2),
                }
                for f in drop["folds"]
            ]
        ),
        "Table view — every fold",
    )

# ---------------------------------------------------------------- methodology
with tab_method:
    st.markdown(
        f"""
### Splitting

Random k-fold would be meaningless here, so two leaks are shut explicitly.

**Chronology.** Folds are expanding windows: each trains on its own past and
validates on its own future.

**Target overlap.** The label at quarter *t* is built from the price at
*t + {cfg.get("features", {}).get("horizon", 4)}*. A training row from 2019Q4 therefore
already contains 2020Q4 information, so an **embargo** of
{cfg.get("model", {}).get("embargo", 4)} quarters sits between the end of training and
the start of validation. `assert_no_target_overlap` re-checks this on every fold
and every holdout — and it earned its keep: it caught a one-quarter off-by-one in
the holdout split where the last training label landed exactly on the first test
quarter.

### Baselines

Every number is quoted against a naive forecast — "real prices hold flat" for the
level, "no out-performance" for alpha — and against a Ridge regression on the same
features. A gradient booster that cannot beat both is not worth shipping, and
saying so in the report is cheaper than discovering it in production.

### Missing data

XGBoost keeps `NaN` and learns a default branch direction, which beats imputing a
guess on this data. The Ridge baseline cannot, so it gets median imputation plus a
missing-indicator. Imputation flags (`area_imputed_share`, `price_interpolated`,
`crime_suppressed`, `school_observed`, `thin_market`) are themselves features:
*that a value had to be guessed* carries information about the market.

### Calibration

Probabilities come from Platt scaling fitted on **out-of-fold** predictions pooled
across regimes — {drop.get("train_meta", {}).get("calibration_n", 0):,} rows spanning
the crash, the recovery and the surge. Isotonic regression was tried first and
rejected: it is clipped to its calibration set's range, so a calibrator fitted on a
calm stretch can never emit a high probability afterwards — it flatlines during
exactly the regime this dashboard exists to warn about.
        """
    )
    st.subheader("Full metrics")
    st.json(m, expanded=False)
