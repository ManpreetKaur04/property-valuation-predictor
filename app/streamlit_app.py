"""Market screener - the dashboard's landing page.

Answers the buying question directly: across every neighbourhood we track,
which ones are most likely to lose real value over the next year, and which are
most likely to beat their metro?
"""

from __future__ import annotations

import _common as C
import streamlit as st

from pvp import dashboard as viz
from pvp.models import predict as P

C.page_setup(
    "Market screener",
    "Neighbourhood-level value forecasts and price-drop risk. " + C.horizon_note(),
)

b = C.require_artifacts()
if b is None:
    st.stop()

f = C.filter_row(b, "screener")
scored = C.scored_view(b, f)
if scored.empty:
    st.stop()

m = C.metrics()
sc = P.SCENARIOS_BY_KEY[f["scenario"]]

# ------------------------------------------------------------------- KPI tiles
high = scored.loc[scored["risk_band"].isin(["Elevated", "High"])]
C.kpi_row(
    [
        ("Neighbourhoods", f"{len(scored):,}", "In scope after filters."),
        (
            "At elevated or high risk",
            f"{len(high):,}  ({len(high) / len(scored):.0%})",
            "Drop probability above 25%.",
        ),
        (
            "Median expected return",
            f"{scored['expected_return'].median():+.1%}",
            f"Under the '{sc.label}' market view.",
        ),
        (
            "Best vs metro",
            f"{scored['alpha_pct'].max():+.1%}",
            "Strongest predicted out-performance - the part the model actually forecasts.",
        ),
    ]
)
st.caption(f"**Market view:** {sc.label} — {sc.note}")

st.divider()

# ------------------------------------------------------------------ main charts
left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("Highest price-drop risk")
    C.chart(viz.risk_bar(scored, top=15), key="risk_bar")
    C.table_view(
        scored[
            [
                "zip",
                "neighborhood",
                "metro",
                "risk_band",
                "drop_probability",
                "expected_return",
                "current_ppsf",
                "n_sales",
            ]
        ].rename(
            columns={
                "zip": "Zip",
                "neighborhood": "Neighbourhood",
                "metro": "Metro",
                "risk_band": "Risk",
                "drop_probability": "Drop risk",
                "expected_return": "Expected return",
                "current_ppsf": "$/sqft",
                "n_sales": "Sales",
            }
        ),
        "Table view — all neighbourhoods, ranked by risk",
        **{
            "Drop risk": st.column_config.NumberColumn(format="%.1f%%"),
            "Expected return": st.column_config.NumberColumn(format="%.1f%%"),
            "$/sqft": st.column_config.NumberColumn(format="$%.0f"),
        },
    )

with right:
    st.subheader("Return against risk")
    st.caption(
        "Colour is predicted out-performance versus the metro — the model's own call, "
        "independent of the market scenario driving the x-axis."
    )
    C.chart(viz.alpha_risk_scatter(scored), key="scatter")

    st.subheader("Where the risk sits")
    band_counts = scored["risk_band"].value_counts().reindex(viz.RISK_ORDER).fillna(0).astype(int)
    for band, count in band_counts.items():
        st.markdown(
            f"{C.risk_badge(band)} &nbsp; **{count}** neighbourhood{'s' if count != 1 else ''}",
            unsafe_allow_html=True,
        )

st.divider()

# -------------------------------------------------------------- honest framing
with st.expander("What this model does and does not claim", expanded=False):
    val = m.get("valuation", {})
    drop = m.get("pricedrop", {})
    alpha_cv = val.get("cv_mean", {}).get("alpha", {})
    alpha_ho = val.get("holdout", {}).get("alpha", {})
    level_known = val.get("holdout", {}).get("level_market_known", {})
    level_flat = val.get("holdout", {}).get("level_flat_market", {})

    st.markdown(
        f"""
**What it predicts well — relative performance.** The valuation model forecasts how
a neighbourhood performs *against its metro*. Measured on walk-forward folds it
removes **{alpha_cv.get("skill_vs_naive", float("nan")):+.1%}** of a naive forecast's
error, and **{alpha_ho.get("skill_vs_naive", float("nan")):+.1%}** on a holdout block
it never saw during training. That skill is stable across every fold.

**What nobody predicts — the market itself.** Forecasting a metro-wide turn from
roughly seventy quarters of history is not a solved problem. An earlier version of
this model aimed at the absolute return and scored between **−74%** and **+22%**
skill depending on the fold: noise dressed as a forecast. So the market move is
*your* input, not a prediction. Given a correct market view the price forecast
lands within **{level_known.get("mape_ppsf", float("nan")):.1%}** MAPE; assuming flat
real prices and nothing else, **{level_flat.get("mape_ppsf", float("nan")):.1%}**.

**Drop risk ranks well, and is deliberately conservative.** ROC-AUC
**{drop.get("cv_mean", {}).get("roc_auc", float("nan")):.3f}** across folds and
**{drop.get("holdout", {}).get("roc_auc", float("nan")):.3f}** on the holdout, with
**{drop.get("holdout", {}).get("precision_top_decile", float("nan")):.0%}** of the
riskiest decile going on to fall. In a severe correction the probabilities read
*low* relative to what lands — see the reliability chart on **Model performance**.
Treat the ranking as the signal and the level as a floor.
        """
    )

st.caption(
    "Data is simulated to mimic county recorder extracts — see the README. "
    "The pipeline, cleaning audit and validation are real."
)
