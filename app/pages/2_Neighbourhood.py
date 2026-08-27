"""Single-neighbourhood drill-down: history, back-test and per-feature drivers."""

from __future__ import annotations

import _common as C
import pandas as pd
import streamlit as st

from pvp import dashboard as viz
from pvp.models import predict as P

C.page_setup("Neighbourhood detail", "One market at a time. " + C.horizon_note())

b = C.require_artifacts()
if b is None:
    st.stop()

f = C.filter_row(b, "detail")
snapshot = P.snapshot(b.features, f["quarter"])
snapshot = snapshot.loc[snapshot["metro"].isin(f["metros"])]
if snapshot.empty:
    st.warning("No neighbourhoods match the current filters.")
    st.stop()

labels = {
    f"{r.neighborhood} · {r.zip} ({r.metro})": r.zip
    for r in snapshot.sort_values(["metro", "neighborhood"]).itertuples()
}
choice = st.selectbox("Neighbourhood", list(labels), key="detail_zip")
zip_code = labels[choice]

row = snapshot.loc[snapshot["zip"] == zip_code]
scored = P.score(b, row, f["scenario"]).iloc[0]
sc = P.SCENARIOS_BY_KEY[f["scenario"]]

# ------------------------------------------------------------------- KPI tiles
C.kpi_row(
    [
        ("Current real $/sqft", f"${scored['current_ppsf']:,.0f}", "Deflated to today's dollars."),
        (
            "Forecast in 4 quarters",
            f"${scored['forecast_ppsf']:,.0f}",
            f"Range ${scored['forecast_ppsf_lo']:,.0f}–${scored['forecast_ppsf_hi']:,.0f} "
            "(80% band from held-out residual spread).",
        ),
        (
            "Expected real return",
            f"{scored['expected_return']:+.1%}",
            f"Under the '{sc.label}' market view.",
        ),
        ("Drop probability", f"{scored['drop_probability']:.0%}", C.horizon_note()),
    ]
)
st.markdown(
    f"**Risk rating:** {C.risk_badge(scored['risk_band'])} &nbsp;·&nbsp; "
    f"predicted performance vs metro **{scored['alpha_pct']:+.1%}** &nbsp;·&nbsp; "
    f"market assumption **{scored['market_return']:+.0%}**",
    unsafe_allow_html=True,
)

if scored["thin_market"] > 0.5 or scored["price_interpolated"] > 0.5:
    st.warning(
        "Thin market this quarter: the price index for this neighbourhood is "
        "interpolated from neighbouring quarters rather than measured from enough "
        "arms-length sales. Treat the level with more caution than the ranking."
    )

st.divider()

series = P.backtest_series(b, zip_code)

left, right = st.columns([3, 2], gap="large")

with left:
    st.subheader("Price history and model back-test")
    st.caption(
        "The forecast line uses the *realised* metro move for each historical quarter, "
        "so the comparison isolates the model's cross-sectional call rather than "
        "grading it on a market forecast it was never asked to make."
    )
    C.chart(viz.price_history(series), key="hist")
    C.table_view(
        series.rename(
            columns={
                "quarter": "Quarter",
                "real_ppsf": "Real $/sqft",
                "forecast_ppsf": "Forecast for this quarter",
                "forecast_made_in": "Forecast made in",
                "n_sales": "Sales",
                "drop_probability": "Drop risk",
                "actual_drop": "Drop occurred",
            }
        ),
        "Table view — quarterly history",
    )

    st.subheader("Predicted drop risk over time")
    st.caption("Markers show the quarters where a real fall past the threshold actually landed.")
    C.chart(viz.probability_history(series), key="prob")

with right:
    st.subheader("Why the model says this")
    which = st.radio(
        "Explain",
        ["Price-drop risk", "Performance vs metro"],
        horizontal=True,
        key="explain_which",
    )
    kind = "pricedrop" if which == "Price-drop risk" else "valuation"
    drivers = P.drivers(b, row, kind, f["scenario"], top=10)
    st.caption(
        "Exact tree SHAP contributions from the booster, so the bars sum to the "
        "prediction rather than approximating it. Positive pushes the outcome up."
    )
    C.chart(
        viz.contribution_bar(drivers, positive_increases_risk=(kind == "pricedrop")),
        key=f"drivers_{kind}",
    )
    C.table_view(
        drivers.rename(
            columns={
                "feature": "Feature",
                "contribution": "Contribution",
                "value": "Value here",
            }
        )[["Feature", "Value here", "Contribution"]],
        "Table view — contributions",
    )

    st.subheader("Fundamentals")
    st.dataframe(
        pd.DataFrame(
            {
                "Measure": [
                    "Violent crime / 1k",
                    "School rating (1-10)",
                    "Sales this quarter",
                    "Median sale price",
                ],
                "Value": [
                    f"{scored['violent_per_1k']:.1f}",
                    f"{scored['school_rating']:.1f}",
                    f"{scored['n_sales']:,.0f}",
                    f"${scored['median_price']:,.0f}",
                ],
            }
        ),
        width="stretch",
        hide_index=True,
    )
