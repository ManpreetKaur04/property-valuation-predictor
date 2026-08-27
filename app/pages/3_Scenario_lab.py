"""Scenario lab: hold a market view, and stress the fundamentals behind it."""

from __future__ import annotations

import _common as C
import numpy as np
import streamlit as st

from pvp import dashboard as viz
from pvp.models import predict as P

C.page_setup(
    "Scenario lab",
    "The market move is an assumption, not a prediction. Set it yourself and see what "
    "changes. " + C.horizon_note(),
)

b = C.require_artifacts()
if b is None:
    st.stop()

quarters = sorted(b.features["quarter"].unique())
c1, c2 = st.columns([2, 3])
with c1:
    quarter = st.selectbox("As of quarter", quarters, index=len(quarters) - 1)
snapshot = P.snapshot(b.features, quarter)
with c2:
    labels = {
        f"{r.neighborhood} · {r.zip} ({r.metro})": r.zip
        for r in snapshot.sort_values(["metro", "neighborhood"]).itertuples()
    }
    choice = st.selectbox("Neighbourhood", list(labels))
zip_code = labels[choice]
row = snapshot.loc[snapshot["zip"] == zip_code].copy()

st.divider()

# ------------------------------------------------------- scenario across presets
st.subheader("The same neighbourhood under every market view")
st.caption(
    "Only the market assumption changes across these bars. The model's own call — "
    "how this neighbourhood performs relative to its metro — is constant, which is "
    "exactly the separation the architecture is built around."
)
by_scenario = P.score_all_scenarios(b, row)
C.chart(viz.scenario_bar(by_scenario), key="tornado")
C.table_view(
    by_scenario[
        [
            "scenario_label",
            "market_return",
            "expected_return",
            "return_lo",
            "return_hi",
            "drop_probability",
            "risk_band",
        ]
    ].rename(
        columns={
            "scenario_label": "Scenario",
            "market_return": "Assumed market move",
            "expected_return": "Expected return",
            "return_lo": "Low case",
            "return_hi": "High case",
            "drop_probability": "Drop risk",
            "risk_band": "Risk",
        }
    ),
    "Table view — scenarios",
)

st.divider()

# --------------------------------------------------------------- custom stress
st.subheader("Stress the inputs")
st.caption(
    "Override the market view and the neighbourhood's fundamentals to ask what would "
    "have to be true for the risk rating to change."
)

s1, s2, s3 = st.columns(3)
with s1:
    market_pct = st.slider(
        "Metro real move over 4 quarters",
        -30.0,
        15.0,
        value=0.0,
        step=0.5,
        format="%.1f%%",
        help="Your market view. 0% means nominal prices track inflation.",
    )
with s2:
    crime_mult = st.slider(
        "Violent crime rate",
        0.25,
        3.0,
        value=1.0,
        step=0.05,
        help="Multiplier on the current rate per 1,000 residents.",
    )
with s3:
    school_shift = st.slider(
        "School rating shift",
        -3.0,
        3.0,
        value=0.0,
        step=0.1,
        help="Points added to the 1-10 average rating.",
    )

stressed = row.copy()
base_crime = float(stressed["violent_per_1k"].iloc[0])
base_school = float(stressed["school_rating"].iloc[0])
stressed["violent_per_1k"] = base_crime * crime_mult
stressed["crime_index"] = stressed["violent_per_1k"] * 3.0 + stressed["property_per_1k"]
stressed["school_rating"] = float(np.clip(base_school + school_shift, 1.0, 10.0))

market_delta = float(np.log1p(market_pct / 100.0))
before = P.score(b, row, market_delta).iloc[0]
after = P.score(b, stressed, market_delta).iloc[0]

k1, k2, k3 = st.columns(3)
k1.metric(
    "Expected real return",
    f"{after['expected_return']:+.1%}",
    delta=f"{after['expected_return'] - before['expected_return']:+.1%} vs unstressed",
)
k2.metric(
    "Drop probability",
    f"{after['drop_probability']:.0%}",
    delta=f"{after['drop_probability'] - before['drop_probability']:+.0%} vs unstressed",
    delta_color="inverse",
)
k3.metric(
    "Forecast $/sqft",
    f"${after['forecast_ppsf']:,.0f}",
    delta=f"${after['forecast_ppsf'] - before['forecast_ppsf']:+,.0f}",
)

st.markdown(
    f"**Risk rating:** {C.risk_badge(after['risk_band'])} "
    f"(unstressed: {C.risk_badge(before['risk_band'])})",
    unsafe_allow_html=True,
)

st.caption(
    f"Fundamentals applied — violent crime {base_crime:.1f} → "
    f"{base_crime * crime_mult:.1f} per 1k · school rating {base_school:.1f} → "
    f"{np.clip(base_school + school_shift, 1, 10):.1f}. "
    "Crime and school ratings move slowly in reality, so large shifts here describe a "
    "multi-year change in the neighbourhood, not next quarter."
)

st.divider()
st.subheader("Whole market under your view")
scored_all = P.score(b, snapshot, market_delta)
C.chart(viz.risk_bar(scored_all, top=12), key="stress_risk")
C.table_view(
    scored_all[
        [
            "zip",
            "neighborhood",
            "metro",
            "risk_band",
            "drop_probability",
            "expected_return",
            "alpha_pct",
        ]
    ].rename(
        columns={
            "zip": "Zip",
            "neighborhood": "Neighbourhood",
            "metro": "Metro",
            "risk_band": "Risk",
            "drop_probability": "Drop risk",
            "expected_return": "Expected return",
            "alpha_pct": "vs metro",
        }
    ),
    "Table view — every neighbourhood under this market view",
)
