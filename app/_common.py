"""Helpers shared by every dashboard page: caching, filters, KPI tiles."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from pvp import dashboard as viz
from pvp.config import CFG, METRICS, QUALITY_REPORT
from pvp.models import predict as P

PAGE_ICON = "🏘️"


def page_setup(title: str, subtitle: str = "") -> None:
    st.set_page_config(page_title=f"{title} · PVP", page_icon=PAGE_ICON, layout="wide")
    st.title(title)
    if subtitle:
        st.caption(subtitle)


@st.cache_resource(show_spinner="Loading models…")
def bundle() -> P.Bundle:
    return P.load_bundle()


@st.cache_data(show_spinner=False)
def metrics() -> dict:
    path = Path(METRICS)
    return json.loads(path.read_text()) if path.exists() else {}


@st.cache_data(show_spinner=False)
def quality() -> dict:
    path = Path(QUALITY_REPORT)
    return json.loads(path.read_text()) if path.exists() else {}


def require_artifacts() -> P.Bundle | None:
    """Load the bundle, or explain exactly how to create it."""
    try:
        return bundle()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.code("pvp all       # generate -> clean -> features -> train", language="bash")
        return None


# --------------------------------------------------------------------- filters


def filter_row(b: P.Bundle, key: str) -> dict:
    """One filter row scoping every chart on the page - never per-chart filters."""
    quarters = sorted(b.features["quarter"].unique())
    metros = sorted(b.features["metro"].dropna().unique())

    c1, c2, c3 = st.columns([2, 2, 3])
    with c1:
        quarter = st.selectbox(
            "As of quarter", quarters, index=len(quarters) - 1, key=f"{key}_quarter"
        )
    with c2:
        scenario_labels = {s.label: s.key for s in P.SCENARIOS}
        default = next(i for i, s in enumerate(P.SCENARIOS) if s.key == P.DEFAULT_SCENARIO)
        label = st.selectbox(
            "Market scenario",
            list(scenario_labels),
            index=default,
            key=f"{key}_scenario",
            help=(
                "The assumed metro-wide real move over the next four quarters. "
                "The model forecasts a neighbourhood's performance *relative* to its "
                "metro, which is the part it can predict; the market move is your call."
            ),
        )
    with c3:
        chosen = st.multiselect(
            "Metros",
            metros,
            default=metros,
            key=f"{key}_metros",
            help="Applies to every chart below.",
        )
    return {
        "quarter": quarter,
        "scenario": scenario_labels[label],
        "scenario_label": label,
        "metros": chosen or metros,
    }


def scored_view(b: P.Bundle, f: dict) -> pd.DataFrame:
    rows = P.snapshot(b.features, f["quarter"])
    rows = rows.loc[rows["metro"].isin(f["metros"])]
    if rows.empty:
        st.warning("No neighbourhoods match the current filters.")
        return pd.DataFrame()
    return P.score(b, rows, f["scenario"])


# ----------------------------------------------------------------------- chrome


def kpi_row(items: list[tuple[str, str, str | None]]) -> None:
    """A row of stat tiles. The number *is* the chart for a single value."""
    cols = st.columns(len(items))
    for col, (label, value, help_text) in zip(cols, items, strict=True):
        col.metric(label, value, help=help_text)


def risk_badge(band: str) -> str:
    """Icon + label + colour - status colour never carries meaning alone."""
    t = viz.tokens()
    colour = t.status[viz.RISK_STATUS[band]]
    icon = viz.RISK_ICON[band]
    return (
        f"<span style='color:{colour};font-weight:600'>{icon}</span> "
        f"<span style='color:{t.ink_secondary}'>{band}</span>"
    )


def table_view(df: pd.DataFrame, label: str = "Table view", **column_config) -> None:
    """Every chart gets a WCAG-clean table twin, never a tooltip-only value."""
    with st.expander(label):
        st.dataframe(df, width="stretch", hide_index=True, column_config=column_config or None)


def chart(spec, key: str) -> None:
    st.altair_chart(spec, use_container_width=True, key=key)


def horizon_note() -> str:
    return (
        f'Horizon: {CFG.features.horizon} quarters. A "drop" is a real '
        f"(inflation-adjusted) fall of more than {CFG.features.drop_threshold:.0%}."
    )


__all__ = [
    "PAGE_ICON",
    "bundle",
    "chart",
    "filter_row",
    "horizon_note",
    "kpi_row",
    "metrics",
    "page_setup",
    "quality",
    "require_artifacts",
    "risk_badge",
    "scored_view",
    "table_view",
]
