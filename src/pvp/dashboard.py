"""Shared theme tokens and chart builders for the Streamlit dashboard.

Lives in the package rather than next to the app so every page imports the same
visual system instead of re-deciding colours per file.

Colour discipline, and why each choice is what it is:

* **Two-series charts** use categorical slots 1 and 2 (blue, orange). Validated
  all-pairs in both modes: worst CVD dE 24.7 light / 26.8 dark against a >=8 target.
* **Risk bands** use a single-hue *ordinal* blue ramp, not four status colours.
  Low -> High is an ordered magnitude, so a ramp is the honest encoding; the four
  status hues fail the categorical gates outright when used as a scale (worst
  all-pairs CVD dE 4.1, and yellow vs serious sits at 13.6 for normal vision).
  Status colours stay where they belong - on badges and KPI tiles, always beside
  the band's name, never carrying meaning by hue alone.
* **Signed values** (alpha, forecast return) use the diverging blue<->red pair with
  a neutral grey midpoint, so "no change" reads as nothing.
* No chart here has two y-scales. Where two measures of different scale need
  comparing, they get two charts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import altair as alt
import pandas as pd


@dataclass(frozen=True)
class Tokens:
    """Every colour the dashboard is allowed to use, by role."""

    surface: str
    plane: str
    ink: str
    ink_secondary: str
    ink_muted: str
    grid: str
    axis: str
    series_1: str
    series_2: str
    #: Ordinal ramp, light -> dark, for the four ordered risk bands.
    risk_ramp: tuple[str, str, str, str]
    #: Diverging poles + neutral midpoint for signed quantities.
    diverging: tuple[str, str, str]
    status: dict[str, str] = field(default_factory=dict)


LIGHT = Tokens(
    surface="#fcfcfb",
    plane="#f9f9f7",
    ink="#0b0b0b",
    ink_secondary="#52514e",
    ink_muted="#898781",
    grid="#e1e0d9",
    axis="#c3c2b7",
    series_1="#2a78d6",
    series_2="#eb6834",
    risk_ramp=("#86b6ef", "#3987e5", "#256abf", "#104281"),
    diverging=("#d03b3b", "#f0efec", "#2a78d6"),
    status={"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b"},
)

DARK = Tokens(
    surface="#1a1a19",
    plane="#0d0d0d",
    ink="#ffffff",
    ink_secondary="#c3c2b7",
    ink_muted="#898781",
    grid="#2c2c2a",
    axis="#383835",
    series_1="#3987e5",
    series_2="#d95926",
    # Dark mode steps no darker than sequential step 600, per the ramp rule.
    risk_ramp=("#86b6ef", "#3987e5", "#256abf", "#184f95"),
    diverging=("#d03b3b", "#383835", "#3987e5"),
    status={"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b"},
)

#: Ordered risk bands. The order *is* the encoding for the ramp.
RISK_ORDER: tuple[str, ...] = ("Low", "Moderate", "Elevated", "High")

#: Band -> status role. Paired with the band name everywhere it appears.
RISK_STATUS: dict[str, str] = {
    "Low": "good",
    "Moderate": "warning",
    "Elevated": "serious",
    "High": "critical",
}

RISK_ICON: dict[str, str] = {"Low": "●", "Moderate": "▲", "Elevated": "▲", "High": "■"}

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def is_dark() -> bool:
    """Detect the viewer's Streamlit theme, defaulting to light."""
    try:
        import streamlit as st

        theme = getattr(getattr(st, "context", None), "theme", None)
        if theme is not None and getattr(theme, "type", None):
            return str(theme.type).lower() == "dark"
        return str(st.get_option("theme.base") or "light").lower() == "dark"
    except Exception:
        return False


def tokens() -> Tokens:
    return DARK if is_dark() else LIGHT


# ----------------------------------------------------------------- chart chrome


#: Pixels per row for horizontal bar charts. Fixing the *band* rather than the
#: chart height keeps mark thickness identical whether there are 4 rows or 20 -
#: a fixed chart height makes a 5-row chart draw absurdly fat bars.
BAND_STEP = 26


def _style(chart: alt.Chart, t: Tokens, height) -> alt.Chart:
    """Recessive, hairline chrome. Solid gridlines only - never dashed."""
    return (
        chart.properties(height=height, width="container", background=t.surface)
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelFont=FONT,
            titleFont=FONT,
            labelColor=t.ink_muted,
            titleColor=t.ink_secondary,
            labelFontSize=11,
            titleFontSize=11,
            titleFontWeight="normal",
            gridColor=t.grid,
            gridWidth=1,
            domainColor=t.axis,
            tickColor=t.axis,
            tickSize=4,
            labelPadding=6,
        )
        .configure_legend(
            labelFont=FONT,
            titleFont=FONT,
            labelColor=t.ink_secondary,
            titleColor=t.ink_secondary,
            labelFontSize=11,
            titleFontSize=11,
            titleFontWeight="normal",
            symbolStrokeWidth=0,
            orient="top",
            direction="horizontal",
            offset=8,
        )
        .configure_scale(bandPaddingInner=0.42)
        .configure_text(font=FONT)
    )


def _risk_color(t: Tokens, legend_title: str = "Drop risk") -> alt.Color:
    return alt.Color(
        "risk_band:N",
        title=legend_title,
        sort=list(RISK_ORDER),
        scale=alt.Scale(domain=list(RISK_ORDER), range=list(t.risk_ramp)),
        legend=alt.Legend(orient="top", direction="horizontal"),
    )


def _diverging_color(t: Tokens, field: str, title: str, limit: float) -> alt.Color:
    """Blue for gains, red for losses, neutral grey at exactly zero."""
    return alt.Color(
        f"{field}:Q",
        title=title,
        # interpolate in Lab: straight RGB interpolation from the warm neutral
        # to blue passes through pink, which reads as a third hue.
        scale=alt.Scale(domain=[-limit, 0.0, limit], range=list(t.diverging), interpolate="lab"),
        legend=alt.Legend(format="+.0%", orient="top", direction="horizontal"),
    )


# ---------------------------------------------------------------------- charts


def risk_bar(scored: pd.DataFrame, top: int = 15, height: int | None = None) -> alt.Chart:
    """Highest-risk neighbourhoods. One ordered ramp, direct value labels."""
    t = tokens()
    data = scored.nlargest(top, "drop_probability").copy()
    data["label"] = data["neighborhood"].fillna("") + "  " + data["zip"]

    # A layered chart silently ignores sort="-x", so the order is passed
    # explicitly. Without this the ranking chart is alphabetical.
    order = data.sort_values("drop_probability", ascending=False)["label"].tolist()
    base = alt.Chart(data).encode(
        y=alt.Y("label:N", sort=order, title=None),
        x=alt.X(
            "drop_probability:Q",
            title=f"P(real price falls > threshold in {int(data['horizon_quarters'].iloc[0])}q)",
            axis=alt.Axis(format=".0%"),
            scale=alt.Scale(domain=[0, 1]),
        ),
        tooltip=[
            alt.Tooltip("label:N", title="Neighbourhood"),
            alt.Tooltip("metro:N", title="Metro"),
            alt.Tooltip("drop_probability:Q", title="Drop risk", format=".1%"),
            alt.Tooltip("expected_return:Q", title="Expected return", format="+.1%"),
            alt.Tooltip("alpha_pct:Q", title="vs metro", format="+.1%"),
            alt.Tooltip("current_ppsf:Q", title="$/sqft now", format="$,.0f"),
            alt.Tooltip("n_sales:Q", title="Sales this quarter", format=",.0f"),
        ],
    )
    bars = base.mark_bar(cornerRadiusEnd=4).encode(color=_risk_color(t))
    # Selective labels: the value only, at the bar end - not a number per point.
    labels = base.mark_text(
        align="left", dx=6, font=FONT, fontSize=11, color=t.ink_secondary
    ).encode(text=alt.Text("drop_probability:Q", format=".0%"))
    return _style((bars + labels), t, height or alt.Step(BAND_STEP))


def alpha_risk_scatter(scored: pd.DataFrame, height: int = 380) -> alt.Chart:
    """Forecast return against drop risk, coloured by signed out-performance."""
    t = tokens()
    limit = max(float(scored["alpha_pct"].abs().max()), 0.02)
    chart = (
        alt.Chart(scored)
        .mark_point(size=110, filled=True, stroke=t.surface, strokeWidth=2, opacity=0.95)
        .encode(
            x=alt.X(
                "expected_return:Q",
                title="Expected 4-quarter real return",
                axis=alt.Axis(format="+.0%"),
            ),
            y=alt.Y(
                "drop_probability:Q",
                title="Drop probability",
                axis=alt.Axis(format=".0%"),
                scale=alt.Scale(domain=[0, 1]),
            ),
            color=_diverging_color(t, "alpha_pct", "Out-performance vs metro", limit),
            tooltip=[
                alt.Tooltip("neighborhood:N", title="Neighbourhood"),
                alt.Tooltip("zip:N", title="Zip"),
                alt.Tooltip("metro:N", title="Metro"),
                alt.Tooltip("expected_return:Q", title="Expected return", format="+.1%"),
                alt.Tooltip("return_lo:Q", title="Low case", format="+.1%"),
                alt.Tooltip("return_hi:Q", title="High case", format="+.1%"),
                alt.Tooltip("drop_probability:Q", title="Drop risk", format=".1%"),
                alt.Tooltip("current_ppsf:Q", title="$/sqft now", format="$,.0f"),
            ],
        )
    )
    zero = (
        alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color=t.axis, strokeWidth=1).encode(x="x:Q")
    )
    return _style((zero + chart), t, height)


def price_history(series: pd.DataFrame, height: int = 340) -> alt.Chart:
    """Realised price path against the model's forward call. Two series, one axis."""
    t = tokens()
    frames = [series[["quarter", "real_ppsf"]].rename(columns={"real_ppsf": "value"})]
    frames[0]["series"] = "Realised $/sqft"
    if "forecast_ppsf" in series.columns:
        pred = series[["quarter", "forecast_ppsf"]].rename(columns={"forecast_ppsf": "value"})
        pred["series"] = "Model forecast for this quarter"
        frames.append(pred.dropna(subset=["value"]))
    long = pd.concat(frames, ignore_index=True)

    color = alt.Color(
        "series:N",
        title=None,
        scale=alt.Scale(
            domain=["Realised $/sqft", "Model forecast for this quarter"],
            range=[t.series_1, t.series_2],
        ),
        legend=alt.Legend(orient="top", direction="horizontal"),
    )
    lines = (
        alt.Chart(long)
        .mark_line(strokeWidth=2, interpolate="monotone")
        .encode(
            x=alt.X(
                "quarter:N", title=None, axis=alt.Axis(labelAngle=-45, values=_tick_years(long))
            ),
            y=alt.Y(
                "value:Q",
                title="Real $/sqft (today's dollars)",
                axis=alt.Axis(format="$,.0f"),
                scale=alt.Scale(zero=False),
            ),
            color=color,
        )
    )
    # Crosshair + tooltip: interactive by default, not an opt-in extra.
    hover = alt.selection_point(fields=["quarter"], nearest=True, on="pointerover", empty=False)
    rule = (
        alt.Chart(long)
        .mark_rule(color=t.axis, strokeWidth=1)
        .encode(
            x=alt.X("quarter:N"),
            opacity=alt.condition(hover, alt.value(1), alt.value(0)),
            tooltip=[
                alt.Tooltip("quarter:N", title="Quarter"),
                alt.Tooltip("value:Q", title="$/sqft", format="$,.0f"),
                alt.Tooltip("series:N", title="Series"),
            ],
        )
        .add_params(hover)
    )
    points = (
        alt.Chart(long)
        .mark_point(size=90, filled=True, stroke=t.surface, strokeWidth=2)
        .encode(
            x="quarter:N",
            y=alt.Y("value:Q", scale=alt.Scale(zero=False)),
            color=color,
            opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        )
    )
    return _style((lines + rule + points), t, height)


def probability_history(series: pd.DataFrame, height: int = 260) -> alt.Chart:
    """Predicted drop risk over time, with the quarters a drop actually landed."""
    t = tokens()
    data = series.dropna(subset=["drop_probability"]).copy()
    line = (
        alt.Chart(data)
        .mark_area(
            line={"color": t.series_1, "strokeWidth": 2},
            color=alt.Gradient(
                gradient="linear",
                stops=[
                    alt.GradientStop(color=t.surface, offset=0),
                    alt.GradientStop(color=t.series_1, offset=1),
                ],
                x1=1,
                x2=1,
                y1=1,
                y2=0,
            ),
            opacity=0.35,
        )
        .encode(
            x=alt.X(
                "quarter:N", title=None, axis=alt.Axis(labelAngle=-45, values=_tick_years(data))
            ),
            y=alt.Y(
                "drop_probability:Q",
                title="Predicted drop risk",
                axis=alt.Axis(format=".0%"),
                scale=alt.Scale(domain=[0, 1]),
            ),
            tooltip=[
                alt.Tooltip("quarter:N", title="Quarter"),
                alt.Tooltip("drop_probability:Q", title="Predicted", format=".1%"),
                alt.Tooltip("actual_drop:Q", title="Drop occurred", format=".0f"),
            ],
        )
    )
    marks = (
        alt.Chart(data.loc[data["actual_drop"] == 1])
        .mark_point(
            size=70,
            filled=True,
            color=t.series_2,
            stroke=t.surface,
            strokeWidth=2,
            shape="triangle-down",
        )
        .encode(
            x="quarter:N",
            y=alt.Y("drop_probability:Q"),
            tooltip=[alt.Tooltip("quarter:N", title="Drop confirmed in")],
        )
    )
    return _style((line + marks), t, height)


def reliability_chart(calibration: list[dict], height: int = 300) -> alt.Chart:
    """Predicted vs observed drop frequency against the 45-degree ideal."""
    t = tokens()
    data = pd.DataFrame(calibration)
    if data.empty:
        data = pd.DataFrame({"predicted": [], "observed": [], "count": []})
    ideal = (
        alt.Chart(pd.DataFrame({"predicted": [0.0, 1.0], "observed": [0.0, 1.0]}))
        .mark_line(strokeWidth=1, color=t.axis)
        .encode(x="predicted:Q", y="observed:Q")
    )
    pts = (
        alt.Chart(data)
        .mark_point(size=130, filled=True, color=t.series_1, stroke=t.surface, strokeWidth=2)
        .encode(
            x=alt.X(
                "predicted:Q",
                title="Predicted probability",
                axis=alt.Axis(format=".0%"),
                scale=alt.Scale(domain=[0, 1]),
            ),
            y=alt.Y(
                "observed:Q",
                title="Observed frequency",
                axis=alt.Axis(format=".0%"),
                scale=alt.Scale(domain=[0, 1]),
            ),
            size=alt.Size(
                "count:Q",
                title="Zip-quarters",
                scale=alt.Scale(range=[60, 400]),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=[
                alt.Tooltip("predicted:Q", title="Predicted", format=".1%"),
                alt.Tooltip("observed:Q", title="Observed", format=".1%"),
                alt.Tooltip("count:Q", title="Zip-quarters", format=",.0f"),
            ],
        )
    )
    return _style((ideal + pts), t, height)


def importance_bar(importances: list[dict], top: int = 15, height: int | None = None) -> alt.Chart:
    """Global gain importance. One series, one colour - length is the encoding."""
    t = tokens()
    data = pd.DataFrame(importances).head(top)
    chart = (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4, color=t.series_1)
        .encode(
            y=alt.Y("feature:N", sort="-x", title=None),
            x=alt.X("share:Q", title="Share of total gain", axis=alt.Axis(format=".0%")),
            tooltip=[
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("share:Q", title="Share of gain", format=".1%"),
            ],
        )
    )
    return _style(chart, t, height or alt.Step(BAND_STEP))


def contribution_bar(
    drivers: pd.DataFrame, positive_increases_risk: bool = False, height: int | None = None
) -> alt.Chart:
    """Signed per-feature contributions for one neighbourhood.

    Colour encodes the **sign only**, as two discrete classes - not a continuous
    ramp. Bar length already shows magnitude, so a ramp would double-encode it
    and, worse, wash every ordinary bar toward the neutral midpoint whenever one
    feature dominates (the market-scenario input routinely does).

    ``positive_increases_risk`` flips the polarity. On the drop-risk chart a
    positive contribution is *bad* and must read red; on the out-performance
    chart a positive contribution is *good* and must read blue. Hard-coding one
    of those makes the other chart lie.
    """
    t = tokens()
    data = drivers.copy()
    data["magnitude"] = data["contribution"].abs()
    data = data.sort_values("magnitude", ascending=False)
    order = data["feature"].tolist()

    if positive_increases_risk:
        up_label, down_label = "Increases risk", "Reduces risk"
        up_colour, down_colour = t.diverging[0], t.diverging[2]
    else:
        up_label, down_label = "Raises the forecast", "Lowers the forecast"
        up_colour, down_colour = t.diverging[2], t.diverging[0]
    data["direction"] = [up_label if v >= 0 else down_label for v in data["contribution"]]

    lo = min(0.0, float(data["contribution"].min()))
    hi = max(0.0, float(data["contribution"].max()))
    pad = 0.08 * max(abs(lo), abs(hi), 1e-3)
    base = alt.Chart(data).encode(
        y=alt.Y("feature:N", sort=order, title=None),
        x=alt.X(
            "contribution:Q",
            title=str(data["unit"].iloc[0]),
            scale=alt.Scale(domain=[lo - pad, hi + pad], nice=False),
        ),
        tooltip=[
            alt.Tooltip("feature:N", title="Feature"),
            alt.Tooltip("value:Q", title="Value for this zip", format=",.3f"),
            alt.Tooltip("contribution:Q", title="Contribution", format="+.3f"),
            alt.Tooltip("direction:N", title="Effect"),
        ],
    )
    bars = base.mark_bar(cornerRadiusEnd=4).encode(
        color=alt.Color(
            "direction:N",
            title=None,
            scale=alt.Scale(domain=[up_label, down_label], range=[up_colour, down_colour]),
            legend=alt.Legend(orient="top", direction="horizontal"),
        )
    )
    zero = (
        alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color=t.axis, strokeWidth=1).encode(x="x:Q")
    )
    return _style((zero + bars), t, height or alt.Step(BAND_STEP))


def funnel_bar(steps: list[dict], height: int | None = None) -> alt.Chart:
    """Rows surviving each cleaning stage. Ordered stages -> ordinal ramp."""
    t = tokens()
    data = pd.DataFrame(steps)
    data["order"] = range(len(data))
    ramp = list(t.risk_ramp)
    chart = (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            y=alt.Y("step:N", sort=alt.EncodingSortField("order", order="ascending"), title=None),
            x=alt.X("rows_out:Q", title="Rows surviving", axis=alt.Axis(format=",.0f")),
            # Ordered stages -> a single-hue ramp interpolated between the
            # ordinal endpoints. An explicit range keeps it off Vega's schemes.
            color=alt.Color(
                "order:Q",
                scale=alt.Scale(domain=[0, max(len(data) - 1, 1)], range=[ramp[0], ramp[-1]]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("step:N", title="Stage"),
                alt.Tooltip("rows_in:Q", title="Rows in", format=",.0f"),
                alt.Tooltip("rows_out:Q", title="Rows out", format=",.0f"),
                alt.Tooltip("dropped:Q", title="Dropped here", format=",.0f"),
            ],
        )
    )
    return _style(chart, t, height or alt.Step(BAND_STEP))


def missingness_bar(before: dict, after: dict, height: int | None = None) -> alt.Chart:
    """Missingness per column, raw vs cleaned. Two series, grouped, one axis."""
    t = tokens()
    rows = [
        {"column": c, "stage": stage, "missing": val}
        for stage, src in (("Raw extract", before), ("After cleaning", after))
        for c, val in src.items()
    ]
    data = pd.DataFrame(rows)
    chart = (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            y=alt.Y("column:N", title=None, sort="-x"),
            x=alt.X("missing:Q", title="Share of rows missing", axis=alt.Axis(format=".0%")),
            # paddingInner leaves a surface gap between the paired bars rather
            # than a drawn border between them.
            yOffset=alt.YOffset(
                "stage:N",
                sort=["Raw extract", "After cleaning"],
                scale=alt.Scale(paddingInner=0.25),
            ),
            color=alt.Color(
                "stage:N",
                title=None,
                scale=alt.Scale(
                    domain=["Raw extract", "After cleaning"], range=[t.series_2, t.series_1]
                ),
                legend=alt.Legend(orient="top", direction="horizontal"),
            ),
            tooltip=[
                alt.Tooltip("column:N", title="Column"),
                alt.Tooltip("stage:N", title="Stage"),
                alt.Tooltip("missing:Q", title="Missing", format=".1%"),
            ],
        )
    )
    # With a yOffset the step sizes each *sub*-bar, so halve it to land on the
    # same total band height as every other horizontal bar chart.
    return _style(chart, t, height or alt.Step(BAND_STEP // 2))


def scenario_bar(by_scenario: pd.DataFrame, height: int | None = None) -> alt.Chart:
    """One neighbourhood's forecast across market scenarios.

    Two-class polarity again, for the same reason as :func:`contribution_bar`:
    the bar length is the magnitude, so colour only has to say gain or loss.
    """
    t = tokens()
    data = by_scenario.copy()
    order = data["scenario_label"].tolist()
    gain, loss = "Real gain", "Real loss"
    data["direction"] = [gain if v >= 0 else loss for v in data["expected_return"]]

    # Labels sit outside the bar end, so the domain needs headroom on both
    # sides or the longest bar's label lands on top of the y-axis labels.
    lo = min(0.0, float(data["expected_return"].min()))
    hi = max(0.0, float(data["expected_return"].max()))
    pad = 0.16 * max(abs(lo), abs(hi), 0.02)
    x_scale = alt.Scale(domain=[lo - pad, hi + pad], nice=False)

    base = alt.Chart(data).encode(
        y=alt.Y("scenario_label:N", sort=order, title=None),
        x=alt.X(
            "expected_return:Q",
            title="Expected 4-quarter real return",
            axis=alt.Axis(format="+.0%"),
            scale=x_scale,
        ),
        tooltip=[
            alt.Tooltip("scenario_label:N", title="Scenario"),
            alt.Tooltip("market_return:Q", title="Assumed market move", format="+.0%"),
            alt.Tooltip("expected_return:Q", title="Expected return", format="+.1%"),
            alt.Tooltip("drop_probability:Q", title="Drop risk", format=".1%"),
        ],
    )
    bars = base.mark_bar(cornerRadiusEnd=4).encode(
        color=alt.Color(
            "direction:N",
            title=None,
            scale=alt.Scale(domain=[gain, loss], range=[t.diverging[2], t.diverging[0]]),
            legend=alt.Legend(orient="top", direction="horizontal"),
        )
    )

    # Labels sit outside the bar end, so they need opposite alignment either
    # side of zero. `align` is a mark property rather than an encoding channel,
    # so this is two layers rather than one conditional.
    def _labels(subset: pd.DataFrame, align: str, dx: int) -> alt.Chart:
        return (
            alt.Chart(subset)
            .mark_text(align=align, dx=dx, font=FONT, fontSize=11, color=t.ink_secondary)
            .encode(
                y=alt.Y("scenario_label:N", sort=order, title=None),
                x=alt.X("expected_return:Q", scale=x_scale),
                text=alt.Text("expected_return:Q", format="+.1%"),
            )
        )

    layers = [
        alt.Chart(pd.DataFrame({"x": [0.0]}))
        .mark_rule(color=t.axis, strokeWidth=1)
        .encode(x="x:Q"),
        bars,
    ]
    gains = data.loc[data["expected_return"] >= 0]
    losses = data.loc[data["expected_return"] < 0]
    if not gains.empty:
        layers.append(_labels(gains, "left", 6))
    if not losses.empty:
        layers.append(_labels(losses, "right", -6))
    return _style(alt.layer(*layers), t, height or alt.Step(BAND_STEP))


def fold_bar(folds: list[dict], metric: str, title: str, height: int = 280) -> alt.Chart:
    """A metric across walk-forward folds. One series; the axis carries the value."""
    t = tokens()
    data = pd.DataFrame(folds)
    if metric not in data.columns:
        data[metric] = float("nan")
    data["window"] = data["test_from"].astype(str) + " - " + data["test_to"].astype(str)
    chart = (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4, color=t.series_1)
        .encode(
            x=alt.X("window:N", title="Validation window", axis=alt.Axis(labelAngle=-30)),
            y=alt.Y(f"{metric}:Q", title=title),
            tooltip=[
                alt.Tooltip("fold:N", title="Fold"),
                alt.Tooltip("window:N", title="Tested on"),
                alt.Tooltip("train_to:N", title="Trained through"),
                alt.Tooltip(f"{metric}:Q", title=title, format=".3f"),
            ],
        )
    )
    return _style(chart, t, height)


def _tick_years(df: pd.DataFrame, every: int = 8) -> list[str]:
    """Thin the quarter axis so labels never collide."""
    quarters = list(dict.fromkeys(df["quarter"].astype(str)))
    return quarters[::every]


__all__ = [
    "DARK",
    "FONT",
    "LIGHT",
    "RISK_ICON",
    "RISK_ORDER",
    "RISK_STATUS",
    "BAND_STEP",
    "Tokens",
    "alpha_risk_scatter",
    "contribution_bar",
    "fold_bar",
    "funnel_bar",
    "importance_bar",
    "is_dark",
    "missingness_bar",
    "price_history",
    "probability_history",
    "reliability_chart",
    "risk_bar",
    "scenario_bar",
    "tokens",
]
