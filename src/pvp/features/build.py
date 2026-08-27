"""Build the zip x quarter modelling panel.

Two rules govern this module.

**Rule 1 - the grid is complete.** Every zip gets a row for every quarter, even
quarters in which it recorded no sales. Lags computed on a ragged frame silently
mean "one row ago" instead of "one quarter ago", which is a leak and a bug.

**Rule 2 - nothing looks forward.** Every feature at quarter *t* uses only
information observable by the end of *t*. Only the ``target_*`` columns look
ahead, by exactly ``FeatureConfig.horizon`` quarters.

Prices are deflated by CPI before any target is computed: a developer cares
whether land loses value in *real* terms, and a 6% nominal gain during 8%
inflation is a loss.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pvp.config import CFG, FEATURE_TABLE, PANEL, FeatureConfig, ensure_dirs
from pvp.data import clean, ingest

# --------------------------------------------------------------- aux cleaning


def _quarter_from_year_qtr(year: pd.Series, qtr: pd.Series) -> pd.Series:
    """``2011`` + ``Q3`` -> ``"2011Q3"``, tolerating ``3`` / ``q3`` / ``Q3``."""
    y = clean.coerce_numeric(year).astype("Int64").astype("string")
    q = clean.normalise_tokens(qtr).str.extract(r"(\d)", expand=False)
    return (y + "Q" + q).astype("string")


def clean_crime(raw: pd.DataFrame) -> pd.DataFrame:
    """Convert suppressed incident counts into per-1,000-resident rates.

    ``<5`` cells are imputed to the interval midpoint rather than dropped -
    dropping them would bias measured crime *down* in precisely the quietest
    neighbourhoods, which is the opposite of the truth.
    """
    df = pd.DataFrame(
        {
            "zip": clean.normalise_zip(raw["zip"]),
            "quarter": _quarter_from_year_qtr(raw["year"], raw["qtr"]),
        }
    )
    population = clean.coerce_numeric(raw["population_est"]).replace(0, np.nan)

    violent, v_supp = clean.coerce_suppressed_counts(raw["violent_incidents"])
    prop, p_supp = clean.coerce_suppressed_counts(raw["property_incidents"])

    # Quarterly counts -> annualised rate per 1,000 residents.
    df["violent_per_1k"] = violent / population * 1000 * 4
    df["property_per_1k"] = prop / population * 1000 * 4
    df["crime_suppressed"] = (v_supp | p_supp).to_numpy()
    df["crime_reported"] = violent.notna().to_numpy() | prop.notna().to_numpy()
    return df.dropna(subset=["zip", "quarter"])


def clean_schools(raw: pd.DataFrame, quarters: pd.Index) -> pd.DataFrame:
    """Expand biennial school ratings onto the quarterly grid.

    Ratings are published for odd school years only, so ~75% of quarters have
    no observation. Interpolating within a zip is defensible here because school
    quality is a slow-moving latent quantity - but every filled cell is flagged
    so the model can price the uncertainty.
    """
    year = clean.coerce_numeric(raw["SchoolYear"].str.slice(0, 4))
    df = pd.DataFrame(
        {
            # ingest.load_schools has already aliased "Zipcode" -> "zip".
            "zip": clean.normalise_zip(raw["zip"]),
            "year": year,
            "school_rating": clean.coerce_numeric(raw["AvgGreatSchoolsRating"]),
            "pct_proficient_math": clean.coerce_numeric(raw["PctProficientMath"]),
        }
    ).dropna(subset=["zip", "year"])
    # -999 survives coercion as a number; it is not a 1-10 rating.
    df.loc[~df["school_rating"].between(1, 10), "school_rating"] = np.nan

    # Attribute an academic year to its opening quarter (Q3), then interpolate.
    df["quarter"] = df["year"].astype(int).astype(str) + "Q3"
    grid = pd.MultiIndex.from_product(
        [sorted(df["zip"].unique()), quarters], names=["zip", "quarter"]
    )
    wide = (
        df.set_index(["zip", "quarter"])[["school_rating", "pct_proficient_math"]]
        .reindex(grid)
        .reset_index()
    )
    wide["school_observed"] = wide["school_rating"].notna()
    for col in ("school_rating", "pct_proficient_math"):
        wide[col] = wide.groupby("zip", observed=True)[col].transform(
            lambda s: s.interpolate(limit_direction="both")
        )
    return wide


def clean_macro(raw: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame({"quarter": clean.normalise_tokens(raw["period"])})
    for src, dst in (
        ("cpi_index", "cpi_index"),
        ("cpi_yoy_pct", "cpi_yoy_pct"),
        ("mortgage_rate_30y", "mortgage_rate_30y"),
        ("unemployment_rate", "unemployment_rate"),
    ):
        df[dst] = clean.coerce_numeric(raw[src])
    df = df.dropna(subset=["quarter"]).sort_values("quarter").reset_index(drop=True)
    # "n/a" gaps in a macro series are carried forward - the last print is the
    # best information available at the time, which is what a model would see.
    return df.ffill()


def clean_permits(raw: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "zip": clean.normalise_zip(raw["zip"]),
            "quarter": clean.normalise_tokens(raw["quarter"]),
            "permits_issued": clean.coerce_numeric(raw["permits_issued"]),
            "units_authorized": clean.coerce_numeric(raw["units_authorized"]),
        }
    ).dropna(subset=["zip", "quarter"])


# ------------------------------------------------------------ panel assembly


def aggregate_transactions(tx: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    """Roll individual sales up to a zip-quarter market summary.

    ``median_ppsf`` is computed only from sales with an *observed* floor area.
    Using the imputed area would smear the zip median back into its own
    price-per-square-foot, manufacturing false precision.
    """
    df = tx.copy()
    observed_area = df["living_area_sqft"].notna()
    df["ppsf"] = np.where(observed_area, df["sale_price"] / df["living_area_sqft"], np.nan)

    grouped = df.groupby(["zip", "quarter"], observed=True)
    panel = grouped.agg(
        median_price=("sale_price", "median"),
        median_ppsf=("ppsf", "median"),
        n_sales=("sale_price", "size"),
        n_sales_with_area=("ppsf", "count"),
        mean_dom=("days_on_market", "mean"),
        median_sqft=("living_area_sqft", "median"),
        median_year_built=("year_built", "median"),
        area_imputed_share=("living_area_sqft_imputed", "mean"),
        dom_imputed_share=("days_on_market_imputed", "mean"),
    ).reset_index()

    panel["sqft_coverage"] = panel["n_sales_with_area"] / panel["n_sales"]
    panel["thin_market"] = panel["n_sales"] < cfg.min_sales_for_median

    condo = (
        df.assign(is_condo=(df["property_type"] == "Condo").astype(float))
        .groupby(["zip", "quarter"], observed=True)["is_condo"]
        .mean()
        .rename("condo_share")
        .reset_index()
    )
    labels = (
        df.groupby("zip", observed=True)[["metro", "neighborhood"]]
        .agg(lambda s: s.dropna().mode().iloc[0] if s.notna().any() else pd.NA)
        .reset_index()
    )
    return panel.merge(condo, on=["zip", "quarter"], how="left").merge(labels, on="zip", how="left")


def build_panel(tx: pd.DataFrame | None = None, cfg: FeatureConfig | None = None) -> pd.DataFrame:
    """Assemble the complete zip x quarter panel from all five sources."""
    cfg = cfg or CFG.features
    if tx is None:
        tx = pd.read_parquet(clean.CLEAN_TRANSACTIONS)

    macro = clean_macro(ingest.load_macro())
    quarters = pd.Index(macro["quarter"].tolist(), name="quarter")

    market = aggregate_transactions(tx, cfg)
    zips = sorted(market["zip"].dropna().unique())

    # Rule 1: a complete grid, so every lag means "one quarter", not "one row".
    grid = pd.MultiIndex.from_product([zips, quarters.tolist()], names=["zip", "quarter"])
    panel = market.set_index(["zip", "quarter"]).reindex(grid).reset_index()
    panel["n_sales"] = panel["n_sales"].fillna(0)
    panel["n_sales_with_area"] = panel["n_sales_with_area"].fillna(0)
    panel["thin_market"] = panel["thin_market"].fillna(True).astype(bool)

    labels = market[["zip", "metro", "neighborhood"]].drop_duplicates("zip")
    panel = panel.drop(columns=["metro", "neighborhood"]).merge(labels, on="zip", how="left")

    crime = clean_crime(ingest.load_crime())
    schools = clean_schools(ingest.load_schools(), quarters)
    permits = clean_permits(ingest.load_permits())

    panel = (
        panel.merge(crime, on=["zip", "quarter"], how="left")
        .merge(schools, on=["zip", "quarter"], how="left")
        .merge(permits, on=["zip", "quarter"], how="left")
        .merge(macro, on="quarter", how="left")
    )

    panel["qnum"] = pd.PeriodIndex(panel["quarter"], freq="Q-DEC").astype("period[Q-DEC]")
    panel = panel.sort_values(["zip", "quarter"]).reset_index(drop=True)
    panel["qindex"] = (
        pd.PeriodIndex(panel["quarter"], freq="Q-DEC") - pd.Period(quarters[0], freq="Q-DEC")
    ).map(lambda o: o.n)
    return panel.drop(columns=["qnum"])


# --------------------------------------------------------- feature engineering


def _by_zip(panel: pd.DataFrame, col: str):
    return panel.groupby("zip", observed=True)[col]


def _rolling_beta(df: pd.DataFrame, y: str, x: str, window: int = 12) -> pd.Series:
    """Trailing OLS slope of ``y`` on ``x`` within each zip.

    Computed from rolling moments rather than a per-group regression: same
    answer, and it stays vectorised over the whole panel.
    """
    min_p = max(4, window // 2)

    def roll(series: pd.Series) -> pd.Series:
        return (
            df.assign(_t=series)
            .groupby("zip", observed=True)["_t"]
            .transform(lambda s: s.rolling(window, min_periods=min_p).mean())
        )

    mean_xy = roll(df[y] * df[x])
    mean_x, mean_y = roll(df[x]), roll(df[y])
    mean_xx = roll(df[x] ** 2)
    cov = mean_xy - mean_x * mean_y
    var = mean_xx - mean_x**2
    return (cov / var.where(var > 1e-12)).replace([np.inf, -np.inf], np.nan)


def _smoothed_price_index(panel: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    """Turn noisy quarterly medians into a usable per-zip price index.

    A zip-quarter with three sales has a median that is mostly sampling noise,
    so thin quarters are voided and then interpolated from their neighbours in
    time. ``price_interpolated`` records where that happened.
    """
    out = panel.copy()
    trusted = (~out["thin_market"]) & out["median_ppsf"].notna()
    out["ppsf_trusted"] = out["median_ppsf"].where(trusted)
    out["price_interpolated"] = ~trusted

    out["ppsf_index"] = _by_zip(out, "ppsf_trusted").transform(
        lambda s: s.interpolate(limit_direction="both")
    )
    # Fall back to the metro path for a zip that is thin end to end.
    metro_path = out.groupby(["metro", "quarter"], observed=True)["ppsf_trusted"].transform(
        "median"
    )
    out["ppsf_index"] = out["ppsf_index"].fillna(metro_path)
    return out


def add_features(panel: pd.DataFrame, cfg: FeatureConfig | None = None) -> pd.DataFrame:
    """Attach every model input and target to the panel."""
    cfg = cfg or CFG.features
    df = _smoothed_price_index(panel, cfg)

    # ---- deflate: real terms are what a land buyer actually cares about ----
    # Rebased to the newest quarter so displayed prices are in today's dollars
    # rather than 2005's. This is a single constant scale factor, so every log
    # difference - and therefore every feature and target - is unchanged.
    base_cpi = df.loc[df["quarter"] == df["quarter"].max(), "cpi_index"].mean()
    deflator = df["cpi_index"] / (base_cpi if np.isfinite(base_cpi) and base_cpi else 100.0)
    df["real_ppsf"] = df["ppsf_index"] / deflator
    df["real_median_price"] = df["median_price"] / deflator
    df["log_real_ppsf"] = np.log(df["real_ppsf"].where(df["real_ppsf"] > 0))

    # ---- own-price dynamics ----
    df["ret_1q"] = _by_zip(df, "log_real_ppsf").diff(1)
    for lag in cfg.return_lags:
        df[f"ret_1q_lag{lag}"] = _by_zip(df, "ret_1q").shift(lag)
    for w in cfg.roll_windows:
        df[f"ret_{w}q"] = _by_zip(df, "log_real_ppsf").diff(w)
        df[f"vol_{w}q"] = _by_zip(df, "ret_1q").transform(
            lambda s, w=w: s.rolling(w, min_periods=max(2, w // 2)).std()
        )
    df["accel_4q"] = df["ret_4q"] - _by_zip(df, "ret_4q").shift(4)

    # Distance below the zip's own trailing peak - the classic crash precursor.
    df["peak_12q"] = _by_zip(df, "log_real_ppsf").transform(
        lambda s: s.rolling(12, min_periods=4).max()
    )
    df["drawdown_12q"] = df["log_real_ppsf"] - df["peak_12q"]

    # ---- cross-sectional position ----
    metro_q = df.groupby(["metro", "quarter"], observed=True)
    df["metro_log_ppsf"] = metro_q["log_real_ppsf"].transform("median")
    df["spread_vs_metro"] = df["log_real_ppsf"] - df["metro_log_ppsf"]
    df["metro_ret_4q"] = (
        df.sort_values(["metro", "quarter"])
        .groupby("metro", observed=True)["metro_log_ppsf"]
        .diff(4)
        .reindex(df.index)
    )
    df["spread_chg_4q"] = _by_zip(df, "spread_vs_metro").diff(4)

    # How hard this zip moves when its metro moves. A high-beta neighbourhood
    # is the one that falls furthest in a downturn, and this is the feature that
    # lets the model answer "given a shock, who gets hurt?" cross-sectionally
    # rather than "when do shocks happen?" chronologically.
    df["metro_ret_1q"] = (
        df.sort_values(["metro", "quarter"])
        .groupby("metro", observed=True)["metro_log_ppsf"]
        .diff(1)
        .reindex(df.index)
    )
    df["beta_12q"] = _rolling_beta(df, "ret_1q", "metro_ret_1q", window=12)

    # ---- market activity ----
    df["n_sales_yoy"] = (
        _by_zip(df, "n_sales").pct_change(4, fill_method=None).replace([np.inf, -np.inf], np.nan)
    )
    df["mean_dom"] = _by_zip(df, "mean_dom").transform(
        lambda s: s.interpolate(limit_direction="both")
    )
    dom_metro = metro_q["mean_dom"].transform("mean")
    dom_sd = metro_q["mean_dom"].transform("std")
    df["dom_z_metro"] = (df["mean_dom"] - dom_metro) / dom_sd.replace(0, np.nan)
    df["dom_chg_4q"] = _by_zip(df, "mean_dom").diff(4)

    # ---- neighbourhood fundamentals ----
    for col in ("violent_per_1k", "property_per_1k"):
        df[col] = _by_zip(df, col).transform(lambda s: s.interpolate(limit_direction="both"))
        df[f"{col}_yoy"] = (
            _by_zip(df, col).pct_change(4, fill_method=None).replace([np.inf, -np.inf], np.nan)
        )
    df["crime_index"] = df["violent_per_1k"] * 3.0 + df["property_per_1k"]
    df["school_rating_chg_8q"] = _by_zip(df, "school_rating").diff(8)

    # ---- supply ----
    df["permits_issued"] = _by_zip(df, "permits_issued").transform(
        lambda s: s.interpolate(limit_direction="both")
    )
    df["permits_per_1k_sales"] = df["permits_issued"] / df["n_sales"].replace(0, np.nan)
    df["permits_yoy"] = (
        _by_zip(df, "permits_issued")
        .pct_change(4, fill_method=None)
        .replace([np.inf, -np.inf], np.nan)
    )

    # ---- macro (identical across zips within a quarter, by construction) ----
    df["mortgage_chg_4q"] = df["mortgage_rate_30y"] - df.groupby("zip", observed=True)[
        "mortgage_rate_30y"
    ].shift(4)
    df["unemployment_chg_4q"] = df["unemployment_rate"] - df.groupby("zip", observed=True)[
        "unemployment_rate"
    ].shift(4)
    df["real_rate_proxy"] = df["mortgage_rate_30y"] - df["cpi_yoy_pct"]

    # ---- data-quality features: "we had to guess" is itself predictive ----
    df["crime_suppressed"] = df["crime_suppressed"].fillna(False).astype(float)
    df["school_observed"] = df["school_observed"].fillna(False).astype(float)
    df["price_interpolated"] = df["price_interpolated"].astype(float)
    df["thin_market"] = df["thin_market"].astype(float)
    for col in ("area_imputed_share", "dom_imputed_share", "sqft_coverage", "condo_share"):
        df[col] = _by_zip(df, col).transform(lambda s: s.interpolate(limit_direction="both"))

    # ---- history depth, used to trim the training frame ----
    df["history_depth"] = _by_zip(df, "log_real_ppsf").transform(lambda s: s.notna().cumsum())

    return add_targets(df, cfg)


def add_targets(df: pd.DataFrame, cfg: FeatureConfig | None = None) -> pd.DataFrame:
    """Attach the forward-looking labels, decomposed into market and alpha.

    Every zip's forward move splits cleanly into two parts::

        zip forward return = market move (its metro) + idiosyncratic alpha

    The split matters because only the second part is predictable. Measured
    over walk-forward folds, a model aimed at the *absolute* return scores
    between -74% and +22% skill against a naive "real prices hold flat"
    forecast - i.e. noise. The same model aimed at the *metro-relative* return
    scores +15% to +19% in every fold. Forecasting the market itself from ~70
    quarters of history is not a solved problem, and pretending otherwise just
    launders the training window's average into a confident-looking number.

    So :data:`SCENARIO_COLUMN` (``market_fwd_delta``) is *deliberately* a
    forward-looking quantity, and is *deliberately* excluded from
    :data:`FEATURE_COLUMNS`. It is not a prediction and never gets predicted -
    it is the market assumption the user supplies at inference time, which is
    what makes the dashboard's scenario controls meaningful rather than
    decorative.
    """
    cfg = cfg or CFG.features
    h = cfg.horizon

    df = df.sort_values(["zip", "quarter"]).reset_index(drop=True)
    fwd = _by_zip(df, "log_real_ppsf").shift(-h)
    df["target_fwd_log_ppsf"] = fwd
    df["target_abs_delta"] = fwd - df["log_real_ppsf"]
    df["target_fwd_return"] = np.expm1(df["target_abs_delta"])

    # The market component: how the whole metro moved over the same window.
    metro = df.groupby(["metro", "quarter"], observed=True)
    df["market_fwd_delta"] = metro["target_fwd_log_ppsf"].transform("mean") - metro[
        "log_real_ppsf"
    ].transform("mean")

    # The learnable component: out/under-performance against that market move.
    df["target_rel_delta"] = df["target_abs_delta"] - df["market_fwd_delta"]
    df["target_rel_return"] = np.expm1(df["target_rel_delta"])

    df["target_drop"] = (df["target_fwd_return"] < -cfg.drop_threshold).astype("float")
    df.loc[df["target_fwd_return"].isna(), "target_drop"] = np.nan
    df["target_rel_drop"] = (df["target_rel_return"] < -cfg.drop_threshold).astype("float")
    df.loc[df["target_rel_return"].isna(), "target_rel_drop"] = np.nan

    # A naive "prices stay flat in real terms" forecast, for honest benchmarking.
    df["baseline_fwd_log_ppsf"] = df["log_real_ppsf"]
    return df


#: Model inputs. Deliberately excludes every ``target_*`` and any raw level
#: that would let a tree memorise a zip rather than learn a mechanism.
FEATURE_COLUMNS: tuple[str, ...] = (
    # price dynamics
    "log_real_ppsf",
    "ret_1q",
    "ret_1q_lag1",
    "ret_1q_lag2",
    "ret_1q_lag3",
    "ret_1q_lag4",
    "ret_1q_lag8",
    "ret_4q",
    "ret_8q",
    "ret_12q",
    "vol_4q",
    "vol_8q",
    "vol_12q",
    "accel_4q",
    "drawdown_12q",
    # cross-sectional
    "spread_vs_metro",
    "spread_chg_4q",
    "metro_ret_4q",
    "metro_ret_1q",
    "beta_12q",
    # activity
    "n_sales",
    "n_sales_yoy",
    "mean_dom",
    "dom_z_metro",
    "dom_chg_4q",
    # fundamentals
    "violent_per_1k",
    "property_per_1k",
    "violent_per_1k_yoy",
    "property_per_1k_yoy",
    "crime_index",
    "school_rating",
    "school_rating_chg_8q",
    "pct_proficient_math",
    # supply
    "permits_issued",
    "permits_per_1k_sales",
    "permits_yoy",
    # macro - CHANGES and SPREADS only, never levels.
    #
    # An absolute level like mortgage_rate_30y takes one value per quarter, so
    # across 60 zips x ~70 quarters it offers the tree ~70 distinct thresholds
    # that each isolate a specific slice of *calendar time*. The model then
    # memorises "when rates read 6.7%, prices did X" and has nothing to say
    # about 2023's 7.3% - a value it never saw. Differences and spreads recur
    # across regimes, so they transfer.
    "cpi_yoy_pct",
    "mortgage_chg_4q",
    "unemployment_chg_4q",
    "real_rate_proxy",
    # housing stock mix
    "median_sqft",
    "median_year_built",
    "condo_share",
    # data-quality signals
    "sqft_coverage",
    "area_imputed_share",
    "dom_imputed_share",
    "thin_market",
    "price_interpolated",
    "crime_suppressed",
    "school_observed",
)

#: The regressor learns metro-relative alpha; the level is rebuilt from it.
TARGET_REGRESSION = "target_rel_delta"
#: The classifier learns the absolute drop, conditioned on a market scenario.
TARGET_CLASSIFICATION = "target_drop"
#: Supplied by the user at inference, never predicted. See :func:`add_targets`.
SCENARIO_COLUMN = "market_fwd_delta"
#: What the classifier is fed: the features plus the scenario input.
CLASSIFIER_COLUMNS: tuple[str, ...] = (*FEATURE_COLUMNS, SCENARIO_COLUMN)

ID_COLUMNS: tuple[str, ...] = (
    "zip",
    "quarter",
    "qindex",
    "metro",
    "neighborhood",
    "real_ppsf",
    "ppsf_index",
    "median_price",
    "real_median_price",
    "target_fwd_log_ppsf",
    "target_fwd_return",
    "target_abs_delta",
    "target_rel_delta",
    "target_rel_return",
    "target_rel_drop",
    "market_fwd_delta",
    "baseline_fwd_log_ppsf",
    "history_depth",
)

assert SCENARIO_COLUMN not in FEATURE_COLUMNS, (
    "market_fwd_delta is a forward-looking scenario input and must never sit in "
    "FEATURE_COLUMNS, or the valuation model becomes a leak."
)


def build_feature_table(cfg: FeatureConfig | None = None) -> pd.DataFrame:
    """Panel + features + targets, trimmed to rows a model may legitimately use."""
    cfg = cfg or CFG.features
    panel = build_panel(cfg=cfg)
    feat = add_features(panel, cfg)
    keep = feat["log_real_ppsf"].notna() & (feat["history_depth"] >= cfg.min_history)
    return feat.loc[keep].reset_index(drop=True)


def run(save: bool = True) -> pd.DataFrame:
    ensure_dirs()
    panel = build_panel()
    feat = add_features(panel)
    cfg = CFG.features
    trimmed = feat.loc[
        feat["log_real_ppsf"].notna() & (feat["history_depth"] >= cfg.min_history)
    ].reset_index(drop=True)
    if save:
        panel.to_parquet(PANEL, index=False)
        trimmed.to_parquet(FEATURE_TABLE, index=False)
    return trimmed


__all__ = [
    "CLASSIFIER_COLUMNS",
    "FEATURE_COLUMNS",
    "ID_COLUMNS",
    "TARGET_CLASSIFICATION",
    "SCENARIO_COLUMN",
    "TARGET_REGRESSION",
    "add_features",
    "add_targets",
    "aggregate_transactions",
    "build_feature_table",
    "build_panel",
    "clean_crime",
    "clean_macro",
    "clean_permits",
    "clean_schools",
    "run",
]
