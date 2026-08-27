"""Simulate the grubby government record set the pipeline has to survive.

Public real-estate data does not arrive tidy. County recorder extracts change
their column names when the vendor changes, prices show up as ``$425,000``,
dates as ``20190314`` *and* ``14-Mar-19``, small crime counts get suppressed to
``<5`` for privacy, school ratings are published every other year, and a
non-trivial slice of every file is a sentinel code (``-999``, ``9999``, ``N/A``)
rather than a value.

Underneath the mess sits a *real* latent process: each zip has a price level
driven by a national cycle (2008 crash, 2020-22 surge, 2022-23 rate shock),
plus its own crime, school-quality and inflation sensitivity. That means the
models downstream have genuine signal to find, and the cleaning layer can be
judged on whether it recovers it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pvp.config import CFG, RAW_DIR, SynthConfig, ensure_dirs

# --------------------------------------------------------------------- macro

# (first quarter, last quarter, mean quarterly log shock, shock sd)
_REGIMES: tuple[tuple[str, str, float, float], ...] = (
    ("2005Q1", "2006Q4", 0.0275, 0.004),  # tail of the bubble
    ("2007Q1", "2007Q4", 0.0015, 0.006),  # rollover
    ("2008Q1", "2011Q4", -0.0205, 0.010),  # crash
    ("2012Q1", "2019Q4", 0.0110, 0.005),  # long recovery
    ("2020Q1", "2020Q1", 0.0035, 0.007),  # pandemic pause
    ("2020Q2", "2022Q2", 0.0350, 0.008),  # surge
    ("2022Q3", "2023Q4", -0.0140, 0.008),  # rate shock correction
    ("2024Q1", "2026Q4", 0.0045, 0.006),  # plateau
)

# Anchor points interpolated across the panel: quarter -> level.
_CPI_YOY_ANCHORS = {
    "2005Q1": 3.0,
    "2008Q3": 5.3,
    "2009Q3": -1.6,
    "2011Q3": 3.8,
    "2015Q1": 0.0,
    "2018Q3": 2.7,
    "2020Q2": 0.4,
    "2021Q4": 6.7,
    "2022Q2": 8.6,
    "2023Q2": 4.0,
    "2024Q2": 3.0,
    "2025Q2": 2.6,
    "2026Q4": 2.4,
}
_MORTGAGE_ANCHORS = {
    "2005Q1": 5.8,
    "2006Q3": 6.6,
    "2008Q4": 5.9,
    "2012Q4": 3.4,
    "2016Q3": 3.5,
    "2018Q4": 4.8,
    "2021Q1": 2.9,
    "2022Q4": 6.7,
    "2023Q4": 7.3,
    "2025Q2": 6.4,
    "2026Q4": 6.0,
}
_UNEMP_ANCHORS = {
    "2005Q1": 5.3,
    "2007Q2": 4.5,
    "2009Q4": 9.9,
    "2013Q2": 7.5,
    "2019Q4": 3.6,
    "2020Q2": 13.0,
    "2021Q4": 4.2,
    "2023Q2": 3.6,
    "2025Q2": 4.3,
    "2026Q4": 4.4,
}


def _quarters(cfg: SynthConfig) -> pd.PeriodIndex:
    return pd.period_range(cfg.start_quarter, cfg.end_quarter, freq="Q-DEC")


def _interpolate_anchors(anchors: dict[str, float], quarters: pd.PeriodIndex) -> np.ndarray:
    """Linearly interpolate hand-set anchor levels onto the quarterly grid."""
    known_q = [pd.Period(q, freq="Q-DEC") for q in anchors]
    xs = np.array([(q - quarters[0]).n for q in known_q], dtype=float)
    ys = np.array(list(anchors.values()), dtype=float)
    order = np.argsort(xs)
    grid = np.arange(len(quarters), dtype=float)
    return np.interp(grid, xs[order], ys[order])


def build_macro(cfg: SynthConfig, rng: np.random.Generator) -> pd.DataFrame:
    """National cycle plus the three macro series the models get to use."""
    quarters = _quarters(cfg)
    shock = np.zeros(len(quarters))
    for start, end, mu, sd in _REGIMES:
        lo, hi = pd.Period(start, freq="Q-DEC"), pd.Period(end, freq="Q-DEC")
        mask = (quarters >= lo) & (quarters <= hi)
        shock[mask] = rng.normal(mu, sd, size=int(mask.sum()))

    cpi_yoy = _interpolate_anchors(_CPI_YOY_ANCHORS, quarters) + rng.normal(0, 0.12, len(quarters))
    mortgage = _interpolate_anchors(_MORTGAGE_ANCHORS, quarters) + rng.normal(
        0, 0.08, len(quarters)
    )
    unemp = _interpolate_anchors(_UNEMP_ANCHORS, quarters) + rng.normal(0, 0.15, len(quarters))

    # A chained index is what a statistics agency actually publishes.
    cpi_index = 100 * np.cumprod(1 + cpi_yoy / 400.0)

    return pd.DataFrame(
        {
            "quarter": quarters.astype(str),
            "national_shock": shock,
            "cpi_index": cpi_index,
            "cpi_yoy_pct": cpi_yoy,
            "mortgage_rate_30y": mortgage,
            "unemployment_rate": unemp,
        }
    )


# ------------------------------------------------------------------ zip panel


def build_zip_attributes(cfg: SynthConfig, rng: np.random.Generator) -> pd.DataFrame:
    """Static per-neighbourhood characteristics."""
    n = cfg.n_zips
    # Plausible-looking but fictional 5-digit codes, unique by construction.
    zips = 30000 + rng.choice(np.arange(1, 9000), size=n, replace=False) * 7 % 60000
    zips = np.unique(zips)
    while len(zips) < n:  # pragma: no cover - collision top-up
        zips = np.unique(np.append(zips, rng.integers(30000, 89999)))
    zips = zips[:n]

    metro = rng.choice(list(cfg.metro_names), size=n)
    suffixes = (
        "Heights",
        "Park",
        "Flats",
        "Ridge",
        "Commons",
        "Landing",
        "Row",
        "Terrace",
        "Gardens",
        "Crossing",
        "Hollow",
        "Point",
    )
    prefixes = ("North", "South", "East", "West", "Old", "New", "Upper", "Lower", "Mid")
    names = [f"{rng.choice(prefixes)} {rng.choice(suffixes)}" for _ in range(n)]

    return pd.DataFrame(
        {
            "zip": [f"{z:05d}" for z in zips],
            "metro": metro,
            "neighborhood": names,
            "base_ppsf": np.exp(rng.normal(np.log(165), 0.42, n)),
            "cycle_beta": np.clip(rng.normal(1.0, 0.32, n), 0.35, 2.0),
            "drift": rng.normal(0.0020, 0.0022, n),
            "median_sqft": np.exp(rng.normal(np.log(1650), 0.26, n)),
            "crime_violent_base": np.clip(rng.gamma(2.4, 2.1, n), 0.4, 22.0),
            "crime_property_base": np.clip(rng.gamma(3.0, 8.0, n), 3.0, 90.0),
            "school_base": np.clip(rng.normal(6.2, 1.9, n), 1.0, 10.0),
            "population": rng.integers(6_000, 62_000, n),
            "sales_intensity": np.exp(rng.normal(0, 0.35, n)),
        }
    )


def build_truth_panel(
    cfg: SynthConfig, zips: pd.DataFrame, macro: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Evolve price, crime and school quality quarter by quarter.

    Prices respond to the national cycle (scaled by each zip's beta), to lagged
    crime and school quality, to changes in the mortgage rate and to inflation.
    Those are exactly the drivers the dashboard claims to model, so the signal
    is real rather than decorative.
    """
    q = macro["quarter"].to_numpy()
    n_q, n_z = len(q), len(zips)

    shock = macro["national_shock"].to_numpy()
    d_rate = np.diff(
        macro["mortgage_rate_30y"].to_numpy(), prepend=macro["mortgage_rate_30y"].iloc[0]
    )
    cpi_yoy = macro["cpi_yoy_pct"].to_numpy()

    log_ppsf = np.zeros((n_q, n_z))
    violent = np.zeros((n_q, n_z))
    prop = np.zeros((n_q, n_z))
    school = np.zeros((n_q, n_z))

    log_ppsf[0] = np.log(zips["base_ppsf"].to_numpy())
    violent[0] = zips["crime_violent_base"].to_numpy()
    prop[0] = zips["crime_property_base"].to_numpy()
    school[0] = zips["school_base"].to_numpy()

    beta = zips["cycle_beta"].to_numpy()
    drift = zips["drift"].to_numpy()
    v_base, p_base, s_base = (
        zips["crime_violent_base"].to_numpy(),
        zips["crime_property_base"].to_numpy(),
        zips["school_base"].to_numpy(),
    )

    for t in range(1, n_q):
        # Crime: AR(1) toward its own base with a slow idiosyncratic trend.
        violent[t] = np.clip(
            0.82 * violent[t - 1] + 0.18 * v_base + rng.normal(0, 0.55, n_z), 0.05, None
        )
        prop[t] = np.clip(0.86 * prop[t - 1] + 0.14 * p_base + rng.normal(0, 2.4, n_z), 0.5, None)
        # School quality: slow random walk, gently anchored.
        school[t] = np.clip(
            0.97 * school[t - 1] + 0.03 * s_base + rng.normal(0, 0.10, n_z), 1.0, 10.0
        )

        crime_z = (violent[t - 1] - v_base.mean()) / max(v_base.std(), 1e-6)
        school_z = (school[t - 1] - s_base.mean()) / max(s_base.std(), 1e-6)

        log_ppsf[t] = (
            log_ppsf[t - 1]
            + drift
            + beta * shock[t]
            - 0.0075 * crime_z
            + 0.0060 * school_z
            - 0.0085 * d_rate[t]
            + 0.0022 * (cpi_yoy[t] - 2.5)
            + rng.normal(0, 0.011, n_z)
        )

    long = pd.DataFrame(
        {
            "quarter": np.repeat(q, n_z),
            "zip": np.tile(zips["zip"].to_numpy(), n_q),
            "true_ppsf": np.exp(log_ppsf).ravel(),
            "violent_per_1k": violent.ravel(),
            "property_per_1k": prop.ravel(),
            "school_rating": school.ravel(),
        }
    )
    return long.merge(
        zips[["zip", "metro", "neighborhood", "population", "median_sqft", "sales_intensity"]],
        on="zip",
        how="left",
    )


# --------------------------------------------------------------- transactions


def build_transactions(
    cfg: SynthConfig, truth: pd.DataFrame, macro: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Draw individual arms-length sales from the latent price surface."""
    # Transaction volume collapses in downturns and spikes in booms.
    heat = macro.set_index("quarter")["national_shock"]
    heat = (1.0 + 9.0 * heat).clip(0.45, 1.8)

    truth = truth.copy()
    truth["heat"] = truth["quarter"].map(heat).astype(float)
    lam = (
        cfg.avg_sales_per_zip_quarter
        * truth["sales_intensity"].to_numpy()
        * truth["heat"].to_numpy()
    )
    counts = rng.poisson(np.clip(lam, 0.5, None))

    idx = np.repeat(np.arange(len(truth)), counts)
    n = len(idx)
    src = truth.iloc[idx].reset_index(drop=True)

    sqft = np.exp(rng.normal(np.log(src["median_sqft"].to_numpy()), 0.30, n)).round(0)
    ppsf = src["true_ppsf"].to_numpy() * np.exp(rng.normal(0, 0.155, n))
    price = ppsf * sqft

    period = pd.PeriodIndex(src["quarter"], freq="Q-DEC")
    day_offset = rng.integers(0, 90, n)
    sale_date = period.start_time + pd.to_timedelta(day_offset, unit="D")

    beds = np.clip((sqft / 520 + rng.normal(0, 0.6, n)).round(), 1, 7).astype(int)
    baths = np.clip((beds * 0.62 + rng.normal(0, 0.4, n)).round(1), 1.0, 5.5)
    year_built = np.clip(
        (1955 + 28 * rng.random(n) + 8 * rng.normal(0, 1, n)).round(), 1890, 2025
    ).astype(int)
    # Days on market moves inversely with market heat.
    dom = np.clip((58 / src["heat"].to_numpy()) * np.exp(rng.normal(0, 0.45, n)), 3, 400).round(0)

    parcel = [
        f"{z}-{i:06d}" for z, i in zip(src["zip"], rng.integers(100000, 999999, n), strict=True)
    ]

    return pd.DataFrame(
        {
            "parcel_id": parcel,
            "sale_date": sale_date,
            "quarter": src["quarter"],
            "zip": src["zip"],
            "metro": src["metro"],
            "neighborhood": src["neighborhood"],
            "sale_price": price.round(0),
            "living_area_sqft": sqft,
            "bedrooms": beds,
            "bathrooms": baths,
            "year_built": year_built,
            "days_on_market": dom,
            "property_type": rng.choice(
                ["Single Family", "Condo", "Townhouse", "Duplex"], n, p=[0.63, 0.2, 0.13, 0.04]
            ),
        }
    )


# ----------------------------------------------------------------- corruption

_NULL_TOKENS = ("", "NA", "N/A", "n/a", "null", "NULL", "UNKNOWN", ".", "-", "  ")
_SENTINELS = ("-999", "9999", "-1", "0", "99999999")


# pandas 3 hands back read-only buffers from .to_numpy(); every corruption helper
# writes in place, so always take an owned object-dtype copy first.
def _as_str_series(values: pd.Series) -> pd.Series:
    return values.astype(object).copy()


def _punch_holes(
    s: pd.Series, rng: np.random.Generator, missing_rate: float, sentinel_rate: float
) -> pd.Series:
    """Replace a random slice of a column with nulls and sentinel codes."""
    out = _as_str_series(s)
    n = len(out)
    draw = rng.random(n)
    miss_idx = np.flatnonzero(draw < missing_rate)
    sent_idx = np.flatnonzero((draw >= missing_rate) & (draw < missing_rate + sentinel_rate))
    if len(miss_idx):
        out.iloc[miss_idx] = rng.choice(_NULL_TOKENS, size=len(miss_idx))
    if len(sent_idx):
        out.iloc[sent_idx] = rng.choice(_SENTINELS, size=len(sent_idx))
    return out


def _format_dates(dates: pd.Series, style: str, rng: np.random.Generator) -> pd.Series:
    """Emit dates in the era-appropriate format, with a minority in a second one."""
    dt = pd.to_datetime(dates)
    primary, secondary = {
        "A": ("%Y%m%d", "%m/%d/%Y"),
        "B": ("%Y-%m-%d", "%d-%b-%y"),
        "C": ("%m/%d/%Y", "%Y-%m-%dT00:00:00"),
    }[style]
    out = dt.dt.strftime(primary)
    alt = rng.random(len(dt)) < 0.17
    out[alt] = dt[alt].dt.strftime(secondary)
    return _as_str_series(out)


def _format_prices(prices: pd.Series, style: str, rng: np.random.Generator) -> pd.Series:
    """Money as it actually appears in extracts: symbols, commas, scientific."""
    vals = prices.to_numpy(dtype=float)
    n = len(vals)
    pick = rng.random(n)
    out = np.empty(n, dtype=object)
    for i, v in enumerate(vals):
        p = pick[i]
        if style == "A":
            out[i] = f"${v:,.0f}" if p < 0.30 else f"{v:.0f}"
        elif style == "B":
            out[i] = f"{v:,.0f}" if p < 0.22 else f"{v:.2f}"
        else:
            if p < 0.45:
                out[i] = f"${v:,.2f}"
            elif p < 0.55:
                out[i] = f"{v:.4E}"
            else:
                out[i] = f"{v:.0f}"
    return pd.Series(out, index=prices.index, dtype=object)


def _inject_outliers(prices: pd.Series, rng: np.random.Generator, rate: float) -> pd.Series:
    """Non-arms-length transfers: $1 quitclaims, bulk portfolio sales, typos."""
    out = prices.to_numpy(dtype=float).copy()
    n = len(out)
    hit = rng.random(n) < rate
    kinds = rng.choice(["nominal", "bulk", "typo"], size=n, p=[0.45, 0.30, 0.25])
    out[hit & (kinds == "nominal")] = rng.choice(
        [1.0, 10.0, 100.0], size=int((hit & (kinds == "nominal")).sum())
    )
    out[hit & (kinds == "bulk")] *= rng.uniform(18, 60, size=int((hit & (kinds == "bulk")).sum()))
    out[hit & (kinds == "typo")] *= 10.0
    return pd.Series(out, index=prices.index)


def _messy_text(s: pd.Series, rng: np.random.Generator) -> pd.Series:
    """Casing drift, stray whitespace and trailing punctuation in free text."""
    out = _as_str_series(s)
    n = len(out)
    pick = rng.random(n)
    vals = np.array(out.to_numpy(dtype=object), dtype=object, copy=True)
    for i in range(n):
        v = str(vals[i])
        p = pick[i]
        if p < 0.12:
            v = v.upper()
        elif p < 0.20:
            v = v.lower()
        if p > 0.88:
            v = f"  {v} "
        elif p > 0.80:
            v = f"{v}."
        vals[i] = v
    return pd.Series(vals, index=out.index, dtype=object)


# ------------------------------------------------------------- raw file dumps

_SCHEMAS: dict[str, dict[str, str]] = {
    # era -> {canonical name: on-disk column name}
    "A": {
        "parcel_id": "PARCELID",
        "sale_date": "SALEDT",
        "sale_price": "SALEAMT",
        "zip": "ZIP",
        "metro": "MSA_NAME",
        "neighborhood": "NBHD",
        "living_area_sqft": "SQFT",
        "bedrooms": "BEDRMS",
        "bathrooms": "BATHRMS",
        "year_built": "YRBLT",
        "days_on_market": "DOM",
        "property_type": "PROPCLASS",
    },
    "B": {
        "parcel_id": "parcel_id",
        "sale_date": "sale_date",
        "sale_price": "sale_price",
        "zip": "zip_code",
        "metro": "metro_area",
        "neighborhood": "neighborhood_name",
        "living_area_sqft": "living_area_sqft",
        "bedrooms": "bedrooms",
        "bathrooms": "bathrooms",
        "year_built": "year_built",
        "days_on_market": "days_on_market",
        "property_type": "property_type",
    },
    "C": {
        "parcel_id": "ParcelNumber",
        "sale_date": "DateOfSale",
        "sale_price": "ConsiderationAmount",
        "zip": "PostalCode",
        "metro": "MetroStatisticalArea",
        "neighborhood": "NeighborhoodDesc",
        "living_area_sqft": "BuildingArea",
        "bedrooms": "BedroomCount",
        "bathrooms": "BathroomCount",
        "year_built": "YearConstructed",
        "days_on_market": "MarketDays",
        "property_type": "UseCode",
    },
}


def _era_for_year(year: int) -> str:
    if year <= 2009:
        return "A"
    if year <= 2016:
        return "B"
    return "C"


def _write_transaction_files(
    tx: pd.DataFrame, cfg: SynthConfig, rng: np.random.Generator, out_dir
) -> list[str]:
    written: list[str] = []
    tx = tx.copy()
    tx["year"] = pd.to_datetime(tx["sale_date"]).dt.year

    for year, grp in tx.groupby("year", sort=True):
        era = _era_for_year(int(year))
        schema = _SCHEMAS[era]
        g = grp.reset_index(drop=True)

        prices = _inject_outliers(g["sale_price"], rng, cfg.outlier_rate)

        frame = pd.DataFrame(index=g.index)
        frame[schema["parcel_id"]] = g["parcel_id"]
        frame[schema["sale_date"]] = _punch_holes(
            _format_dates(g["sale_date"], era, rng), rng, 0.012, 0.004
        )
        frame[schema["sale_price"]] = _punch_holes(
            _format_prices(prices, era, rng), rng, 0.018, 0.010
        )
        frame[schema["zip"]] = _punch_holes(
            # Leading zeros get eaten by spreadsheets: emit some as bare ints.
            g["zip"].where(rng.random(len(g)) > 0.25, g["zip"].str.lstrip("0")),
            rng,
            0.008,
            0.003,
        )
        frame[schema["metro"]] = _messy_text(g["metro"], rng)
        frame[schema["neighborhood"]] = _punch_holes(
            _messy_text(g["neighborhood"], rng), rng, 0.05, 0.0
        )

        area = g["living_area_sqft"].astype(float)
        if era == "C":
            # Era C reports a unit column - which is itself sometimes missing,
            # sometimes says "sq m", and the values follow suit.
            unit_kind = rng.choice(
                ["sf", "sqm", "blank_sf", "blank_sqm"], size=len(g), p=[0.74, 0.12, 0.11, 0.03]
            )
            area_out = area.copy()
            sqm = np.isin(unit_kind, ["sqm", "blank_sqm"])
            area_out[sqm] = (area[sqm] / 10.7639).round(1)
            unit_col = pd.Series(
                np.select(
                    [unit_kind == "sf", unit_kind == "sqm"],
                    ["SF", rng.choice(["sq m", "M2", "SQM"], size=len(g))],
                    default="",
                ),
                index=g.index,
                dtype=object,
            )
            frame["AreaUnit"] = unit_col
            frame[schema["living_area_sqft"]] = _punch_holes(
                area_out, rng, cfg.missing_rate, cfg.sentinel_rate
            )
        else:
            frame[schema["living_area_sqft"]] = _punch_holes(
                area, rng, cfg.missing_rate, cfg.sentinel_rate
            )

        frame[schema["bedrooms"]] = _punch_holes(
            g["bedrooms"], rng, cfg.missing_rate, cfg.sentinel_rate
        )
        frame[schema["bathrooms"]] = _punch_holes(
            g["bathrooms"], rng, cfg.missing_rate, cfg.sentinel_rate
        )
        frame[schema["year_built"]] = _punch_holes(g["year_built"], rng, 0.07, 0.05)
        frame[schema["days_on_market"]] = _punch_holes(
            g["days_on_market"], rng, cfg.missing_rate * 1.6, cfg.sentinel_rate
        )
        frame[schema["property_type"]] = _messy_text(g["property_type"], rng)

        # Duplicated filings: the same deed re-recorded, sometimes byte-identical.
        n_dup = int(len(frame) * cfg.duplicate_rate)
        if n_dup:
            dup = frame.sample(n=n_dup, random_state=int(rng.integers(0, 2**31)))
            frame = pd.concat([frame, dup], ignore_index=True)
            frame = frame.sample(frac=1.0, random_state=int(rng.integers(0, 2**31))).reset_index(
                drop=True
            )

        name = f"sales_{era.lower()}_{int(year)}.csv"
        frame.to_csv(out_dir / name, index=False)
        written.append(name)
    return written


def _write_crime(truth: pd.DataFrame, rng: np.random.Generator, out_dir) -> str:
    """Crime counts with privacy suppression and whole-years missing per zip."""
    g = truth[["quarter", "zip", "violent_per_1k", "property_per_1k", "population"]].copy()
    pop = g["population"].to_numpy(dtype=float)
    violent = np.round(g["violent_per_1k"].to_numpy() * pop / 1000 / 4).astype(int)
    prop = np.round(g["property_per_1k"].to_numpy() * pop / 1000 / 4).astype(int)

    period = pd.PeriodIndex(g["quarter"], freq="Q-DEC")
    out = pd.DataFrame(
        {
            "reporting_zip": g["zip"].to_numpy(),
            "year": period.year,
            "qtr": [f"Q{q}" for q in period.quarter],
            "population_est": g["population"].to_numpy(),
            "violent_incidents": violent.astype(object),
            "property_incidents": prop.astype(object),
        }
    )

    # Small counts are suppressed rather than published.
    supp = out["violent_incidents"].astype(float) < 5
    out.loc[supp, "violent_incidents"] = "<5"

    # Some agencies simply did not report in some years.
    holes = rng.random(len(out)) < 0.06
    out.loc[holes, ["violent_incidents", "property_incidents"]] = np.nan
    zip_year_gap = rng.random(len(out)) < 0.02
    out.loc[zip_year_gap, "property_incidents"] = "NOT REPORTED"

    out.to_csv(out_dir / "crime_incidents_by_zip.csv", index=False)
    return "crime_incidents_by_zip.csv"


def _write_schools(truth: pd.DataFrame, rng: np.random.Generator, out_dir) -> str:
    """Ratings published biennially, so half the years are structurally absent."""
    g = truth[["quarter", "zip", "school_rating"]].copy()
    period = pd.PeriodIndex(g["quarter"], freq="Q-DEC")
    g["year"] = period.year
    annual = g.groupby(["zip", "year"], as_index=False)["school_rating"].mean()
    annual = annual[annual["year"] % 2 == 1]  # odd years only

    out = pd.DataFrame(
        {
            "Zipcode": annual["zip"].to_numpy(),
            "SchoolYear": [f"{y}-{str(y + 1)[2:]}" for y in annual["year"]],
            "AvgGreatSchoolsRating": annual["school_rating"].round(1),
            "PctProficientMath": (annual["school_rating"] * 7.4 + rng.normal(0, 5, len(annual)))
            .clip(5, 99)
            .round(1),
        }
    )
    # pandas 3 refuses to silently upcast a float column, so opt into object.
    out["AvgGreatSchoolsRating"] = out["AvgGreatSchoolsRating"].astype(object)
    blank = rng.random(len(out)) < 0.05
    out.loc[blank, "AvgGreatSchoolsRating"] = rng.choice(["N/A", "", "-999"], size=int(blank.sum()))
    out.to_csv(out_dir / "school_ratings.csv", index=False)
    return "school_ratings.csv"


def _write_macro(macro: pd.DataFrame, rng: np.random.Generator, out_dir) -> str:
    out = macro.drop(columns=["national_shock"]).copy()
    out["cpi_index"] = out["cpi_index"].round(2)
    out["cpi_yoy_pct"] = out["cpi_yoy_pct"].round(2)
    out["mortgage_rate_30y"] = out["mortgage_rate_30y"].round(2)
    out["unemployment_rate"] = out["unemployment_rate"].round(2)
    out = out.rename(columns={"quarter": "period"})
    out = out.astype(object)
    gaps = rng.random(len(out)) < 0.03
    out.loc[gaps, "unemployment_rate"] = "n/a"
    out.to_csv(out_dir / "macro_indicators.csv", index=False)
    return "macro_indicators.csv"


def _write_permits(truth: pd.DataFrame, rng: np.random.Generator, out_dir) -> str:
    n = len(truth)
    permits = np.clip(
        rng.poisson(truth["population"].to_numpy() / 4200) * rng.uniform(0.4, 1.6, n), 0, None
    ).round(0)
    out = pd.DataFrame(
        {
            "zip": truth["zip"].to_numpy(),
            "quarter": truth["quarter"].to_numpy(),
            "permits_issued": permits.astype(object),
            "units_authorized": (permits * rng.uniform(1.0, 2.4, n)).round(0).astype(object),
        }
    )
    holes = rng.random(n) < 0.09
    out.loc[holes, "permits_issued"] = ""
    out.to_csv(out_dir / "building_permits.csv", index=False)
    return "building_permits.csv"


# --------------------------------------------------------------------- driver


def generate(cfg: SynthConfig | None = None, out_dir=None) -> dict[str, object]:
    """Write a complete messy raw dataset and return a manifest."""
    cfg = cfg or CFG.synth
    ensure_dirs()
    out_dir = out_dir or RAW_DIR
    rng = np.random.default_rng(cfg.seed)

    macro = build_macro(cfg, rng)
    zips = build_zip_attributes(cfg, rng)
    truth = build_truth_panel(cfg, zips, macro, rng)
    tx = build_transactions(cfg, truth, macro, rng)

    files = _write_transaction_files(tx, cfg, rng, out_dir)
    files.append(_write_crime(truth, rng, out_dir))
    files.append(_write_schools(truth, rng, out_dir))
    files.append(_write_macro(macro, rng, out_dir))
    files.append(_write_permits(truth, rng, out_dir))

    # Ground truth is kept aside for evaluation only - never a model input.
    truth_cols = [
        "quarter",
        "zip",
        "metro",
        "neighborhood",
        "true_ppsf",
        "violent_per_1k",
        "property_per_1k",
        "school_rating",
        "population",
    ]
    truth[truth_cols].to_parquet(out_dir.parent / "interim" / "ground_truth.parquet", index=False)

    return {
        "files": files,
        "n_transactions": int(len(tx)),
        "n_zips": int(zips["zip"].nunique()),
        "quarters": [cfg.start_quarter, cfg.end_quarter],
    }


__all__ = [
    "generate",
    "build_macro",
    "build_zip_attributes",
    "build_truth_panel",
    "build_transactions",
]
