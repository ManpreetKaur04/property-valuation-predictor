# Property Valuation & Price-Drop Predictor

A machine-learning dashboard for land acquisition: for every neighbourhood it
tracks, forecast the real value of property a year out and estimate the
probability that prices fall before you can build.

**Stack:** Python 3.10+ · pandas · scikit-learn · XGBoost · Streamlit · Altair

```bash
make install     # venv + editable install
make all         # generate → clean → features → train  (~15s)
make app         # launch the dashboard
```

---

## The finding that shaped this project

The obvious build is "regress next year's price on everything we know." It
scores beautifully on R² and it does not work. Measured across walk-forward
folds, a model aimed at the **absolute** forward return scored between **−74%**
and **+22%** skill against a naive "real prices hold flat" forecast — that is
noise with a confidence interval. The reason is structural: a neighbourhood's
forward move is *market + idiosyncratic*, the market term dominates, and
forecasting a metro-wide turn from ~70 quarters of history is not something this
data can support. The model was learning its training window's average market
move and applying it to a window where that average was different.

The same model aimed at the **metro-relative** return scored **+15% to +19% in
every fold**, including a holdout it never saw.

So the architecture splits the problem where the data splits it:

```
zip forward return  =  market move  +  idiosyncratic alpha
                       ↑                ↑
                  YOUR assumption    THE MODEL
                  (a scenario input) (measured skill, ~+17%)
```

The market view is an explicit control in the UI, not a hidden prediction. The
price-drop classifier takes that same view as an input feature, which turns an
unanswerable question ("will the market fall?") into an answerable one ("if the
market falls like this, does *this* neighbourhood fall further?"). That single
change lifted holdout ROC-AUC from **0.61 to 0.81** and Brier from 0.29 to 0.24.

---

## Results

Panel: **4,260 zip-quarters**, 60 neighbourhoods, 2007Q4–2025Q2, 50 features.
Holdout block: **2021Q3–2024Q2**, never seen in training.

### Valuation model — XGBoost regressor on metro-relative alpha

| | Cross-validated | Holdout |
|---|---|---|
| Skill vs naive forecast | **+15.9%** | **+18.3%** |
| MAE, log points | — | 0.0537 (Ridge baseline: 0.0539) |
| Price MAPE, market view correct | 5.5% | **5.4%** (skill +34.8%) |
| Price MAPE, flat-market assumption | 7.2% | 7.8% (skill +9.4%) |

The two MAPE rows are both reported on purpose. The first is what you get when
you drive the scenario controls with a market view that turns out right; the
second is the unconditional number with no market view at all. Quoting only the
first would be flattering and misleading.

### Price-drop model — XGBoost classifier, `P(real fall > 5% in 4 quarters)`

| | Cross-validated | Holdout |
|---|---|---|
| ROC-AUC | 0.767 | **0.811** |
| PR-AUC | 0.382 | 0.773 |
| Brier | 0.153 | 0.239 |
| Riskiest decile that actually fell | 45% | **94%** (2.15× the 44% base rate) |

**Known limitation, surfaced in the UI.** On the holdout the model reads ~24%
average probability against a 44% realised drop rate — every reliability bin
sits *above* the diagonal. That window is a severe correction, and a tree cannot
extrapolate past the shocks it was trained on. Calibrating on out-of-fold
predictions pooled across the 2008 crash, the recovery and the 2020-22 surge
improved it materially (Brier 0.27 → 0.24) but does not remove it. The
**ranking** is trustworthy — every bin is monotone — so the dashboard says to
read the ordering as the signal and the probability as a floor.

---

## The key challenge: cleaning historical government records

The raw data is simulated, but the *mess* is modelled on real county recorder
and assessor extracts, and the cleaning layer is the real deliverable. What the
generator inflicts, and what `pvp.data.clean` does about it:

| The mess | The handling |
|---|---|
| **Schema drift** across three eras — `SALEAMT` → `sale_price` → `ConsiderationAmount` | Punctuation-insensitive alias map; unrecognised columns are *reported*, never dropped silently |
| **Money as text** — `$425,000`, `425000.00`, `4.2500E+05`, `(1200)` | Explicit coercion; **0 parse failures** across 117k rows |
| **Four date formats**, two per era — `20060730`, `14-Mar-13`, `2021-09-19T00:00:00` | Formats tried in order, never `to_datetime` inference (which reads `03/14` day-first for half a file and month-first for the rest) |
| **Sentinel codes** — `-999`, `9999`, `0`, `N/A`, `UNKNOWN`, `.`, `NOT REPORTED` | Per-column sentinel sets: `0` is a nonsense sale price but a valid permit count, so a global list would destroy real data |
| **Mixed units** — era C reports sq ft *and* sq m, with the unit column sometimes blank | Declared unit wins; blank unit falls back to a magnitude heuristic (a 90 sq ft detached house does not exist) |
| **Privacy suppression** — crime counts published as `<5` | Imputed to the interval midpoint and flagged. Dropping them biases measured crime *downward* in exactly the quietest neighbourhoods |
| **Biennial publication** — school ratings exist for odd years only | Interpolated within zip, with `school_observed` kept as a feature |
| **Duplicate filings** — byte-identical re-recordings and same-deed refilings | Two-pass dedupe, keeping the most complete copy of each deed |
| **Non-arms-length sales** — $1 quitclaims, bulk portfolio sales, 10× typos | Robust (MAD) bounds computed **within metro-quarter** |
| **Zips mangled by spreadsheets** — `02134` saved as `2134` | Only *four*-digit values are re-padded (see below) |

Retention: **117,016 → 107,316 rows (91.7%)**, with every dropped row accounted
for in an auditable funnel the dashboard renders.

### Three decisions worth calling out

**Missingness legitimately goes *up*.** `living_area_sqft` reads 11.0% missing in
the raw file and 15.2% after cleaning. That is correct: a `-999` counts as a
present value until you identify it. The dashboard says so rather than hiding it.

**Blind zero-padding invents neighbourhoods.** `zfill(5)` turns the sentinels
`-999` and `0` into the well-formed zips `00999` and `00000`. An early build did
exactly that and reported 64 zips where the generator made 60 — four phantom
neighbourhoods that acquired price histories, features and predictions. Only
four-digit values are padded now, and a test pins each sentinel.

**Outlier bounds must be local, or they delete the crash.** A market-wide 30%
fall moves the whole metro-quarter's median, so genuine crash prices stay inside
a within-group robust bound while a $1 family transfer does not. A global bound
would have erased 2008 — the single most valuable signal in the panel. There is
a test that halves every price in one quarter and asserts >90% survives.

---

## Leakage control

The target at quarter *t* is built from the price at *t+4*, which makes ordinary
cross-validation actively misleading. Two leaks are shut explicitly:

- **Chronology** — expanding-window folds; each trains on its own past.
- **Target overlap** — an **embargo** of 4 quarters between the end of training
  and the start of validation, because a 2019Q4 training row already contains
  2020Q4 information.

`splits.assert_no_target_overlap` re-checks every fold and every holdout, and it
earned its keep: it caught a one-quarter off-by-one where the last training
label landed exactly on the first test quarter.

Every headline number is quoted against **two** baselines — a naive forecast and
a Ridge regression on the same features. A booster that cannot beat both is not
worth shipping, and finding that out in the metrics file is cheaper than finding
out in production.

## Missing data at model level

Two strategies coexist, deliberately:

- **XGBoost keeps `NaN`** and learns a default branch direction, which beats
  imputing a guess on this data.
- **The Ridge baseline can't**, so it gets median imputation plus a missing
  indicator — and the two are compared in the report.

Imputation flags are themselves features: `price_interpolated`,
`area_imputed_share`, `crime_suppressed`, `school_observed`, `thin_market`. That
a value *had to be guessed* carries information about how thin the market is.

---

## The dashboard

```bash
make app          # or: pvp app
```

| Page | What it answers |
|---|---|
| **Market screener** | Which neighbourhoods carry the most drop risk, and which beat their metro |
| **Data quality** | The full cleaning audit — funnel, missingness before/after, per-column diagnostics, schema drift |
| **Neighbourhood detail** | Price history vs model back-test, risk over time, and exact tree-SHAP drivers |
| **Scenario lab** | Hold your own market view; stress crime and school ratings |
| **Model performance** | Every fold, the holdout, the reliability curve and the methodology |

Charts follow one validated colour system (`pvp.dashboard`): two categorical
slots for two-series charts, a single-hue **ordinal** ramp for the four ordered
risk bands, and a two-class diverging polarity for signed values. Status colours
appear only on badges, always beside the band's name. Every chart has a table
view, because a value reachable only through a tooltip is not accessible.

---

## CLI

```bash
pvp generate                       # write the messy raw extracts
pvp clean --verbose                # clean + per-column missingness report
pvp features                       # build the zip × quarter panel
pvp train                          # train, validate, save artefacts
pvp all                            # the whole pipeline
pvp predict --scenario rate_shock  # score the latest quarter
pvp predict --json --zip 30046     # machine-readable output
pvp report                         # dump the saved metrics
```

Scenarios: `surge` (+8%), `flat` (0%), `mild` (−5%), `rate_shock` (−12%),
`crash` (−22%). The percentages are grounded in the panel's own worst and best
four-quarter metro moves.

---

## Layout

```
src/pvp/
  config.py              paths, panel geometry, hyper-parameters (env-overridable)
  data/generate_raw.py   the simulated messy extracts
  data/ingest.py         schema harmonisation across three eras
  data/clean.py          coercion, sentinels, units, dedupe, outliers, imputation
  features/build.py      the zip × quarter panel, features and decomposed targets
  models/splits.py       walk-forward folds + the embargo and its assertion
  models/estimators.py   ValuationModel, PriceDropModel, Platt calibration, tree SHAP
  models/metrics.py      scoring, always against a baseline
  models/train.py        validation, holdout, artefact persistence
  models/predict.py      scenario scoring, drivers, back-test series
  dashboard.py           validated colour tokens and every chart builder
app/                     Streamlit entry point + four pages
tests/                   122 tests
```

## Development

```bash
make test      # 122 tests, ~19s
make lint      # ruff check + format --check
make clean     # drop generated data and artefacts
```

The test suite runs the **real** pipeline end to end in a temp root at reduced
size (`PVP_N_ZIPS=24`), rather than testing a parallel fake. Every dashboard page
is executed through Streamlit's `AppTest` harness, which is how the Altair and
polarity bugs in the charts were caught rather than shipped.

## A note on the data

The records are generated by `pvp.data.generate_raw`, not downloaded. Underneath
the mess sits a real latent process — a national cycle with the 2008 crash, the
2020-22 surge and the 2022-23 rate shock, plus per-neighbourhood sensitivity to
crime, school quality, inflation and mortgage rates — so the models have genuine
signal to find and the validation means something. Point the ingest layer at real
county extracts and the cleaning contract is what needs to hold; nothing
downstream assumes synthetic data.

## Licence

MIT
