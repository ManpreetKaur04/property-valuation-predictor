"""The cleaning audit trail: what the raw records did, and what was done about it."""

from __future__ import annotations

import _common as C
import pandas as pd
import streamlit as st

from pvp import dashboard as viz

C.page_setup(
    "Data quality",
    "Every transformation between the raw government extracts and the modelling table.",
)

q = C.quality()
if not q:
    st.error("No data-quality report found. Run `pvp clean` first.")
    st.stop()

summary = q.get("summary", {})
steps = q.get("steps", [])

C.kpi_row(
    [
        ("Raw rows", f"{summary.get('rows_raw', 0):,}", "Across every sales extract."),
        ("Rows retained", f"{summary.get('rows_final', 0):,}", None),
        (
            "Retention",
            f"{summary.get('retention', 0):.1%}",
            "Everything dropped is accounted for in the funnel below.",
        ),
        (
            "Parse failures",
            f"{sum(q.get('coercion_failures', {}).values()):,}",
            "Values that survived token cleaning but no date or money format could read. "
            "Zero means every format in the corpus is handled.",
        ),
    ]
)

st.divider()

left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("Cleaning funnel")
    st.caption("Rows surviving each stage, in order.")
    C.chart(viz.funnel_bar(steps), key="funnel")
    C.table_view(
        pd.DataFrame(steps)[["step", "rows_in", "rows_out", "dropped"]].rename(
            columns={
                "step": "Stage",
                "rows_in": "Rows in",
                "rows_out": "Rows out",
                "dropped": "Dropped",
            }
        ),
        "Table view — cleaning funnel",
    )

with right:
    st.subheader("Missingness before and after")
    st.caption(
        "Missingness often **rises**. A sentinel code like `-999` counts as a present "
        "value in the raw file and as missing once identified — which is the honest "
        "reading, not a regression."
    )
    C.chart(
        viz.missingness_bar(q.get("missingness_before", {}), q.get("missingness_after", {})),
        key="missing",
    )

st.divider()

st.subheader("What was found, column by column")
diag = (
    pd.DataFrame(
        {
            "Sentinel codes removed": q.get("sentinels_removed", {}),
            "Impossible values voided": q.get("out_of_range", {}),
            "Unparseable values": q.get("coercion_failures", {}),
            "Gaps filled (with a flag)": q.get("imputed_counts", {}),
        }
    )
    .fillna(0)
    .astype(int)
)
diag.index.name = "Column"
st.dataframe(diag.reset_index(), width="stretch", hide_index=True)

c1, c2 = st.columns(2)
with c1:
    st.subheader("Stage detail")
    for s in steps:
        detail = {k: v for k, v in (s.get("detail") or {}).items() if v not in (None, {}, [])}
        with st.expander(f"{s['step']} — {s['dropped']:,} rows dropped"):
            if detail:
                st.json(detail, expanded=False)
            else:
                st.caption("No rows dropped at this stage; values were corrected in place.")

with c2:
    st.subheader("Schema drift")
    unmapped = q.get("unmapped_columns", {})
    if unmapped:
        st.caption(
            "Source columns with no canonical mapping. They are recorded rather than "
            "dropped silently, so a new vendor column shows up here instead of vanishing."
        )
        st.json(unmapped, expanded=False)
    else:
        st.success("Every source column mapped to a canonical field.")

    st.subheader("Decisions worth knowing about")
    st.markdown(
        """
* **Zips are only zero-padded from four digits.** Blind `zfill(5)` turns the
  sentinels `-999` and `0` into the well-formed zips `00999` and `00000` —
  inventing neighbourhoods that then acquire price histories and predictions.
  An earlier build did exactly that and reported 64 zips instead of 60.
* **Sentinels are stripped before unit conversion.** Otherwise a `-999` floor
  area looks suspiciously small, gets "converted" from square metres, and
  becomes a plausible number.
* **Outliers are judged within metro-quarter.** A market-wide 30% fall moves the
  whole group's median, so real crash prices stay inside the robust bound while
  a $1 family transfer does not. A global bound would have deleted the 2008
  crash — the exact signal the models need.
* **Suppressed crime counts (`<5`) are imputed to the interval midpoint**, not
  dropped. Dropping them biases measured crime *downward* in precisely the
  quietest neighbourhoods.
* **Price-per-sqft uses only sales with an observed floor area.** Feeding the
  imputed area back in would smear a zip's own median into its price per square
  foot and manufacture false precision.
        """
    )
