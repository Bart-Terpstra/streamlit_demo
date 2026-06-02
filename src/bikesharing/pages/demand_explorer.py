"""Demand explorer page with filtering and demand visualization."""

import pandas as pd
import streamlit as st

from bikesharing.data import (
    apply_filters,
    enrich_labels,
    load_day_data,
    load_hour_data,
)
from bikesharing.ui_filters import render_filter_controls


def render() -> None:
    """Render demand charts and metrics for filtered bike sharing data.

    Returns:
        None: This function renders Streamlit components as side effects.
    """
    st.title("Demand Explorer")
    st.write("Analyze ride counts with filters for season, day type, and weather.")

    per_hour = st.toggle("Show per hour", value=False)
    if per_hour:
        base_df: pd.DataFrame = enrich_labels(load_hour_data())
    else:
        base_df = enrich_labels(load_day_data())

    filters = render_filter_controls(base_df)

    filtered = apply_filters(
        base_df,
        seasons=filters.seasons,
        day_type=filters.day_type,
        weather=filters.weather,
        start_date=filters.start_date,
        end_date=filters.end_date,
    )

    if filtered.empty:
        st.warning("No data available for the selected filters.")
        return

    if per_hour:
        demand: pd.DataFrame = (
            filtered.groupby("datetime", as_index=False)["cnt"].sum().sort_values("datetime")
        )
        demand = demand.rename(columns={"datetime": "timestamp", "cnt": "rides"})
    else:
        demand = filtered.groupby("dteday", as_index=False)["cnt"].sum().sort_values("dteday")
        demand = demand.rename(columns={"dteday": "date", "cnt": "rides"})

    x_col = "timestamp" if per_hour else "date"
    st.line_chart(demand.set_index(x_col)["rides"], use_container_width=True)
    st.metric("Total rides", f"{int(filtered['cnt'].sum()):,}".replace(",", "."))
    st.dataframe(filtered, use_container_width=True)
