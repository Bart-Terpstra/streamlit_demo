"""Demand explorer page with filtering and demand visualization."""

import plotly.express as px
import pandas as pd
import streamlit as st

from bikesharing.data import (
    apply_filters,
    enrich_labels,
    load_day_data,
    load_hour_data,
)
from bikesharing.ui_filters import render_filter_controls


def _get_base_dataframe(per_hour: bool) -> pd.DataFrame:
    """Load and enrich the base dataframe for day-level or hour-level analysis.

    Args:
        per_hour: Whether to use the hourly dataset.

    Returns:
        pd.DataFrame: Enriched dataframe for downstream filtering and aggregation.
    """
    if per_hour:
        return enrich_labels(load_hour_data())
    return enrich_labels(load_day_data())


def _build_demand_dataframe(filtered: pd.DataFrame, per_hour: bool) -> tuple[pd.DataFrame, str]:
    """Aggregate filtered data into a demand dataframe ready for plotting.

    Args:
        filtered: Filtered bike sharing rows.
        per_hour: Whether to aggregate by hour instead of day.

    Returns:
        tuple[pd.DataFrame, str]: Aggregated dataframe and x-axis column.
    """
    if per_hour:
        demand = (
            filtered.groupby("datetime", as_index=False)["cnt"].sum().sort_values("datetime")
        )
        demand = demand.rename(columns={"datetime": "timestamp", "cnt": "rides"})
        return demand, "timestamp"

    demand = filtered.groupby("dteday", as_index=False)["cnt"].sum().sort_values("dteday")
    demand = demand.rename(columns={"dteday": "date", "cnt": "rides"})
    return demand, "date"


def _render_demand_plot(demand: pd.DataFrame, x_col: str) -> None:
    """Render a Plotly line chart for rides over time.

    Args:
        demand: Aggregated demand dataframe.
        x_col: Column name used as x-axis.

    Returns:
        None: This function renders Streamlit components as side effects.
    """
    x_label = "Time" if x_col == "timestamp" else "Date"
    fig = px.line(
        demand,
        x=x_col,
        y="rides",
        markers=True,
        labels={x_col: x_label, "rides": "Rides"},
    )
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")


def render() -> None:
    """Render demand charts and metrics for filtered bike sharing data.

    Returns:
        None: This function renders Streamlit components as side effects.
    """
    st.title("Demand Explorer")
    st.write("Analyze ride counts with filters for season, day type, and weather.")

    per_hour = st.toggle("Show per hour", value=False)
    base_df: pd.DataFrame = _get_base_dataframe(per_hour)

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

    demand, x_col = _build_demand_dataframe(filtered, per_hour)
    _render_demand_plot(demand, x_col)
    st.metric("Total rides", f"{int(filtered['cnt'].sum()):,}".replace(",", "."))
    st.dataframe(filtered, width="stretch")
