"""Demand explorer page with filtering and demand visualization."""

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import streamlit as st

from bikesharing.data import (
    apply_filters,
    enrich_labels,
    load_day_data,
    load_hour_data,
)
from bikesharing.ui_filters import FilterState, render_filter_controls


def _get_base_dataframe(per_hour: bool) -> pd.DataFrame:
    """Load and enrich the day or hour dataframe used throughout the page.

    Returns:
        pd.DataFrame: Enriched dataframe for filtering and aggregation.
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


def _render_temperature_scatter(hourly_filtered: pd.DataFrame) -> None:
    """Render a scatterplot for temperature versus ride count.

    Args:
        hourly_filtered: Filtered hourly dataframe.

    Returns:
        None: This function renders Streamlit components as side effects.
    """
    scatter_df = hourly_filtered.copy()
    scatter_df["temperature_c"] = scatter_df["temp"] * 41.0
    fig = px.scatter(
        scatter_df,
        x="temperature_c",
        y="cnt",
        opacity=0.35,
        labels={"temperature_c": "Temperature (°C)", "cnt": "Rides"},
        title="Temperature vs rides",
    )
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")


def _render_weather_category_plot(hourly_filtered: pd.DataFrame) -> None:
    """Render ride distributions by weather category.

    Args:
        hourly_filtered: Filtered hourly dataframe.

    Returns:
        None: This function renders Streamlit components as side effects.
    """
    fig = px.box(
        hourly_filtered,
        x="weather_label",
        y="cnt",
        points="outliers",
        labels={"weather_label": "Weather category", "cnt": "Rides"},
        title="Rides by weather category",
    )
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")


def _render_weekday_hour_heatmap(hourly_filtered: pd.DataFrame) -> None:
    """Render a heatmap of ride counts by weekday and hour.

    Args:
        hourly_filtered: Filtered hourly dataframe.

    Returns:
        None: This function renders Streamlit components as side effects.
    """
    weekdays = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
    heatmap_data = (
        hourly_filtered.groupby(["weekday_label", "hr"], as_index=False)["cnt"]
        .sum()
        .pivot(index="weekday_label", columns="hr", values="cnt")
        .reindex(weekdays)
        .fillna(0)
    )
    fig = go.Figure(
        data=go.Heatmap(
            z=heatmap_data.values,
            x=heatmap_data.columns,
            y=heatmap_data.index,
            colorscale="Viridis",
            colorbar=dict(title="Rides"),
        )
    )
    fig.update_layout(
        title="Rides by hour of day and weekday",
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis_title="Hour of day",
        yaxis_title="Weekday",
    )
    st.plotly_chart(fig, width="stretch")


def render() -> None:
    """Render demand charts and metrics for filtered bike sharing data.

    Returns:
        None: This function renders Streamlit components as side effects.
    """
    st.title("Demand Explorer")
    st.write("Analyze ride counts with filters for season, day type, and weather.")

    per_hour = st.sidebar.toggle("Show per hour", value=False)
    base_df: pd.DataFrame = _get_base_dataframe(per_hour)

    filters: FilterState = render_filter_controls(base_df, per_hour)

    filtered = apply_filters(
        base_df,
        seasons=filters.seasons,
        day_type=filters.day_type,
        weather=filters.weather,
        hour_range=filters.hour_range,
        start_date=filters.start_date,
        end_date=filters.end_date,
    )

    if filtered.empty:
        st.warning("No data available for the selected filters.")
        return

    demand, x_col = _build_demand_dataframe(filtered, per_hour)
    _render_demand_plot(demand, x_col)
    st.metric("Total rides", f"{int(filtered['cnt'].sum()):,}".replace(",", "."))

    _render_temperature_scatter(filtered)
    _render_weather_category_plot(filtered)

    if per_hour:
        st.subheader("Additional analysis")
        _render_weekday_hour_heatmap(filtered)
