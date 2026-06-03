"""Sidebar filter widgets and typed filter state for the demand explorer."""

from dataclasses import dataclass
from datetime import date
from typing import Tuple
from typing import Union

import pandas as pd
import streamlit as st

from bikesharing.data import DayType, date_bounds, season_options, weather_options

DateSelection = Union[date, Tuple[date, date]]


@dataclass(frozen=True)
class FilterState:
    """Normalized filter values selected by the user in the sidebar.

    Attributes:
        seasons: Selected season labels.
        day_type: Selected day type filter.
        weather: Selected weather labels.
        hour_range: Inclusive lower and upper hour bounds.
        start_date: Inclusive lower bound for date filtering.
        end_date: Inclusive upper bound for date filtering.
    """

    seasons: list[str]
    day_type: DayType
    weather: list[str]
    hour_range: tuple[int, int] | None
    start_date: date
    end_date: date


def _normalize_date_selection(date_selection: DateSelection) -> tuple[date, date]:
    """Convert Streamlit date_input output into a consistent start/end tuple.

    Args:
        date_selection: Single date or start/end date tuple from Streamlit.

    Returns:
        tuple[date, date]: Normalized inclusive start and end dates.
    """
    if isinstance(date_selection, tuple) and len(date_selection) == 2:
        return date_selection
    return date_selection, date_selection


def render_filter_controls(df: pd.DataFrame, per_hour: bool) -> FilterState:
    """Render sidebar filter controls and return selected values.

    Args:
        df: Dataframe used to derive the available date range.
        per_hour: Whether hourly controls should be shown.

    Returns:
        FilterState: Normalized filter selections from the sidebar.
    """
    st.sidebar.subheader("Filters")
    selected_seasons = st.sidebar.multiselect(
        "Season",
        options=season_options(),
        default=season_options(),
    )
    selected_day_type = st.sidebar.selectbox(
        "Workday / weekend",
        options=["All", "Workday", "Weekend"],
        index=0,
        key="day_type_filter",
    )
    selected_weather = st.sidebar.multiselect(
        "Weather",
        options=weather_options(),
        default=weather_options(),
    )

    hour_range = None
    if per_hour:
        hour_range = st.sidebar.slider(
            "Hours of day",
            min_value=0,
            max_value=24,
            value=(6, 22),
            step=1,
        )

    min_date, max_date = date_bounds(df)
    date_selection = st.sidebar.date_input(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    start_date, end_date = _normalize_date_selection(date_selection)

    return FilterState(
        seasons=selected_seasons,
        day_type=selected_day_type,
        weather=selected_weather,
        hour_range=hour_range,
        start_date=start_date,
        end_date=end_date,
    )
