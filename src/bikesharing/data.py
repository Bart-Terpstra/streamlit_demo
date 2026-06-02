"""Data access and pure filtering helpers for the Bike Sharing app."""

from datetime import date
from pathlib import Path
from typing import Literal
from typing import Sequence

import pandas as pd
import streamlit as st


DATA_DIR: Path = Path(__file__).resolve().parents[2] / "data" / "bikesharing"
DAY_FILE: Path = DATA_DIR / "day.csv"
HOUR_FILE: Path = DATA_DIR / "hour.csv"

SEASON_LABELS: dict[int, str] = {
    1: "Spring",
    2: "Summer",
    3: "Autumn",
    4: "Winter",
}

WEATHER_LABELS: dict[int, str] = {
    1: "Clear / partly cloudy",
    2: "Mist / cloudy",
    3: "Light rain or snow",
    4: "Heavy rain or snow",
}

DAY_TYPE_LABELS: dict[int, str] = {
    1: "Workday",
    0: "Weekend",
}

WEEKDAY_LABELS: dict[int, str] = {
    0: "Sunday",
    1: "Monday",
    2: "Tuesday",
    3: "Wednesday",
    4: "Thursday",
    5: "Friday",
    6: "Saturday",
}

DayType = Literal["All", "Workday", "Weekend"]


@st.cache_data
def load_day_data() -> pd.DataFrame:
    """Load bike sharing records aggregated per day.

    Returns:
        pd.DataFrame: Daily bike sharing dataset with parsed dteday values.
    """
    return pd.read_csv(DAY_FILE, parse_dates=["dteday"])


@st.cache_data
def load_hour_data() -> pd.DataFrame:
    """Load bike sharing records per hour and add a combined datetime column.

    Returns:
        pd.DataFrame: Hourly bike sharing dataset with an added datetime column.
    """
    df = pd.read_csv(HOUR_FILE, parse_dates=["dteday"])
    df["datetime"] = df["dteday"] + pd.to_timedelta(df["hr"], unit="h")
    return df


def enrich_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add human-readable labels used by the UI filters.

    Args:
        df: Raw bike sharing dataframe containing numeric category columns.

    Returns:
        pd.DataFrame: Copy of the dataframe with season/weather/day type labels.
    """
    copy = df.copy()
    copy["season_label"] = copy["season"].map(SEASON_LABELS)
    copy["weather_label"] = copy["weathersit"].map(WEATHER_LABELS)
    copy["day_type"] = copy["workingday"].map(DAY_TYPE_LABELS)
    if "weekday" in copy.columns:
        copy["weekday_label"] = copy["weekday"].map(WEEKDAY_LABELS)
    return copy


def season_options() -> list[str]:
    """Return season labels in the canonical order."""
    return [SEASON_LABELS[k] for k in sorted(SEASON_LABELS)]


def weather_options() -> list[str]:
    """Return weather labels in the canonical order."""
    return [WEATHER_LABELS[k] for k in sorted(WEATHER_LABELS)]


def date_bounds(df: pd.DataFrame) -> tuple[date, date]:
    """Get min/max dates present in a dataframe with a dteday column.

    Args:
        df: Dataframe containing a dteday datetime column.

    Returns:
        tuple[date, date]: Earliest and latest date available in the dataframe.
    """
    return df["dteday"].min().date(), df["dteday"].max().date()


def apply_filters(
    df: pd.DataFrame,
    seasons: Sequence[str],
    day_type: DayType,
    weather: Sequence[str],
    hour_range: tuple[int, int] | None,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """Filter rows by season, day type, weather, and inclusive date range.

    Args:
        df: Dataframe enriched with season_label, weather_label, and day_type columns.
        seasons: Selected season labels to keep.
        day_type: Selected day type (All, Workday, or Weekend).
        weather: Selected weather labels to keep.
        hour_range: Inclusive lower and upper hour bounds, if hourly data is present.
        start_date: Inclusive lower bound of the date filter.
        end_date: Inclusive upper bound of the date filter.

    Returns:
        pd.DataFrame: Filtered subset matching all selected criteria.
    """
    filtered = df[
        df["season_label"].isin(seasons)
        & df["weather_label"].isin(weather)
    ]

    if day_type != "All":
        filtered = filtered[filtered["day_type"] == day_type]

    if hour_range is not None and "hr" in filtered.columns:
        start_hour, end_hour = hour_range
        filtered = filtered[(filtered["hr"] >= start_hour) & (filtered["hr"] <= end_hour)]

    return filtered[
        (filtered["dteday"].dt.date >= start_date)
        & (filtered["dteday"].dt.date <= end_date)
    ]
