"""Forecast page for predicting the next seven days with user overrides."""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from bikesharing.data import enrich_labels, load_day_data


FORECAST_HORIZON = 7
WEEKDAY_ORDER = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]


def _load_forecast_dataframe() -> pd.DataFrame:
    """Load the daily bike sharing dataset for forecasting.

    Returns:
        pd.DataFrame: Enriched daily dataframe sorted by date.
    """
    df = enrich_labels(load_day_data()).sort_values("dteday").reset_index(drop=True)
    return df


def _build_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Add regression-friendly time features to the daily dataframe.

    Args:
        df: Daily bike sharing dataframe.

    Returns:
        pd.DataFrame: Dataframe with numeric time index and weekday labels.
    """
    training_df = df.copy()
    training_df["time_idx"] = np.arange(len(training_df), dtype=float)
    return training_df


def _build_design_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Create a simple design matrix using time trend and weekday dummies.

    Args:
        df: Daily dataframe with time and weekday features.

    Returns:
        pd.DataFrame: Numeric feature matrix.
    """
    weekday_cat = pd.Categorical(df["weekday_label"], categories=WEEKDAY_ORDER, ordered=True)
    feature_df = pd.DataFrame({"time_idx": df["time_idx"]}, index=df.index)
    weekday_dummies = pd.get_dummies(weekday_cat, prefix="weekday", drop_first=True)
    return pd.concat([feature_df, weekday_dummies], axis=1).astype(float)


def _fit_forecast_model(history_df: pd.DataFrame, target: str) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    """Fit a least-squares regression model on historical daily data.

    Args:
        history_df: Historical daily dataframe.
        target: Target column to forecast.

    Returns:
        tuple[np.ndarray, pd.DataFrame, np.ndarray]: Model coefficients, design matrix, and target values.
    """
    x = _build_design_matrix(history_df)
    y = history_df[target].astype(float).to_numpy()
    x_matrix = np.c_[np.ones(len(x)), x.to_numpy()]
    coefs, *_ = np.linalg.lstsq(x_matrix, y, rcond=None)
    return coefs, x, y


def _build_future_frame(last_date: pd.Timestamp, start_idx: int) -> pd.DataFrame:
    """Build the next seven daily timestamps and time features.

    Args:
        last_date: Last observed date in the dataset.
        start_idx: Next time index after history.

    Returns:
        pd.DataFrame: Future dates with weekday labels and time index.
    """
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=FORECAST_HORIZON, freq="D")
    future_df = pd.DataFrame({"dteday": future_dates})
    future_df["weekday_label"] = future_df["dteday"].dt.dayofweek.map(
        {
            6: "Sunday",
            0: "Monday",
            1: "Tuesday",
            2: "Wednesday",
            3: "Thursday",
            4: "Friday",
            5: "Saturday",
        }
    )
    future_df["time_idx"] = np.arange(start_idx, start_idx + FORECAST_HORIZON, dtype=float)
    return future_df


def _predict_future(coefs: np.ndarray, future_df: pd.DataFrame) -> np.ndarray:
    """Generate model predictions for the future horizon.

    Args:
        coefs: Fitted model coefficients.
        future_df: Future dataframe with model features.

    Returns:
        np.ndarray: Predicted target values for the forecast horizon.
    """
    x_future = _build_design_matrix(future_df)
    x_future_matrix = np.c_[np.ones(len(x_future)), x_future.to_numpy()]
    return x_future_matrix @ coefs


def _build_forecast_output(future_df: pd.DataFrame, predictions: np.ndarray, target: str) -> pd.DataFrame:
    """Prepare the editable forecast output dataframe.

    Args:
        future_df: Future dates and features.
        predictions: Raw model predictions.
        target: Selected target column.

    Returns:
        pd.DataFrame: Forecast dataframe with editable override column.
    """
    output = future_df[["dteday", "weekday_label"]].copy()
    output["model_prediction"] = predictions
    output["override"] = np.nan
    output["final_forecast"] = output["model_prediction"]
    output = output.rename(columns={"dteday": "date", "weekday_label": "weekday"})
    output["target"] = target
    return output


def render() -> None:
    """Render the seven-day forecast page with editable overrides."""
    st.title("7-Day Forecast")
    st.write("Forecast the next seven days at the end of the time series and optionally override the predicted values.")

    df = _load_forecast_dataframe()
    numeric_targets = [
        col for col in df.select_dtypes(include=["number"]).columns if col not in {"instant", "casual", "registered"}
    ]
    default_target = "cnt" if "cnt" in numeric_targets else numeric_targets[0]
    target = st.selectbox("Target to forecast", options=numeric_targets, index=numeric_targets.index(default_target))
    history_days = st.slider("History window (days)", min_value=60, max_value=len(df), value=min(180, len(df)), step=10)

    history_df = _build_training_frame(df.tail(history_days).reset_index(drop=True))
    coefs, _, y = _fit_forecast_model(history_df, target)
    future_df = _build_future_frame(history_df["dteday"].max(), len(history_df))
    predictions = _predict_future(coefs, future_df)
    forecast_df = _build_forecast_output(future_df, predictions, target)

    editable_forecast = st.data_editor(
        forecast_df[["date", "weekday", "model_prediction", "override"]],
        width="stretch",
        hide_index=True,
        column_config={
            "date": st.column_config.DateColumn("Date", disabled=True),
            "weekday": st.column_config.TextColumn("Weekday", disabled=True),
            "model_prediction": st.column_config.NumberColumn("Model prediction", format="%.1f", disabled=True),
            "override": st.column_config.NumberColumn("Override", format="%.1f"),
        },
    )
    editable_forecast["final_forecast"] = editable_forecast["override"].fillna(editable_forecast["model_prediction"])

    st.subheader("Forecast summary")
    summary_cols = st.columns(3)
    summary_cols[0].metric("7-day total", f"{editable_forecast['final_forecast'].sum():.0f}")
    summary_cols[1].metric("Daily average", f"{editable_forecast['final_forecast'].mean():.1f}")
    summary_cols[2].metric("Peak day", editable_forecast.loc[editable_forecast['final_forecast'].idxmax(), 'weekday'])

    history_plot = history_df[["dteday", target]].rename(columns={"dteday": "date", target: "value"}).copy()
    history_plot["series"] = "History"
    forecast_plot = editable_forecast[["date", "final_forecast"]].rename(columns={"final_forecast": "value"}).copy()
    forecast_plot["series"] = "Forecast"
    combined_plot = pd.concat([history_plot, forecast_plot], ignore_index=True)

    fig = px.line(
        combined_plot,
        x="date",
        y="value",
        color="series",
        markers=True,
        labels={"value": target, "date": "Date"},
        title=f"Historical and next 7-day forecast for {target}",
    )
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Editable forecast table")
    st.dataframe(editable_forecast, width="stretch", hide_index=True)
