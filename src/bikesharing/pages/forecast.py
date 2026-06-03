"""Forecast page for predicting the next seven days with user overrides."""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from bikesharing.data import enrich_labels, load_day_data
from bikesharing.modeling import (
    SAVED_REGRESSION_MODEL_KEY,
    SavedRegressionModel,
    add_daily_model_features,
    align_design_matrix,
    predict_least_squares,
)


FORECAST_HORIZON = 7
WEATHER_INPUT_COLUMNS = ["temp", "hum", "windspeed"]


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
    return add_daily_model_features(df)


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
    return add_daily_model_features(future_df, start_idx=start_idx)


def _predict_future_with_saved_model(
    saved_model: SavedRegressionModel,
    future_df: pd.DataFrame,
) -> np.ndarray:
    """Generate future predictions using a saved regression model.

    Args:
        saved_model: Saved regression model from session state.
        future_df: Future daily dataframe with derived date features.

    Returns:
        np.ndarray: Predicted values for the forecast horizon.
    """
    x_future = align_design_matrix(
        future_df,
        features=saved_model.selected_features,
        design_columns=saved_model.design_columns,
    )
    coefficients = np.asarray(saved_model.coefficients, dtype=float)
    return predict_least_squares(x_future, coefficients)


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


def _default_future_weather_inputs(history_df: pd.DataFrame) -> dict[str, float]:
    """Compute default future assumptions for weather-related inputs.

    Args:
        history_df: Historical daily dataframe.

    Returns:
        dict[str, float]: Default values for temp, hum, and windspeed.
    """
    lookback = history_df.tail(min(30, len(history_df)))
    defaults: dict[str, float] = {}
    for column in WEATHER_INPUT_COLUMNS:
        defaults[column] = float(lookback[column].mean()) if column in lookback.columns else 0.0
    return defaults


def _render_future_inputs_editor(future_df: pd.DataFrame, history_df: pd.DataFrame) -> pd.DataFrame:
    """Render editable weather assumptions for the next 7 days.

    Args:
        future_df: Future daily dataframe.
        history_df: Historical daily dataframe for computing defaults.

    Returns:
        pd.DataFrame: Future dataframe with user-edited temp/hum/windspeed values.
    """
    defaults = _default_future_weather_inputs(history_df)
    editor_df = future_df[["dteday", "weekday_label"]].rename(
        columns={"dteday": "date", "weekday_label": "weekday"}
    ).copy()
    for column in WEATHER_INPUT_COLUMNS:
        editor_df[column] = defaults[column]

    edited = st.data_editor(
        editor_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "date": st.column_config.DateColumn("Date", disabled=True),
            "weekday": st.column_config.TextColumn("Weekday", disabled=True),
            "temp": st.column_config.NumberColumn("Temp", format="%.3f"),
            "hum": st.column_config.NumberColumn("Hum", format="%.3f"),
            "windspeed": st.column_config.NumberColumn("Windspeed", format="%.3f"),
        },
        key="future_feature_inputs",
    )

    merged = future_df.copy()
    for column in WEATHER_INPUT_COLUMNS:
        merged[column] = edited[column].astype(float).to_numpy()
    return merged


def render() -> None:
    """Render the seven-day forecast page with editable overrides."""
    st.title("7-Day Forecast")

    df = _load_forecast_dataframe()
    target = "cnt"
    saved_model = st.session_state.get(SAVED_REGRESSION_MODEL_KEY)

    if not isinstance(saved_model, SavedRegressionModel):
        st.info("No saved regression model found yet. Train and save one on the Regression Model page to reuse it here.")
        return

    if not saved_model.supports_forecast:
        unsupported = ", ".join(saved_model.unsupported_features)
        st.warning(
            f"Saved model cannot be used for forecasting because it includes unsupported features: {unsupported}. "
            "Save a compatible model on the Regression Model page."
        )
        return

    if saved_model.target != target:
        st.warning(
            f"Saved model target is '{saved_model.target}', but this page is fixed to '{target}'. "
            "Save a compatible model first."
        )
        return

    st.info(
        f"Using saved model trained on {saved_model.training_rows} rows "
        f"with features: {', '.join(saved_model.selected_features)}"
    )

    history_df = _build_training_frame(df)
    next_time_idx = int(history_df["time_idx"].max()) + 1
    future_df = _build_future_frame(df["dteday"].max(), next_time_idx)

    # --- Actuals: last 7 days ---
    st.subheader("Last 7 days (actuals)")
    actuals = (
        df[["dteday", "weekday_label", "temp", "hum", "windspeed", target]]
        .tail(FORECAST_HORIZON)
        .rename(columns={"dteday": "date", "weekday_label": "weekday", target: "cnt"})
    )
    st.dataframe(
        actuals,
        use_container_width=True,
        hide_index=True,
        column_config={
            "date": st.column_config.DateColumn("Date"),
            "weekday": st.column_config.TextColumn("Weekday"),
            "temp": st.column_config.NumberColumn("Temp", format="%.3f"),
            "hum": st.column_config.NumberColumn("Hum", format="%.3f"),
            "windspeed": st.column_config.NumberColumn("Windspeed", format="%.3f"),
            "cnt": st.column_config.NumberColumn("Cnt", format="%.0f"),
        },
    )

    # --- Feature assumptions: next 7 days ---
    st.subheader("Feature assumptions (next 7 days)")
    st.caption("Set the expected temp, hum, and windspeed for each forecast day. Defaults are the 30-day average.")
    future_df = _render_future_inputs_editor(future_df, history_df)

    # --- Predictions + overrides ---
    predictions = _predict_future_with_saved_model(saved_model, future_df)
    forecast_df = _build_forecast_output(future_df, predictions, target)

    st.subheader("Forecast (next 7 days)")
    st.caption("Override individual predictions in the Override column. Final forecast uses the override when filled in.")
    edited_forecast = st.data_editor(
        forecast_df[["date", "weekday", "model_prediction", "override"]],
        use_container_width=True,
        hide_index=True,
        column_config={
            "date": st.column_config.DateColumn("Date", disabled=True),
            "weekday": st.column_config.TextColumn("Weekday", disabled=True),
            "model_prediction": st.column_config.NumberColumn("Model prediction", format="%.1f", disabled=True),
            "override": st.column_config.NumberColumn("Override", format="%.1f"),
        },
        key="forecast_overrides",
    )
    edited_forecast["final_forecast"] = edited_forecast["override"].fillna(edited_forecast["model_prediction"])

    # --- Plot ---
    st.subheader("Forecast chart")
    history_plot = (
        df[["dteday", target]]
        .rename(columns={"dteday": "date", target: "value"})
        .assign(series="Actuals")
    )
    forecast_plot = (
        edited_forecast[["date", "final_forecast"]]
        .rename(columns={"final_forecast": "value"})
        .assign(series="Forecast")
    )
    combined = pd.concat([history_plot, forecast_plot], ignore_index=True)
    fig = px.line(
        combined,
        x="date",
        y="value",
        color="series",
        markers=True,
        labels={"value": target, "date": "Date"},
        title=f"{target} — actuals and 7-day forecast",
    )
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

