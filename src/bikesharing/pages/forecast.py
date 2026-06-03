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
    """Render editable assumptions for future weather inputs.

    Args:
        future_df: Future daily dataframe.
        history_df: Historical daily dataframe for defaults.

    Returns:
        pd.DataFrame: Future dataframe with user-edited assumptions.
    """
    defaults = _default_future_weather_inputs(history_df)
    forecast_rows = future_df[["dteday", "weekday_label"]].rename(
        columns={"dteday": "date", "weekday_label": "weekday"}
    )
    forecast_rows["scenario"] = "Forecast input"
    forecast_rows["reference_date"] = pd.NaT
    for column in WEATHER_INPUT_COLUMNS:
        forecast_rows[column] = defaults[column]

    previous_week_rows = future_df[["dteday", "weekday_label"]].rename(
        columns={"dteday": "date", "weekday_label": "weekday"}
    )
    previous_week_rows["scenario"] = "Previous week"
    previous_week_rows["reference_date"] = previous_week_rows["date"] - pd.Timedelta(days=7)

    history_lookup = history_df.set_index("dteday")
    for column in WEATHER_INPUT_COLUMNS:
        previous_week_rows[column] = previous_week_rows["reference_date"].map(history_lookup[column])

    editable = pd.concat([forecast_rows, previous_week_rows], ignore_index=True)
    editable["scenario_order"] = editable["scenario"].map({"Forecast input": 0, "Previous week": 1})
    editable = editable.sort_values(["date", "scenario_order"]).drop(columns=["scenario_order"])

    edited = st.data_editor(
        editable,
        width="stretch",
        hide_index=True,
        column_config={
            "date": st.column_config.DateColumn("Date", disabled=True),
            "weekday": st.column_config.TextColumn("Weekday", disabled=True),
            "scenario": st.column_config.TextColumn("Scenario", disabled=True),
            "reference_date": st.column_config.DateColumn("Reference date", disabled=True),
            "temp": st.column_config.NumberColumn("Temp", format="%.3f"),
            "hum": st.column_config.NumberColumn("Hum", format="%.3f"),
            "windspeed": st.column_config.NumberColumn("Windspeed", format="%.3f"),
        },
        key="future_feature_inputs",
    )
    st.caption("Only rows with Scenario = Forecast input are used to build the forecast features.")

    edited_forecast_rows = edited[edited["scenario"] == "Forecast input"].copy()

    merged = future_df.copy()
    for column in WEATHER_INPUT_COLUMNS:
        merged[column] = (
            edited_forecast_rows.set_index("date")[column].reindex(merged["dteday"]).astype(float).to_numpy()
        )
    return merged


def render() -> None:
    """Render the seven-day forecast page with editable overrides."""
    st.title("7-Day Forecast")
    st.write("Forecast the next seven days at the end of the time series and optionally override the predicted values.")

    df = _load_forecast_dataframe()
    target = "cnt"
    saved_model = st.session_state.get(SAVED_REGRESSION_MODEL_KEY)
    if not isinstance(saved_model, SavedRegressionModel):
        st.info("No saved regression model found yet. Train and save one on the Regression Model page to reuse it here.")
        return

    if not saved_model.supports_forecast:
        unsupported = ", ".join(saved_model.unsupported_features)
        st.warning(
            "Saved model cannot be used for forecasting because it includes unsupported features: "
            f"{unsupported}. Save a compatible model on the Regression Model page."
        )
        return

    if saved_model.target != "cnt":
        st.warning(
            f"Saved model target is '{saved_model.target}', but this page is fixed to 'cnt'. Save a compatible model first."
        )
        return

    st.info(
        f"Using saved regression model for target '{saved_model.target}' with features: {', '.join(saved_model.selected_features)}"
    )

    history_days = st.slider("History window (days)", min_value=60, max_value=len(df), value=min(180, len(df)), step=10)

    history_df = _build_training_frame(df.tail(history_days).reset_index(drop=True))
    next_time_idx = int(history_df["time_idx"].max()) + 1
    future_df = _build_future_frame(df["dteday"].max(), next_time_idx)

    st.subheader("Future feature assumptions")
    st.caption("Edit temp, hum, and windspeed for the next 7 days. These are used when the selected model contains those features.")
    future_df = _render_future_inputs_editor(future_df, history_df)

    predictions = _predict_future_with_saved_model(saved_model, future_df)
    forecast_df = _build_forecast_output(future_df, predictions, target)

    previous_week_actuals = forecast_df[["date", "weekday"]].copy()
    previous_week_actuals["scenario"] = "Actuals (prev week)"
    previous_week_actuals["reference_date"] = previous_week_actuals["date"] - pd.Timedelta(days=7)
    history_actual_lookup = df.set_index("dteday")[target]
    previous_week_actuals["model_prediction"] = previous_week_actuals["reference_date"].map(history_actual_lookup)
    previous_week_actuals["override"] = np.nan

    forecast_rows = forecast_df[["date", "weekday", "model_prediction", "override"]].copy()
    forecast_rows["scenario"] = "Forecast"
    forecast_rows["reference_date"] = pd.NaT

    prediction_table = pd.concat([forecast_rows, previous_week_actuals], ignore_index=True)
    prediction_table["scenario_order"] = prediction_table["scenario"].map({"Forecast": 0, "Actuals (prev week)": 1})
    prediction_table = prediction_table.sort_values(["date", "scenario_order"]).drop(columns=["scenario_order"])

    editable_prediction_table = st.data_editor(
        prediction_table[["date", "weekday", "scenario", "reference_date", "model_prediction", "override"]],
        width="stretch",
        hide_index=True,
        column_config={
            "date": st.column_config.DateColumn("Date", disabled=True),
            "weekday": st.column_config.TextColumn("Weekday", disabled=True),
            "scenario": st.column_config.TextColumn("Scenario", disabled=True),
            "reference_date": st.column_config.DateColumn("Reference date", disabled=True),
            "model_prediction": st.column_config.NumberColumn("Model prediction", format="%.1f", disabled=True),
            "override": st.column_config.NumberColumn("Override", format="%.1f"),
        },
    )
    st.caption("Only rows with Scenario = Forecast are used for final forecast values and summary metrics.")

    editable_forecast = editable_prediction_table[editable_prediction_table["scenario"] == "Forecast"].copy()
    editable_forecast["final_forecast"] = editable_forecast["override"].fillna(editable_forecast["model_prediction"])
    editable_forecast = editable_forecast[["date", "weekday", "model_prediction", "override", "final_forecast"]]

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
    st.dataframe(editable_prediction_table, width="stretch", hide_index=True)
