"""Regression page for training a simple user-configurable linear model."""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from bikesharing.data import enrich_labels, load_day_data
from bikesharing.modeling import (
    SAVED_REGRESSION_MODEL_KEY,
    add_daily_model_features,
    build_design_matrix,
    build_saved_model,
    fit_least_squares,
    predict_least_squares,
)


def _load_regression_dataframe() -> pd.DataFrame:
    """Load the daily dataset for regression analysis.

    Returns:
        pd.DataFrame: Enriched daily dataframe for modeling.
    """
    df = enrich_labels(load_day_data()).sort_values("dteday").reset_index(drop=True)
    return add_daily_model_features(df)


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute the coefficient of determination.

    Args:
        y_true: True target values.
        y_pred: Predicted target values.

    Returns:
        float: R-squared score.
    """
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot == 0:
        return 0.0
    return 1 - (ss_res / ss_tot)


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute mean absolute error.

    Args:
        y_true: True target values.
        y_pred: Predicted target values.

    Returns:
        float: Mean absolute error.
    """
    return float(np.mean(np.abs(y_true - y_pred)))


def render() -> None:
    """Render the regression page UI and model outputs."""
    st.title("Regression Model")
    st.write("Train a simple daily linear regression model with user-selected parameters.")

    df = _load_regression_dataframe()

    excluded_cols = {"dteday", "datetime", "instant", "casual", "registered"}
    numeric_cols = [
        c for c in df.select_dtypes(include=["number"]).columns if c not in excluded_cols
    ]

    if not numeric_cols:
        st.warning("No numeric target columns are available for modeling.")
        return

    target = "cnt"

    feature_candidates = [c for c in df.columns if c not in {target, "dteday", "datetime"}]
    default_features = [
        c for c in ["time_idx", "season_label", "weekday_label", "temp", "hum", "windspeed"] if c in feature_candidates
    ]
    selected_features = st.multiselect(
        "Features",
        options=feature_candidates,
        default=default_features,
    )

    if not selected_features:
        st.info("Select at least one feature to train the model.")
        return

    train_ratio = st.slider("Train split (%)", min_value=50, max_value=90, value=80, step=5)

    model_df = df[selected_features + [target]].dropna().copy()
    if model_df.shape[0] < 20:
        st.warning("Not enough rows after filtering missing values to train a stable model.")
        return

    model_df = model_df.sample(frac=1.0, random_state=42)

    x = build_design_matrix(model_df, selected_features)
    y = model_df[target].astype(float).to_numpy()

    split_idx = int(len(model_df) * (train_ratio / 100))
    x_train = x.iloc[:split_idx]
    x_test = x.iloc[split_idx:]
    y_train = y[:split_idx]
    y_test = y[split_idx:]

    if x_test.empty:
        st.warning("Test split is empty. Lower the train split percentage.")
        return

    coefs = fit_least_squares(x_train, y_train)
    y_pred_train = predict_least_squares(x_train, coefs)
    y_pred_test = predict_least_squares(x_test, coefs)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Train R²", f"{_r2_score(y_train, y_pred_train):.3f}")
    col2.metric("Test R²", f"{_r2_score(y_test, y_pred_test):.3f}")
    col3.metric("Train MAE", f"{_mae(y_train, y_pred_train):.2f}")
    col4.metric("Test MAE", f"{_mae(y_test, y_pred_test):.2f}")

    pred_df = pd.DataFrame({"actual": y_test, "predicted": y_pred_test})
    fig = px.scatter(
        pred_df,
        x="actual",
        y="predicted",
        title="Actual vs predicted",
        labels={"actual": f"Actual {target}", "predicted": f"Predicted {target}"},
        opacity=0.55,
    )
    diag_min = float(min(pred_df["actual"].min(), pred_df["predicted"].min()))
    diag_max = float(max(pred_df["actual"].max(), pred_df["predicted"].max()))
    fig.add_shape(
        type="line",
        x0=diag_min,
        y0=diag_min,
        x1=diag_max,
        y1=diag_max,
        line=dict(color="firebrick", dash="dash"),
    )
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")

    coef_index = ["intercept", *x_train.columns.tolist()]
    coef_df = pd.DataFrame({"feature": coef_index, "coefficient": coefs})
    coef_df = coef_df.sort_values("coefficient", key=lambda s: np.abs(s), ascending=False)
    st.subheader("Model coefficients")
    st.dataframe(coef_df, width="stretch")

    full_fit_coefs = fit_least_squares(x, y)
    saved_model = build_saved_model(
        target=target,
        selected_features=selected_features,
        design_columns=x.columns.tolist(),
        coefficients=full_fit_coefs,
        training_rows=len(model_df),
    )
    if st.button("Save model", type="primary"):
        st.session_state[SAVED_REGRESSION_MODEL_KEY] = saved_model
        if saved_model.supports_forecast:
            st.success("Model saved. It is available on the forecast page.")
        else:
            unsupported = ", ".join(saved_model.unsupported_features)
            st.warning(
                f"Model saved, but it cannot be used on the forecast page because these features are not available in the future: {unsupported}."
            )