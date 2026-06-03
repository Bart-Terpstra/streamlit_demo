"""Regression page for training a simple user-configurable linear model."""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from bikesharing.data import enrich_labels, load_day_data, load_hour_data


def _load_regression_dataframe(per_hour: bool) -> pd.DataFrame:
    """Load the selected dataset for regression analysis.

    Args:
        per_hour: Whether to load the hourly dataset.

    Returns:
        pd.DataFrame: Enriched dataframe for modeling.
    """
    if per_hour:
        return enrich_labels(load_hour_data())
    return enrich_labels(load_day_data())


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


def _build_design_matrix(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Build a one-hot encoded design matrix from selected features.

    Args:
        df: Source dataframe.
        features: Selected feature column names.

    Returns:
        pd.DataFrame: Numeric feature matrix ready for regression.
    """
    x = pd.get_dummies(df[features], drop_first=False)
    return x.astype(float)


def render() -> None:
    """Render the regression page UI and model outputs."""
    st.title("Regression Model")
    st.write("Train a simple linear regression model with user-selected parameters.")

    per_hour = st.sidebar.toggle("Use hourly data", value=False)
    df = _load_regression_dataframe(per_hour)

    excluded_cols = {"dteday", "datetime", "instant", "casual", "registered"}
    numeric_cols = [
        c for c in df.select_dtypes(include=["number"]).columns if c not in excluded_cols
    ]

    if not numeric_cols:
        st.warning("No numeric target columns are available for modeling.")
        return

    default_target = "cnt" if "cnt" in numeric_cols else numeric_cols[0]
    target = st.selectbox("Target", options=numeric_cols, index=numeric_cols.index(default_target))

    feature_candidates = [c for c in df.columns if c not in {target, "dteday", "datetime"}]
    default_features = [c for c in ["temp", "atemp", "hum", "windspeed", "season_label"] if c in feature_candidates]
    selected_features = st.multiselect(
        "Features",
        options=feature_candidates,
        default=default_features,
    )

    if not selected_features:
        st.info("Select at least one feature to train the model.")
        return

    train_ratio = st.slider("Train split (%)", min_value=50, max_value=90, value=80, step=5)
    shuffle = st.checkbox("Shuffle before split", value=True)

    model_df = df[selected_features + [target]].dropna().copy()
    if model_df.shape[0] < 20:
        st.warning("Not enough rows after filtering missing values to train a stable model.")
        return

    if shuffle:
        model_df = model_df.sample(frac=1.0, random_state=42)

    x = _build_design_matrix(model_df, selected_features)
    y = model_df[target].astype(float).to_numpy()

    split_idx = int(len(model_df) * (train_ratio / 100))
    x_train = x.iloc[:split_idx]
    x_test = x.iloc[split_idx:]
    y_train = y[:split_idx]
    y_test = y[split_idx:]

    if x_test.empty:
        st.warning("Test split is empty. Lower the train split percentage.")
        return

    x_train_m = np.c_[np.ones(len(x_train)), x_train.to_numpy()]
    x_test_m = np.c_[np.ones(len(x_test)), x_test.to_numpy()]

    coefs, *_ = np.linalg.lstsq(x_train_m, y_train, rcond=None)
    y_pred_train = x_train_m @ coefs
    y_pred_test = x_test_m @ coefs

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