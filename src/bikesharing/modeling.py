"""Shared modeling helpers for regression and forecasting pages."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from bikesharing.data import SEASON_LABELS, WEEKDAY_LABELS

SAVED_REGRESSION_MODEL_KEY = "saved_regression_model"
SUPPORTED_FORECAST_FEATURES = {
    "time_idx",
    "season",
    "season_label",
    "mnth",
    "month",
    "weekday",
    "weekday_label",
    "yr",
    "temp",
    "hum",
    "windspeed",
}


@dataclass(frozen=True)
class SavedRegressionModel:
    """Serialized regression model stored in Streamlit session state."""

    target: str
    selected_features: list[str]
    design_columns: list[str]
    coefficients: list[float]
    training_rows: int
    supports_forecast: bool
    unsupported_features: list[str]


def add_daily_model_features(df: pd.DataFrame, start_idx: int = 0) -> pd.DataFrame:
    """Add deterministic date-based features used by daily models.

    Args:
        df: Daily dataframe containing a dteday column.
        start_idx: Starting integer index for the time trend feature.

    Returns:
        pd.DataFrame: Copy with derived daily modeling features.
    """
    copy = df.copy()
    copy["time_idx"] = np.arange(start_idx, start_idx + len(copy), dtype=float)
    if "dteday" in copy.columns:
        copy["month"] = copy["dteday"].dt.month
        copy["mnth"] = copy.get("mnth", copy["month"])
        copy["weekday"] = copy["dteday"].dt.dayofweek.map({6: 0, 0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6})
        copy["weekday_label"] = copy["weekday"].map(WEEKDAY_LABELS)
        copy["season"] = copy.get("season", copy["month"].map(_month_to_season))
        copy["season_label"] = copy["season"].map(SEASON_LABELS)
        min_year = copy["dteday"].dt.year.min()
        copy["yr"] = copy.get("yr", copy["dteday"].dt.year - min_year)
    return copy


def build_design_matrix(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Build a one-hot encoded design matrix from selected features.

    Args:
        df: Source dataframe.
        features: Selected feature column names.

    Returns:
        pd.DataFrame: Numeric feature matrix ready for regression.
    """
    x = pd.get_dummies(df[features], drop_first=False)
    return x.astype(float)


def align_design_matrix(df: pd.DataFrame, features: list[str], design_columns: list[str]) -> pd.DataFrame:
    """Build and align a design matrix to previously trained columns.

    Args:
        df: Source dataframe.
        features: Feature names used during training.
        design_columns: Expected encoded design column names.

    Returns:
        pd.DataFrame: Encoded matrix aligned to the training schema.
    """
    x = build_design_matrix(df, features)
    return x.reindex(columns=design_columns, fill_value=0.0)


def fit_least_squares(x: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    """Fit an ordinary least-squares model with intercept.

    Args:
        x: Numeric design matrix.
        y: Numeric target array.

    Returns:
        np.ndarray: Coefficients including the intercept as the first value.
    """
    x_matrix = np.c_[np.ones(len(x)), x.to_numpy()]
    coefs, *_ = np.linalg.lstsq(x_matrix, y, rcond=None)
    return coefs


def predict_least_squares(x: pd.DataFrame, coefficients: np.ndarray) -> np.ndarray:
    """Generate predictions from an OLS model with intercept.

    Args:
        x: Numeric design matrix.
        coefficients: Model coefficients including intercept.

    Returns:
        np.ndarray: Predicted values.
    """
    x_matrix = np.c_[np.ones(len(x)), x.to_numpy()]
    return x_matrix @ coefficients


def build_saved_model(
    target: str,
    selected_features: list[str],
    design_columns: list[str],
    coefficients: np.ndarray,
    training_rows: int,
) -> SavedRegressionModel:
    """Create the saved regression model payload.

    Args:
        target: Trained target column.
        selected_features: Original selected feature names.
        design_columns: Encoded design matrix columns.
        coefficients: Learned coefficients including intercept.
        training_rows: Number of rows used for model fitting.

    Returns:
        SavedRegressionModel: Serializable model metadata for session state.
    """
    unsupported_features = sorted(set(selected_features) - SUPPORTED_FORECAST_FEATURES)
    return SavedRegressionModel(
        target=target,
        selected_features=selected_features,
        design_columns=design_columns,
        coefficients=coefficients.tolist(),
        training_rows=training_rows,
        supports_forecast=not unsupported_features,
        unsupported_features=unsupported_features,
    )


def _month_to_season(month: int) -> int:
    """Map month number to the bike-sharing season code."""
    if month in {12, 1, 2}:
        return 4
    if month in {3, 4, 5}:
        return 1
    if month in {6, 7, 8}:
        return 2
    return 3
