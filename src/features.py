"""Deterministic feature construction and preprocessing pipelines.

All functions here depend only on Date and Hour (never on the target or on
Functioning Day), so features can be computed identically for training,
validation, and test rows without any risk of leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERICAL_WEATHER_FEATURES = [
    "Temperature(°C)",
    "Humidity(%)",
    "Wind speed (m/s)",
    "Visibility (10m)",
    "Dew point temperature(°C)",
    "Solar Radiation (MJ/m2)",
    "Rainfall(mm)",
    "Snowfall (cm)",
]

DERIVED_NUMERICAL_FEATURES = [
    "hour_sin",
    "hour_cos",
    "day_of_year_sin",
    "day_of_year_cos",
    "is_weekend",
]

CATEGORICAL_FEATURES = ["Seasons", "Holiday"]

MODEL_FEATURES = NUMERICAL_WEATHER_FEATURES + DERIVED_NUMERICAL_FEATURES + CATEGORICAL_FEATURES

# Functioning Day is used only for the deterministic zero-demand rule.
# Date, timestamp, and the target must never reach the model.
EXCLUDED_COLUMNS = ["Date", "timestamp", "Rented Bike Count", "Functioning Day"]

HOURS_IN_DAY = 24
DAYS_IN_YEAR = 365


def add_engineered_features(input_df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``input_df`` with cyclical and calendar features added.

    Only the Date and Hour columns are read, so the derived columns can never
    depend on the target or on any other observed outcome.
    """
    output_df = input_df.copy()

    output_df["hour_sin"] = np.sin(2 * np.pi * output_df["Hour"] / HOURS_IN_DAY)
    output_df["hour_cos"] = np.cos(2 * np.pi * output_df["Hour"] / HOURS_IN_DAY)

    day_of_year = output_df["Date"].dt.dayofyear
    output_df["day_of_year_sin"] = np.sin(2 * np.pi * day_of_year / DAYS_IN_YEAR)
    output_df["day_of_year_cos"] = np.cos(2 * np.pi * day_of_year / DAYS_IN_YEAR)

    output_df["is_weekend"] = (output_df["Date"].dt.dayofweek >= 5).astype(int)

    return output_df


def build_linear_preprocessor() -> ColumnTransformer:
    """Preprocessor for linear models: scaled numeric features, one-hot categoricals."""
    numeric_features = NUMERICAL_WEATHER_FEATURES + DERIVED_NUMERICAL_FEATURES
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def build_tree_preprocessor() -> ColumnTransformer:
    """Preprocessor for tree-based models: unscaled numeric features, dense one-hot categoricals."""
    numeric_features = NUMERICAL_WEATHER_FEATURES + DERIVED_NUMERICAL_FEATURES
    return ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", numeric_features),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
