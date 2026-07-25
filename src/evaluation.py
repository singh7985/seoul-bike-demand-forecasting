"""Reusable evaluation metrics and chronological cross-validation utilities."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

FUNCTIONING_YES = "Yes"


def weighted_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Total absolute error divided by total actual demand.

    Returns NaN when total actual demand is zero, to avoid division by zero.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    total_actual = y_true.sum()
    if total_actual == 0:
        return float("nan")
    return float(np.abs(y_true - y_pred).sum() / total_actual)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Mean Absolute Error, Root Mean Squared Error, R-squared, and WAPE."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)
    wape = weighted_absolute_percentage_error(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "WAPE": wape}


def predict_with_functioning_rule(
    model,
    data: pd.DataFrame,
    feature_columns: Sequence[str],
    functioning_column: str = "Functioning Day",
) -> pd.Series:
    """Predict zero for non-functioning rows; use the model for functioning rows.

    Predictions are clipped at zero because bicycle counts cannot be negative.
    """
    predictions = pd.Series(0.0, index=data.index)
    functioning_mask = data[functioning_column] == FUNCTIONING_YES
    if functioning_mask.any():
        functioning_rows = data.loc[functioning_mask]
        raw_predictions = model.predict(functioning_rows[feature_columns])
        predictions.loc[functioning_mask] = np.clip(raw_predictions, 0, None)
    return predictions


def chronological_cross_validate(
    model_builder: Callable[[], object],
    data: pd.DataFrame,
    feature_columns: Sequence[str],
    target_column: str,
    functioning_column: str = "Functioning Day",
    n_splits: int = 5,
) -> list[dict[str, float]]:
    """Manual chronological cross-validation using TimeSeriesSplit.

    In every fold: the model is trained only on functioning rows of the fold's
    training portion, predictions are made for functioning validation rows,
    non-functioning validation rows are set to zero, predictions are clipped
    at zero, and the complete fold (including non-functioning rows) is scored.
    """
    splitter = TimeSeriesSplit(n_splits=n_splits)
    fold_metrics = []
    for train_index, validation_index in splitter.split(data):
        train_fold = data.iloc[train_index]
        validation_fold = data.iloc[validation_index]

        train_functioning = train_fold.loc[train_fold[functioning_column] == FUNCTIONING_YES]

        model = model_builder()
        model.fit(train_functioning[feature_columns], train_functioning[target_column])

        predictions = predict_with_functioning_rule(
            model, validation_fold, feature_columns, functioning_column
        )
        metrics = compute_metrics(validation_fold[target_column].values, predictions.values)
        fold_metrics.append(metrics)
    return fold_metrics


def summarize_fold_metrics(fold_metrics: list[dict[str, float]]) -> dict[str, float]:
    """Mean and standard deviation of each metric across folds."""
    summary: dict[str, float] = {}
    for metric_name in fold_metrics[0].keys():
        values = np.array([fold[metric_name] for fold in fold_metrics], dtype=float)
        summary[f"mean_{metric_name}"] = float(np.mean(values))
        summary[f"std_{metric_name}"] = float(np.std(values))
    return summary
