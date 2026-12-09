"""Pure helpers for the internal forecasting model diagnostics page."""

import numpy as np
import pandas as pd


METRIC_COLUMNS = [
    "observations",
    "MAE",
    "RMSE",
    "R2",
    "bias",
    "median_absolute_error",
    "p90_absolute_error",
]


def validate_prediction_schema(frame, required_columns):
    """Return required prediction columns that are absent from a frame."""
    return [
        column for column in required_columns
        if column not in frame.columns
    ]


def _valid_pairs(actual, predicted):
    actual_values = pd.to_numeric(
        pd.Series(actual), errors="coerce"
    ).to_numpy(dtype=float)
    predicted_values = pd.to_numeric(
        pd.Series(predicted), errors="coerce"
    ).to_numpy(dtype=float)

    if actual_values.shape != predicted_values.shape:
        raise ValueError("Actual and predicted values must have the same length.")

    valid = np.isfinite(actual_values) & np.isfinite(predicted_values)
    return actual_values[valid], predicted_values[valid]


def regression_metrics(actual, predicted):
    """Calculate regression diagnostics after excluding missing/non-finite pairs."""
    actual_values, predicted_values = _valid_pairs(actual, predicted)
    count = len(actual_values)

    if count == 0:
        return {
            "observations": 0,
            "MAE": None,
            "RMSE": None,
            "R2": None,
            "bias": None,
            "median_absolute_error": None,
            "p90_absolute_error": None,
        }

    residual = actual_values - predicted_values
    absolute_error = np.abs(residual)
    target_variance = np.sum((actual_values - actual_values.mean()) ** 2)

    r2 = None
    if count >= 2 and target_variance > np.finfo(float).eps:
        r2 = float(
            1.0 - np.sum(residual ** 2) / target_variance
        )

    return {
        "observations": count,
        "MAE": float(np.mean(absolute_error)),
        "RMSE": float(np.sqrt(np.mean(residual ** 2))),
        "R2": r2,
        "bias": float(np.mean(residual)),
        "median_absolute_error": float(np.median(absolute_error)),
        "p90_absolute_error": float(np.quantile(absolute_error, 0.90)),
    }


def grouped_regression_metrics(
    frame,
    group_column,
    actual_column,
    prediction_column,
):
    """Calculate metrics for each observed non-null subgroup."""
    columns = [group_column, *METRIC_COLUMNS]
    if group_column not in frame.columns:
        return pd.DataFrame(columns=columns)

    rows = []
    for group_value, group in frame.dropna(
        subset=[group_column]
    ).groupby(group_column, sort=True, observed=True):
        metrics = regression_metrics(
            group[actual_column],
            group[prediction_column],
        )
        rows.append({group_column: group_value, **metrics})

    return pd.DataFrame(rows, columns=columns)


def episode_balanced_metrics(
    frame,
    episode_column,
    actual_column,
    prediction_column,
):
    """Weight each episode equally when calculating aggregate diagnostics."""
    required = [episode_column, actual_column, prediction_column]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing episode metric columns: {missing}")

    valid = frame[required].copy()
    valid[actual_column] = pd.to_numeric(
        valid[actual_column], errors="coerce"
    )
    valid[prediction_column] = pd.to_numeric(
        valid[prediction_column], errors="coerce"
    )
    valid = valid.dropna(subset=required)
    finite = (
        np.isfinite(valid[actual_column].to_numpy(dtype=float))
        & np.isfinite(valid[prediction_column].to_numpy(dtype=float))
    )
    valid = valid.loc[finite]

    if valid.empty:
        return {
            "observations": 0,
            "episodes": 0,
            "MAE": None,
            "RMSE": None,
            "R2": None,
            "bias": None,
            "median_absolute_error": None,
            "p90_absolute_error": None,
        }

    group_sizes = valid.groupby(episode_column)[episode_column].transform("size")
    weights = 1.0 / group_sizes.to_numpy(dtype=float)
    actual_values = valid[actual_column].to_numpy(dtype=float)
    predicted_values = valid[prediction_column].to_numpy(dtype=float)
    residual = actual_values - predicted_values
    absolute_error = np.abs(residual)
    weight_total = weights.sum()
    weighted_mean = np.average(actual_values, weights=weights)
    target_variance = np.sum(weights * (actual_values - weighted_mean) ** 2)

    r2 = None
    if len(valid) >= 2 and target_variance > np.finfo(float).eps:
        r2 = float(
            1.0 - np.sum(weights * residual ** 2) / target_variance
        )

    per_episode = []
    for _, group in valid.groupby(episode_column, sort=False):
        metrics = regression_metrics(
            group[actual_column],
            group[prediction_column],
        )
        per_episode.append(metrics)

    episode_metrics = pd.DataFrame(per_episode)
    return {
        "observations": int(len(valid)),
        "episodes": int(valid[episode_column].nunique()),
        "MAE": float(np.sum(weights * absolute_error) / weight_total),
        "RMSE": float(np.sqrt(np.sum(weights * residual ** 2) / weight_total)),
        "R2": r2,
        "bias": float(np.sum(weights * residual) / weight_total),
        "median_absolute_error": float(
            episode_metrics["median_absolute_error"].mean()
        ),
        "p90_absolute_error": float(
            episode_metrics["p90_absolute_error"].mean()
        ),
    }
