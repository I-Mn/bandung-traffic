
"""
Multi-Horizon Short-Term Traffic Forecast Training.

Horizons:
    15, 30, 45, ..., 180 minutes.

Model:
    Multi-output Random Forest Regressor.

Baseline:
    Persistence (future speed ratio = current speed ratio).

Evaluation:
    Chronological 80/20 split with 180-minute purge.
"""

import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = (
    BASE_DIR / "data"
    / "synthetic_traffic_multi_horizon_training.csv"
)

MODEL_DIR = BASE_DIR / "models"

MODEL_FILE = (
    MODEL_DIR / "traffic_multi_horizon_forecaster.joblib"
)

PREDICTION_FILE = (
    BASE_DIR / "data"
    / "multi_horizon_forecast_test_predictions.csv"
)

EVALUATION_FILE = (
    BASE_DIR / "data"
    / "multi_horizon_forecast_evaluation.json"
)

INTERVAL_MINUTES = 15
MAX_HORIZON_MINUTES = 180

HORIZONS = list(
    range(
        INTERVAL_MINUTES,
        MAX_HORIZON_MINUTES + 1,
        INTERVAL_MINUTES,
    )
)

TARGET_COLUMNS = [
    f"target_speed_ratio_{horizon}m"
    for horizon in HORIZONS
]

RANDOM_STATE = 42
TIMEZONE = ZoneInfo("Asia/Jakarta")


# ==========================================
# 2. FEATURE DEFINITIONS
# ==========================================

CATEGORICAL_FEATURES = [
    "segment_id",
]

NUMERIC_FEATURES = [
    "free_flow_speed",
    "current_speed",
    "current_speed_ratio",
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "is_weekend",
    "temperature",
    "humidity",
    "precipitation",
    "wind_speed",
]

FEATURES = (
    CATEGORICAL_FEATURES
    + NUMERIC_FEATURES
)


# ==========================================
# 3. LOAD AND VALIDATE DATA
# ==========================================

def load_dataset():

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    df = pd.read_csv(DATA_FILE)

    required = (
        FEATURES
        + TARGET_COLUMNS
        + [
            "timestamp",
            "is_synthetic",
        ]
    )

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    synthetic = (
        df["is_synthetic"]
        .astype(str)
        .str.lower()
        .isin(["true", "1", "yes"])
    )

    if not synthetic.all():
        raise ValueError(
            "Non-synthetic records detected."
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True,
        errors="coerce",
    )

    numeric_columns = (
        NUMERIC_FEATURES
        + TARGET_COLUMNS
    )

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    if df["timestamp"].isna().any():
        raise ValueError(
            "Invalid timestamps detected."
        )

    if df[FEATURES + TARGET_COLUMNS].isna().any().any():
        raise ValueError(
            "Missing feature or target values detected."
        )

    if not np.isfinite(
        df[numeric_columns].to_numpy()
    ).all():
        raise ValueError(
            "Infinite or invalid numeric values detected."
        )

    duplicates = df.duplicated(
        subset=["segment_id", "timestamp"]
    ).sum()

    if duplicates:
        raise ValueError(
            f"Found {duplicates} duplicate observations."
        )

    for target in TARGET_COLUMNS:

        if not df[target].between(0.20, 1.05).all():
            raise ValueError(
                f"Target outside expected range: {target}"
            )

    df = df.sort_values(
        ["timestamp", "segment_id"]
    ).reset_index(drop=True)

    print("Dataset rows:", len(df))
    print(
        "Road segments:",
        df["segment_id"].nunique()
    )

    print(
        "Unique timestamps:",
        df["timestamp"].nunique()
    )

    print(
        "Date range:",
        df["timestamp"].min(),
        "to",
        df["timestamp"].max(),
    )

    print(
        "Target columns:",
        len(TARGET_COLUMNS)
    )

    return df


# ==========================================
# 4. CHRONOLOGICAL SPLIT
# ==========================================

def chronological_split(df):

    timestamps = np.sort(
        df["timestamp"].unique()
    )

    split_index = int(
        len(timestamps) * 0.80
    )

    test_start = pd.Timestamp(
        timestamps[split_index]
    )

    # Purge training observations whose furthest
    # future target reaches or crosses test_start.
    target_end = (
        df["timestamp"]
        + pd.Timedelta(
            minutes=MAX_HORIZON_MINUTES
        )
    )

    train_mask = (
        target_end < test_start
    )

    test_mask = (
        df["timestamp"] >= test_start
    )

    train = df.loc[train_mask].copy()
    test = df.loc[test_mask].copy()

    if train.empty or test.empty:
        raise ValueError(
            "Training or testing dataset is empty."
        )

    print("\nChronological split")

    print("Test starts:", test_start)

    print("Training rows:", len(train))
    print("Testing rows:", len(test))

    print(
        "Training target ends:",
        train["timestamp"].max()
        + pd.Timedelta(
            minutes=MAX_HORIZON_MINUTES
        ),
    )

    print(
        "Testing observations start:",
        test["timestamp"].min(),
    )

    return train, test, test_start


# ==========================================
# 5. CREATE MULTI-OUTPUT MODEL
# ==========================================

def create_model():

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "segment",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                CATEGORICAL_FEATURES,
            ),

            (
                "numeric",
                "passthrough",
                NUMERIC_FEATURES,
            ),
        ]
    )

    forest = RandomForestRegressor(
        n_estimators=300,
        max_features=1.0,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return Pipeline([
        ("preprocessor", preprocessing),
        ("model", forest),
    ])


# ==========================================
# 6. METRICS
# ==========================================

def calculate_metrics(actual, predicted):

    return {
        "MAE": float(
            mean_absolute_error(
                actual,
                predicted,
            )
        ),

        "RMSE": float(
            np.sqrt(
                mean_squared_error(
                    actual,
                    predicted,
                )
            )
        ),

        "R2": float(
            r2_score(
                actual,
                predicted,
            )
        ),
    }


# ==========================================
# 7. MAIN TRAINING
# ==========================================

def main():

    print("================================")
    print("MULTI-HORIZON TRAFFIC TRAINING")
    print("================================")

    df = load_dataset()

    train, test, test_start = (
        chronological_split(df)
    )

    X_train = train[FEATURES]
    X_test = test[FEATURES]

    y_train = train[TARGET_COLUMNS]
    y_test = test[TARGET_COLUMNS]

    # --------------------------------------
    # Persistence baseline
    # --------------------------------------

    print("\nCalculating persistence baseline...")

    baseline_predictions = np.repeat(
        X_test["current_speed_ratio"].to_numpy()[:, None],
        len(HORIZONS),
        axis=1,
    )

    # --------------------------------------
    # Multi-output Random Forest
    # --------------------------------------

    print("\nTraining Multi-output Random Forest...")
    print("Horizons:", HORIZONS)

    model = create_model()

    model.fit(
        X_train,
        y_train,
    )

    print("\nGenerating predictions...")

    predictions = model.predict(
        X_test
    )

    # --------------------------------------
    # Prediction results
    # --------------------------------------

    result = test[
        [
            "timestamp",
            "segment_id",
            "current_speed_ratio",
            *TARGET_COLUMNS,
        ]
    ].copy()

    result["target_timestamp_15m"] = (
        result["timestamp"]
        + pd.Timedelta(minutes=15)
    )

    for index, horizon in enumerate(HORIZONS):

        result[
            f"target_timestamp_{horizon}m"
        ] = (
            result["timestamp"]
            + pd.Timedelta(minutes=horizon)
        )

        result[
            f"random_forest_prediction_{horizon}m"
        ] = predictions[:, index]

        result[
            f"persistence_prediction_{horizon}m"
        ] = baseline_predictions[:, index]

    PREDICTION_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        PREDICTION_FILE,
        index=False,
    )

    # --------------------------------------
    # Evaluation per horizon
    # --------------------------------------

    horizon_metrics = {}

    for index, horizon in enumerate(HORIZONS):

        target = y_test.iloc[:, index]

        rf_prediction = predictions[:, index]

        baseline_prediction = (
            baseline_predictions[:, index]
        )

        rf_metrics = calculate_metrics(
            target,
            rf_prediction,
        )

        baseline_metrics = calculate_metrics(
            target,
            baseline_prediction,
        )

        improvement = (
            (
                baseline_metrics["MAE"]
                - rf_metrics["MAE"]
            )
            / baseline_metrics["MAE"]
            * 100
            if baseline_metrics["MAE"] > 0
            else 0
        )

        horizon_metrics[str(horizon)] = {
            "horizon_minutes": horizon,
            "observations": len(target),

            "persistence": baseline_metrics,
            "random_forest": rf_metrics,

            "mae_improvement_percent": float(
                improvement
            ),
        }

    # --------------------------------------
    # Evaluation per road and horizon
    # --------------------------------------

    per_segment = {}

    for segment_id, group in result.groupby(
        "segment_id"
    ):

        per_segment[segment_id] = {}

        for horizon in HORIZONS:

            target = group[
                f"target_speed_ratio_{horizon}m"
            ]

            rf_prediction = group[
                f"random_forest_prediction_{horizon}m"
            ]

            baseline_prediction = group[
                f"persistence_prediction_{horizon}m"
            ]

            per_segment[segment_id][str(horizon)] = {
                "observations": len(group),

                "persistence": calculate_metrics(
                    target,
                    baseline_prediction,
                ),

                "random_forest": calculate_metrics(
                    target,
                    rf_prediction,
                ),
            }

    # --------------------------------------
    # Feature importance
    # --------------------------------------

    preprocessor = model.named_steps[
        "preprocessor"
    ]

    forest = model.named_steps[
        "model"
    ]

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    importance = {
        name: float(value)
        for name, value in zip(
            feature_names,
            forest.feature_importances_,
        )
    }

    importance = dict(
        sorted(
            importance.items(),
            key=lambda item: item[1],
            reverse=True,
        )
    )

    # --------------------------------------
    # Save model
    # --------------------------------------

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        model,
        MODEL_FILE,
    )

    # --------------------------------------
    # Save evaluation
    # --------------------------------------

    evaluation = {
        "dataset": DATA_FILE.name,
        "dataset_type": "synthetic",

        "model_type": "multi_output_random_forest",

        "interval_minutes": INTERVAL_MINUTES,
        "maximum_horizon_minutes": MAX_HORIZON_MINUTES,
        "horizons_minutes": HORIZONS,

        "split_method": "chronological_80_20_with_180_minute_purge",

        "training_period_start": str(
            train["timestamp"].min()
        ),

        "training_period_end": str(
            train["timestamp"].max()
        ),

        "test_start": str(test_start),

        "training_rows": len(train),
        "testing_rows": len(test),

        "number_of_segments": int(
            df["segment_id"].nunique()
        ),

        "features": FEATURES,
        "targets": TARGET_COLUMNS,

        "baseline_description": (
            "Persistence baseline: future speed ratio "
            "is assumed equal to current speed ratio."
        ),

        "horizon_metrics": horizon_metrics,
        "per_segment": per_segment,
        "feature_importance": importance,

        "trained_at": datetime.now(
            TIMEZONE
        ).isoformat(),

        "limitations": [
            "Traffic observations are synthetic.",
            "Weather observations are synthetic.",
            "Traffic patterns are based on simulation assumptions.",
            "All horizons share one multi-output Random Forest.",
            "Performance does not establish real-world accuracy.",
            "Real-world traffic validation remains necessary.",
        ],
    }

    with open(
        EVALUATION_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            evaluation,
            file,
            indent=4,
        )

    # --------------------------------------
    # Print report
    # --------------------------------------

    print("\n================================")
    print("HORIZON EVALUATION")
    print("================================")

    rows = []

    for horizon in HORIZONS:

        metrics = horizon_metrics[str(horizon)]

        baseline_mae = (
            metrics["persistence"]["MAE"]
        )

        rf = metrics["random_forest"]

        improvement = (
            metrics["mae_improvement_percent"]
        )

        rows.append({
            "horizon_min": horizon,
            "baseline_MAE": baseline_mae,
            "RF_MAE": rf["MAE"],
            "RF_RMSE": rf["RMSE"],
            "RF_R2": rf["R2"],
            "MAE_improvement_%": improvement,
        })

    report = pd.DataFrame(rows)

    print(
        report.to_string(
            index=False,
            formatters={
                "baseline_MAE": "{:.5f}".format,
                "RF_MAE": "{:.5f}".format,
                "RF_RMSE": "{:.5f}".format,
                "RF_R2": "{:.5f}".format,
                "MAE_improvement_%": "{:.2f}".format,
            },
        )
    )

    print("\nTop 10 important features:")

    for name, value in list(
        importance.items()
    )[:10]:

        print(f"{name}: {value:.5f}")

    print("\n================================")
    print("TRAINING COMPLETED")
    print("================================")

    print("Model:", MODEL_FILE)
    print("Predictions:", PREDICTION_FILE)
    print("Evaluation:", EVALUATION_FILE)


if __name__ == "__main__":
    main()
