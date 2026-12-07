
"""
Date-Based Traffic Forecast Model Training.

Target:
    Expected traffic speed ratio at a selected date and hour.

Models:
    1. Typical-day baseline
    2. Random Forest Regressor

Dataset:
    Synthetic two-year traffic simulation.

Evaluation:
    Chronological 80/20 split.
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
    BASE_DIR / "data" / "synthetic_date_training.csv"
)

MODEL_DIR = BASE_DIR / "models"

MODEL_FILE = (
    MODEL_DIR / "date_traffic_forecaster.joblib"
)

PREDICTION_FILE = (
    BASE_DIR / "data" / "date_forecast_test_predictions.csv"
)

EVALUATION_FILE = (
    BASE_DIR / "data" / "date_forecast_evaluation.json"
)

TIMEZONE = ZoneInfo("Asia/Jakarta")

RANDOM_STATE = 42


# ==========================================
# 2. FEATURE DEFINITIONS
# ==========================================

CATEGORICAL_FEATURES = [
    "segment_id",
]

NUMERIC_FEATURES = [
    "free_flow_speed",

    "hour_sin",
    "hour_cos",

    "day_of_week_sin",
    "day_of_week_cos",

    "month_sin",
    "month_cos",

    "is_weekend",
    "is_national_holiday",
    "is_joint_leave",
    "is_pre_holiday",
    "is_post_holiday",
    "is_long_weekend",

    "temperature",
    "humidity",
    "precipitation",
    "rain_probability",
    "wind_speed",

    "event_nearby",
    "event_scale",
    "event_distance_km",
    "event_impact",
]

FEATURES = (
    CATEGORICAL_FEATURES
    + NUMERIC_FEATURES
)

TARGET = "target_speed_ratio"


# ==========================================
# 3. BASELINE CONFIGURATION
# ==========================================

BASELINE_FEATURES = [
    "segment_id",
    "hour",
    "is_weekend",
    "is_national_holiday",
    "is_joint_leave",
]


# ==========================================
# 4. LOAD DATASET
# ==========================================

def load_dataset():

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    df = pd.read_csv(DATA_FILE)

    required = (
        FEATURES
        + BASELINE_FEATURES
        + [
            TARGET,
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

    # Ensure the dataset is synthetic
    synthetic = (
        df["is_synthetic"]
        .astype(str)
        .str.lower()
        .isin(["true", "1", "yes"])
    )

    if not synthetic.all():
        raise ValueError(
            "Non-synthetic records detected in training dataset."
        )

    # Parse timestamps as UTC for chronological sorting
    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True,
        errors="coerce",
    )

    df[TARGET] = pd.to_numeric(
        df[TARGET],
        errors="coerce",
    )

    numeric_columns = (
        NUMERIC_FEATURES
        + ["hour"]
        + [TARGET]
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

    duplicates = df.duplicated(
        subset=["segment_id", "timestamp"]
    ).sum()

    if duplicates:
        raise ValueError(
            f"Found {duplicates} duplicate observations."
        )

    if df[FEATURES + [TARGET]].isna().any().any():
        raise ValueError(
            "Missing values found in training features."
        )

    # Validate simulated target range
    if not df[TARGET].between(0.20, 1.05).all():
        raise ValueError(
            "Target speed ratio outside expected range."
        )

    df = df.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    print("Dataset rows:", len(df))
    print("Road segments:", df["segment_id"].nunique())
    print("Timestamp count:", df["timestamp"].nunique())

    print(
        "Date range:",
        df["timestamp"].min(),
        "to",
        df["timestamp"].max(),
    )

    return df


# ==========================================
# 5. CHRONOLOGICAL SPLIT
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

    train = df[
        df["timestamp"] < test_start
    ].copy()

    test = df[
        df["timestamp"] >= test_start
    ].copy()

    if train.empty or test.empty:
        raise ValueError(
            "Training or test split is empty."
        )

    print("\nChronological split")
    print("Test starts:", test_start)
    print("Training rows:", len(train))
    print("Testing rows:", len(test))

    print(
        "Training ends:",
        train["timestamp"].max()
    )

    print(
        "Testing starts:",
        test["timestamp"].min()
    )

    return train, test, test_start


# ==========================================
# 6. CREATE RANDOM FOREST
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
        n_estimators=400,
        min_samples_leaf=5,
        max_features=1.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return Pipeline([
        ("preprocessor", preprocessing),
        ("model", forest),
    ])


# ==========================================
# 7. TYPICAL-DAY BASELINE
# ==========================================

def predict_typical_day(train, test):

    # Learn average conditions for the same:
    # road + hour + weekend/holiday category

    profile = (
        train.groupby(BASELINE_FEATURES)[TARGET]
        .mean()
        .to_dict()
    )

    road_hour_profile = (
        train.groupby(
            ["segment_id", "hour"]
        )[TARGET]
        .mean()
        .to_dict()
    )

    road_profile = (
        train.groupby("segment_id")[TARGET]
        .mean()
        .to_dict()
    )

    predictions = []

    for row in test[BASELINE_FEATURES].itertuples(
        index=False,
        name=None
    ):

        prediction = profile.get(tuple(row))

        if prediction is None:

            prediction = road_hour_profile.get(
                (row[0], row[1])
            )

        if prediction is None:

            prediction = road_profile.get(row[0])

        if prediction is None:
            prediction = float(
                train[TARGET].mean()
            )

        predictions.append(prediction)

    return np.array(predictions)


# ==========================================
# 8. EVALUATION METRICS
# ==========================================

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(
        actual,
        predicted,
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted,
        )
    )

    r2 = r2_score(
        actual,
        predicted,
    )

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),
    }


# ==========================================
# 9. MAIN TRAINING
# ==========================================

def main():

    print("================================")
    print("DATE-BASED FORECAST TRAINING")
    print("================================")

    df = load_dataset()

    train, test, test_start = (
        chronological_split(df)
    )

    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_test = test[FEATURES]
    y_test = test[TARGET]

    # --------------------------------------
    # Typical-day baseline
    # --------------------------------------

    print("\nCalculating typical-day baseline...")

    baseline_predictions = predict_typical_day(
        train,
        test,
    )

    baseline_metrics = calculate_metrics(
        y_test,
        baseline_predictions,
    )

    # --------------------------------------
    # Random Forest
    # --------------------------------------

    print("\nTraining Random Forest...")

    model = create_model()

    model.fit(
        X_train,
        y_train,
    )

    predictions = model.predict(
        X_test
    )

    rf_metrics = calculate_metrics(
        y_test,
        predictions,
    )

    # --------------------------------------
    # Prediction results
    # --------------------------------------

    result = test[
        [
            "timestamp",
            "segment_id",
            "hour",
            "is_weekend",
            "is_national_holiday",
            "is_joint_leave",
            "event_nearby",
            TARGET,
        ]
    ].copy()

    result["typical_day_prediction"] = (
        baseline_predictions
    )

    result["random_forest_prediction"] = (
        predictions
    )

    PREDICTION_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        PREDICTION_FILE,
        index=False,
    )

    # --------------------------------------
    # Per-segment evaluation
    # --------------------------------------

    per_segment = {}

    for segment_id, group in result.groupby(
        "segment_id"
    ):

        per_segment[segment_id] = {
            "typical_day": calculate_metrics(
                group[TARGET],
                group["typical_day_prediction"],
            ),

            "random_forest": calculate_metrics(
                group[TARGET],
                group["random_forest_prediction"],
            ),
        }

    # --------------------------------------
    # Per-condition evaluation
    # --------------------------------------

    per_condition = {}

    conditions = [
        "is_weekend",
        "is_national_holiday",
        "is_joint_leave",
        "is_pre_holiday",
        "is_long_weekend",
        "event_nearby",
    ]

    for condition in conditions:

        per_condition[condition] = {}

        for value in [0, 1]:

            subset = result[
                test[condition].to_numpy() == value
            ]

            if subset.empty:
                continue

            per_condition[condition][str(value)] = {
                "observations": len(subset),

                "typical_day": calculate_metrics(
                    subset[TARGET],
                    subset["typical_day_prediction"],
                ),

                "random_forest": calculate_metrics(
                    subset[TARGET],
                    subset["random_forest_prediction"],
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
    # Improvement
    # --------------------------------------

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

        "dataset": "synthetic_date_training.csv",
        "dataset_type": "synthetic",

        "training_period_start": str(
            train["timestamp"].min()
        ),

        "training_period_end": str(
            train["timestamp"].max()
        ),

        "test_start": str(test_start),

        "training_rows": len(train),
        "testing_rows": len(test),

        "number_of_segments": (
            df["segment_id"].nunique()
        ),

        "features": FEATURES,
        "target": TARGET,

        "baseline_description": (
            "Historical average by road, hour, "
            "weekend, national holiday and joint leave."
        ),

        "models": {
            "typical_day": baseline_metrics,
            "random_forest": rf_metrics,
        },

        "mae_improvement_percent": float(
            improvement
        ),

        "per_segment": per_segment,

        "per_condition": per_condition,

        "feature_importance": importance,

        "trained_at": datetime.now(
            ZoneInfo("Asia/Jakarta")
        ).isoformat(),

        "limitations": [
            "Traffic observations are synthetic.",
            "Weather observations are synthetic.",
            "Local event scenarios are synthetic.",
            "School holiday features are not included.",
            "Evaluation represents simulated conditions only.",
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

    # ======================================
    # PRINT REPORT
    # ======================================

    print("\n================================")
    print("MODEL EVALUATION")
    print("================================")

    print("\nTypical-day baseline:")

    for name, value in baseline_metrics.items():
        print(f"{name}: {value:.5f}")

    print("\nRandom Forest:")

    for name, value in rf_metrics.items():
        print(f"{name}: {value:.5f}")

    print(
        "\nMAE improvement:",
        f"{improvement:.2f}%",
    )

    print("\nPer-segment results:")

    for segment, metrics in per_segment.items():

        print(f"\n{segment}")

        print(
            "Typical-day MAE:",
            round(
                metrics["typical_day"]["MAE"],
                5,
            ),
        )

        print(
            "Random Forest MAE:",
            round(
                metrics["random_forest"]["MAE"],
                5,
            ),
        )

    print("\nTop 10 important features:")

    for name, value in list(
        importance.items()
    )[:10]:

        print(
            f"{name}: {value:.5f}"
        )

    print("\n================================")
    print("TRAINING COMPLETED")
    print("================================")

    print("Model:", MODEL_FILE)
    print("Predictions:", PREDICTION_FILE)
    print("Evaluation:", EVALUATION_FILE)


if __name__ == "__main__":
    main()
