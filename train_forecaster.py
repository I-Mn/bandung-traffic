
import json
from pathlib import Path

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
    BASE_DIR / "data" / "synthetic_traffic_training.csv"
)

MODEL_DIR = BASE_DIR / "models"

MODEL_FILE = MODEL_DIR / "traffic_forecaster.joblib"

PREDICTION_FILE = (
    BASE_DIR / "data" / "forecast_test_predictions.csv"
)

METRICS_FILE = (
    BASE_DIR / "data" / "forecast_evaluation.json"
)

HORIZON_MINUTES = 60

RANDOM_STATE = 42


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

TARGET = "target_speed_ratio_60m"


# ==========================================
# 3. LOAD AND VALIDATE DATA
# ==========================================

def load_dataset():

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    df = pd.read_csv(DATA_FILE)

    required_columns = (
        FEATURES
        + [TARGET, "timestamp", "is_synthetic"]
    )

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    synthetic_flag = (
        df["is_synthetic"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    if not synthetic_flag.isin(
        ["true", "1", "yes"]
    ).all():

        raise ValueError(
            "Training dataset contains non-synthetic rows."
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True
    )

    df[TARGET] = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    # Reject invalid or duplicate observations
    duplicates = df.duplicated(
        subset=["segment_id", "timestamp"]
    ).sum()

    if duplicates:
        raise ValueError(
            f"Found {duplicates} duplicate observations."
        )

    # Remove incomplete records
    original_count = len(df)

    df = df.dropna(
        subset=FEATURES + [TARGET, "timestamp"]
    ).copy()

    print("Rows loaded:", original_count)
    print("Complete rows:", len(df))

    return df


# ==========================================
# 4. CHRONOLOGICAL TRAIN/TEST SPLIT
# ==========================================

def chronological_split(df):

    unique_timestamps = np.sort(
        df["timestamp"].unique()
    )

    split_index = int(
        len(unique_timestamps) * 0.8
    )

    test_start = pd.Timestamp(
        unique_timestamps[split_index]
    )

    # A training observation is valid only if
    # its future target occurs before the test period.
    target_timestamps = (
        df["timestamp"]
        + pd.Timedelta(minutes=HORIZON_MINUTES)
    )

    train_mask = (
        target_timestamps < test_start
    )

    test_mask = (
        df["timestamp"] >= test_start
    )

    train = df.loc[train_mask].copy()
    test = df.loc[test_mask].copy()

    if train.empty or test.empty:
        raise ValueError(
            "Training or test dataset is empty."
        )

    print("\nChronological split")
    print("Test starts:", test_start)

    print("Training rows:", len(train))
    print("Testing rows:", len(test))

    print(
        "Training target ends:",
        (
            train["timestamp"].max()
            + pd.Timedelta(minutes=HORIZON_MINUTES)
        )
    )

    print(
        "Test observations start:",
        test["timestamp"].min()
    )

    return train, test, test_start


# ==========================================
# 5. MODEL PIPELINE
# ==========================================

def create_model():

    preprocessor = ColumnTransformer(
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

    random_forest = RandomForestRegressor(
        n_estimators=300,
        max_features=1.0,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", random_forest),
        ]
    )

    return pipeline


# ==========================================
# 6. EVALUATION METRICS
# ==========================================

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(
        actual, predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual, predicted
        )
    )

    r2 = r2_score(
        actual, predicted
    )

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),
    }


# ==========================================
# 7. MAIN TRAINING PROCESS
# ==========================================

def main():

    print("================================")
    print("TRAFFIC FORECAST MODEL TRAINING")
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
    # Persistence baseline
    # --------------------------------------

    persistence_predictions = (
        X_test["current_speed_ratio"].to_numpy()
    )

    persistence_metrics = calculate_metrics(
        y_test,
        persistence_predictions
    )

    # --------------------------------------
    # Train Random Forest
    # --------------------------------------

    print("\nTraining Random Forest...")

    model = create_model()

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )

    rf_metrics = calculate_metrics(
        y_test,
        predictions
    )

    # --------------------------------------
    # Save predictions
    # --------------------------------------

    prediction_results = test[
        [
            "timestamp",
            "segment_id",
            "current_speed_ratio",
            TARGET,
        ]
    ].copy()

    prediction_results["target_timestamp"] = (
        prediction_results["timestamp"]
        + pd.Timedelta(minutes=HORIZON_MINUTES)
    )

    prediction_results["persistence_prediction"] = (
        persistence_predictions
    )

    prediction_results["random_forest_prediction"] = (
        predictions
    )

    prediction_results.to_csv(
        PREDICTION_FILE,
        index=False
    )

    # --------------------------------------
    # Per-segment evaluation
    # --------------------------------------

    segment_results = {}

    for segment_id, group in prediction_results.groupby(
        "segment_id"
    ):

        segment_results[segment_id] = {
            "persistence": calculate_metrics(
                group[TARGET],
                group["persistence_prediction"]
            ),

            "random_forest": calculate_metrics(
                group[TARGET],
                group["random_forest_prediction"]
            ),
        }

    # --------------------------------------
    # Feature importance
    # --------------------------------------

    preprocessor = model.named_steps[
        "preprocessor"
    ]

    forest = model.named_steps["model"]

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    feature_importance = {
        name: float(importance)
        for name, importance in zip(
            feature_names,
            forest.feature_importances_
        )
    }

    feature_importance = dict(
        sorted(
            feature_importance.items(),
            key=lambda item: item[1],
            reverse=True
        )
    )

    # --------------------------------------
    # Save model and metadata
    # --------------------------------------

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        model,
        MODEL_FILE
    )

    evaluation = {
        "dataset": "synthetic_traffic_training.csv",
        "dataset_type": "synthetic",
        "prediction_horizon_minutes": HORIZON_MINUTES,

        "split_method": "chronological",
        "test_start": str(test_start),

        "training_rows": len(train),
        "testing_rows": len(test),

        "features": FEATURES,
        "target": TARGET,

        "models": {
            "persistence": persistence_metrics,
            "random_forest": rf_metrics,
        },

        "per_segment": segment_results,

        "feature_importance": feature_importance,

        "limitations": [
            "Evaluation uses synthetic test observations.",
            "Metrics do not establish real-world accuracy.",
            "Real historical traffic validation is still required."
        ],
    }

    with open(
        METRICS_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            evaluation,
            file,
            indent=4
        )

    # --------------------------------------
    # PRINT REPORT
    # --------------------------------------

    print("\n================================")
    print("MODEL EVALUATION")
    print("================================")

    print("\nPersistence baseline:")

    for name, value in persistence_metrics.items():
        print(f"{name}: {value:.5f}")

    print("\nRandom Forest:")

    for name, value in rf_metrics.items():
        print(f"{name}: {value:.5f}")

    print("\nPer-segment results:")

    for segment_id, results in segment_results.items():

        print(f"\n{segment_id}")

        print(
            "Persistence MAE:",
            round(results["persistence"]["MAE"], 5)
        )

        print(
            "Random Forest MAE:",
            round(results["random_forest"]["MAE"], 5)
        )

    print("\nTop 10 important features:")

    for name, importance in list(
        feature_importance.items()
    )[:10]:

        print(
            f"{name}: {importance:.5f}"
        )

    print("\n================================")
    print("TRAINING COMPLETED")
    print("================================")

    print("Model:", MODEL_FILE)
    print("Predictions:", PREDICTION_FILE)
    print("Evaluation:", METRICS_FILE)


if __name__ == "__main__":
    main()
