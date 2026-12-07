
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

DATASET_FILE = DATA_DIR / "synthetic_congestion_duration_training.csv"
EPISODES_FILE = DATA_DIR / "synthetic_congestion_episodes.csv"
SOURCE_FILE = DATA_DIR / "synthetic_traffic_multi_horizon_training.csv"

MODEL_FILE = MODEL_DIR / "congestion_duration_forecaster.joblib"
EVALUATION_FILE = DATA_DIR / "congestion_duration_evaluation.json"
PREDICTIONS_FILE = DATA_DIR / "congestion_duration_test_predictions.csv"

TARGET = "remaining_duration_minutes"

FEATURES = [
    "segment_id",
    "current_speed_ratio",
    "current_speed",
    "free_flow_speed",
    "elapsed_congestion_minutes",
    "speed_ratio_change_15m",
    "speed_ratio_change_30m",
    "has_15m_history",
    "has_30m_history",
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

CATEGORICAL_FEATURES = ["segment_id"]

NUMERIC_FEATURES = [
    feature for feature in FEATURES
    if feature not in CATEGORICAL_FEATURES
]


def calculate_metrics(actual, predicted):

    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
    }


def main():

    print("=== CONGESTION DURATION MODEL TRAINING ===")

    for file in [DATASET_FILE, EPISODES_FILE, SOURCE_FILE]:
        if not file.exists():
            raise FileNotFoundError(file)

    MODEL_DIR.mkdir(exist_ok=True)

    data = pd.read_csv(DATASET_FILE)
    episodes = pd.read_csv(EPISODES_FILE)
    source = pd.read_csv(SOURCE_FILE)

    data["timestamp"] = pd.to_datetime(
        data["timestamp"], utc=True
    )

    episodes["start_time"] = pd.to_datetime(
        episodes["start_time"], utc=True
    )

    episodes["recovery_time"] = pd.to_datetime(
        episodes["recovery_time"], utc=True
    )

    source["timestamp"] = pd.to_datetime(
        source["timestamp"], utc=True
    )

    required = FEATURES + [TARGET, "episode_id", "timestamp"]

    missing = [column for column in required if column not in data.columns]

    if missing:
        raise ValueError(f"Missing dataset columns: {missing}")

    # --------------------------------------------------
    # 1. CHRONOLOGICAL EPISODE-LEVEL SPLIT
    # --------------------------------------------------

    cutoff = source["timestamp"].quantile(0.80)

    # Training episodes must finish before the cutoff.
    train_episodes = episodes[
        episodes["recovery_time"] < cutoff
    ].copy()

    # Test episodes must begin at or after the cutoff.
    test_episodes = episodes[
        episodes["start_time"] >= cutoff
    ].copy()

    # Episodes crossing the boundary are excluded.
    excluded_episodes = len(episodes) - len(train_episodes) - len(test_episodes)

    train_ids = set(train_episodes["episode_id"])
    test_ids = set(test_episodes["episode_id"])

    if train_ids.intersection(test_ids):
        raise RuntimeError("Episode leakage detected!")

    train = data[data["episode_id"].isin(train_ids)].copy()
    test = data[data["episode_id"].isin(test_ids)].copy()

    if len(train) == 0 or len(test) == 0:
        raise ValueError("Training or testing dataset is empty.")

    if len(test_episodes) < 10:
        raise ValueError(
            "Too few test episodes. Review the chronological split."
        )

    # Confirm no episode appears on both sides.
    assert set(train["episode_id"]).isdisjoint(
        set(test["episode_id"])
    )

    print("\nChronological split:")
    print("Cutoff:", cutoff)
    print("Training episodes:", len(train_episodes))
    print("Testing episodes:", len(test_episodes))
    print("Excluded boundary episodes:", excluded_episodes)
    print("Training rows:", len(train))
    print("Testing rows:", len(test))

    print("\nTraining target range:")
    print(train[TARGET].describe().round(2))

    # --------------------------------------------------
    # 2. PREPROCESSING AND RANDOM FOREST
    # --------------------------------------------------

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            (
                "numeric",
                "passthrough",
                NUMERIC_FEATURES,
            ),
        ]
    )

    regressor = RandomForestRegressor(
        n_estimators=400,
        max_features=0.8,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", regressor),
    ])

    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_test = test[FEATURES]
    y_test = test[TARGET]

    print("\nTraining Random Forest...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    # --------------------------------------------------
    # 3. BASELINES
    # --------------------------------------------------

    global_median = float(y_train.median())

    global_baseline = np.full(
        len(test),
        global_median,
    )

    # Road-specific typical total duration minus elapsed time.
    road_medians = (
        train_episodes.groupby("segment_id")[
            "total_duration_minutes"
        ].median()
    )

    global_duration_median = float(
        train_episodes["total_duration_minutes"].median()
    )

    road_baseline = []

    for _, row in test.iterrows():

        typical_duration = road_medians.get(
            row["segment_id"],
            global_duration_median,
        )

        remaining = max(
            15.0,
            float(typical_duration)
            - float(row["elapsed_congestion_minutes"]),
        )

        road_baseline.append(remaining)

    road_baseline = np.asarray(road_baseline)

    # --------------------------------------------------
    # 4. EVALUATION
    # --------------------------------------------------

    metrics = {
        "global_median": calculate_metrics(
            y_test, global_baseline
        ),
        "road_duration_baseline": calculate_metrics(
            y_test, road_baseline
        ),
        "random_forest": calculate_metrics(
            y_test, predictions
        ),
    }

    for baseline_name in [
        "global_median",
        "road_duration_baseline",
    ]:

        baseline_mae = metrics[baseline_name]["MAE"]
        rf_mae = metrics["random_forest"]["MAE"]

        metrics[baseline_name]["mae_improvement_percent"] = float(
            (baseline_mae - rf_mae) / baseline_mae * 100
        )

    # --------------------------------------------------
    # 5. PER-ROAD EVALUATION
    # --------------------------------------------------

    per_road = {}

    for road in sorted(test["segment_id"].unique()):

        mask = test["segment_id"].to_numpy() == road

        per_road[road] = {
            "testing_observations": int(mask.sum()),
            "testing_episodes": int(
                test.loc[mask, "episode_id"].nunique()
            ),
            "random_forest": calculate_metrics(
                y_test.to_numpy()[mask],
                predictions[mask],
            ),
            "road_duration_baseline": calculate_metrics(
                y_test.to_numpy()[mask],
                road_baseline[mask],
            ),
        }

    # --------------------------------------------------
    # 6. FEATURE IMPORTANCE
    # --------------------------------------------------

    feature_names = (
        model.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    importances = (
        model.named_steps["regressor"]
        .feature_importances_
    )

    feature_importance = {
        str(name): float(value)
        for name, value in sorted(
            zip(feature_names, importances),
            key=lambda item: item[1],
            reverse=True,
        )
    }

    # --------------------------------------------------
    # 7. EPISODE-BALANCED MAE
    # --------------------------------------------------

    prediction_results = test[
        ["episode_id", "timestamp", "segment_id", TARGET]
    ].copy()

    prediction_results["rf_prediction"] = predictions
    prediction_results["road_baseline"] = road_baseline
    prediction_results["global_baseline"] = global_baseline

    prediction_results["rf_absolute_error"] = (
        prediction_results[TARGET]
        - prediction_results["rf_prediction"]
    ).abs()

    prediction_results["baseline_absolute_error"] = (
        prediction_results[TARGET]
        - prediction_results["road_baseline"]
    ).abs()

    episode_errors = prediction_results.groupby("episode_id").agg(
        rf_mae=("rf_absolute_error", "mean"),
        baseline_mae=("baseline_absolute_error", "mean"),
    )

    episode_balanced = {
        "random_forest_MAE": float(episode_errors["rf_mae"].mean()),
        "road_baseline_MAE": float(episode_errors["baseline_mae"].mean()),
        "number_of_episodes": len(episode_errors),
    }

    # --------------------------------------------------
    # 8. SAVE RESULTS
    # --------------------------------------------------

    evaluation = {
        "model": "RandomForestRegressor",
        "target": TARGET,
        "features": FEATURES,
        "training_source": DATASET_FILE.name,
        "synthetic_training_data": True,
        "start_threshold": 0.80,
        "recovery_threshold": 0.85,
        "split_method": "Chronological episode-level split",
        "cutoff": cutoff.isoformat(),
        "training_rows": len(train),
        "testing_rows": len(test),
        "training_episodes": len(train_episodes),
        "testing_episodes": len(test_episodes),
        "excluded_boundary_episodes": excluded_episodes,
        "metrics": metrics,
        "episode_balanced_metrics": episode_balanced,
        "per_road": per_road,
        "feature_importance": feature_importance,
    }

    joblib.dump(model, MODEL_FILE)

    prediction_results.to_csv(
        PREDICTIONS_FILE,
        index=False,
    )

    with open(EVALUATION_FILE, "w", encoding="utf-8") as file:
        json.dump(evaluation, file, indent=4)

    # --------------------------------------------------
    # 9. CONSOLE REPORT
    # --------------------------------------------------

    print("\n=== MODEL COMPARISON ===")

    for name, result in metrics.items():

        print(f"\n{name.upper()}")

        for key, value in result.items():
            print(f"  {key}: {value:.4f}")

    print("\n=== EPISODE-BALANCED EVALUATION ===")

    for name, value in episode_balanced.items():
        print(f"{name}: {value}")

    print("\n=== PER-ROAD RESULTS ===")

    for road, result in per_road.items():

        print(
            f"{road}: "
            f"RF MAE={result['random_forest']['MAE']:.2f} min, "
            f"baseline MAE={result['road_duration_baseline']['MAE']:.2f} min, "
            f"episodes={result['testing_episodes']}"
        )

    print("\n=== TOP 10 FEATURES ===")

    for name, importance in list(feature_importance.items())[:10]:
        print(f"{name}: {importance:.5f}")

    print("\nSaved model:", MODEL_FILE)
    print("Saved evaluation:", EVALUATION_FILE)
    print("Saved predictions:", PREDICTIONS_FILE)

    print("\n=== TRAINING COMPLETED ===")


if __name__ == "__main__":
    main()
