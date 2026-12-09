"""Train Versioned 16-Road Date-Based Traffic Forecaster (v2)."""

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import train_date_forecaster as base

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "synthetic_date_16roads_training.csv"
MODEL_FILE = BASE_DIR / "models" / "date_traffic_forecaster_16roads.joblib"
PREDICTION_FILE = BASE_DIR / "data" / "date_forecast_16roads_test_predictions.csv"
EVALUATION_FILE = BASE_DIR / "data" / "date_forecast_16roads_evaluation.json"
TIMEZONE = ZoneInfo("Asia/Jakarta")


def main():
    base.DATA_FILE = DATA_FILE
    df = base.load_dataset()
    train, test, test_start = base.chronological_split(df)

    X_train, y_train = train[base.FEATURES], train[base.TARGET]
    X_test, y_test = test[base.FEATURES], test[base.TARGET]

    baseline_predictions = base.predict_typical_day(train, test)
    baseline_metrics = base.calculate_metrics(y_test, baseline_predictions)

    model = base.create_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    rf_metrics = base.calculate_metrics(y_test, predictions)

    result = test[
        [
            "timestamp",
            "segment_id",
            "hour",
            "is_weekend",
            "is_national_holiday",
            "is_joint_leave",
            "event_nearby",
            base.TARGET,
        ]
    ].copy()
    result["typical_day_prediction"] = baseline_predictions
    result["random_forest_prediction"] = predictions
    result.to_csv(PREDICTION_FILE, index=False)

    per_segment = {}
    for seg_id, group in result.groupby("segment_id"):
        per_segment[seg_id] = {
            "typical_day": base.calculate_metrics(group[base.TARGET], group["typical_day_prediction"]),
            "random_forest": base.calculate_metrics(group[base.TARGET], group["random_forest_prediction"]),
        }

    improvement = (
        ((baseline_metrics["MAE"] - rf_metrics["MAE"]) / baseline_metrics["MAE"] * 100)
        if baseline_metrics["MAE"] > 0
        else 0.0
    )

    joblib.dump(model, MODEL_FILE)
    evaluation = {
        "version": "v2_16roads",
        "dataset": DATA_FILE.name,
        "dataset_type": "synthetic",
        "test_start": str(test_start),
        "training_rows": len(train),
        "testing_rows": len(test),
        "number_of_segments": int(df["segment_id"].nunique()),
        "models": {
            "typical_day": baseline_metrics,
            "random_forest": rf_metrics,
        },
        "mae_improvement_percent": float(improvement),
        "per_segment": per_segment,
        "trained_at": datetime.now(TIMEZONE).isoformat(),
    }
    EVALUATION_FILE.write_text(json.dumps(evaluation, indent=4), encoding="utf-8")

    print("\n=== 16-ROAD DATE-BASED OVERALL EVALUATION ===")
    print(f"  Typical-day MAE : {baseline_metrics['MAE']:.5f} | R2: {baseline_metrics['R2']:.5f}")
    print(f"  Random Forest MAE: {rf_metrics['MAE']:.5f} | R2: {rf_metrics['R2']:.5f} | Gain: {improvement:.2f}%")
    print("\n=== PER-ROAD MAE (16 ROADS) ===")
    for seg_id in sorted(per_segment):
        m = per_segment[seg_id]
        print(
            f"  {seg_id:<22} | Typical: {m['typical_day']['MAE']:.5f} | "
            f"RF: {m['random_forest']['MAE']:.5f} | R2: {m['random_forest']['R2']:.5f}"
        )


if __name__ == "__main__":
    main()
