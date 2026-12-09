"""Train Versioned 16-Road Multi-Horizon Short-Term Forecaster (v2)."""

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd

import train_multi_horizon_forecaster as base

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "synthetic_traffic_multi_horizon_16roads_training.csv"
MODEL_FILE = BASE_DIR / "models" / "traffic_multi_horizon_forecaster_16roads.joblib"
PREDICTION_FILE = BASE_DIR / "data" / "multi_horizon_forecast_16roads_test_predictions.csv"
EVALUATION_FILE = BASE_DIR / "data" / "multi_horizon_forecast_16roads_evaluation.json"
TIMEZONE = ZoneInfo("Asia/Jakarta")


def main():
    base.DATA_FILE = DATA_FILE
    df = base.load_dataset()
    train, test, test_start = base.chronological_split(df)

    X_train, y_train = train[base.FEATURES], train[base.TARGET_COLUMNS]
    X_test, y_test = test[base.FEATURES], test[base.TARGET_COLUMNS]

    baseline_predictions = np.repeat(
        X_test["current_speed_ratio"].to_numpy()[:, None],
        len(base.HORIZONS),
        axis=1,
    )

    model = base.create_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    result = test[["timestamp", "segment_id", "current_speed_ratio", *base.TARGET_COLUMNS]].copy()
    horizon_metrics = {}
    for index, horizon in enumerate(base.HORIZONS):
        target = y_test.iloc[:, index]
        rf_pred = predictions[:, index]
        base_pred = baseline_predictions[:, index]
        result[f"random_forest_prediction_{horizon}m"] = rf_pred
        result[f"persistence_prediction_{horizon}m"] = base_pred

        rf_m = base.calculate_metrics(target, rf_pred)
        base_m = base.calculate_metrics(target, base_pred)
        imp = ((base_m["MAE"] - rf_m["MAE"]) / base_m["MAE"] * 100) if base_m["MAE"] > 0 else 0.0
        horizon_metrics[str(horizon)] = {
            "horizon_minutes": horizon,
            "observations": len(target),
            "persistence": base_m,
            "random_forest": rf_m,
            "mae_improvement_percent": float(imp),
        }

    per_segment = {}
    for seg_id, group in result.groupby("segment_id"):
        per_segment[seg_id] = {}
        for horizon in base.HORIZONS:
            t = group[f"target_speed_ratio_{horizon}m"]
            per_segment[seg_id][str(horizon)] = {
                "observations": len(group),
                "persistence": base.calculate_metrics(t, group[f"persistence_prediction_{horizon}m"]),
                "random_forest": base.calculate_metrics(t, group[f"random_forest_prediction_{horizon}m"]),
            }

    result.to_csv(PREDICTION_FILE, index=False)
    joblib.dump(model, MODEL_FILE)

    evaluation = {
        "version": "v2_16roads",
        "dataset": DATA_FILE.name,
        "dataset_type": "synthetic",
        "split_method": "chronological_80_20_with_180_minute_purge",
        "test_start": str(test_start),
        "training_rows": len(train),
        "testing_rows": len(test),
        "number_of_segments": int(df["segment_id"].nunique()),
        "horizon_metrics": horizon_metrics,
        "per_segment": per_segment,
        "trained_at": datetime.now(TIMEZONE).isoformat(),
    }
    EVALUATION_FILE.write_text(json.dumps(evaluation, indent=4), encoding="utf-8")

    print("\n=== 16-ROAD SHORT-TERM EVALUATION (SELECTED HORIZONS) ===")
    for h in ["15", "60", "120", "180"]:
        m = horizon_metrics[h]
        print(
            f"  +{h:>3}m | Persistence MAE: {m['persistence']['MAE']:.4f} | "
            f"RF MAE: {m['random_forest']['MAE']:.4f} | R2: {m['random_forest']['R2']:.4f} | "
            f"Gain: {m['mae_improvement_percent']:.1f}%"
        )

    print("\n=== PER-ROAD +60m MAE (16 ROADS) ===")
    for seg_id in sorted(per_segment):
        m60 = per_segment[seg_id]["60"]
        print(
            f"  {seg_id:<22} | Persist: {m60['persistence']['MAE']:.4f} | "
            f"RF: {m60['random_forest']['MAE']:.4f} | R2: {m60['random_forest']['R2']:.4f}"
        )


if __name__ == "__main__":
    main()
