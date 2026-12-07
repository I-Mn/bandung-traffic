
from pathlib import Path
import sys

import joblib
import pandas as pd

# Ensure the project root is importable when this
# script is executed from the scripts directory.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from multi_horizon_predictor import predict_multi_horizon


DATA_PATH = ROOT / "data" / "traffic_snapshots.csv"
MODEL_PATH = ROOT / "models" / "traffic_multi_horizon_forecaster.joblib"


def main():
    print("=== MULTI-HORIZON INFERENCE TEST ===")

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    # Load traffic observations.
    df = pd.read_csv(DATA_PATH)

    # Identify the most recent collection batch.
    batch_times = pd.to_datetime(
        df["batch_started_at"],
        utc=True,
        errors="coerce",
    )

    if batch_times.isna().all():
        raise ValueError("No valid collection timestamps found.")

    latest_index = batch_times.idxmax()
    latest_batch_id = df.loc[latest_index, "batch_id"]

    batch = df[df["batch_id"] == latest_batch_id].copy()

    # Keep the latest observation for each road.
    batch = (
        batch.sort_values("collected_at")
        .drop_duplicates("segment_id", keep="last")
    )

    print(f"\nLatest batch: {latest_batch_id}")
    print(f"Road observations: {len(batch)}")

    # Load trained model.
    print("\nLoading model...")
    model = joblib.load(MODEL_PATH)
    print("Model loaded successfully.")

    successful = 0

    for _, row in batch.iterrows():

        print("\n" + "=" * 55)
        print(f"Road: {row['segment_name']}")

        if (
            row["traffic_status"] != "success"
            or row["weather_status"] != "success"
        ):
            print("Skipped: traffic or weather data unavailable.")
            continue

        observation = {
            "id": row["segment_id"],
            "name": row["segment_name"],
            "collected_at": row["collected_at"],

            "traffic_ok": True,
            "weather_ok": True,

            "speed": row["current_speed"],
            "free_flow": row["free_flow_speed"],

            "temperature": row["temperature"],
            "humidity": row["humidity"],
            "precipitation": row["precipitation"],
            "wind": row["wind_speed"],
        }

        try:
            result = predict_multi_horizon(
                model,
                observation,
            )

            print(
                f"Current speed: {row['current_speed']} km/h"
            )
            print(
                f"Free-flow speed: {row['free_flow_speed']} km/h"
            )
            print(
                f"Current speed ratio: "
                f"{row['speed_ratio']:.3f}"
            )

            if result["input_was_clipped"]:
                print(
                    "Warning: Current speed ratio was clipped "
                    "to match the model input range."
                )

            print("\nPredictions:")

            for horizon, forecast in result["forecasts"].items():
                print(
                    f"+{horizon:3d} min | "
                    f"{forecast['time'].strftime('%H:%M')} | "
                    f"{forecast['speed']:.2f} km/h | "
                    f"ratio: {forecast['ratio']:.3f}"
                )

            successful += 1

        except Exception as error:
            print(f"Inference failed: {error}")

    print("\n" + "=" * 55)
    print(f"Successful predictions: {successful}/{len(batch)}")
    print("=== TEST COMPLETED ===")


if __name__ == "__main__":
    main()
