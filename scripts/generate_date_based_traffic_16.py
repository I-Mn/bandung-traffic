"""16-Road Date-Based Synthetic Traffic Dataset Generator (v2)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.generate_date_based_traffic as base_dt
from scripts.road_profiles_16 import build_16_road_profiles

DATA_DIR = ROOT / "data"
OUTPUT_FILE = DATA_DIR / "synthetic_date_16roads_training.csv"
EVENT_OUTPUT = DATA_DIR / "synthetic_local_events_16roads.csv"
CLIMATE_OUTPUT = DATA_DIR / "date_weather_climatology_16roads.csv"
METADATA_FILE = DATA_DIR / "synthetic_date_16roads_metadata.json"


def main():
    rng = np.random.default_rng(base_dt.RANDOM_SEED)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    profiles = build_16_road_profiles()
    base_dt.SEGMENTS = profiles

    holidays = base_dt.load_holidays()
    timestamps = pd.date_range(
        start=f"{base_dt.START_DATE} 00:00",
        end=f"{base_dt.END_DATE} 23:00",
        freq="h",
        tz=base_dt.TIMEZONE,
    )

    calendar = base_dt.create_calendar_features(timestamps, holidays)
    weather = base_dt.generate_weather(rng, timestamps)
    events = base_dt.generate_synthetic_events(rng)
    events.to_csv(EVENT_OUTPUT, index=False)

    frames = []
    for seg_id, profile in profiles.items():
        mapped_profile = {
            **profile,
            "morning_peak": profile["dt_morning_peak"],
            "evening_peak": profile["dt_evening_peak"],
            "weekend_peak": profile["dt_weekend_peak"],
            "holiday_tourism": profile["dt_holiday_tourism"],
        }
        event_features = base_dt.create_event_features(timestamps, seg_id, events)
        speed_ratio = base_dt.generate_traffic(
            rng,
            timestamps,
            calendar,
            weather,
            event_features,
            mapped_profile,
        )

        frame = pd.DataFrame({
            "timestamp": timestamps,
            "is_synthetic": True,
            "segment_id": seg_id,
            "segment_name": profile["name"],
            "free_flow_speed": profile["free_flow_speed"],
            "hour": timestamps.hour,
            "hour_sin": np.sin(2 * np.pi * timestamps.hour / 24),
            "hour_cos": np.cos(2 * np.pi * timestamps.hour / 24),
            "day_of_week": timestamps.dayofweek,
            "day_of_week_sin": np.sin(2 * np.pi * timestamps.dayofweek / 7),
            "day_of_week_cos": np.cos(2 * np.pi * timestamps.dayofweek / 7),
            "month": timestamps.month,
            "month_sin": np.sin(2 * np.pi * timestamps.month / 12),
            "month_cos": np.cos(2 * np.pi * timestamps.month / 12),
            **calendar,
            **weather.to_dict(orient="list"),
            **event_features.to_dict(orient="list"),
            "target_speed_ratio": speed_ratio,
        })
        frame["target_speed"] = frame["target_speed_ratio"] * frame["free_flow_speed"]
        frames.append(frame)

    dataset = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["timestamp", "segment_id"])
        .reset_index(drop=True)
    )
    dataset.to_csv(OUTPUT_FILE, index=False)

    climate = (
        dataset.groupby("month")[
            ["temperature", "humidity", "precipitation", "rain_probability", "wind_speed"]
        ]
        .mean()
        .reset_index()
    )
    climate.to_csv(CLIMATE_OUTPUT, index=False)

    metadata = {
        "version": "v2_16roads",
        "dataset_type": "synthetic",
        "random_seed": base_dt.RANDOM_SEED,
        "start_date": base_dt.START_DATE,
        "end_date": base_dt.END_DATE,
        "timezone": base_dt.TIMEZONE,
        "sampling_interval": "1 hour",
        "segments": len(profiles),
        "segment_ids": list(profiles.keys()),
        "timestamps": len(timestamps),
        "total_observations": len(dataset),
        "holiday_records": len(holidays),
        "synthetic_event_records": len(events),
        "profile_assumptions": {
            seg_id: {
                "archetype": p["archetype"],
                "free_flow_speed": p["free_flow_speed"],
                "dt_morning_peak": p["dt_morning_peak"],
                "dt_evening_peak": p["dt_evening_peak"],
                "dt_weekend_peak": p["dt_weekend_peak"],
                "dt_holiday_tourism": p["dt_holiday_tourism"],
                "rationale": p["rationale"],
            }
            for seg_id, p in profiles.items()
        },
        "limitations": [
            "Traffic, weather, and local event scenarios are simulated.",
            "Official holiday dates are loaded from indonesia_holidays.csv.",
            "The 11 expanded roads use explicit archetype priors anchored to pilot roads.",
            "Synthetic evaluation metrics do not establish real-world accuracy.",
        ],
    }
    METADATA_FILE.write_text(json.dumps(metadata, indent=4), encoding="utf-8")
    print(f"Saved 16-road date dataset: {OUTPUT_FILE} ({len(dataset):,} rows, {dataset['segment_id'].nunique()} roads)")


if __name__ == "__main__":
    main()
