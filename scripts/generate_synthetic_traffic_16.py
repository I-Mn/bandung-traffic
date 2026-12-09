"""16-Road Synthetic Multi-Horizon Traffic Dataset Generator (v2)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_synthetic_traffic import (
    DAYS,
    HORIZON_MINUTES,
    INTERVAL_MINUTES,
    INTERVALS_PER_DAY,
    MAX_HORIZON_MINUTES,
    MAX_HORIZON_STEPS,
    RANDOM_SEED,
    START_DATE,
    gaussian_peak,
    generate_weather,
)
from scripts.road_profiles_16 import build_16_road_profiles

DATA_DIR = ROOT / "data"
OUTPUT_FILE = DATA_DIR / "synthetic_traffic_multi_horizon_16roads_training.csv"
METADATA_FILE = DATA_DIR / "synthetic_traffic_multi_horizon_16roads_metadata.json"


def generate_traffic_16(rng, timestamps, weather, profile):
    n = len(timestamps)
    hours = timestamps.hour + timestamps.minute / 60
    is_weekend = (timestamps.dayofweek >= 5).astype(int)

    morning = gaussian_peak(hours, center=7.75, width=1.4)
    evening = gaussian_peak(hours, center=17.5, width=1.6)
    midday = gaussian_peak(hours, center=13.0, width=2.5)

    weekday_traffic = (1 - is_weekend) * (
        profile["st_morning_peak"] * morning
        + profile["st_evening_peak"] * evening
    )
    weekend_traffic = is_weekend * profile["st_weekend_peak"] * midday
    rain_impact = np.minimum(0.18, weather["precipitation"] * 0.035)

    mean_speed_ratio = 0.99 - weekday_traffic - weekend_traffic - rain_impact

    random_effect = np.zeros(n)
    state = 0.0
    for i in range(n):
        state = 0.78 * state + rng.normal(0, 0.035)
        random_effect[i] = state

    speed_ratio = np.clip(mean_speed_ratio + random_effect, 0.20, 1.0)
    return speed_ratio, is_weekend


def main():
    rng = np.random.default_rng(RANDOM_SEED)
    profiles = build_16_road_profiles()
    timestamps = pd.date_range(
        start=START_DATE,
        periods=DAYS * INTERVALS_PER_DAY,
        freq=f"{INTERVAL_MINUTES}min",
        tz="Asia/Jakarta",
    )
    weather = generate_weather(rng, timestamps)

    frames = []
    for seg_id, profile in profiles.items():
        speed_ratio, is_weekend = generate_traffic_16(rng, timestamps, weather, profile)
        hours = timestamps.hour + timestamps.minute / 60
        day_of_week = timestamps.dayofweek
        free_flow = profile["free_flow_speed"]

        future_targets = {}
        for horizon in HORIZON_MINUTES:
            steps = horizon // INTERVAL_MINUTES
            shifted = np.roll(speed_ratio, -steps)
            shifted[-steps:] = np.nan
            future_targets[f"target_speed_ratio_{horizon}m"] = shifted

        hour_angle = 2 * np.pi * hours / 24
        day_angle = 2 * np.pi * day_of_week / 7

        frame = pd.DataFrame({
            "timestamp": timestamps,
            "is_synthetic": True,
            "segment_id": seg_id,
            "segment_name": profile["name"],
            "free_flow_speed": free_flow,
            "current_speed": speed_ratio * free_flow,
            "current_speed_ratio": speed_ratio,
            "hour_sin": np.sin(hour_angle),
            "hour_cos": np.cos(hour_angle),
            "day_of_week_sin": np.sin(day_angle),
            "day_of_week_cos": np.cos(day_angle),
            "is_weekend": is_weekend,
            "temperature": weather["temperature"],
            "humidity": weather["humidity"],
            "precipitation": weather["precipitation"],
            "wind_speed": weather["wind_speed"],
            **future_targets,
        }).iloc[:-MAX_HORIZON_STEPS].copy()
        frames.append(frame)

    dataset = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["timestamp", "segment_id"])
        .reset_index(drop=True)
    )
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(OUTPUT_FILE, index=False)

    metadata = {
        "version": "v2_16roads",
        "dataset_type": "synthetic",
        "random_seed": RANDOM_SEED,
        "simulation_days": DAYS,
        "interval_minutes": INTERVAL_MINUTES,
        "prediction_horizons_minutes": HORIZON_MINUTES,
        "number_of_segments": len(profiles),
        "segment_ids": list(profiles.keys()),
        "total_observations": len(dataset),
        "profile_assumptions": {
            seg_id: {
                "archetype": p["archetype"],
                "free_flow_speed": p["free_flow_speed"],
                "st_morning_peak": p["st_morning_peak"],
                "st_evening_peak": p["st_evening_peak"],
                "st_weekend_peak": p["st_weekend_peak"],
                "rationale": p["rationale"],
            }
            for seg_id, p in profiles.items()
        },
        "limitations": [
            "Traffic and weather observations are simulated.",
            "The 11 expanded roads use explicit archetype priors anchored to pilot roads.",
            "Free-flow speeds are calibrated from observed TomTom snapshots.",
            "Synthetic evaluation metrics do not establish real-world accuracy.",
        ],
    }
    METADATA_FILE.write_text(json.dumps(metadata, indent=4), encoding="utf-8")
    print(f"Saved 16-road dataset: {OUTPUT_FILE} ({len(dataset):,} rows, {dataset['segment_id'].nunique()} roads)")


if __name__ == "__main__":
    main()
