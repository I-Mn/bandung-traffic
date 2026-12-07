
import json
from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"

REAL_DATA_FILE = DATA_DIR / "traffic_snapshots.csv"
OUTPUT_FILE = (
    DATA_DIR / "synthetic_traffic_multi_horizon_training.csv"
)
METADATA_FILE = (
    DATA_DIR / "synthetic_traffic_multi_horizon_metadata.json"
)

RANDOM_SEED = 42

DAYS = 28
INTERVAL_MINUTES = 15
MAX_HORIZON_MINUTES = 180

HORIZON_MINUTES = list(
    range(
        INTERVAL_MINUTES,
        MAX_HORIZON_MINUTES + 1,
        INTERVAL_MINUTES,
    )
)

INTERVALS_PER_DAY = (
    24 * 60 // INTERVAL_MINUTES
)

MAX_HORIZON_STEPS = (
    MAX_HORIZON_MINUTES // INTERVAL_MINUTES
)

START_DATE = "2026-01-05 00:00:00"


# ==========================================
# 2. ROAD CONFIGURATION
# ==========================================

SEGMENTS = {
    "djunjunan": {
        "name": "Dr. Djunjunan",
        "fallback_free_flow": 43,
        "morning_peak": 0.27,
        "evening_peak": 0.33,
        "weekend_peak": 0.08,
    },

    "buahbatu": {
        "name": "Buah Batu",
        "fallback_free_flow": 33,
        "morning_peak": 0.25,
        "evening_peak": 0.31,
        "weekend_peak": 0.12,
    },

    "setiabudi": {
        "name": "Dr. Setiabudi",
        "fallback_free_flow": 36,
        "morning_peak": 0.23,
        "evening_peak": 0.27,
        "weekend_peak": 0.24,
    },

    "amir_machmud": {
        "name": "Amir Machmud",
        "fallback_free_flow": 40,
        "morning_peak": 0.25,
        "evening_peak": 0.32,
        "weekend_peak": 0.09,
    },

    "cibiru": {
        "name": "Jalan Cibiru",
        "fallback_free_flow": 35,
        "morning_peak": 0.28,
        "evening_peak": 0.30,
        "weekend_peak": 0.10,
    },
}


# ==========================================
# 3. LOAD REAL FREE-FLOW REFERENCES
# ==========================================

def load_free_flow_speeds():

    speeds = {
        segment_id: profile["fallback_free_flow"]
        for segment_id, profile in SEGMENTS.items()
    }

    if not REAL_DATA_FILE.exists():
        print("Real snapshot file not found.")
        print("Using configured fallback speeds.")
        return speeds

    real_data = pd.read_csv(REAL_DATA_FILE)

    if "segment_id" not in real_data.columns:
        return speeds

    for segment_id in SEGMENTS:

        rows = real_data[
            real_data["segment_id"] == segment_id
        ]

        if rows.empty or "free_flow_speed" not in rows:
            continue

        values = pd.to_numeric(
            rows["free_flow_speed"],
            errors="coerce"
        ).dropna()

        if not values.empty and values.iloc[-1] > 0:

            speeds[segment_id] = float(values.iloc[-1])

    return speeds


# ==========================================
# 4. GENERATE SYNTHETIC WEATHER
# ==========================================

def generate_weather(rng, timestamps):

    n = len(timestamps)

    hours = (
        timestamps.hour
        + timestamps.minute / 60
    )

    # Daily temperature variation
    temperature = (
        23.5
        + 3.2 * np.sin(
            2 * np.pi * (hours - 8) / 24
        )
        + rng.normal(0, 0.8, n)
    )

    # Simulated rain episodes
    raining = np.zeros(n, dtype=bool)

    for i in range(n):

        if i == 0:
            raining[i] = rng.random() < 0.15

        elif raining[i - 1]:
            raining[i] = rng.random() < 0.72

        else:
            raining[i] = rng.random() < 0.012

    precipitation = np.zeros(n)

    precipitation[raining] = rng.gamma(
        shape=1.5,
        scale=0.7,
        size=raining.sum()
    )

    # Humidity
    humidity = (
        78
        - 1.6 * (temperature - 24)
        + raining * 10
        + rng.normal(0, 4, n)
    )

    humidity = np.clip(humidity, 45, 100)

    # Wind speed
    wind_speed = rng.gamma(
        shape=2,
        scale=1.1,
        size=n
    )

    wind_speed = np.clip(wind_speed, 0.2, 12)

    return {
        "temperature": temperature,
        "humidity": humidity,
        "precipitation": precipitation,
        "wind_speed": wind_speed,
    }


# ==========================================
# 5. SIMULATE TRAFFIC CONDITIONS
# ==========================================

def gaussian_peak(hours, center, width):

    return np.exp(
        -0.5 * ((hours - center) / width) ** 2
    )


def generate_traffic(
    rng,
    timestamps,
    weather,
    profile
):

    n = len(timestamps)

    hours = (
        timestamps.hour
        + timestamps.minute / 60
    )

    weekdays = timestamps.dayofweek

    is_weekend = (weekdays >= 5).astype(int)

    # Morning and evening traffic patterns
    morning = gaussian_peak(
        hours, center=7.75, width=1.4
    )

    evening = gaussian_peak(
        hours, center=17.5, width=1.6
    )

    midday = gaussian_peak(
        hours, center=13.0, width=2.5
    )

    weekday_traffic = (
        (1 - is_weekend)
        * (
            profile["morning_peak"] * morning
            + profile["evening_peak"] * evening
        )
    )

    weekend_traffic = (
        is_weekend
        * profile["weekend_peak"]
        * midday
    )

    # Weather impact
    rain_impact = np.minimum(
        0.18,
        weather["precipitation"] * 0.035
    )

    mean_speed_ratio = (
        0.99
        - weekday_traffic
        - weekend_traffic
        - rain_impact
    )

    # Temporally correlated traffic variation
    random_effect = np.zeros(n)

    state = 0.0

    for i in range(n):

        state = (
            0.78 * state
            + rng.normal(0, 0.035)
        )

        random_effect[i] = state

    speed_ratio = np.clip(
        mean_speed_ratio + random_effect,
        0.20,
        1.0
    )

    return speed_ratio, is_weekend


# ==========================================
# 6. BUILD ONE SEGMENT DATASET
# ==========================================

def build_segment_dataset(
    rng,
    segment_id,
    profile,
    free_flow_speed,
    timestamps,
    weather,
):

    speed_ratio, is_weekend = generate_traffic(
        rng,
        timestamps,
        weather,
        profile
    )

    hours = (
        timestamps.hour
        + timestamps.minute / 60
    )

    day_of_week = timestamps.dayofweek

    # Generate future targets for all horizons.
    future_targets = {}

    for horizon in HORIZON_MINUTES:

        steps = horizon // INTERVAL_MINUTES

        future_speed_ratio = np.roll(
            speed_ratio,
            -steps,
        )

        future_speed_ratio[-steps:] = np.nan

        future_targets[
            f"target_speed_ratio_{horizon}m"
        ] = future_speed_ratio

    # Actual time-based features
    hour_angle = 2 * np.pi * hours / 24

    day_angle = (
        2 * np.pi * day_of_week / 7
    )

    current_speed = (
        speed_ratio * free_flow_speed
    )

    frame = pd.DataFrame({

        "timestamp": timestamps,

        "is_synthetic": True,

        "segment_id": segment_id,
        "segment_name": profile["name"],

        "free_flow_speed": free_flow_speed,

        "current_speed": current_speed,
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
    })

    # Remove observations without a future target
    frame = frame.iloc[:-MAX_HORIZON_STEPS].copy()

    return frame


# ==========================================
# 7. MAIN GENERATOR
# ==========================================

def main():

    print("================================")
    print("SYNTHETIC TRAFFIC GENERATOR")
    print("================================")

    rng = np.random.default_rng(RANDOM_SEED)

    free_flow_speeds = load_free_flow_speeds()

    print("\nFree-flow speed references:")

    for segment_id, speed in free_flow_speeds.items():
        print(f"{segment_id}: {speed} km/h")

    timestamps = pd.date_range(
        start=START_DATE,
        periods=DAYS * INTERVALS_PER_DAY,
        freq=f"{INTERVAL_MINUTES}min",
        tz="Asia/Jakarta"
    )

    print("\nGenerating simulated weather...")

    weather = generate_weather(
        rng,
        timestamps
    )

    frames = []

    print("\nGenerating traffic conditions...")

    for segment_id, profile in SEGMENTS.items():

        print(f"Generating: {profile['name']}")

        frame = build_segment_dataset(
            rng=rng,
            segment_id=segment_id,
            profile=profile,
            free_flow_speed=free_flow_speeds[segment_id],
            timestamps=timestamps,
            weather=weather,
        )

        frames.append(frame)

    # Combine all road segments
    dataset = pd.concat(
        frames,
        ignore_index=True
    )

    dataset = dataset.sort_values(
        ["timestamp", "segment_id"]
    ).reset_index(drop=True)

    # Save dataset
    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # Dataset metadata
    metadata = {
        "dataset_type": "synthetic",
        "random_seed": RANDOM_SEED,
        "simulation_days": DAYS,
        "interval_minutes": INTERVAL_MINUTES,
        "prediction_horizons_minutes": HORIZON_MINUTES,
        "maximum_prediction_horizon_minutes": MAX_HORIZON_MINUTES,
        "number_of_segments": len(SEGMENTS),
        "total_observations": len(dataset),
        "synthetic_start": str(timestamps[0]),
        "synthetic_end": str(timestamps[-1]),
        "targets": [
            f"target_speed_ratio_{horizon}m"
            for horizon in HORIZON_MINUTES
        ],
        "limitations": [
            "Traffic data is simulated, not measured.",
            "Weather data is simulated.",
            "Traffic patterns are based on assumptions.",
            "Model performance on this dataset does not establish real-world accuracy."
        ]
    }

    with open(
        METADATA_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    # ======================================
    # 8. SUMMARY
    # ======================================

    print("\n================================")
    print("GENERATION COMPLETED")
    print("================================")

    print("Total observations:", len(dataset))
    print("Road segments:", dataset["segment_id"].nunique())

    print("\nObservations per segment:")

    print(
        dataset.groupby("segment_id").size()
    )

    print("\nSpeed ratio statistics:")

    print(
        dataset["current_speed_ratio"].describe()
    )

    print("\nTarget statistics:")

    print(
        dataset["target_speed_ratio_60m"].describe()
    )

    print("\nDataset saved to:", OUTPUT_FILE)
    print("Metadata saved to:", METADATA_FILE)


if __name__ == "__main__":
    main()
