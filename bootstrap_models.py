"""Bootstrap synthetic datasets and trained models on a fresh clone."""

import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

STEPS = [
    (
        "16-road short-term dataset",
        BASE_DIR / "data" / "synthetic_traffic_multi_horizon_16roads_training.csv",
        [sys.executable, "scripts/generate_synthetic_traffic_16.py"],
    ),
    (
        "16-road short-term model",
        BASE_DIR / "models" / "traffic_multi_horizon_forecaster_16roads.joblib",
        [sys.executable, "train_multi_horizon_forecaster_16.py"],
    ),
    (
        "16-road date-based dataset",
        BASE_DIR / "data" / "synthetic_date_16roads_training.csv",
        [sys.executable, "scripts/generate_date_based_traffic_16.py"],
    ),
    (
        "16-road date-based model",
        BASE_DIR / "models" / "date_traffic_forecaster_16roads.joblib",
        [sys.executable, "train_date_forecaster_16.py"],
    ),
]

# Include experimental 5-road congestion duration model if its scripts exist
dur_gen = BASE_DIR / "scripts" / "generate_congestion_duration_dataset.py"
dur_train = BASE_DIR / "scripts" / "train_congestion_duration_forecaster.py"
if dur_gen.exists() and dur_train.exists():
    STEPS.extend([
        (
            "5-road congestion duration dataset",
            BASE_DIR / "data" / "synthetic_congestion_duration_training.csv",
            [sys.executable, str(dur_gen)],
        ),
        (
            "5-road congestion duration model",
            BASE_DIR / "models" / "congestion_duration_forecaster.joblib",
            [sys.executable, str(dur_train)],
        ),
    ])


def main():
    force = "--force" in sys.argv
    print("=== BANDUNG RAYA TRAFFIC MODEL BOOTSTRAP ===")
    for label, artifact, cmd in STEPS:
        if artifact.exists() and not force:
            print(f"[SKIP] {label} already exists: {artifact.name}")
            continue
        print(f"[RUN ] Building {label}...")
        subprocess.run(cmd, cwd=BASE_DIR, check=True)
    print("=== BOOTSTRAP COMPLETE ===")


if __name__ == "__main__":
    main()
