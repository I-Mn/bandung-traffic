"""Uji sederhana: python -m pytest test_model.py  (atau jalankan langsung)."""
import numpy as np

import config
from generate_dataset import generate_dataset
from predictor import TrafficPredictor


def test_dataset_size_and_columns():
    df = generate_dataset(1000)
    assert len(df) == 1000
    assert df.isna().sum().sum() == 0
    assert set(df["lokasi"]) == set(config.LOCATIONS)


def test_posterior_sums_to_one_and_matches_manual():
    p = TrafficPredictor.load_or_train()
    for combo in [("Cileunyi", "Hujan Deras", "Akhir Pekan", "Sore"),
                  ("Dago", "Cerah", "Hari Kerja", "Malam")]:
        proba = p.predict_proba(*combo)
        assert abs(proba.sum() - 1) < 1e-9
        assert np.allclose(proba.values, p.explain(*combo).posterior.values)


def test_all_locations_consistent_with_single_prediction():
    p = TrafficPredictor.load_or_train()
    allp = p.predict_all_locations("Hujan Deras", "Akhir Pekan", "Sore")
    for lokasi in config.LOCATIONS:
        single = p.predict_proba(lokasi, "Hujan Deras", "Akhir Pekan", "Sore")
        assert np.allclose(allp.loc[lokasi].values, single.values)


def test_logical_ordering():
    p = TrafficPredictor.load_or_train()
    worst = p.predict_proba("Cileunyi", "Hujan Deras", "Akhir Pekan", "Sore")["Macet Total"]
    best = p.predict_proba("Cileunyi", "Cerah", "Hari Kerja", "Malam")["Macet Total"]
    assert worst > best and worst > 0.5


if __name__ == "__main__":
    for fn in (test_dataset_size_and_columns, test_posterior_sums_to_one_and_matches_manual,
               test_all_locations_consistent_with_single_prediction, test_logical_ordering):
        fn()
    print("Semua uji lolos.")
