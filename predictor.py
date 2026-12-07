"""
predictor.py
Lapisan inferensi: memuat model per koridor, memprediksi, dan MENJELASKAN
perhitungan Bayes langkah demi langkah (agar transparan saat presentasi).
"""
from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

import config
import train_model


@dataclass
class Explanation:
    """Rincian perhitungan Teorema Bayes untuk satu input pada satu koridor."""
    prior: pd.Series              # P(Y=k | koridor)
    likelihood: pd.DataFrame      # baris = kelas, kolom = P(fitur=nilai | Y=k, koridor)
    joint: pd.Series              # P(x|Y=k) * P(Y=k)   (pembilang Bayes)
    evidence: float               # P(x) = jumlah semua 'joint'
    posterior: pd.Series          # P(Y=k | x, koridor) = joint / evidence


class TrafficPredictor:
    def __init__(self, bundle: dict):
        self.models = bundle["models"]
        self.metrics = bundle["metrics"]

    # ------------------------------------------------------------------
    @classmethod
    def load_or_train(cls) -> "TrafficPredictor":
        """Muat artifact model; latih ulang jika belum ada atau skema berubah."""
        bundle = joblib.load(config.MODEL_PATH) if config.MODEL_PATH.exists() else None
        if bundle is None or bundle.get("schema") != config.SCHEMA:
            df = train_model.load_dataset()
            models, metrics = train_model.train_and_evaluate(df)
            train_model.save_artifact(models, metrics)
            bundle = joblib.load(config.MODEL_PATH)
        return cls(bundle)

    # ------------------------------------------------------------------
    @staticmethod
    def _make_frame(lokasi, cuaca, jenis_hari, waktu) -> pd.DataFrame:
        """Validasi input lalu bentuk DataFrame 1 baris untuk model koridor."""
        values = {"lokasi": lokasi, "cuaca": cuaca, "jenis_hari": jenis_hari, "waktu": waktu}
        if lokasi not in config.LOCATIONS:
            raise ValueError(f"Lokasi '{lokasi}' tidak dikenal.")
        for name in config.FEATURE_NAMES:
            if values[name] not in config.FEATURES[name]:
                raise ValueError(f"Nilai '{values[name]}' tidak valid untuk '{name}'.")
        return pd.DataFrame([[values[n] for n in config.FEATURE_NAMES]],
                            columns=config.FEATURE_NAMES)

    def predict_proba(self, lokasi: str, cuaca: str, jenis_hari: str, waktu: str) -> pd.Series:
        """Posterior P(Y=k | x, koridor) untuk tiap kelas, urutan = config.CLASSES."""
        x = self._make_frame(lokasi, cuaca, jenis_hari, waktu)
        pipe = self.models[lokasi]
        proba = pipe.predict_proba(x)[0]
        s = pd.Series(proba, index=pipe.named_steps["clf"].classes_)
        return s.reindex(config.CLASSES).fillna(0.0)

    def predict_all_locations(self, cuaca: str, jenis_hari: str, waktu: str) -> pd.DataFrame:
        """Posterior semua koridor untuk kondisi yang sama (baris = lokasi)."""
        rows = {loc: self.predict_proba(loc, cuaca, jenis_hari, waktu)
                for loc in config.LOCATIONS}
        return pd.DataFrame(rows).T[config.CLASSES]

    def explain(self, lokasi: str, cuaca: str, jenis_hari: str, waktu: str) -> Explanation:
        """
        Hitung ulang posterior SECARA MANUAL dari parameter model koridor.
        Hasilnya identik dengan predict_proba (diverifikasi di test).
        """
        x = self._make_frame(lokasi, cuaca, jenis_hari, waktu)
        pipe = self.models[lokasi]
        enc, clf = pipe.named_steps["enc"], pipe.named_steps["clf"]
        idx = enc.transform(x)[0].astype(int)         # indeks kategori tiap fitur

        prior = np.exp(clf.class_log_prior_)                       # P(Y=k | koridor)
        lik = np.column_stack([                                    # P(x_i | Y=k, koridor)
            np.exp(clf.feature_log_prob_[i][:, idx[i]])
            for i in range(len(config.FEATURE_NAMES))
        ])
        joint = prior * lik.prod(axis=1)      # asumsi naive: kalikan likelihood
        evidence = joint.sum()                # P(x)
        posterior = joint / evidence

        classes = list(clf.classes_)
        values = x.iloc[0].tolist()
        lik_df = pd.DataFrame(
            lik, index=classes,
            columns=[f"P({config.FEATURE_LABELS[n]}={v} | Y)"
                     for n, v in zip(config.FEATURE_NAMES, values)],
        )
        order = config.CLASSES
        return Explanation(
            prior=pd.Series(prior, index=classes).reindex(order),
            likelihood=lik_df.reindex(order),
            joint=pd.Series(joint, index=classes).reindex(order),
            evidence=float(evidence),
            posterior=pd.Series(posterior, index=classes).reindex(order),
        )
