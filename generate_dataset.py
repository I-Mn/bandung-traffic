"""
generate_dataset.py
Generator dataset dummy kemacetan (konteks: beberapa koridor di Bandung Raya, termasuk Cileunyi).

PRINSIP DESAIN (penting untuk presentasi)
-----------------------------------------
Dataset ini SINTETIS, bukan hasil pengamatan nyata. Agar distribusinya logis,
data dibangkitkan dengan proses generatif dua tahap:

1. Sampling fitur X (cuaca, jenis hari, waktu) dari distribusi marginal
   kategorikal yang masuk akal (mis. cerah lebih sering daripada hujan deras).

2. Sampling label Y (status lalu lintas) dari distribusi kategorikal
   P(Y | X) yang dibentuk lewat fungsi softmax atas "skor kemacetan":

        skor_k(x) = b_k + w_k,cuaca + w_k,hari + w_k,waktu + interaksi_k(x)
        P(Y=k | x) = exp(skor_k) / sum_j exp(skor_j)

   dengan 'Lancar' sebagai kelas acuan (skor = 0).

Ada suku INTERAKSI (mis. Hujan Deras + Sore + Akhir Pekan) yang sengaja
dibuat agar peluang Macet Total melonjak pada kombinasi tersebut. Ini
sekaligus menjadi bahan diskusi: Naive Bayes mengasumsikan fitur
independen bersyarat, sehingga efek interaksi hanya bisa didekati,
tidak ditangkap sempurna. Itu keterbatasan metode yang jujur untuk
dibahas saat presentasi.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import config

# ----------------------------------------------------------------------
# 1. Distribusi marginal fitur  P(X)
# ----------------------------------------------------------------------
FEATURE_PROBS = {
    # Tiap koridor diasumsikan sama sering diamati (seimbang).
    "lokasi": {k: 1 / len(config.LOCATIONS) for k in config.LOCATIONS},
    "cuaca": {"Cerah": 0.50, "Gerimis": 0.28, "Hujan Deras": 0.22},
    # Libur nasional dinaikkan dari proporsi kalender asli (~4%) menjadi 10%
    # agar kombinasi langka tetap punya cukup sampel.
    "jenis_hari": {"Hari Kerja": 0.60, "Akhir Pekan": 0.30, "Libur Nasional": 0.10},
    "waktu": {"Pagi": 0.25, "Siang": 0.25, "Sore": 0.25, "Malam": 0.25},
}

# ----------------------------------------------------------------------
# 2. Bobot skor (log-odds relatif terhadap 'Lancar')
#    Format: bobot[faktor][kategori] = (skor_padat_merayap, skor_macet_total)
# ----------------------------------------------------------------------
INTERCEPT = (-2.6, -2.8)

# Profil tiap koridor: (skor_padat, skor_macet) dasar. ASUMSI DUMMY - silakan
# ubah sesuai pengamatan Anda di lapangan.
LOCATION_BASE = {
    "Cileunyi":          (0.3, 0.3),   # simpul arus Bandung-Timur (Nagreg/Garut/Cirebon)
    "Buah Batu":         (0.5, 0.3),   # padat permukiman & komuter
    "Pasteur":           (0.6, 0.5),   # akses tol & pusat belanja
    "Dago":              (0.2, 0.1),
    "Kopo":              (0.4, 0.2),
    "Soekarno-Hatta":    (0.3, 0.2),   # jalur truk & komuter
    "Setiabudi-Lembang": (-0.2, 0.0),  # relatif lengang kecuali wisata
    "Asia Afrika":       (0.5, 0.3),   # pusat kota
}

# Kekuatan sinyal: pengali seluruh bobot faktor & interaksi (intercept tidak ikut).
# Makin besar -> pola makin tegas/kurang acak. Nilai 1.0 = bobot apa adanya.
SIGNAL_STRENGTH = 1.5

WEIGHTS = {
    "cuaca": {
        "Cerah":       (0.0, 0.0),
        "Gerimis":     (0.6, 0.5),
        "Hujan Deras": (1.0, 1.5),
    },
    "jenis_hari": {
        "Hari Kerja":     (0.6, 0.4),
        "Akhir Pekan":    (0.3, 0.3),
        "Libur Nasional": (0.7, 0.9),   # arus wisata/mudik lewat Cileunyi
    },
    "waktu": {
        "Pagi":  (1.0, 0.3),    # jam berangkat kerja/sekolah
        "Siang": (0.3, -0.4),
        "Sore":  (1.2, 0.9),    # jam pulang kerja
        "Malam": (-0.2, -0.8),
    },
}


def _location_interaction(lokasi: str, cuaca: str, hari: str, waktu: str) -> tuple[float, float]:
    """Karakter khas tiap koridor (efek yang hanya berlaku di lokasi tertentu)."""
    padat, macet = 0.0, 0.0
    rush = hari == "Hari Kerja" and waktu in ("Pagi", "Sore")
    leisure = hari in ("Akhir Pekan", "Libur Nasional")

    if lokasi == "Cileunyi":
        if leisure and waktu in ("Siang", "Sore"):
            macet += 0.6                      # arus wisata/mudik lewat Cileunyi
        if rush:
            padat += 0.2
    elif lokasi == "Buah Batu":
        if rush:
            macet += 0.4
    elif lokasi == "Pasteur":
        if rush:
            macet += 0.4
        if leisure and waktu in ("Siang", "Sore"):
            macet += 0.5                      # belanja/wisata + akses tol
    elif lokasi == "Dago":
        if leisure and waktu in ("Siang", "Sore"):
            macet += 0.7                      # wisata kuliner & kota
    elif lokasi == "Kopo":
        if rush:
            macet += 0.3
        if cuaca == "Hujan Deras":
            macet += 0.5                      # genangan
    elif lokasi == "Soekarno-Hatta":
        if rush:
            padat += 0.3
        if cuaca == "Hujan Deras":
            macet += 0.4
    elif lokasi == "Setiabudi-Lembang":
        if leisure and waktu in ("Siang", "Sore"):
            macet += 2.0                      # puncak arus wisata Lembang
            padat += 0.7
        if hari == "Hari Kerja":
            macet -= 0.3
    elif lokasi == "Asia Afrika":
        if leisure and waktu in ("Sore", "Malam"):
            macet += 0.6                      # keramaian pusat kota
    return padat, macet


def _interaction(cuaca: str, hari: str, waktu: str) -> tuple[float, float]:
    """Suku interaksi: efek gabungan yang lebih besar dari jumlah efek tunggal."""
    padat, macet = 0.0, 0.0

    # Hujan deras di jam pulang kerja -> jalan tergenang, kecepatan turun drastis
    if cuaca == "Hujan Deras" and waktu == "Sore":
        padat += 0.3
        macet += 1.0

    # Skenario utama tugas: Hujan Deras + Sore + Akhir Pekan
    # (arus wisata ke/dari Bandung bertemu hujan di jam sibuk)
    if cuaca == "Hujan Deras" and waktu == "Sore" and hari == "Akhir Pekan":
        macet += 1.4

    # Jam sibuk hari kerja (pagi & sore)
    if hari == "Hari Kerja" and waktu in ("Pagi", "Sore"):
        padat += 0.3
        macet += 0.5

    # Libur nasional siang-sore: puncak arus wisata
    if hari == "Libur Nasional" and waktu in ("Siang", "Sore"):
        macet += 0.6

    return padat, macet


def conditional_probs(lokasi: str, cuaca: str, hari: str, waktu: str) -> np.ndarray:
    """P(Y | X=x) 'kebenaran' pembangkit data, urutan = config.CLASSES."""
    s_padat, s_macet = INTERCEPT
    e_padat, e_macet = LOCATION_BASE[lokasi]   # efek koridor + faktor + interaksi (dikali SIGNAL_STRENGTH)
    for factor, value in (("cuaca", cuaca), ("jenis_hari", hari), ("waktu", waktu)):
        w_padat, w_macet = WEIGHTS[factor][value]
        e_padat += w_padat
        e_macet += w_macet
    for i_padat, i_macet in (_interaction(cuaca, hari, waktu),
                             _location_interaction(lokasi, cuaca, hari, waktu)):
        e_padat += i_padat
        e_macet += i_macet
    s_padat += SIGNAL_STRENGTH * e_padat
    s_macet += SIGNAL_STRENGTH * e_macet

    scores = np.array([0.0, s_padat, s_macet])  # Lancar, Padat Merayap, Macet Total
    scores -= scores.max()                       # stabilitas numerik
    expd = np.exp(scores)
    return expd / expd.sum()


def bayes_optimal_accuracy(lokasi: str | None = None) -> float:
    """
    Plafon akurasi teoretis: akurasi jika kita MENGETAHUI distribusi pembangkit
    P(Y|X) yang sebenarnya dan selalu menebak kelas dengan peluang tertinggi.
        Acc* = sum_x P(x) * max_k P(Y=k | x)
    Jika `lokasi` diisi, dihitung khusus untuk koridor itu.
    Tidak ada model yang bisa melampaui angka ini pada data sintetis ini,
    karena sisa kesalahannya adalah keacakan bawaan (irreducible error).
    """
    import itertools
    acc, mass = 0.0, 0.0
    locs = [lokasi] if lokasi else config.LOCATIONS
    for l, c, h, w in itertools.product(locs, *config.FEATURES.values()):
        p_x = (FEATURE_PROBS["lokasi"][l] * FEATURE_PROBS["cuaca"][c]
               * FEATURE_PROBS["jenis_hari"][h] * FEATURE_PROBS["waktu"][w])
        acc += p_x * conditional_probs(l, c, h, w).max()
        mass += p_x
    return float(acc / mass)


def generate_dataset(n_rows: int = 8000, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Bangkitkan dataset sebanyak n_rows baris."""
    if n_rows < 1000:
        raise ValueError("Minimal 1.000 baris sesuai kebutuhan tugas.")

    rng = np.random.default_rng(seed)

    # Tahap 1: sampling X ~ P(X)  (fitur diasumsikan independen saat dibangkitkan)
    data = {}
    for name, dist in FEATURE_PROBS.items():
        cats = list(dist.keys())
        probs = np.array(list(dist.values()))
        data[name] = rng.choice(cats, size=n_rows, p=probs / probs.sum())
    df = pd.DataFrame(data)[[config.LOCATION_COL] + config.FEATURE_NAMES]

    # Tahap 2: sampling Y ~ P(Y | X)
    labels = np.empty(n_rows, dtype=object)
    for i, row in enumerate(df.itertuples(index=False)):
        p = conditional_probs(row.lokasi, row.cuaca, row.jenis_hari, row.waktu)
        labels[i] = rng.choice(config.CLASSES, p=p)
    df[config.TARGET] = labels
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generator dataset kemacetan (dummy).")
    parser.add_argument("--rows", type=int, default=8000, help="Jumlah baris (min. 1000)")
    parser.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    args = parser.parse_args()

    df = generate_dataset(args.rows, args.seed)
    config.DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.DATA_PATH, index=False)

    print(f"Dataset tersimpan: {config.DATA_PATH}  ({len(df)} baris)")
    print("\nDistribusi kelas (prior empiris):")
    print(df[config.TARGET].value_counts(normalize=True).reindex(config.CLASSES).round(3))

    print("\nProporsi Macet Total per koridor:")
    print(df.groupby(config.LOCATION_COL)[config.TARGET].apply(lambda s: (s == "Macet Total").mean()).round(3))

    print("\nSanity check - skenario utama (Hujan Deras + Sore + Akhir Pekan):")
    sub = df[(df.cuaca == "Hujan Deras") & (df.waktu == "Sore") & (df.jenis_hari == "Akhir Pekan")]
    print(f"n = {len(sub)}")
    print(sub[config.TARGET].value_counts(normalize=True).reindex(config.CLASSES).round(3))


if __name__ == "__main__":
    main()
