"""
config.py
Konfigurasi terpusat: nama kolom, kategori, dan lokasi file.

Urutan kategori di sini PENTING: OrdinalEncoder memakai urutan ini untuk
memetakan kategori -> angka, dan CategoricalNB memakai angka itu sebagai
indeks tabel probabilitas (likelihood). Dengan satu sumber kebenaran,
dataset, model, dan UI selalu konsisten.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "traffic_dataset.csv"
MODEL_PATH = BASE_DIR / "models" / "naive_bayes_traffic.joblib"

RANDOM_STATE = 42

# --- Koridor / lokasi ---
# Satu model Naive Bayes dilatih PER KORIDOR (lihat penjelasan di train_model.py).
# Tambah koridor baru: tambahkan di sini, di COORDS, dan di generate_dataset.LOCATION_BASE.
LOCATION_COL = "lokasi"
LOCATIONS = ["Cileunyi", "Buah Batu", "Pasteur", "Dago", "Kopo",
             "Soekarno-Hatta", "Setiabudi-Lembang", "Asia Afrika"]

# Koordinat PERKIRAAN titik tengah tiap koridor (hanya untuk menampilkan peta).
COORDS = {
    "Cileunyi":          (-6.9407, 107.7512),
    "Buah Batu":         (-6.9560, 107.6350),
    "Pasteur":           (-6.8940, 107.5960),
    "Dago":              (-6.8850, 107.6130),
    "Kopo":              (-6.9500, 107.5830),
    "Soekarno-Hatta":    (-6.9410, 107.6560),
    "Setiabudi-Lembang": (-6.8400, 107.6050),
    "Asia Afrika":       (-6.9210, 107.6070),
}

# --- Variabel independen (fitur X) ---
FEATURES = {
    "cuaca": ["Cerah", "Gerimis", "Hujan Deras"],
    "jenis_hari": ["Hari Kerja", "Akhir Pekan", "Libur Nasional"],
    "waktu": ["Pagi", "Siang", "Sore", "Malam"],
}
FEATURE_NAMES = list(FEATURES.keys())

# --- Variabel dependen (kelas / label Y) ---
TARGET = "status_lalu_lintas"
CLASSES = ["Lancar", "Padat Merayap", "Macet Total"]  # urutan tampilan

# Label tampilan yang lebih ramah untuk UI
FEATURE_LABELS = {
    "cuaca": "Cuaca",
    "jenis_hari": "Jenis Hari",
    "waktu": "Waktu",
}

# Skema lengkap; disimpan bersama model agar model usang terdeteksi otomatis.
SCHEMA = {"lokasi": LOCATIONS, **FEATURES}
