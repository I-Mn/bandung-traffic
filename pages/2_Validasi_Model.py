
"""
Model Validation Page

Displays:
- Synthetic dataset information
- Train/test configuration
- Persistence vs Random Forest
- Per-segment evaluation
- Feature importance
- Experiment limitations
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

EVALUATION_FILE = DATA_DIR / "forecast_evaluation.json"
METADATA_FILE = DATA_DIR / "synthetic_traffic_metadata.json"
DATASET_FILE = DATA_DIR / "synthetic_traffic_training.csv"
REAL_DATA_FILE = DATA_DIR / "traffic_snapshots.csv"

SEGMENT_NAMES = {
    "djunjunan": "Dr. Djunjunan",
    "buahbatu": "Buah Batu",
    "setiabudi": "Dr. Setiabudi",
    "amir_machmud": "Amir Machmud",
    "cibiru": "Jalan Cibiru",
}

FEATURE_NAMES = {
    "numeric__current_speed_ratio": "Current speed ratio",
    "numeric__current_speed": "Current speed",
    "numeric__free_flow_speed": "Free-flow speed",
    "numeric__hour_sin": "Time of day (sin)",
    "numeric__hour_cos": "Time of day (cos)",
    "numeric__day_of_week_sin": "Day of week (sin)",
    "numeric__day_of_week_cos": "Day of week (cos)",
    "numeric__is_weekend": "Weekend indicator",
    "numeric__temperature": "Temperature",
    "numeric__humidity": "Humidity",
    "numeric__precipitation": "Precipitation",
    "numeric__wind_speed": "Wind speed",
}


# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Validasi Model | Bandung Traffic",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Validasi Model Prediksi")
st.caption(
    "Pengujian dan evaluasi model prediksi kemacetan "
    "lalu lintas Bandung Raya."
)


# ==========================================
# 3. LOAD EXPERIMENT FILES
# ==========================================

def load_json(path):

    if not path.exists():
        return None

    with open(path, encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_dataset():

    if not DATASET_FILE.exists():
        return None

    return pd.read_csv(DATASET_FILE)


@st.cache_data
def load_real_data():

    if not REAL_DATA_FILE.exists():
        return None

    return pd.read_csv(REAL_DATA_FILE)


evaluation = load_json(EVALUATION_FILE)
metadata = load_json(METADATA_FILE)
dataset = load_dataset()
real_data = load_real_data()


if evaluation is None or metadata is None:
    st.error(
        "File evaluasi atau metadata tidak ditemukan. "
        "Jalankan train_forecaster.py dan "
        "generate_synthetic_traffic.py terlebih dahulu."
    )
    st.stop()


# ==========================================
# 4. DATASET INFORMATION
# ==========================================

st.header("1. Dataset Penelitian")

st.warning(
    """
    **Catatan metodologi**

    Model dilatih dan dievaluasi menggunakan data sintetis.
    Data lalu lintas aktual dari TomTom dan Open-Meteo
    digunakan secara terpisah untuk demonstrasi monitoring
    dan input prediksi, bukan sebagai data pengujian model.
    """
)

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Jumlah Observasi",
    f"{metadata['total_observations']:,}"
)

c2.metric(
    "Jumlah Koridor",
    metadata["number_of_segments"]
)

c3.metric(
    "Durasi Simulasi",
    f"{metadata['simulation_days']} hari"
)

c4.metric(
    "Interval Data",
    f"{metadata['interval_minutes']} menit"
)

st.markdown("### Karakteristik Dataset")

dataset_info = pd.DataFrame([
    {
        "Komponen": "Sumber data",
        "Nilai": "Data sintetis",
    },
    {
        "Komponen": "Periode simulasi",
        "Nilai": (
            f"{metadata['synthetic_start']} "
            f"sampai {metadata['synthetic_end']}"
        ),
    },
    {
        "Komponen": "Variabel target",
        "Nilai": "Speed ratio 60 menit ke depan",
    },
    {
        "Komponen": "Jenis permasalahan",
        "Nilai": "Regresi",
    },
    {
        "Komponen": "Algoritma utama",
        "Nilai": "Random Forest Regressor",
    },
])

st.dataframe(
    dataset_info,
    hide_index=True,
    use_container_width=True,
)

if dataset is not None:

    with st.expander("Lihat distribusi dataset"):

        st.write("Distribusi observasi per koridor")

        counts = (
            dataset["segment_id"]
            .value_counts()
            .rename(index=SEGMENT_NAMES)
        )

        st.bar_chart(counts)

        st.write("Distribusi target speed ratio")

        st.bar_chart(
            dataset["target_speed_ratio_60m"]
            .value_counts(bins=15)
            .sort_index()
        )

        st.write("Contoh data")

        st.dataframe(
            dataset.head(20),
            hide_index=True,
            use_container_width=True,
        )


# ==========================================
# 5. TRAINING CONFIGURATION
# ==========================================

st.divider()
st.header("2. Metodologi Pengujian")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Data Training",
    f"{evaluation['training_rows']:,}"
)

c2.metric(
    "Data Testing",
    f"{evaluation['testing_rows']:,}"
)

c3.metric(
    "Horizon Prediksi",
    f"{evaluation['prediction_horizon_minutes']} menit"
)

st.markdown("### Pembagian Data")

st.markdown(
    """
    Data dibagi secara kronologis berdasarkan waktu.

    - Training menggunakan observasi dari periode awal.
    - Testing menggunakan observasi dari periode berikutnya.
    - Target training harus selesai sebelum periode testing dimulai.

    Pendekatan ini mencegah penggunaan informasi masa depan
    dalam proses pelatihan.
    """
)

st.code(
    f"""
Metode: {evaluation['split_method']}
Awal periode testing: {evaluation['test_start']}

Training: {evaluation['training_rows']:,} observasi
Testing:  {evaluation['testing_rows']:,} observasi
""",
    language="text",
)


# ==========================================
# 6. MODEL COMPARISON
# ==========================================

st.divider()
st.header("3. Perbandingan Model")

persistence = evaluation["models"]["persistence"]
rf = evaluation["models"]["random_forest"]

comparison = pd.DataFrame({
    "Persistence": persistence,
    "Random Forest": rf,
}).T

comparison.index.name = "Model"

st.dataframe(
    comparison.style.format("{:.5f}"),
    use_container_width=True,
)

mae_improvement = (
    (persistence["MAE"] - rf["MAE"])
    / persistence["MAE"]
    * 100
)

st.subheader("Hasil Random Forest")

c1, c2, c3 = st.columns(3)

c1.metric(
    "MAE",
    f"{rf['MAE']:.5f}",
)

c2.metric(
    "RMSE",
    f"{rf['RMSE']:.5f}",
)

c3.metric(
    "R²",
    f"{rf['R2']:.4f}",
)

st.info(
    f"Pada test set sintetis, Random Forest memiliki MAE "
    f"{mae_improvement:.1f}% lebih rendah dibandingkan "
    f"Persistence baseline."
    if mae_improvement > 0
    else
    "Random Forest belum menunjukkan MAE yang lebih baik "
    "dibandingkan Persistence baseline."
)

st.markdown("""
**Penjelasan metrik:**

- **MAE:** Rata-rata besarnya kesalahan prediksi.
- **RMSE:** Besarnya kesalahan dengan penalti lebih tinggi
  untuk kesalahan yang besar.
- **R²:** Seberapa besar variasi target yang dapat dijelaskan
  oleh model dibandingkan prediksi menggunakan rata-rata target.

MAE dan RMSE semakin kecil semakin baik. R² semakin mendekati
1 semakin baik.
""")


# ==========================================
# 7. PER SEGMENT EVALUATION
# ==========================================

st.divider()
st.header("4. Evaluasi per Koridor")

segment_results = []

for segment_id, result in evaluation["per_segment"].items():

    segment_results.append({
        "Koridor": SEGMENT_NAMES.get(
            segment_id,
            segment_id
        ),

        "Persistence MAE": (
            result["persistence"]["MAE"]
        ),

        "Random Forest MAE": (
            result["random_forest"]["MAE"]
        ),

        "Persistence RMSE": (
            result["persistence"]["RMSE"]
        ),

        "Random Forest RMSE": (
            result["random_forest"]["RMSE"]
        ),
    })

segment_df = pd.DataFrame(segment_results)

st.dataframe(
    segment_df.style.format({
        "Persistence MAE": "{:.5f}",
        "Random Forest MAE": "{:.5f}",
        "Persistence RMSE": "{:.5f}",
        "Random Forest RMSE": "{:.5f}",
    }),
    hide_index=True,
    use_container_width=True,
)

st.markdown("### Perbandingan MAE")

chart = segment_df.set_index("Koridor")[[
    "Persistence MAE",
    "Random Forest MAE",
]]

st.bar_chart(chart)


# ==========================================
# 8. FEATURE IMPORTANCE
# ==========================================

st.divider()
st.header("5. Faktor yang Dipelajari Model")

importance = evaluation.get(
    "feature_importance",
    {}
)

importance_df = pd.DataFrame([
    {
        "Faktor": FEATURE_NAMES.get(
            name,
            name
        ),
        "Importance": value,
    }
    for name, value in importance.items()
])

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
)

st.caption(
    "Feature importance menunjukkan seberapa besar "
    "kontribusi relatif fitur dalam pembagian keputusan "
    "Random Forest. Nilai ini bukan hubungan sebab-akibat."
)

st.bar_chart(
    importance_df.set_index("Faktor")["Importance"]
)

st.dataframe(
    importance_df,
    hide_index=True,
    use_container_width=True,
)


# ==========================================
# 9. REAL DATA AVAILABILITY
# ==========================================

st.divider()
st.header("6. Ketersediaan Data Aktual")

if real_data is not None and not real_data.empty:

    c1, c2 = st.columns(2)

    c1.metric(
        "Observasi Aktual Terkumpul",
        f"{len(real_data):,}"
    )

    c2.metric(
        "Segmen Aktual",
        real_data["segment_id"].nunique()
    )

    st.caption(
        "Data ini diperoleh dari TomTom dan Open-Meteo. "
        "Data aktual belum digunakan untuk validasi "
        "akurasi forecasting karena jumlah observasinya "
        "belum memadai."
    )

else:

    st.info(
        "Belum terdapat data aktual yang tersimpan."
    )


# ==========================================
# 10. LIMITATIONS
# ==========================================

st.divider()
st.header("7. Batasan Penelitian")

st.warning(
    """
    1. Dataset training dan testing bersifat sintetis.
    2. Pola lalu lintas dihasilkan berdasarkan asumsi simulasi.
    3. Hasil evaluasi belum menunjukkan akurasi pada lalu lintas
       Bandung Raya yang sebenarnya.
    4. Penggunaan data aktual pada tahap ini terbatas pada
       monitoring dan input prediksi.
    5. Pengujian terhadap data historis aktual diperlukan untuk
       mengetahui kemampuan generalisasi model.
    """
)

st.caption(
    "Bandung Raya Traffic Forecasting System · "
    "Synthetic Model Validation"
)
