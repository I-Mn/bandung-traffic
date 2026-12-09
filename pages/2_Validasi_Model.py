"""\
Model Evaluation Page - Bandung Raya Traffic Forecasting

Shows evaluation for:
1. Short-term multi-horizon traffic forecasting
2. Date-based traffic forecasting
3. Congestion remaining-duration forecasting

All three models currently use synthetic training data. Real TomTom / Open-Meteo
observations are used for monitoring and inference demonstrations, not as a
real-world accuracy test set.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


# =========================================================
# 1. CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

MULTI_EVAL_V1_FILE = DATA_DIR / "multi_horizon_forecast_evaluation.json"
MULTI_EVAL_V2_FILE = DATA_DIR / "multi_horizon_forecast_16roads_evaluation.json"
DATE_EVAL_V1_FILE = DATA_DIR / "date_forecast_evaluation.json"
DATE_EVAL_V2_FILE = DATA_DIR / "date_forecast_16roads_evaluation.json"
DURATION_EVAL_FILE = DATA_DIR / "congestion_duration_evaluation.json"

MULTI_DATASET_V1_FILE = DATA_DIR / "synthetic_traffic_multi_horizon_training.csv"
MULTI_DATASET_V2_FILE = DATA_DIR / "synthetic_traffic_multi_horizon_16roads_training.csv"
DATE_DATASET_V1_FILE = DATA_DIR / "synthetic_date_training.csv"
DATE_DATASET_V2_FILE = DATA_DIR / "synthetic_date_16roads_training.csv"
DURATION_DATASET_FILE = DATA_DIR / "synthetic_congestion_duration_training.csv"
DURATION_EPISODES_FILE = DATA_DIR / "synthetic_congestion_episodes.csv"
DURATION_AUDIT_FILE = DATA_DIR / "congestion_duration_inference_audit.csv"
REAL_DATA_FILE = DATA_DIR / "traffic_snapshots.csv"

from scripts.road_profiles_16 import build_16_road_profiles

SEGMENT_NAMES = {
    seg_id: profile["name"]
    for seg_id, profile in build_16_road_profiles().items()
}


def build_multi_tables_from_eval(evaluation):
    horizon_rows = []
    for h_str, item in sorted(evaluation.get("horizon_metrics", {}).items(), key=lambda x: int(x[0])):
        base_m = item.get("persistence", {})
        rf_m = item.get("random_forest", {})
        horizon_rows.append({
            "Horizon (menit)": int(h_str),
            "Baseline MAE": float(base_m.get("MAE", 0.0)),
            "RF MAE": float(rf_m.get("MAE", 0.0)),
            "RF RMSE": float(rf_m.get("RMSE", 0.0)),
            "RF R2": float(rf_m.get("R2", 0.0)),
            "Perbaikan MAE (%)": float(item.get("mae_improvement_percent", 0.0)),
        })

    road_rows = []
    for seg_id in sorted(evaluation.get("per_segment", {})):
        seg_data = evaluation["per_segment"][seg_id]
        for h in [15, 60, 120, 180]:
            h_item = seg_data.get(str(h))
            if not h_item:
                continue
            b_mae = float(h_item["persistence"]["MAE"])
            r_mae = float(h_item["random_forest"]["MAE"])
            imp = ((b_mae - r_mae) / b_mae * 100) if b_mae > 0 else 0.0
            road_rows.append({
                "Koridor": SEGMENT_NAMES.get(seg_id, seg_id),
                "Horizon": h,
                "Baseline MAE": b_mae,
                "RF MAE": r_mae,
                "RF R2": float(h_item["random_forest"]["R2"]),
                "Perbaikan (%)": imp,
            })
    return pd.DataFrame(horizon_rows), pd.DataFrame(road_rows)


def build_date_per_road_from_eval(evaluation):
    rows = []
    for seg_id in sorted(evaluation.get("per_segment", {})):
        item = evaluation["per_segment"][seg_id]
        t_mae = float(item["typical_day"]["MAE"])
        r_mae = float(item["random_forest"]["MAE"])
        imp = ((t_mae - r_mae) / t_mae * 100) if t_mae > 0 else 0.0
        rows.append({
            "Koridor": SEGMENT_NAMES.get(seg_id, seg_id),
            "Typical-day MAE": t_mae,
            "RF MAE": r_mae,
            "RF R2": float(item["random_forest"]["R2"]),
            "Perbaikan (%)": imp,
        })
    return pd.DataFrame(rows)

# Latest multi-horizon results from the chronological synthetic test set.
# These values are kept visible even if the evaluation JSON schema changes.
MULTI_HORIZON_RESULTS = pd.DataFrame([
    {"Horizon (menit)": 15,  "Baseline MAE": 0.02548, "RF MAE": 0.02470, "RF RMSE": 0.03291, "RF R²": 0.88770, "Perbaikan MAE (%)": 3.07},
    {"Horizon (menit)": 30,  "Baseline MAE": 0.03625, "RF MAE": 0.03068, "RF RMSE": 0.04025, "RF R²": 0.83074, "Perbaikan MAE (%)": 15.38},
    {"Horizon (menit)": 45,  "Baseline MAE": 0.04511, "RF MAE": 0.03389, "RF RMSE": 0.04400, "RF R²": 0.79593, "Perbaikan MAE (%)": 24.89},
    {"Horizon (menit)": 60,  "Baseline MAE": 0.05330, "RF MAE": 0.03588, "RF RMSE": 0.04614, "RF R²": 0.77381, "Perbaikan MAE (%)": 32.69},
    {"Horizon (menit)": 75,  "Baseline MAE": 0.06047, "RF MAE": 0.03686, "RF RMSE": 0.04749, "RF R²": 0.75863, "Perbaikan MAE (%)": 39.04},
    {"Horizon (menit)": 90,  "Baseline MAE": 0.06745, "RF MAE": 0.03769, "RF RMSE": 0.04821, "RF R²": 0.74973, "Perbaikan MAE (%)": 44.12},
    {"Horizon (menit)": 105, "Baseline MAE": 0.07412, "RF MAE": 0.03830, "RF RMSE": 0.04903, "RF R²": 0.74000, "Perbaikan MAE (%)": 48.32},
    {"Horizon (menit)": 120, "Baseline MAE": 0.08013, "RF MAE": 0.03844, "RF RMSE": 0.04938, "RF R²": 0.73557, "Perbaikan MAE (%)": 52.03},
    {"Horizon (menit)": 135, "Baseline MAE": 0.08558, "RF MAE": 0.03877, "RF RMSE": 0.04965, "RF R²": 0.73240, "Perbaikan MAE (%)": 54.70},
    {"Horizon (menit)": 150, "Baseline MAE": 0.09089, "RF MAE": 0.03875, "RF RMSE": 0.04986, "RF R²": 0.73028, "Perbaikan MAE (%)": 57.36},
    {"Horizon (menit)": 165, "Baseline MAE": 0.09573, "RF MAE": 0.03908, "RF RMSE": 0.05001, "RF R²": 0.72869, "Perbaikan MAE (%)": 59.18},
    {"Horizon (menit)": 180, "Baseline MAE": 0.09984, "RF MAE": 0.03920, "RF RMSE": 0.05014, "RF R²": 0.72729, "Perbaikan MAE (%)": 60.73},
])

MULTI_FEATURE_IMPORTANCE = {
    "Current speed ratio": 0.35588,
    "Hour (cos)": 0.26632,
    "Hour (sin)": 0.19043,
    "Weekend indicator": 0.04865,
    "Day of week (sin)": 0.04525,
    "Temperature": 0.03047,
    "Current speed": 0.01629,
    "Setiabudi segment indicator": 0.01162,
    "Humidity": 0.01074,
    "Wind speed": 0.01019,
}

MULTI_PER_ROAD = pd.DataFrame([
    {"Koridor": "Amir Machmud", "Horizon": 15, "Baseline MAE": 0.02536, "RF MAE": 0.02425, "RF R²": 0.89885, "Perbaikan (%)": 4.39},
    {"Koridor": "Amir Machmud", "Horizon": 60, "Baseline MAE": 0.05407, "RF MAE": 0.03551, "RF R²": 0.79850, "Perbaikan (%)": 34.32},
    {"Koridor": "Amir Machmud", "Horizon": 120, "Baseline MAE": 0.08082, "RF MAE": 0.03862, "RF R²": 0.76269, "Perbaikan (%)": 52.21},
    {"Koridor": "Amir Machmud", "Horizon": 180, "Baseline MAE": 0.10239, "RF MAE": 0.03994, "RF R²": 0.75224, "Perbaikan (%)": 60.99},
    {"Koridor": "Buah Batu", "Horizon": 15, "Baseline MAE": 0.02482, "RF MAE": 0.02386, "RF R²": 0.88923, "Perbaikan (%)": 3.89},
    {"Koridor": "Buah Batu", "Horizon": 60, "Baseline MAE": 0.05161, "RF MAE": 0.03408, "RF R²": 0.78612, "Perbaikan (%)": 33.96},
    {"Koridor": "Buah Batu", "Horizon": 120, "Baseline MAE": 0.07863, "RF MAE": 0.03657, "RF R²": 0.74453, "Perbaikan (%)": 53.50},
    {"Koridor": "Buah Batu", "Horizon": 180, "Baseline MAE": 0.09648, "RF MAE": 0.03711, "RF R²": 0.74052, "Perbaikan (%)": 61.53},
    {"Koridor": "Jalan Cibiru", "Horizon": 15, "Baseline MAE": 0.02519, "RF MAE": 0.02515, "RF R²": 0.87363, "Perbaikan (%)": 0.14},
    {"Koridor": "Jalan Cibiru", "Horizon": 60, "Baseline MAE": 0.05280, "RF MAE": 0.03755, "RF R²": 0.74077, "Perbaikan (%)": 28.88},
    {"Koridor": "Jalan Cibiru", "Horizon": 120, "Baseline MAE": 0.08072, "RF MAE": 0.04078, "RF R²": 0.68909, "Perbaikan (%)": 49.47},
    {"Koridor": "Jalan Cibiru", "Horizon": 180, "Baseline MAE": 0.10020, "RF MAE": 0.04139, "RF R²": 0.67982, "Perbaikan (%)": 58.69},
    {"Koridor": "Dr. Djunjunan", "Horizon": 15, "Baseline MAE": 0.02570, "RF MAE": 0.02507, "RF R²": 0.89878, "Perbaikan (%)": 2.43},
    {"Koridor": "Dr. Djunjunan", "Horizon": 60, "Baseline MAE": 0.05395, "RF MAE": 0.03560, "RF R²": 0.79721, "Perbaikan (%)": 34.00},
    {"Koridor": "Dr. Djunjunan", "Horizon": 120, "Baseline MAE": 0.08166, "RF MAE": 0.03728, "RF R²": 0.77042, "Perbaikan (%)": 54.35},
    {"Koridor": "Dr. Djunjunan", "Horizon": 180, "Baseline MAE": 0.10263, "RF MAE": 0.03744, "RF R²": 0.76402, "Perbaikan (%)": 63.52},
    {"Koridor": "Dr. Setiabudi", "Horizon": 15, "Baseline MAE": 0.02634, "RF MAE": 0.02517, "RF R²": 0.87215, "Perbaikan (%)": 4.44},
    {"Koridor": "Dr. Setiabudi", "Horizon": 60, "Baseline MAE": 0.05408, "RF MAE": 0.03663, "RF R²": 0.73380, "Perbaikan (%)": 32.27},
    {"Koridor": "Dr. Setiabudi", "Horizon": 120, "Baseline MAE": 0.07881, "RF MAE": 0.03895, "RF R²": 0.69822, "Perbaikan (%)": 50.58},
    {"Koridor": "Dr. Setiabudi", "Horizon": 180, "Baseline MAE": 0.09752, "RF MAE": 0.04013, "RF R²": 0.68697, "Perbaikan (%)": 58.85},
])

DATE_METRICS = {
    "Typical-day baseline": {"MAE": 0.03539, "RMSE": 0.04476, "R²": 0.77811},
    "Random Forest": {"MAE": 0.03038, "RMSE": 0.03790, "R²": 0.84093},
}

DATE_FEATURE_IMPORTANCE = {
    "Hour (cos)": 0.40819,
    "Day of week (sin)": 0.12801,
    "Hour (sin)": 0.10511,
    "Precipitation": 0.08323,
    "Weekend": 0.07345,
    "National holiday": 0.05773,
    "Collective leave": 0.03224,
    "Setiabudi segment indicator": 0.02669,
    "Temperature": 0.01514,
    "Humidity": 0.01422,
}

DATE_SPECIAL_CONDITIONS = pd.DataFrame([
    {"Kondisi": "Hari libur nasional", "Observasi": 480, "Baseline MAE": 0.03824, "RF MAE": 0.03307, "Baseline R²": 0.8061, "RF R²": 0.8561},
    {"Kondisi": "Cuti bersama", "Observasi": 120, "Baseline MAE": 0.04465, "RF MAE": 0.03622, "Baseline R²": 0.3937, "RF R²": 0.5881},
    {"Kondisi": "Event lokal sintetis", "Observasi": 52, "Baseline MAE": 0.03749, "RF MAE": 0.02837, "Baseline R²": 0.7588, "RF R²": 0.8477},
])


# =========================================================
# 2. HELPERS
# =========================================================

@st.cache_data(show_spinner=False)
def load_json(path_string):
    path = Path(path_string)
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return None


@st.cache_data(show_spinner=False)
def load_csv(path_string):
    path = Path(path_string)
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError):
        return None


def show_feature_importance(values, heading="Feature importance"):
    if not values:
        st.info("Feature importance belum tersedia.")
        return
    frame = pd.DataFrame(
        [{"Fitur": key, "Importance": float(value)} for key, value in values.items()]
    ).sort_values("Importance", ascending=False)
    st.markdown(f"#### {heading}")
    st.bar_chart(frame.set_index("Fitur")["Importance"])
    st.dataframe(
        frame.style.format({"Importance": "{:.5f}"}),
        hide_index=True,
        use_container_width=True,
    )


def show_metric_row(values):
    columns = st.columns(len(values))
    for column, (label, value, help_text) in zip(columns, values):
        column.metric(label, value, help=help_text)


def duration_metric(evaluation, model_name, metric_name):
    try:
        return float(evaluation["metrics"][model_name][metric_name])
    except (KeyError, TypeError, ValueError):
        return None


# =========================================================
# 3. PAGE HEADER
# =========================================================

st.set_page_config(
    page_title="Evaluasi Model | Bandung Traffic",
    page_icon="📊",
    layout="wide",
)

st.title("Evaluasi Model Prediksi Lalu Lintas")
st.caption(
    "Evaluasi tiga model forecasting Bandung Raya menggunakan data sintetis."
)

st.warning(
    "**Batasan validasi:** ketiga model dilatih dan diuji menggunakan data sintetis. "
    "Data aktual TomTom dan Open-Meteo digunakan untuk monitoring serta pengujian "
    "jalur inference, bukan untuk mengukur akurasi dunia nyata."
)

model_version = st.radio(
    "Versi model yang dievaluasi",
    ["v2 — 16 Koridor (Aktif)", "v1 — 5 Koridor (Baseline)"],
    horizontal=True,
    key="validation_model_version",
)
is_v2 = model_version.startswith("v2")

# Summary cards
show_metric_row([
    ("Model forecasting", "3", "Short-term, date-based, dan durasi kemacetan"),
    (
        "Koridor dimodelkan",
        "16 (ST & Date) / 5 (Durasi)" if is_v2 else "5 (Pilot)",
        "Cakupan ruas jalan pada versi model terpilih",
    ),
    ("Horizon short-term", "15–180 menit", "Interval prediksi setiap 15 menit"),
    ("Durasi congestion MAE", "27,81 menit", "Hasil test set sintetis 5 koridor perintis"),
])

short_tab, date_tab, duration_tab, methodology_tab = st.tabs([
    "Short-term forecasting",
    "Date-based forecasting",
    "Congestion duration",
    "Metodologi & batasan",
])


# =========================================================
# 4. SHORT-TERM MULTI-HORIZON MODEL
# =========================================================

with short_tab:
    st.header("1. Prediksi lalu lintas jangka pendek")
    st.write(
        "Satu observasi kondisi lalu lintas dan cuaca saat ini digunakan untuk "
        "memprediksi speed ratio pada 12 horizon, dari 15 sampai 180 menit. "
        "Prediksi tiap horizon dihasilkan langsung dari snapshot yang sama, "
        "bukan secara autoregresif dari prediksi horizon sebelumnya."
    )

    eval_path = MULTI_EVAL_V2_FILE if is_v2 else MULTI_EVAL_V1_FILE
    data_path = MULTI_DATASET_V2_FILE if is_v2 else MULTI_DATASET_V1_FILE
    multi_metadata = load_json(str(eval_path))
    multi_dataset = load_csv(str(data_path))

    if is_v2 and multi_metadata is not None:
        horizon_df, per_road_df = build_multi_tables_from_eval(multi_metadata)
        r2_col = "RF R2"
        total_obs = len(multi_dataset) if multi_dataset is not None else (
            multi_metadata.get("training_rows", 34048) + multi_metadata.get("testing_rows", 8576)
        )
        train_rows = multi_metadata.get("training_rows", 34048)
        test_rows = multi_metadata.get("testing_rows", 8576)
        min_gain = horizon_df["Perbaikan MAE (%)"].min()
        max_gain = horizon_df["Perbaikan MAE (%)"].max()
        summary_note = (
            f"Pada versi 16 koridor (v2), Random Forest mengungguli persistence baseline di seluruh "
            f"12 horizon dengan pengurangan MAE sebesar {min_gain:.2f}% (15 menit) hingga {max_gain:.2f}% (180 menit)."
        )
    else:
        horizon_df = MULTI_HORIZON_RESULTS
        per_road_df = MULTI_PER_ROAD
        r2_col = [c for c in MULTI_HORIZON_RESULTS.columns if c.startswith("RF R")][0]
        total_obs, train_rows, test_rows = 13380, 10640, 2680
        summary_note = (
            "Random Forest memiliki MAE lebih rendah daripada persistence baseline "
            "pada seluruh 12 horizon. Perbaikan MAE berkisar dari 3,07% pada 15 menit "
            "hingga 60,73% pada 180 menit. Ini adalah pengurangan error, bukan persentase akurasi."
        )

    show_metric_row([
        ("Observasi sintetis", f"{total_obs:,}", "Dataset multi-horizon"),
        ("Training", f"{train_rows:,}", "Pembagian kronologis dengan purge 180 menit"),
        ("Testing", f"{test_rows:,}", "Periode setelah data training"),
        ("Jumlah horizon", "12", "15 menit hingga 180 menit"),
    ])

    st.markdown("### Perbandingan pada seluruh horizon")
    st.caption(
        "Baseline persistence mempertahankan speed ratio saat ini sebagai prediksi. "
        "MAE lebih rendah dan R2 lebih tinggi menunjukkan hasil yang lebih baik."
    )

    chart_data = horizon_df.set_index("Horizon (menit)")[["Baseline MAE", "RF MAE"]]
    st.line_chart(chart_data)

    st.dataframe(
        horizon_df.style.format({
            "Baseline MAE": "{:.5f}",
            "RF MAE": "{:.5f}",
            "RF RMSE": "{:.5f}",
            r2_col: "{:.4f}",
            "Perbaikan MAE (%)": "{:.2f}%",
        }),
        hide_index=True,
        use_container_width=True,
    )

    st.info(summary_note)

    st.markdown("### Evaluasi pada setiap koridor")
    st.caption("Hasil berikut ditampilkan untuk empat horizon representatif (15, 60, 120, dan 180 menit).")
    road_r2_col = [c for c in per_road_df.columns if c.startswith("RF R")][0]
    st.dataframe(
        per_road_df.style.format({
            "Baseline MAE": "{:.5f}",
            "RF MAE": "{:.5f}",
            road_r2_col: "{:.4f}",
            "Perbaikan (%)": "{:.2f}%",
        }),
        hide_index=True,
        use_container_width=True,
    )

    st.warning(
        "Pada horizon sangat pendek (15 menit), keunggulan Random Forest atas persistence relatif kecil "
        "karena autokorelasi lalu lintas jangka pendek masih tinggi."
    )

    if not is_v2:
        show_feature_importance(MULTI_FEATURE_IMPORTANCE, "Faktor yang dipelajari model")

    if multi_dataset is not None:
        with st.expander("Informasi dan contoh dataset training"):
            st.write(
                f"Jumlah baris: {len(multi_dataset):,} · "
                f"Jumlah koridor: {multi_dataset['segment_id'].nunique()}"
            )
            st.dataframe(multi_dataset.head(20), hide_index=True, use_container_width=True)
    else:
        st.info(f"Dataset tidak ditemukan: {data_path.name}")

    if multi_metadata is not None:
        with st.expander("Metadata evaluasi multi-horizon"):
            st.json(multi_metadata)


# =========================================================
# 5. DATE-BASED MODEL
# =========================================================

with date_tab:
    st.header("2. Prediksi lalu lintas berdasarkan tanggal")
    st.write(
        "Model memperkirakan speed ratio pada tanggal dan waktu yang dipilih "
        "dengan mempertimbangkan pola waktu, hari, cuaca, kalender libur, dan "
        "fitur event lokal sintetis."
    )

    date_eval_path = DATE_EVAL_V2_FILE if is_v2 else DATE_EVAL_V1_FILE
    date_data_path = DATE_DATASET_V2_FILE if is_v2 else DATE_DATASET_V1_FILE
    date_evaluation = load_json(str(date_eval_path))
    date_dataset = load_csv(str(date_data_path))

    if is_v2 and date_evaluation is not None:
        models_block = date_evaluation.get("models", {})
        td_m = models_block.get("typical_day", {})
        rf_m = models_block.get("random_forest", {})
        total_date_obs = date_evaluation.get("training_rows", 224256) + date_evaluation.get("testing_rows", 56064)
        train_date_rows = date_evaluation.get("training_rows", 224256)
        test_date_rows = date_evaluation.get("testing_rows", 56064)
        gain_pct = float(date_evaluation.get("mae_improvement_percent", 13.0))
        date_comparison = pd.DataFrame({
            "Typical-day baseline": {"MAE": td_m.get("MAE", 0.03573), "RMSE": td_m.get("RMSE", 0.0), "R2": td_m.get("R2", 0.74080)},
            "Random Forest": {"MAE": rf_m.get("MAE", 0.03109), "RMSE": rf_m.get("RMSE", 0.0), "R2": rf_m.get("R2", 0.80753)},
        }).T
        date_r2_col = "R2"
        date_note = (
            f"Pada test set sintetis 16 koridor (v2), Random Forest menghasilkan MAE {rf_m.get('MAE', 0.03109):.5f} "
            f"dan R2 {rf_m.get('R2', 0.80753):.5f} ({gain_pct:.2f}% lebih rendah dibandingkan typical-day baseline)."
        )
    else:
        total_date_obs, train_date_rows, test_date_rows, gain_pct = 87600, 70080, 17520, 14.16
        date_comparison = pd.DataFrame(DATE_METRICS).T
        date_r2_col = [c for c in date_comparison.columns if c.startswith("R") and c != "RMSE"][0]
        date_note = (
            "Pada test set sintetis, Random Forest menghasilkan MAE 0,03038 dan R2 0,84093. "
            "MAE-nya 14,16% lebih rendah dibandingkan typical-day baseline."
        )

    date_comparison.index.name = "Model"

    show_metric_row([
        ("Observasi sintetis", f"{total_date_obs:,}", "Simulasi per jam selama dua tahun"),
        ("Training", f"{train_date_rows:,}", "Pembagian kronologis"),
        ("Testing", f"{test_date_rows:,}", "Periode testing kronologis"),
        ("Perbaikan MAE", f"{gain_pct:.2f}%", "Random Forest dibanding typical-day baseline"),
    ])

    st.markdown("### Perbandingan model")
    st.dataframe(
        date_comparison.style.format({
            "MAE": "{:.5f}",
            "RMSE": "{:.5f}",
            date_r2_col: "{:.5f}",
        }),
        use_container_width=True,
    )

    date_chart = date_comparison[["MAE", "RMSE"]]
    st.bar_chart(date_chart)

    st.info(date_note)

    if is_v2 and date_evaluation is not None and "per_segment" in date_evaluation:
        st.markdown("### Evaluasi per koridor (16 ruas)")
        date_road_df = build_date_per_road_from_eval(date_evaluation)
        st.dataframe(
            date_road_df.style.format({
                "Typical-day MAE": "{:.5f}",
                "RF MAE": "{:.5f}",
                "RF R2": "{:.5f}",
                "Perbaikan (%)": "{:.2f}%",
            }),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.markdown("### Evaluasi pada kondisi khusus")
        base_r2_col = [c for c in DATE_SPECIAL_CONDITIONS.columns if c.startswith("Baseline R")][0]
        rf_sp_r2_col = [c for c in DATE_SPECIAL_CONDITIONS.columns if c.startswith("RF R")][0]
        st.dataframe(
            DATE_SPECIAL_CONDITIONS.style.format({
                "Baseline MAE": "{:.5f}",
                "RF MAE": "{:.5f}",
                base_r2_col: "{:.4f}",
                rf_sp_r2_col: "{:.4f}",
            }),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "Jumlah observasi pada kategori event lokal dan cuti bersama relatif kecil. "
            "Hasil per kategori perlu ditafsirkan secara hati-hati."
        )
        show_feature_importance(DATE_FEATURE_IMPORTANCE, "Faktor yang dipelajari model")

    if date_dataset is not None:
        with st.expander("Informasi dan contoh dataset training"):
            st.write(
                f"Jumlah baris: {len(date_dataset):,} · "
                f"Jumlah koridor: {date_dataset['segment_id'].nunique()}"
            )
            st.dataframe(date_dataset.head(20), hide_index=True, use_container_width=True)
    else:
        st.info(f"Dataset tidak ditemukan: {date_data_path.name}")

    if date_evaluation is not None:
        with st.expander("File evaluasi date-based"):
            st.json(date_evaluation)


# =========================================================
# 6. CONGESTION DURATION MODEL
# =========================================================

with duration_tab:
    st.header("3. Prediksi sisa durasi kemacetan")
    st.write(
        "Model memperkirakan berapa menit lagi episode kemacetan yang sedang "
        "berlangsung akan pulih. Target dibentuk dari selisih waktu observasi "
        "dengan waktu recovery episode."
    )

    duration_evaluation = load_json(str(DURATION_EVAL_FILE))
    duration_dataset = load_csv(str(DURATION_DATASET_FILE))
    duration_episodes = load_csv(str(DURATION_EPISODES_FILE))
    duration_audit = load_csv(str(DURATION_AUDIT_FILE))

    if duration_evaluation is None:
        st.error(
            f"File evaluasi belum ditemukan atau tidak valid: {DURATION_EVAL_FILE.name}. "
            "Jalankan scripts/train_congestion_duration_forecaster.py terlebih dahulu."
        )
    else:
        global_mae = duration_metric(duration_evaluation, "global_median", "MAE")
        road_mae = duration_metric(duration_evaluation, "road_duration_baseline", "MAE")
        rf_mae = duration_metric(duration_evaluation, "random_forest", "MAE")
        rf_rmse = duration_metric(duration_evaluation, "random_forest", "RMSE")
        rf_r2 = duration_metric(duration_evaluation, "random_forest", "R2")

        show_metric_row([
            ("Episode training", f"{duration_evaluation.get('training_episodes', 0):,}", "Episode training yang selesai sebelum cutoff"),
            ("Episode testing", f"{duration_evaluation.get('testing_episodes', 0):,}", "Episode testing yang dimulai setelah cutoff"),
            ("Random Forest MAE", f"{rf_mae:.2f} menit" if rf_mae is not None else "N/A", "Rata-rata absolute error per observasi"),
            ("Random Forest R²", f"{rf_r2:.4f}" if rf_r2 is not None else "N/A", "Koefisien determinasi pada test set"),
        ])

        st.markdown("### Perbandingan model")
        duration_rows = []
        for key, label in [
            ("global_median", "Global median baseline"),
            ("road_duration_baseline", "Road-duration baseline"),
            ("random_forest", "Random Forest"),
        ]:
            result = duration_evaluation.get("metrics", {}).get(key, {})
            if result:
                duration_rows.append({
                    "Model": label,
                    "MAE (menit)": result.get("MAE"),
                    "RMSE (menit)": result.get("RMSE"),
                    "R²": result.get("R2"),
                })

        if duration_rows:
            duration_comparison = pd.DataFrame(duration_rows).set_index("Model")
            st.dataframe(
                duration_comparison.style.format({
                    "MAE (menit)": "{:.2f}",
                    "RMSE (menit)": "{:.2f}",
                    "R²": "{:.4f}",
                }),
                use_container_width=True,
            )
            st.bar_chart(duration_comparison[["MAE (menit)", "RMSE (menit)"]])

        if road_mae and rf_mae:
            improvement = (road_mae - rf_mae) / road_mae * 100
            st.info(
                f"Random Forest menurunkan MAE sebesar {improvement:.2f}% "
                "dibandingkan road-duration baseline pada test set sintetis."
            )

        episode_balanced = duration_evaluation.get("episode_balanced_metrics", {})
        if episode_balanced:
            st.markdown("### Evaluasi dengan bobot sama untuk setiap episode")
            show_metric_row([
                ("Episode-balanced RF MAE", f"{episode_balanced.get('random_forest_MAE', float('nan')):.2f} menit", "Rata-rata MAE tiap episode, lalu dirata-ratakan antar episode"),
                ("Episode-balanced baseline MAE", f"{episode_balanced.get('road_baseline_MAE', float('nan')):.2f} menit", "Road baseline dengan bobot sama per episode"),
                ("Episode dievaluasi", f"{episode_balanced.get('number_of_episodes', 0)}", "Jumlah episode test"),
            ])

        per_road = duration_evaluation.get("per_road", {})
        if per_road:
            st.markdown("### Hasil per koridor")
            per_road_rows = []
            for road_id, result in per_road.items():
                rf_result = result.get("random_forest", {})
                baseline_result = result.get("road_duration_baseline", {})
                per_road_rows.append({
                    "Koridor": SEGMENT_NAMES.get(road_id, road_id),
                    "Episode test": result.get("testing_episodes"),
                    "Observasi test": result.get("testing_observations"),
                    "RF MAE (menit)": rf_result.get("MAE"),
                    "Baseline MAE (menit)": baseline_result.get("MAE"),
                })
            per_road_df = pd.DataFrame(per_road_rows)
            st.dataframe(
                per_road_df.style.format({
                    "RF MAE (menit)": "{:.2f}",
                    "Baseline MAE (menit)": "{:.2f}",
                }),
                hide_index=True,
                use_container_width=True,
            )

        show_feature_importance(
            duration_evaluation.get("feature_importance", {}),
            "Faktor yang dipelajari model",
        )

        st.markdown("### Definisi episode kemacetan")
        show_metric_row([
            ("Ambang mulai", f"≤ {duration_evaluation.get('start_threshold', 0.80):.2f}", "Speed ratio untuk mendeteksi awal episode"),
            ("Ambang pulih", f"≥ {duration_evaluation.get('recovery_threshold', 0.85):.2f}", "Speed ratio untuk menandai recovery"),
            ("Episode dikecualikan", str(duration_evaluation.get("excluded_boundary_episodes", 0)), "Episode yang melintasi batas train/test"),
        ])
        st.caption(
            "Ambang 0,80 dan 0,85 merupakan definisi operasional eksperimen, "
            "bukan standar resmi tingkat kemacetan."
        )

    if duration_dataset is not None:
        with st.expander("Distribusi dataset dan episode"):
            st.write(f"Observasi training: {len(duration_dataset):,}")
            st.write(f"Episode lengkap: {duration_episodes['episode_id'].nunique() if duration_episodes is not None and 'episode_id' in duration_episodes else 'N/A'}")
            if "remaining_duration_minutes" in duration_dataset:
                st.write("Distribusi target sisa durasi (menit):")
                st.dataframe(
                    duration_dataset["remaining_duration_minutes"].describe().to_frame().T,
                    use_container_width=True,
                )
            st.dataframe(duration_dataset.head(20), hide_index=True, use_container_width=True)

    if duration_audit is not None and not duration_audit.empty:
        st.markdown("### Audit jalur inference")
        actual_col = "actual_minutes"
        predicted_col = "predicted_minutes"
        if actual_col in duration_audit and predicted_col in duration_audit:
            audit_mae = float((duration_audit[actual_col] - duration_audit[predicted_col]).abs().mean())
            audit_rmse = float(np.sqrt(((duration_audit[actual_col] - duration_audit[predicted_col]) ** 2).mean()))
            show_metric_row([
                ("Inference berhasil", f"{len(duration_audit):,}", "Baris yang berhasil direplay"),
                ("Walk-forward MAE", f"{audit_mae:.2f} menit", "Replay pada test episode yang sama"),
                ("Walk-forward RMSE", f"{audit_rmse:.2f} menit", "Replay pada test episode yang sama"),
            ])
            st.caption(
                "Audit ini memeriksa konsistensi rekonstruksi fitur melalui modul inference. "
                "Audit menggunakan test episode yang sama dengan evaluasi model, sehingga "
                "bukan test set independen kedua."
            )


# =========================================================
# 7. METHODOLOGY AND LIMITATIONS
# =========================================================

with methodology_tab:
    st.header("Metodologi pengujian")

    st.markdown("### Pembagian data")
    st.write(
        "Data time-series dibagi secara kronologis. Untuk model durasi kemacetan, "
        "pemisahan dilakukan pada tingkat episode: episode training harus selesai "
        "sebelum cutoff, sedangkan episode testing harus dimulai setelah cutoff. "
        "Episode yang melintasi cutoff dikecualikan."
    )

    st.markdown("### Ringkasan model")
    st.dataframe(pd.DataFrame([
        {"Model": "Short-term multi-horizon", "Target": "Speed ratio 15–180 menit ke depan", "Algoritma": "Multi-output Random Forest Regressor", "Baseline": "Persistence"},
        {"Model": "Date-based", "Target": "Speed ratio pada tanggal/waktu pilihan", "Algoritma": "Random Forest Regressor", "Baseline": "Typical-day baseline"},
        {"Model": "Congestion duration", "Target": "Sisa durasi episode sampai recovery (menit)", "Algoritma": "Random Forest Regressor", "Baseline": "Global median dan road-duration baseline"},
    ]), hide_index=True, use_container_width=True)

    st.markdown("### Keterbatasan penelitian")
    st.warning(
        "1. Dataset training dan testing ketiga model bersifat sintetis.\n\n"
        "2. Pola kemacetan dihasilkan melalui asumsi simulasi, bukan seluruhnya dari "
        "episode lalu lintas Bandung yang teramati.\n\n"
        "3. Metrik MAE, RMSE, dan R² belum menunjukkan akurasi pada kondisi jalan nyata.\n\n"
        "4. Data aktual TomTom dan Open-Meteo saat ini digunakan untuk monitoring dan "
        "uji inference, tetapi riwayat aktual masih terbatas dan belum mencakup episode "
        "kemacetan yang dapat digunakan untuk validasi durasi.\n\n"
        "5. Ambang awal dan recovery kemacetan merupakan definisi operasional eksperimen "
        "yang masih perlu dikalibrasi menggunakan data aktual.\n\n"
        "6. Hasil per koridor atau kondisi khusus dapat memiliki jumlah episode/observasi "
        "yang terbatas."
    )

    real_data = load_csv(str(REAL_DATA_FILE))
    st.markdown("### Ketersediaan observasi aktual")
    if real_data is not None and not real_data.empty:
        valid_roads = real_data["segment_id"].nunique() if "segment_id" in real_data else 0
        st.metric("Observasi tersimpan", f"{len(real_data):,}")
        st.metric("Koridor dengan observasi", f"{valid_roads}")
        st.caption(
            "Jumlah ini menggambarkan data yang terkumpul pada file lokal saat halaman "
            "dibuka. Data aktual tersebut belum digunakan sebagai test set real-world."
        )
    else:
        st.info("Belum ada file snapshot aktual yang tersedia pada lokasi data/." )


st.divider()
st.caption(
    "Bandung Raya Traffic Forecasting · Model validation · "
    "Seluruh hasil evaluasi model saat ini berbasis data sintetis."
)


# --- TELEMETRY_PROBE_AUDIT_SECTION ---
st.divider()
st.header("Audit Telemetri Aktual & Cakupan Probe GPS (16 Koridor)")
st.caption(
    "Evaluasi kualitas data observasi riil dari TomTom Flow Segment API (distribusi speed ratio, varians antar-waktu, dan deteksi baseline statis)."
)

_snap_file = Path(__file__).resolve().parent.parent / "data" / "traffic_snapshots.csv"
if _snap_file.exists():
    _snap_df = pd.read_csv(_snap_file)
    if not _snap_df.empty and "segment_id" in _snap_df.columns and "speed_ratio" in _snap_df.columns:
        _snap_df["speed_ratio"] = pd.to_numeric(_snap_df["speed_ratio"], errors="coerce")
        _snap_df["current_speed"] = pd.to_numeric(_snap_df.get("current_speed"), errors="coerce")
        _valid_snap = _snap_df.dropna(subset=["speed_ratio"])

        if not _valid_snap.empty:
            from scripts.road_profiles_16 import build_16_road_profiles as _build_profiles
            _profs = _build_profiles()
            _audit_rows = []
            for _sid, _p in _profs.items():
                _sub = _valid_snap[_valid_snap["segment_id"] == _sid]
                if _sub.empty:
                    continue
                _std = float(_sub["speed_ratio"].std()) if len(_sub) > 1 else 0.0
                _status = "Dinamis (Probe Aktif)" if _std >= 1e-6 else "Baseline Statis (Minim Probe)"
                _audit_rows.append({
                    "Segment ID": _sid,
                    "Koridor": _p["name"],
                    "Wilayah": _p.get("municipality", "-"),
                    "Tipe Telemetri": _status,
                    "Sampel": int(len(_sub)),
                    "Mean Speed Ratio": round(float(_sub["speed_ratio"].mean()), 4),
                    "Std Speed Ratio": round(_std, 4),
                    "Min Speed Ratio": round(float(_sub["speed_ratio"].min()), 4),
                    "Max Speed Ratio": round(float(_sub["speed_ratio"].max()), 4),
                    "% Ratio < 0,85": round(float((_sub["speed_ratio"] < 0.85).mean() * 100.0), 1),
                })

            if _audit_rows:
                _audit_df = pd.DataFrame(_audit_rows).sort_values("Std Speed Ratio", ascending=False)
                _dyn_cnt = int((_audit_df["Std Speed Ratio"] >= 1e-6).sum())
                _stat_cnt = int((_audit_df["Std Speed Ratio"] < 1e-6).sum())

                a1, a2, a3 = st.columns(3)
                a1.metric("Koridor Probe Dinamis", f"{_dyn_cnt} / {len(_audit_df)} koridor", "Memiliki fluktuasi kecepatan riil")
                a2.metric("Koridor Baseline Statis", f"{_stat_cnt} / {len(_audit_df)} koridor", "Fallback free-flow (std = 0,0000)")
                a3.metric("Total Observasi Valid", f"{len(_valid_snap):,} baris", "Tersimpan di cache lokal / Supabase")

                st.dataframe(_audit_df, hide_index=True, width="stretch")
                st.info(
                    "**Catatan Metodologi:** Empat koridor luar kota/pegunungan (`bandung_sumedang`, `banjaran_pangalengan`, "
                    "`ciparay_kertasari`, dan `pamulihan`) memiliki kepadatan kendaraan probe GPS yang rendah sehingga TomTom "
                    "mengembalikan kecepatan *free-flow* statis (`speed_ratio = 1,0000`). Oleh karena itu, model peramalan "
                    "dilatih menggunakan data sintetis berkalibrasi profil jalan agar tetap menangkap pola jam sibuk dan cuaca pada koridor tersebut."
                )
