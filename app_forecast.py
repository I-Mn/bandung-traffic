
"""
Bandung Raya Traffic Dashboard

Current conditions:
    Real observations from TomTom and Open-Meteo.

Short-term forecast:
    Multi-output Random Forest trained using synthetic traffic data.
    Predicts traffic speed ratios from 15 to 180 minutes ahead.

Run:
    streamlit run app_forecast.py
"""

import html
import json
from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from date_forecaster import (
    MODEL_FILE as DATE_MODEL_FILE,
    MODEL_START,
    MODEL_END,
    SEGMENTS as DATE_SEGMENTS,
    predict_date_based,
)

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from multi_horizon_predictor import (
    HORIZONS,
    predict_multi_horizon,
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

SNAPSHOT_FILE = DATA_DIR / "traffic_snapshots.csv"
MODEL_FILE = MODEL_DIR / "traffic_multi_horizon_forecaster.joblib"

TIMEZONE = ZoneInfo("Asia/Jakarta")

SEGMENTS = {
    "djunjunan": "Dr. Djunjunan",
    "buahbatu": "Buah Batu",
    "setiabudi": "Dr. Setiabudi",
    "amir_machmud": "Amir Machmud",
    "cibiru": "Jalan Cibiru",
}



# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Lalu Lintas Bandung Raya",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container {
        max-width: 1200px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }

    h1, h2, h3 {
        letter-spacing: -0.5px;
    }

    .eyebrow {
        color: #6b7280;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 1.5px;
        margin-bottom: 0.4rem;
    }

    .subtitle {
        color: #64748b;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }

    .road-name {
        font-size: 1.05rem;
        font-weight: 700;
        margin-bottom: 0.6rem;
    }

    .speed-value {
        font-size: 2rem;
        font-weight: 750;
        letter-spacing: -1px;
        margin: 0.3rem 0;
    }

    .muted {
        color: #64748b;
        font-size: 0.85rem;
    }

    .status-text {
        font-size: 0.85rem;
        font-weight: 600;
        margin-top: 0.6rem;
    }

    .source-note {
        color: #64748b;
        font-size: 0.82rem;
        line-height: 1.5;
    }

    div[data-testid="stMetric"] {
        background: transparent;
    }

    div[data-testid="stMetricValue"] {
        font-weight: 700;
    }

    .stButton button {
        border-radius: 10px;
    }

    hr {
        margin-top: 1.5rem;
        margin-bottom: 1.5rem;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD DATA AND MODEL
# ==========================================

@st.cache_resource(show_spinner="Memuat model prediksi jangka pendek...")
def load_model():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            "Model multi-horizon belum ditemukan. "
            "Jalankan scripts/train_multi_horizon_forecaster.py terlebih dahulu."
        )

    return joblib.load(MODEL_FILE)
@st.cache_resource(show_spinner="Memuat model date-based...")
def load_date_model():

    if not DATE_MODEL_FILE.exists():
        raise FileNotFoundError(
            "Model date-based belum ditemukan."
        )

    return joblib.load(DATE_MODEL_FILE)

@st.cache_data(ttl=30)
def load_latest_batch():

    if not SNAPSHOT_FILE.exists():
        raise FileNotFoundError(
            "Data lalu lintas belum tersedia."
        )

    df = pd.read_csv(SNAPSHOT_FILE)

    if df.empty:
        raise ValueError("Dataset lalu lintas kosong.")

    required = [
        "batch_id",
        "batch_started_at",
        "collected_at",
        "segment_id",
        "traffic_status",
        "weather_status",
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Kolom dataset tidak ditemukan: {missing}"
        )

    df["_batch_time"] = pd.to_datetime(
        df["batch_started_at"],
        utc=True,
        errors="coerce",
    )

    df = df.dropna(subset=["_batch_time"])

    if df.empty:
        raise ValueError(
            "Tidak ada waktu pengumpulan yang valid."
        )

    latest = df.sort_values(
        "_batch_time"
    ).iloc[-1]

    return df[
        df["batch_id"] == latest["batch_id"]
    ].drop(columns=["_batch_time"]).copy()


@st.cache_data
# ==========================================
# 4. HELPER FUNCTIONS
# ==========================================

def number(value):

    result = pd.to_numeric(
        pd.Series([value]),
        errors="coerce"
    ).iloc[0]

    return None if pd.isna(result) else float(result)


def get_latest_observations(batch):

    observations = {}

    for _, row in batch.iterrows():

        segment_id = row["segment_id"]

        if segment_id not in SEGMENTS:
            continue

        observations[segment_id] = {
            "id": segment_id,
            "name": SEGMENTS[segment_id],

            "traffic_ok": (
                row["traffic_status"] == "success"
            ),

            "weather_ok": (
                row["weather_status"] == "success"
            ),

            "speed": number(row.get("current_speed")),
            "free_flow": number(row.get("free_flow_speed")),

            "temperature": number(row.get("temperature")),
            "humidity": number(row.get("humidity")),
            "precipitation": number(row.get("precipitation")),
            "rain": number(row.get("rain")),
            "wind": number(row.get("wind_speed")),

            "confidence": number(row.get("confidence")),

            "collected_at": row.get("collected_at"),
        }

    return observations


def get_speed_description(speed, free_flow):

    ratio = speed / free_flow

    difference = (1 - ratio) * 100

    if difference > 0:
        message = (
            f"{difference:.0f}% lebih lambat "
            "dibanding kecepatan acuan"
        )
    elif difference < 0:
        message = (
            f"{abs(difference):.0f}% lebih cepat "
            "dibanding kecepatan acuan"
        )
    else:
        message = "Sama dengan kecepatan acuan"

    return message



# ==========================================
# 5. HEADER
# ==========================================

st.markdown(
    '<div class="eyebrow">BANDUNG RAYA · TRAFFIC MONITORING</div>',
    unsafe_allow_html=True
)

st.title("Pantau Lalu Lintas Bandung Raya")

st.markdown(
    '<div class="subtitle">'
    'Lihat kondisi jalan saat ini dan perkiraan '
    'hingga tiga jam ke depan.'
    '</div>',
    unsafe_allow_html=True
)

st.info(
    "Kondisi saat ini menggunakan data aktual dari TomTom "
    "dan Open-Meteo. Perkiraan 15 hingga 180 menit ke depan "
    "menggunakan model multi-horizon yang dilatih dengan data "
    "simulasi, sehingga "
    "belum dapat dianggap sebagai prediksi yang tervalidasi "
    "untuk lalu lintas Bandung."
)


# ==========================================
# 6. LOAD CURRENT INFORMATION
# ==========================================

try:

    model = load_model()
    batch = load_latest_batch()
    observations = get_latest_observations(batch)

except Exception as error:

    st.error(f"Tidak dapat membuka dashboard: {error}")
    st.stop()


if st.button("↻ Perbarui data terbaru"):

    load_latest_batch.clear()
    st.rerun()


valid_traffic = [
    item for item in observations.values()
    if item["traffic_ok"]
    and item["speed"] is not None
]

valid_weather = [
    item for item in observations.values()
    if item["weather_ok"]
]

timestamps = [
    pd.Timestamp(item["collected_at"])
    for item in observations.values()
    if item["collected_at"] is not None
    and not pd.isna(pd.Timestamp(item["collected_at"]))
]

if not timestamps:
    st.error("Waktu pengumpulan data tidak valid.")
    st.stop()

latest_timestamp = max(timestamps)

if latest_timestamp.tzinfo is None:
    latest_timestamp = latest_timestamp.tz_localize(
        "Asia/Jakarta"
    )
else:
    latest_timestamp = latest_timestamp.tz_convert(
        "Asia/Jakarta"
    )

now = pd.Timestamp.now(tz="Asia/Jakarta")

age_minutes = max(
    0,
    (now - latest_timestamp).total_seconds() / 60
)


# ==========================================
# 7. SIMPLE SUMMARY
# ==========================================

st.subheader("Ringkasan")

a, b, c = st.columns(3)

a.metric(
    "Titik jalan terpantau",
    f"{len(valid_traffic)} dari 5"
)

b.metric(
    "Kondisi cuaca tersedia",
    f"{len(valid_weather)} dari 5"
)

c.metric(
    "Pembaruan terakhir",
    latest_timestamp.strftime("%H:%M")
)

if age_minutes > 30:

    st.warning(
        f"Data terakhir dikumpulkan {age_minutes:.0f} menit lalu. "
        "Periksa koneksi atau jadwal pengumpulan data."
    )

else:

    st.caption(
        f"Data terakhir dikumpulkan sekitar "
        f"{age_minutes:.0f} menit yang lalu."
    )


# ==========================================
# 8. CURRENT TRAFFIC CONDITIONS
# ==========================================

st.divider()

st.header("🚗 Kondisi jalan saat ini")

st.caption(
    "Informasi kecepatan kendaraan berdasarkan pengukuran TomTom."
)

road_ids = [
    "djunjunan",
    "buahbatu",
    "setiabudi",
    "amir_machmud",
    "cibiru",
]

available_roads = [
    observations[road_id]
    for road_id in road_ids
    if road_id in observations
]

for start in range(0, len(available_roads), 3):

    columns = st.columns(3)

    for column, item in zip(
        columns,
        available_roads[start:start + 3]
    ):

        with column:

            with st.container(border=True):

                st.markdown(
                    f"**{item['name']}**"
                )

                if item["traffic_ok"]:

                    speed = item["speed"]
                    free_flow = item["free_flow"]

                    if (
                        speed is None
                        or free_flow is None
                        or free_flow <= 0
                    ):

                        st.warning(
                            "Informasi kecepatan tidak lengkap."
                        )

                    else:

                        difference = (
                            (speed / free_flow) - 1
                        ) * 100

                        st.metric(
                            "Kecepatan saat ini",
                            f"{speed:.0f} km/jam",
                            delta=(
                                f"{difference:+.0f}% "
                                "dibanding normal"
                            ),
                            delta_color="off",
                        )

                        st.caption(
                            f"Kecepatan acuan: "
                            f"{free_flow:.0f} km/jam"
                        )

                        st.caption(
                            get_speed_description(
                                speed, free_flow
                            )
                        )

                else:

                    st.warning(
                        "Data lalu lintas belum tersedia."
                    )

                if item["weather_ok"]:

                    temperature = item["temperature"]
                    rain = item["rain"]

                    if temperature is not None:

                        rain_text = (
                            f" · Hujan {rain:.1f} mm"
                            if rain is not None
                            else ""
                        )

                        st.caption(
                            f"🌡️ {temperature:.1f}°C"
                            f"{rain_text}"
                        )

                else:

                    st.caption(
                        "Data cuaca belum tersedia."
                    )


# ==========================================
# 9. SHORT-TERM MULTI-HORIZON FORECAST
# ==========================================

st.divider()

st.header("🔮 Perkiraan 15 menit hingga 3 jam ke depan")

st.caption(
    "Pilih berapa jauh ke depan yang ingin dilihat. "
    "Seluruh horizon dihitung dari satu pengamatan aktual terbaru."
)

selected_horizon = st.select_slider(
    "Horizon prediksi",
    options=HORIZONS,
    value=60,
    format_func=lambda minutes: f"{minutes} menit",
)

forecasts = {}

for road_id in road_ids:

    if road_id not in observations:
        continue

    item = observations[road_id]

    try:
        result = predict_multi_horizon(model, item)
        forecasts[road_id] = result

    except Exception as error:
        st.warning(
            f"Belum dapat membuat perkiraan untuk "
            f"{item['name']}: {error}"
        )


if not forecasts:
    st.warning(
        "Belum ada titik yang memiliki data lalu lintas dan cuaca "
        "yang cukup untuk membuat perkiraan."
    )
else:
    first_forecast = next(iter(forecasts.values()))
    selected_time = first_forecast["forecasts"][selected_horizon]["time"]

    st.caption(
        f"Perkiraan untuk sekitar {selected_time.strftime('%H:%M')} WIB "
        f"({selected_horizon} menit setelah pengamatan)"
    )

    for start in range(0, len(forecasts), 2):
        columns = st.columns(2)
        group = list(forecasts.items())[start:start + 2]

        for column, (road_id, result) in zip(columns, group):
            item = observations[road_id]
            forecast = result["forecasts"][selected_horizon]

            with column:
                with st.container(border=True):
                    st.markdown(f"**{item['name']}**")

                    current = item["speed"]
                    predicted = forecast["speed"]
                    difference = predicted - current

                    if difference < -1:
                        explanation = (
                            f"Diperkirakan melambat {abs(difference):.1f} km/jam"
                        )
                    elif difference > 1:
                        explanation = (
                            f"Diperkirakan lebih lancar {difference:.1f} km/jam"
                        )
                    else:
                        explanation = "Diperkirakan relatif stabil"

                    st.metric(
                        "Perkiraan kecepatan",
                        f"{predicted:.1f} km/jam",
                        delta=explanation,
                        delta_color="off",
                    )

                    st.caption(f"Saat ini: {current:.0f} km/jam")
                    st.caption(
                        f"Rasio kecepatan perkiraan: "
                        f"{forecast['ratio'] * 100:.1f}% dari kecepatan acuan"
                    )
                    st.progress(
                        float(np.clip(forecast["ratio"], 0, 1))
                    )

                    if result["input_was_clipped"]:
                        st.caption(
                            "Catatan: kecepatan aktual berada di luar "
                            "rentang input simulasi yang digunakan saat pelatihan."
                        )

    st.warning(
        "Perkiraan ini bersifat eksperimental. Model dilatih dan diuji "
        "menggunakan data sintetis, sehingga hasilnya belum tervalidasi "
        "terhadap kondisi lalu lintas Bandung Raya yang sebenarnya."
    )


# ==========================================
# 10. DATE-BASED FORECAST
# ==========================================

st.divider()

st.header("Prediksi berdasarkan tanggal")

st.caption(
    "Pilih tanggal, waktu, dan ruas jalan untuk "
    "memperkirakan kondisi lalu lintas."
)

st.info(
    "Prediksi ini menggunakan pola kalender, cuaca, "
    "dan event lokal. Model dilatih menggunakan "
    "data simulasi."
)

now_local = datetime.now(TIMEZONE)

default_target = (
    now_local.replace(
        minute=0,
        second=0,
        microsecond=0,
    )
    + timedelta(hours=1)
)

with st.form("date_forecast_form"):

    col1, col2 = st.columns(2)

    with col1:

        selected_date = st.date_input(
            "Tanggal prediksi",

            value=default_target.date(),

            min_value=max(
                MODEL_START,
                now_local.date(),
            ),

            max_value=MODEL_END,
        )

    with col2:

        selected_time = st.time_input(
            "Waktu prediksi",
            value=default_target.time(),
            step=timedelta(hours=1),
        )

    road_options = [
        "all",
        *DATE_SEGMENTS.keys(),
    ]

    selected_road = st.selectbox(
        "Ruas jalan",

        options=road_options,

        format_func=lambda road_id: (
            "Semua ruas jalan"
            if road_id == "all"
            else DATE_SEGMENTS[road_id]["name"]
        ),
    )

    submitted_date_forecast = st.form_submit_button(
        "Buat prediksi",
        type="primary",
        use_container_width=True,
    )


if submitted_date_forecast:

    target_datetime = datetime.combine(
        selected_date,
        selected_time,
    ).replace(tzinfo=TIMEZONE)

    current_time = datetime.now(TIMEZONE)

    if target_datetime < current_time:

        st.warning(
            "Pilih waktu saat ini atau waktu mendatang. "
            "Prediksi ini dirancang untuk tanggal mendatang."
        )

    else:

        selected_roads = (
            list(DATE_SEGMENTS.keys())
            if selected_road == "all"
            else [selected_road]
        )

        results = []
        failures = []

        try:

            with st.spinner(
                "Memuat model dan menghitung prediksi..."
            ):

                date_model = load_date_model()

                for road_id in selected_roads:

                    try:

                        result = predict_date_based(
                            road_id,
                            target_datetime,
                            model=date_model,
                        )

                        results.append(result)

                    except Exception as error:

                        failures.append(
                            f"{DATE_SEGMENTS[road_id]['name']}: "
                            f"{error}"
                        )

        except Exception as error:

            st.error(
                f"Tidak dapat memuat model date-based: {error}"
            )

            results = []

        if results:

            st.subheader("Hasil prediksi")

            st.caption(
                target_datetime.strftime(
                    "%A, %d %B %Y · %H:%M WIB"
                )
            )

            columns = st.columns(2)

            for index, result in enumerate(results):

                with columns[index % 2]:

                    with st.container(border=True):

                        st.markdown(
                            f"**{result['segment_name']}**"
                        )

                        st.metric(
                            "Estimasi kecepatan",

                            f"{result['predicted_speed']:.1f} km/jam",
                        )

                        st.caption(
                            f"{result['predicted_speed_ratio'] * 100:.1f}% "
                            "dari kecepatan acuan "
                            f"{result['free_flow_speed']:.0f} km/jam"
                        )

                        weather = result["weather"]

                        st.markdown("**Kondisi cuaca**")

                        st.caption(
                            f"{weather['temperature']:.1f}°C"
                            f" · Kelembapan {weather['humidity']:.0f}%"
                            f" · Hujan {weather['precipitation']:.1f} mm"
                        )

                        st.caption(
                            f"Probabilitas hujan: "
                            f"{weather['rain_probability']:.0f}%"
                        )

                        st.caption(
                            f"Sumber: {result['weather_source']}"
                        )

                        active_events = (
                            result["event"]["active_events"]
                        )

                        if active_events:

                            event_names = ", ".join(
                                event["name"]
                                for event in active_events
                            )

                            st.caption(
                                f"Event terdeteksi: {event_names}"
                            )

                        else:

                            st.caption(
                                "Tidak ada event terverifikasi "
                                "yang terdeteksi di sekitar ruas ini."
                            )

            weather_sources = sorted({
                result["weather_source"]
                for result in results
            })

            st.divider()

            st.markdown("**Sumber cuaca yang digunakan:**")

            for source in weather_sources:
                st.caption(f"• {source}")

            with st.expander("Detail kalender dan event"):

                for result in results:

                    st.markdown(
                        f"**{result['segment_name']}**"
                    )

                    calendar = result["calendar"]

                    st.caption(
                        f"Akhir pekan: {bool(calendar['is_weekend'])}"
                        f" · Libur nasional: "
                        f"{bool(calendar['is_national_holiday'])}"
                        f" · Cuti bersama: "
                        f"{bool(calendar['is_joint_leave'])}"
                    )

                    st.caption(
                        f"Long weekend: "
                        f"{bool(calendar['is_long_weekend'])}"
                        f" · Event terdekat: "
                        f"{result['event']['event_nearby']}"
                    )

            st.warning(
                "Hasil merupakan estimasi eksperimental dari model "
                "yang dilatih menggunakan data sintetis. "
                "Hasil belum tervalidasi terhadap kondisi lalu lintas "
                "aktual di Bandung Raya."
            )

        if failures:

            for failure in failures:
                st.error(failure)


# ==========================================
# 11. MAP
# ==========================================

st.divider()

st.header("📍 Lokasi pemantauan")

st.caption(
    "Peta menunjukkan lima titik pengambilan data "
    "di wilayah Bandung Raya."
)

map_rows = []

for item in available_roads:

    SEGMENT_COORDINATES = {
        "djunjunan": (-6.892643, 107.585073),
        "buahbatu": (-6.95793, 107.63960),
        "setiabudi": (-6.87078, 107.59362),
        "amir_machmud": (-6.87724, 107.548151),
        "cibiru": (-6.934598, 107.719654),
    }

    latitude, longitude = SEGMENT_COORDINATES[item["id"]]

    map_rows.append({
        "latitude": latitude,
        "longitude": longitude,
    })

if map_rows:

    st.map(
        pd.DataFrame(map_rows),
        latitude="latitude",
        longitude="longitude",
        zoom=11,
    )


# ==========================================
# 11. EXPLANATION FOR GENERAL USERS
# ==========================================

st.divider()

with st.expander("ℹ️ Bagaimana cara membaca dashboard ini?"):

    st.markdown("""
    **Kondisi jalan saat ini**

    Kecepatan kendaraan dibandingkan dengan kecepatan
    acuan jalan menurut TomTom. Semakin rendah kecepatan
    saat ini dibandingkan acuan, semakin besar penurunannya.

    **Perkiraan jangka pendek**

    Sistem memperkirakan kecepatan kendaraan pada 12 horizon,
    mulai dari 15 menit hingga 180 menit setelah pengumpulan data.
    Setiap horizon dihitung dari pengamatan aktual yang sama.

    **Sumber data**

    - TomTom menyediakan informasi kondisi lalu lintas.
    - Open-Meteo menyediakan informasi cuaca.
    - Model prediksi dilatih menggunakan data lalu lintas
      dan cuaca simulasi.

    **Batasan**

    Hasil perkiraan belum diuji menggunakan data historis
    lalu lintas Bandung yang nyata. Karena itu, hasilnya
    merupakan demonstrasi prediksi berbasis simulasi,
    bukan jaminan kondisi jalan pada waktu mendatang.
    """)


# ==========================================
# 13. FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding: 12px 0;">
        <div style="font-weight:700;">
            Bandung Raya Traffic Monitoring
        </div>
        <div class="source-note">
            Kondisi aktual: TomTom & Open-Meteo
            · Prediksi jangka pendek: Multi-horizon Random Forest sintetis
            · Prediksi tanggal: Random Forest berbasis kalender sintetis
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
