"""
app.py - Antarmuka Streamlit: Prediksi Kemacetan Bandung Raya (Naive Bayes per koridor)
Jalankan:  streamlit run app.py
"""
import pandas as pd
import streamlit as st

import config
from predictor import TrafficPredictor

st.set_page_config(page_title="Prediksi Kemacetan Bandung", page_icon="🚦", layout="wide")

STATUS_STYLE = {
    "Lancar": ("🟢", st.success),
    "Padat Merayap": ("🟡", st.warning),
    "Macet Total": ("🔴", st.error),
}


@st.cache_resource(show_spinner="Menyiapkan model...")
def get_predictor() -> TrafficPredictor:
    return TrafficPredictor.load_or_train()


@st.cache_data
def get_dataset() -> pd.DataFrame:
    from train_model import load_dataset
    return load_dataset()


def fmt(p: float) -> str:
    return f"{p:.4f}" if p < 0.001 else f"{p:.3f}"


def risk_color(p: float) -> str:
    """Gradasi hijau -> kuning -> merah menurut peluang Macet Total."""
    p = max(0.0, min(1.0, p))
    if p < 0.5:
        r, g = int(80 + 350 * p), 190
    else:
        r, g = 255, int(190 - 300 * (p - 0.5))
    return f"#{r:02x}{max(g, 40):02x}40"


predictor = get_predictor()

st.title("🚦 Prediksi Kemacetan Lalu Lintas Bandung Raya")
st.caption("Naïve Bayes per koridor · data sintetis untuk keperluan akademik")

# ---------------- Input global (dipakai semua tab) ----------------
c0, c1, c2, c3 = st.columns(4)
lokasi = c0.selectbox("Koridor / Lokasi", config.LOCATIONS)
cuaca = c1.selectbox("Cuaca", config.FEATURES["cuaca"])
hari = c2.selectbox("Jenis Hari", config.FEATURES["jenis_hari"])
waktu = c3.selectbox("Waktu", config.FEATURES["waktu"], index=2)

tab_pred, tab_map, tab_eval, tab_data = st.tabs(
    ["Prediksi", "Peta Koridor", "Evaluasi Model", "Dataset"])

# ----------------------------------------------------------------------
# TAB 1 - PREDIKSI SATU KORIDOR
# ----------------------------------------------------------------------
with tab_pred:
    proba = predictor.predict_proba(lokasi, cuaca, hari, waktu)
    top = proba.idxmax()
    icon, box = STATUS_STYLE[top]
    box(f"{icon} **{lokasi}** · {cuaca} · {hari} · {waktu} → paling mungkin: "
        f"**{top}** ({proba[top]:.1%})")

    cols = st.columns(3)
    for col, cls in zip(cols, config.CLASSES):
        col.metric(f"{STATUS_STYLE[cls][0]} {cls}", f"{proba[cls]:.1%}")

    st.bar_chart(proba.rename("Probabilitas"), y_label="Probabilitas posterior")

    with st.expander("Bagaimana angka ini dihitung? (Teorema Bayes)"):
        ex = predictor.explain(lokasi, cuaca, hari, waktu)
        st.markdown(
            f"Model yang dipakai: Naive Bayes khusus koridor **{lokasi}**.  \n"
            "**Rumus:** P(Y | x, koridor) = P(Y | koridor) × P(cuaca | Y) × "
            "P(hari | Y) × P(waktu | Y) / P(x)"
        )
        st.markdown("**1. Prior** P(Y | koridor): peluang tiap status di koridor ini sebelum "
                    "melihat cuaca/hari/waktu.")
        st.dataframe(ex.prior.map(fmt).rename("P(Y)").to_frame())
        st.markdown("**2. Likelihood** P(fitur | Y): seberapa lazim kondisi yang dipilih "
                    "muncul pada tiap status di koridor ini (Laplace smoothing, α = 1).")
        st.dataframe(ex.likelihood.map(fmt))
        st.markdown("**3. Pembilang Bayes** = prior × ketiga likelihood (asumsi *naive*: "
                    "fitur saling bebas jika status diketahui).")
        st.dataframe(ex.joint.map(lambda v: f"{v:.6f}").rename("P(Y) × ΠP(xᵢ|Y)").to_frame())
        st.markdown(f"**4. Normalisasi:** evidence P(x) = jumlah pembilang = "
                    f"`{ex.evidence:.6f}`. Tiap pembilang dibagi P(x) sehingga totalnya 100%.")
        st.dataframe((ex.posterior * 100).round(2).astype(str).add("%")
                     .rename("Posterior P(Y|x)").to_frame())

# ----------------------------------------------------------------------
# TAB 2 - PETA / PERBANDINGAN SEMUA KORIDOR
# ----------------------------------------------------------------------
with tab_map:
    st.markdown(f"Kondisi: **{cuaca} · {hari} · {waktu}**. Ganti pilihan di atas "
                "untuk melihat koridor mana yang paling rawan macet.")
    allp = predictor.predict_all_locations(cuaca, hari, waktu)
    ranking = allp.sort_values("Macet Total", ascending=False)
    worst = ranking.index[0]
    st.error(f"🔴 Paling rawan macet: **{worst}** (Macet Total {ranking.loc[worst, 'Macet Total']:.1%})")
    st.success(f"🟢 Paling lancar: **{ranking.index[-1]}** "
               f"(Macet Total {ranking.iloc[-1]['Macet Total']:.1%})")

    left, right = st.columns([3, 2])
    with left:
        pts = pd.DataFrame({
            "lat": [config.COORDS[l][0] for l in allp.index],
            "lon": [config.COORDS[l][1] for l in allp.index],
            "color": [risk_color(allp.loc[l, "Macet Total"]) for l in allp.index],
            "size": [400 + 2600 * allp.loc[l, "Macet Total"] for l in allp.index],
        })
        st.map(pts, latitude="lat", longitude="lon", color="color", size="size")
        st.caption("Warna & ukuran titik ∝ peluang Macet Total. Koordinat koridor perkiraan.")
    with right:
        table = (ranking * 100).round(1).rename_axis("Koridor").reset_index()
        st.dataframe(
            table, hide_index=True,
            column_config={
                "Macet Total": st.column_config.ProgressColumn(
                    "Macet Total (%)", min_value=0, max_value=100, format="%.1f"),
                "Lancar": st.column_config.NumberColumn("Lancar (%)", format="%.1f"),
                "Padat Merayap": st.column_config.NumberColumn("Padat (%)", format="%.1f"),
            },
        )

# ----------------------------------------------------------------------
# TAB 3 - EVALUASI
# ----------------------------------------------------------------------
with tab_eval:
    m = predictor.metrics
    a, b, c, d = st.columns(4)
    a.metric("Akurasi data uji", f"{m['accuracy_test']:.1%}")
    b.metric("Akurasi CV 5-fold", f"{m['cv_accuracy_mean']:.1%}", f"± {m['cv_accuracy_std']:.1%}",
             delta_color="off")
    c.metric("Baseline (tebak mayoritas)", f"{m['baseline_majority']:.1%}")
    d.metric("Plafon teoretis", f"{m['bayes_optimal_accuracy']:.1%}")
    st.info(
        "**Plafon teoretis** = akurasi maksimum jika distribusi pembangkit data diketahui "
        "sempurna. Selisih terhadap 100% adalah keacakan bawaan, bukan kesalahan model."
    )

    st.subheader("Kenapa model dipisah per koridor?")
    tc = m["truth_comparison"]
    cmp = pd.DataFrame({
        "Model per koridor": [m["accuracy_test"], m["log_loss_test"],
                              tc["mae_macet_per_koridor"], tc["rank_var_per_koridor"]],
        "Model global (lokasi = fitur biasa)": [m["accuracy_global_nb"], m["log_loss_global_nb"],
                                                tc["mae_macet_global"], tc["rank_var_global"]],
        "Nilai sebenarnya (data sintetis)": [None, None, None, tc["rank_var_sebenarnya"]],
    }, index=["Akurasi (↑)", "Log-loss (↓)", "MAE P(Macet) vs sebenarnya (↓)",
              "Variasi peringkat koridor antar kondisi"])
    st.dataframe(cmp.round(3))
    st.caption(
        "Akurasi kedua pendekatan hampir sama. Bedanya ada pada kualitas probabilitas (log-loss, MAE) "
        "dan pada pola antar koridor: model global nyaris selalu mengurutkan koridor dengan cara yang sama "
        "di semua kondisi (variasi peringkat rendah), padahal pada data sebenarnya urutannya berubah-ubah.")

    st.subheader("Per koridor")
    pl = pd.DataFrame(m["per_location"]).T.rename(columns={
        "n_test": "n uji", "accuracy": "Akurasi uji", "ceiling": "Plafon teoretis",
        "macet_rate": "Proporsi Macet Total"})
    st.dataframe(pl.round(3))

    st.subheader("Confusion matrix (semua koridor)")
    cm = pd.DataFrame(m["confusion_matrix"],
                      index=[f"Aktual: {l}" for l in m["labels"]],
                      columns=[f"Prediksi: {l}" for l in m["labels"]])
    st.dataframe(cm)
    rep = pd.DataFrame(m["report"]).T.loc[m["labels"], ["precision", "recall", "f1-score", "support"]]
    st.dataframe(rep.round(3))
    st.caption(f"Data latih {m['n_train']} / uji {m['n_test']} baris.")

# ----------------------------------------------------------------------
# TAB 4 - DATASET
# ----------------------------------------------------------------------
with tab_data:
    df = get_dataset()
    st.write(f"Dataset: **{len(df):,} baris** (sintetis, dibangkitkan oleh `generate_dataset.py`).")
    pick = st.selectbox("Filter koridor", ["Semua koridor"] + config.LOCATIONS)
    view = df if pick == "Semua koridor" else df[df[config.LOCATION_COL] == pick]
    st.subheader("Prior empiris P(Y)")
    st.bar_chart(view[config.TARGET].value_counts(normalize=True).reindex(config.CLASSES))
    factor = st.selectbox("Distribusi status per faktor", config.FEATURE_NAMES,
                          format_func=lambda k: config.FEATURE_LABELS[k])
    ct = pd.crosstab(view[factor], view[config.TARGET], normalize="index").reindex(
        index=config.FEATURES[factor], columns=config.CLASSES)
    st.dataframe((ct * 100).round(1).astype(str).add("%"))
    st.caption("Tabel ini adalah P(Y | faktor): sumber intuisi di balik likelihood model.")
    st.dataframe(view.head(50))
