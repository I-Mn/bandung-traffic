"""
train_model.py
Pelatihan & evaluasi Naive Bayes Classifier untuk prediksi status lalu lintas.

LANDASAN STATISTIK
==================
Teorema Bayes untuk satu kelas Y=k dan kombinasi fitur x = (cuaca, hari, waktu):

                      P(x | Y=k) * P(Y=k)
    P(Y=k | x)  =  -----------------------
                            P(x)

  - P(Y=k)      : PRIOR      -> keyakinan awal tentang peluang tiap status
                                 SEBELUM melihat kondisi cuaca/hari/waktu.
                                 Diestimasi dari frekuensi relatif di data latih:
                                     P(Y=k) = n_k / N
  - P(x | Y=k)  : LIKELIHOOD -> seberapa mungkin kondisi x muncul JIKA status = k.
  - P(x)        : EVIDENCE   -> konstanta normalisasi (sama untuk semua kelas),
                                 memastikan total peluang = 100%.
  - P(Y=k | x)  : POSTERIOR  -> peluang status k SETELAH mengetahui kondisi x.
                                 Inilah output yang ditampilkan di aplikasi.

ASUMSI "NAIVE" (independensi bersyarat)
---------------------------------------
Menghitung P(cuaca, hari, waktu | Y) secara langsung butuh tabel dengan
3 x 3 x 4 = 36 sel per kelas. Naive Bayes menyederhanakannya dengan
mengasumsikan fitur saling bebas JIKA kelasnya diketahui:

    P(x | Y=k) = P(cuaca | Y=k) * P(hari | Y=k) * P(waktu | Y=k)

Cukup 3 + 3 + 4 = 10 parameter per kelas, sehingga stabil walau data terbatas.
Asumsi ini jarang benar 100% (mis. hujan deras + sore punya efek sinergis),
tetapi klasifikasi sering tetap akurat karena yang penting adalah URUTAN
posterior antar kelas, bukan nilai absolutnya.

LAPLACE SMOOTHING (alpha = 1)
-----------------------------
Likelihood diestimasi dengan:

    P(fitur=c | Y=k) = (count(c, k) + alpha) / (n_k + alpha * jumlah_kategori)

Tanpa smoothing, kombinasi yang tidak pernah muncul di data latih akan
memberi likelihood 0, dan seluruh hasil kali (posterior) ikut menjadi 0.
alpha = 1 menjamin tidak ada peluang yang persis nol.

MODEL PER KORIDOR (kenapa lokasi TIDAK dijadikan fitur biasa)
-------------------------------------------------------------
Jika "lokasi" hanya ditambahkan sebagai fitur ke-4, Naive Bayes menghitung
    P(Y | l, x) ∝ P(Y) · P(l | Y) · P(x | Y)
sehingga pengaruh koridor hanya berupa faktor pengali TETAP P(l | Y). Akibatnya
perbedaan antar koridor sangat terbatas dan hampir tidak berubah menurut
cuaca/hari/waktu, padahal karakter koridor berbeda (Lembang macet saat akhir
pekan, Pasteur/Buah Batu macet saat jam kerja). Itu pelanggaran asumsi
independensi yang nyata: lokasi berinteraksi dengan waktu & jenis hari.

Solusinya: kondisikan seluruh model pada lokasi, yaitu satu Naive Bayes per
koridor l:
    P(Y | x, l) ∝ P(Y | l) · P(cuaca | Y, l) · P(hari | Y, l) · P(waktu | Y, l)
Prior dan likelihood kini khas tiap koridor. Asumsi independensi hanya dipakai
di antara cuaca/hari/waktu DI DALAM satu koridor, jauh lebih masuk akal.
Perbandingan dengan model global ikut dilaporkan di metrics. Akurasi kedua
pendekatan hampir sama (argmax didominasi cuaca/hari/waktu); selisihnya ada
pada kualitas PROBABILITAS dan pada pola perbedaan antar koridor.

STABILITAS NUMERIK
------------------
Perkalian banyak peluang kecil rawan underflow, sehingga scikit-learn bekerja
di ruang logaritma:

    log P(Y=k | x) ∝ log P(Y=k) + sum_i log P(x_i | Y=k)

lalu dinormalisasi dengan softmax (log-sum-exp) agar jumlahnya = 1.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

import config
from generate_dataset import bayes_optimal_accuracy, generate_dataset

ALPHA = 1.0  # Laplace smoothing

ALL_CATEGORIES = {config.LOCATION_COL: config.LOCATIONS, **config.FEATURES}


def load_dataset() -> pd.DataFrame:
    """Muat dataset dari CSV; bangkitkan otomatis jika belum ada / skemanya lama."""
    expected = [config.LOCATION_COL] + config.FEATURE_NAMES + [config.TARGET]
    if config.DATA_PATH.exists():
        df = pd.read_csv(config.DATA_PATH)
        if list(df.columns) == expected:
            return df
    df = generate_dataset()
    config.DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.DATA_PATH, index=False)
    return df


def build_pipeline(feature_names: list[str] | None = None) -> Pipeline:
    """
    Pipeline 2 tahap:
      1. OrdinalEncoder : teks kategori -> indeks bilangan bulat (0,1,2,...).
         Urutan kategori dikunci dari config agar konsisten.
         CategoricalNB menuntut input berupa indeks kategori, bukan teks.
      2. CategoricalNB  : Naive Bayes untuk fitur kategorikal.
         min_categories memastikan ukuran tabel likelihood selalu penuh,
         meskipun suatu kategori kebetulan tidak muncul di data latih.
    """
    feature_names = feature_names or config.FEATURE_NAMES
    categories = [ALL_CATEGORIES[n] for n in feature_names]
    return Pipeline([
        ("enc", OrdinalEncoder(categories=categories)),
        ("clf", CategoricalNB(alpha=ALPHA, min_categories=[len(c) for c in categories])),
    ])


# ----------------------------------------------------------------------
# Model per koridor
# ----------------------------------------------------------------------
def fit_models(df: pd.DataFrame) -> dict[str, Pipeline]:
    """Latih satu Naive Bayes per koridor. Estimasi prior & likelihood terjadi di .fit()."""
    models = {}
    for loc in config.LOCATIONS:
        sub = df[df[config.LOCATION_COL] == loc]
        models[loc] = build_pipeline().fit(sub[config.FEATURE_NAMES], sub[config.TARGET])
    return models


def predict_proba_matrix(models: dict[str, Pipeline], df: pd.DataFrame) -> np.ndarray:
    """Posterior P(Y|x,l) untuk tiap baris; kolom mengikuti urutan config.CLASSES."""
    out = np.zeros((len(df), len(config.CLASSES)))
    for loc, pipe in models.items():
        mask = (df[config.LOCATION_COL] == loc).to_numpy()
        if not mask.any():
            continue
        proba = pipe.predict_proba(df.loc[mask, config.FEATURE_NAMES])
        classes = list(pipe.named_steps["clf"].classes_)
        block = np.zeros((mask.sum(), len(config.CLASSES)))
        for j, cls in enumerate(config.CLASSES):
            if cls in classes:
                block[:, j] = proba[:, classes.index(cls)]
        out[mask] = block
    return out


def _labels_from_proba(proba: np.ndarray) -> np.ndarray:
    return np.array(config.CLASSES)[proba.argmax(axis=1)]


def compare_with_truth(models: dict[str, Pipeline], global_model: Pipeline) -> dict:
    """
    Khusus data SINTETIS: kita tahu P(Y|x,l) yang sebenarnya, sehingga bisa
    mengukur seberapa dekat probabilitas model ke kebenaran, di 288 kombinasi
    (8 koridor x 36 kondisi):
      - MAE P(Macet Total)  : rata-rata |P_model - P_sebenarnya|
      - variasi peringkat   : seberapa berubah urutan koridor (dari yang paling
                              macet) antar kondisi. Nilai model yang mendekati
                              nilai sebenarnya = pola antar koridor tertangkap.
    """
    import itertools
    from generate_dataset import conditional_probs
    cells = list(itertools.product(config.LOCATIONS, *config.FEATURES.values()))
    gf = [config.LOCATION_COL] + config.FEATURE_NAMES
    frame = pd.DataFrame(cells, columns=gf)
    k = config.CLASSES.index("Macet Total")
    p_loc = predict_proba_matrix(models, frame)[:, k]
    g_classes = list(global_model.named_steps["clf"].classes_)
    p_glob = global_model.predict_proba(frame[gf])[:, g_classes.index("Macet Total")]
    truth = np.array([conditional_probs(*c)[k] for c in cells])

    def rank_var(p):
        m = pd.DataFrame(p.reshape(len(config.LOCATIONS), -1), index=config.LOCATIONS)
        return float(m.rank(axis=0).std(axis=1).mean())

    return {
        "mae_macet_per_koridor": float(np.abs(p_loc - truth).mean()),
        "mae_macet_global": float(np.abs(p_glob - truth).mean()),
        "rank_var_per_koridor": rank_var(p_loc),
        "rank_var_global": rank_var(p_glob),
        "rank_var_sebenarnya": rank_var(truth),
    }


def train_and_evaluate(df: pd.DataFrame) -> tuple[dict[str, Pipeline], dict]:
    y = df[config.TARGET]
    # Stratifikasi gabungan (koridor + kelas) agar tiap koridor terwakili di data uji
    strat = df[config.LOCATION_COL] + "|" + y
    df_tr, df_te = train_test_split(df, test_size=0.2, stratify=strat,
                                    random_state=config.RANDOM_STATE)

    models = fit_models(df_tr)
    proba = predict_proba_matrix(models, df_te)
    y_pred = _labels_from_proba(proba)
    y_te = df_te[config.TARGET]
    labels = config.CLASSES

    # log_loss meminta label terurut alfabet -> susun ulang kolom proba
    sorted_labels = sorted(labels)
    cols = [labels.index(c) for c in sorted_labels]
    ll = log_loss(y_te, proba[:, cols], labels=sorted_labels)

    # Cross-validation 5-fold (model per koridor dilatih ulang di tiap fold)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    cv_scores = []
    for tr_idx, te_idx in skf.split(df, strat):
        m = fit_models(df.iloc[tr_idx])
        pred = _labels_from_proba(predict_proba_matrix(m, df.iloc[te_idx]))
        cv_scores.append(accuracy_score(df.iloc[te_idx][config.TARGET], pred))
    cv_scores = np.array(cv_scores)

    # Pembanding: satu Naive Bayes global dengan 'lokasi' sebagai fitur biasa
    global_feats = [config.LOCATION_COL] + config.FEATURE_NAMES
    global_model = build_pipeline(global_feats).fit(df_tr[global_feats], df_tr[config.TARGET])
    acc_global = accuracy_score(y_te, global_model.predict(df_te[global_feats]))
    ll_global = log_loss(y_te, global_model.predict_proba(df_te[global_feats]),
                         labels=list(global_model.named_steps["clf"].classes_))

    # Akurasi & plafon per koridor
    per_loc = {}
    for loc in config.LOCATIONS:
        mask = (df_te[config.LOCATION_COL] == loc).to_numpy()
        per_loc[loc] = {
            "n_test": int(mask.sum()),
            "accuracy": float(accuracy_score(y_te[mask], y_pred[mask])),
            "ceiling": bayes_optimal_accuracy(loc),
            "macet_rate": float((df[df[config.LOCATION_COL] == loc][config.TARGET]
                                 == "Macet Total").mean()),
        }

    metrics = {
        "n_total": int(len(df)),
        "n_train": int(len(df_tr)),
        "n_test": int(len(df_te)),
        "accuracy_test": float(accuracy_score(y_te, y_pred)),
        "accuracy_global_nb": float(acc_global),
        "log_loss_global_nb": float(ll_global),
        "truth_comparison": compare_with_truth(models, global_model),
        "baseline_majority": float(y_te.value_counts(normalize=True).max()),
        "bayes_optimal_accuracy": bayes_optimal_accuracy(),
        "cv_accuracy_mean": float(cv_scores.mean()),
        "cv_accuracy_std": float(cv_scores.std()),
        "log_loss_test": float(ll),
        "per_location": per_loc,
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_te, y_pred, labels=labels).tolist(),
        "report": classification_report(y_te, y_pred, labels=labels, output_dict=True,
                                        zero_division=0),
    }
    return models, metrics


def save_artifact(models: dict[str, Pipeline], metrics: dict) -> None:
    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    # 'schema' menyimpan daftar lokasi, fitur & kategori saat training, sehingga
    # model lama otomatis dilatih ulang kalau konfigurasi berubah.
    joblib.dump({"models": models, "metrics": metrics, "schema": config.SCHEMA},
                config.MODEL_PATH)


def main() -> None:
    df = load_dataset()
    models, metrics = train_and_evaluate(df)
    save_artifact(models, metrics)

    print(f"Model tersimpan: {config.MODEL_PATH}  ({len(models)} model koridor)")
    print(f"Akurasi data uji         : {metrics['accuracy_test']:.3f}")
    print(f"Akurasi NB global (lokasi=fitur biasa): {metrics['accuracy_global_nb']:.3f}")
    tc = metrics["truth_comparison"]
    print(f"Log-loss: per-koridor {metrics['log_loss_test']:.3f} vs global {metrics['log_loss_global_nb']:.3f}")
    print(f"MAE P(Macet) vs sebenarnya: per-koridor {tc['mae_macet_per_koridor']:.3f} vs global {tc['mae_macet_global']:.3f}")
    print(f"Variasi peringkat koridor : per-koridor {tc['rank_var_per_koridor']:.2f} | global {tc['rank_var_global']:.2f} | sebenarnya {tc['rank_var_sebenarnya']:.2f}")
    print(f"Baseline (mayoritas)     : {metrics['baseline_majority']:.3f}")
    print(f"Plafon teoretis          : {metrics['bayes_optimal_accuracy']:.3f}")
    print(f"CV 5-fold                : {metrics['cv_accuracy_mean']:.3f} ± {metrics['cv_accuracy_std']:.3f}")
    print(f"Log-loss data uji        : {metrics['log_loss_test']:.3f}")
    print("\nPer koridor (akurasi uji / plafon / proporsi Macet Total di data):")
    for loc, v in metrics["per_location"].items():
        print(f"  {loc:<18} {v['accuracy']:.3f} / {v['ceiling']:.3f} / {v['macet_rate']:.3f}  (n uji={v['n_test']})")
    print("\nPrior P(Y | koridor):")
    prior = pd.DataFrame({loc: np.exp(m.named_steps['clf'].class_log_prior_)
                          for loc, m in models.items()},
                         index=models[config.LOCATIONS[0]].named_steps['clf'].classes_).T
    print(prior.round(3))
    print("\nConfusion matrix (baris=aktual, kolom=prediksi):")
    print(pd.DataFrame(metrics["confusion_matrix"], index=metrics["labels"],
                       columns=metrics["labels"]))


if __name__ == "__main__":
    main()
