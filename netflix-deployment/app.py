"""
Aplikasi Streamlit: Klasifikasi Movie vs TV Show Netflix (Random Forest)
Jalankan lokal:  streamlit run app.py
"""
import os
import joblib
import pandas as pd
import streamlit as st

from pipeline_netflix import latih_dari_csv, prediksi, LABEL_UMUM

st.set_page_config(page_title="Netflix: Movie atau TV Show?", page_icon="🎬", layout="wide")

# Cari berkas di folder yang sama dengan app.py (aman walau app.py ada di subfolder repo)
FOLDER_APP = os.path.dirname(os.path.abspath(__file__))
PATH_MODEL = os.path.join(FOLDER_APP, "model_netflix.joblib")
PATH_CSV = os.path.join(FOLDER_APP, "netflix_titles.csv")


@st.cache_resource(show_spinner=False)
def muat_artefak():
    """Muat model tersimpan. Jika tidak ada / versi tidak cocok, latih ulang dari CSV."""
    if os.path.exists(PATH_MODEL):
        try:
            return joblib.load(PATH_MODEL), "file model"
        except Exception:
            pass
    if os.path.exists(PATH_CSV):
        artefak = latih_dari_csv(PATH_CSV)
        try:
            joblib.dump(artefak, PATH_MODEL, compress=3)
        except Exception:
            pass
        return artefak, "dilatih ulang dari dataset"
    return None, None


with st.spinner("Menyiapkan model (pertama kali bisa sekitar 1 menit)..."):
    artefak, sumber = muat_artefak()

if artefak is None:
    st.error("Tidak menemukan `model_netflix.joblib` maupun `netflix_titles.csv`. "
             "Letakkan salah satunya di folder yang sama dengan app.py.")
    st.write("Isi folder app.py saat ini:", sorted(os.listdir(FOLDER_APP)))
    st.stop()

daftar_rating = list(artefak["ohe"].categories_[0])
daftar_genre = list(artefak["cv_genre"].get_feature_names_out())
daftar_negara = list(artefak["cv_negara"].get_feature_names_out())
m = artefak["metrik"]

# ------------------------------------------------------------------ header
st.title("🎬 Netflix: Movie atau TV Show?")
st.caption("Klasifikasi jenis konten dari metadata (tahun rilis, rating, negara, genre, deskripsi) "
           "menggunakan Random Forest hasil GridSearchCV.")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Accuracy (data uji)", f"{m['accuracy']:.4f}")
k2.metric("F1-score TV Show", f"{m['f1']:.4f}")
k3.metric("ROC-AUC", f"{m['roc_auc']:.4f}")
k4.metric("Jumlah fitur", f"{m['n_fitur']:,}".replace(",", "."))

tab1, tab2, tab3 = st.tabs(["🔮 Prediksi satu judul", "📄 Prediksi banyak (CSV)", "ℹ️ Tentang model"])

# ------------------------------------------------------------------ tab 1
CONTOH = {
    "Kosong": dict(judul="", tahun=2020, rating="TV-MA", negara=["United States"], genre=["Dramas"], desk=""),
    "Contoh TV Show": dict(
        judul="Contoh serial", tahun=2019, rating="TV-MA", negara=["South Korea"],
        genre=["International", "Romance", "Dramas"] , desk=(
            "In this series, a young detective and her estranged family uncover secrets "
            "across a small town over the course of one turbulent season.")),
    "Contoh Movie": dict(
        judul="Contoh film", tahun=2008, rating="PG-13", negara=["United States"],
        genre=["Action & Adventure", "Comedies"], desk=(
            "When a retired cop is pulled back for one last job, he teams up with an "
            "unlikely partner to stop a heist before the night is over.")),
}

with tab1:
    pilih = st.radio("Isi otomatis dengan:", list(CONTOH), horizontal=True)
    c = CONTOH[pilih]
    with st.form("form_prediksi"):
        kiri, kanan = st.columns(2)
        with kiri:
            judul = st.text_input("Judul (tidak dipakai sebagai fitur)", c["judul"])
            tahun = st.number_input("Tahun rilis", 1925, 2030, c["tahun"], step=1)
            rating = st.selectbox("Rating usia", daftar_rating,
                                  index=daftar_rating.index(c["rating"]) if c["rating"] in daftar_rating else 0)
            negara = st.multiselect("Negara produksi (boleh lebih dari satu)", daftar_negara,
                                    [n for n in c["negara"] if n in daftar_negara])
            negara_lain = st.text_input("Negara lain (pisahkan dengan koma, opsional)")
        with kanan:
            genre = st.multiselect("Genre (sudah disatukan antara varian Movie dan TV)", daftar_genre,
                                   [g for g in c["genre"] if g in daftar_genre])
            desk = st.text_area("Deskripsi / sinopsis (bahasa Inggris)", c["desk"], height=180)
        kirim = st.form_submit_button("Prediksi", type="primary", width="stretch")

    if kirim:
        semua_negara = negara + [n.strip() for n in negara_lain.split(",") if n.strip()]
        baris = pd.DataFrame([{
            "title": judul, "release_year": tahun, "rating": rating,
            "country": ", ".join(semua_negara) if semua_negara else None,
            "listed_in": ", ".join(genre) if genre else None,
            "description": desk,
        }])
        label, prob = prediksi(artefak, baris)
        p = float(prob[0])
        hasil, rinci = st.columns([1, 2])
        with hasil:
            ikon = "📺" if label[0] == "TV Show" else "🎞️"
            st.subheader(f"{ikon} {label[0]}")
            st.write(f"Probabilitas TV Show: **{p:.3f}**")
            st.write(f"Probabilitas Movie: **{1 - p:.3f}**")
        with rinci:
            st.progress(p, text=f"Ambang keputusan {artefak['ambang']:.2f}: "
                                f"≥ ambang → TV Show, < ambang → Movie")
            if 0.35 <= p <= 0.65:
                st.info("Probabilitas dekat ambang, jadi model kurang yakin dengan judul ini.")
            if not desk.strip():
                st.warning("Deskripsi kosong. TF-IDF deskripsi adalah kelompok fitur paling berpengaruh, "
                           "jadi prediksi tanpa deskripsi kurang akurat.")

# ------------------------------------------------------------------ tab 2
with tab2:
    st.write("Unggah CSV berformat sama dengan `netflix_titles.csv`. Kolom yang dipakai: "
             "`release_year`, `rating`, `country`, `listed_in`, `description` "
             "(kolom `title` dan `type` opsional).")
    contoh_csv = pd.DataFrame([
        {"title": "Contoh A", "release_year": 2021, "rating": "TV-14", "country": "India",
         "listed_in": "International TV Shows, TV Dramas",
         "description": "A family saga follows three generations as they fight to keep their village alive."},
        {"title": "Contoh B", "release_year": 1999, "rating": "R", "country": "United States",
         "listed_in": "Thrillers, Independent Movies",
         "description": "A troubled man wakes up in a motel with no memory and a stranger's gun."},
    ])
    st.download_button("Unduh template CSV", contoh_csv.to_csv(index=False), "template_prediksi.csv", "text/csv")

    berkas = st.file_uploader("Pilih berkas CSV", type="csv")
    if berkas is not None:
        df_in = pd.read_csv(berkas)
        label, prob = prediksi(artefak, df_in)
        df_out = df_in.copy()
        df_out["prediksi"] = label
        df_out["prob_tv_show"] = prob.round(4)
        st.success(f"{len(df_out)} judul diprediksi: {(label == 'Movie').sum()} Movie, "
                   f"{(label == 'TV Show').sum()} TV Show.")
        if "type" in df_out.columns and df_out["type"].isin(["Movie", "TV Show"]).all():
            akurasi = (df_out["type"] == df_out["prediksi"]).mean()
            st.write(f"Kolom `type` tersedia → accuracy pada berkas ini: **{akurasi:.4f}**")
        kolom = [k for k in ["title", "type", "prediksi", "prob_tv_show", "release_year", "rating"] if k in df_out]
        st.dataframe(df_out[kolom], width="stretch", hide_index=True)
        st.download_button("Unduh hasil prediksi", df_out.to_csv(index=False), "hasil_prediksi.csv", "text/csv")

# ------------------------------------------------------------------ tab 3
with tab3:
    a, b = st.columns(2)
    with a:
        st.subheader("Metrik pada data uji")
        st.dataframe(pd.DataFrame({
            "Metrik": ["Accuracy", "Precision (TV Show)", "Recall (TV Show)", "F1-score (TV Show)",
                       "F1 macro", "ROC-AUC", "Average Precision"],
            "Nilai": [round(m[k], 4) for k in ["accuracy", "precision", "recall", "f1",
                                                "f1_macro", "roc_auc", "avg_precision"]],
        }), hide_index=True, width="stretch")
        st.subheader("Confusion matrix")
        st.dataframe(pd.DataFrame(
            [[m["tn"], m["fp"]], [m["fn"], m["tp"]]],
            index=["Aktual Movie", "Aktual TV Show"], columns=["Prediksi Movie", "Prediksi TV Show"]),
            width="stretch")
    with b:
        st.subheader("15 fitur paling berpengaruh")
        st.bar_chart(pd.Series(artefak["fitur_penting"]).sort_values(), horizontal=True)
    st.subheader("Konfigurasi model")
    st.markdown(f"""
- **Algoritma:** Random Forest, `n_estimators=300`, `max_depth=None`, `min_samples_leaf=2`,
  `max_features='sqrt'`, `class_weight='balanced_subsample'`, `random_state=2026`
- **Data:** {m['n_latih']} data latih, {m['n_uji']} data uji (stratified 80:20)
- **Fitur ({m['n_fitur']}):** 4 numerik, one-hot rating, multi-hot genre dan negara, TF-IDF deskripsi (maks. 1.200 kata)
- **Kolom yang tidak dipakai:** `duration` (membocorkan target), `title`, `director`, `cast`, `date_added`
- **Sumber model:** {sumber} · scikit-learn {artefak['versi_sklearn']}
""")
    st.caption("Dataset: Netflix Movies and TV Shows (Shivam Bansal, Kaggle).")
