"""
Aplikasi Streamlit: Klasifikasi Jenis Konten Netflix (Movie vs TV Show) dengan Random Forest
Yolanda Isabella Sriratu Rosari · 2455301197
Jalankan lokal:  streamlit run app.py
"""
import os
import html
import joblib
import pandas as pd
import streamlit as st

from pipeline_netflix import latih_dari_csv, prediksi

st.set_page_config(page_title="Klasifikasi Konten Netflix", page_icon="🎬",
                   layout="wide", initial_sidebar_state="collapsed")

FOLDER_APP = os.path.dirname(os.path.abspath(__file__))
PATH_MODEL = os.path.join(FOLDER_APP, "model_netflix.joblib")
PATH_CSV = os.path.join(FOLDER_APP, "netflix_titles.csv")

MERAH, MERAH_GELAP, BIRU = "#E50914", "#B20710", "#3DA9FC"

# ====================================================================== STYLE
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');
html, body, [class*="css"], .stMarkdown, .stTextInput, .stTextArea, .stSelectbox {{
    font-family: 'Inter', sans-serif;
}}
.stApp {{
    background:
        radial-gradient(1200px 500px at 85% -10%, rgba(229,9,20,.22), transparent 60%),
        radial-gradient(900px 400px at -10% 10%, rgba(61,169,252,.08), transparent 60%),
        #0B0B0F;
}}
.block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px; }}
#MainMenu, footer, header [data-testid="stToolbar"] {{ visibility: hidden; }}

/* ---------- hero ---------- */
.hero {{
    position: relative; overflow: hidden;
    border-radius: 24px; padding: 38px 40px 34px;
    background: linear-gradient(135deg, rgba(229,9,20,.95) 0%, rgba(120,4,10,.95) 55%, rgba(20,20,26,.95) 100%);
    box-shadow: 0 20px 60px rgba(229,9,20,.25);
    margin-bottom: 22px;
}}
.hero::after {{
    content: "🎬"; position: absolute; right: 34px; top: 10px;
    font-size: 150px; opacity: .13; transform: rotate(-12deg);
}}
.hero .kicker {{ letter-spacing: .22em; font-size: 12px; font-weight: 700; color: #FFD7D9; text-transform: uppercase; }}
.hero h1 {{ color: #fff; font-size: 44px; line-height: 1.08; font-weight: 900; margin: 8px 0 10px; padding: 0; }}
.hero p {{ color: #FBE4E5; font-size: 16px; max-width: 720px; margin: 0 0 18px; }}
.chip {{
    display: inline-block; margin: 0 8px 6px 0; padding: 6px 12px; border-radius: 999px;
    background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25);
    color: #fff; font-size: 12.5px; font-weight: 600;
}}

/* ---------- kartu metrik ---------- */
.grid4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 26px; }}
@media (max-width: 800px) {{ .grid4 {{ grid-template-columns: repeat(2, 1fr); }} .hero h1 {{ font-size: 32px; }} }}
.kartu {{
    background: linear-gradient(180deg, #18181F, #121217);
    border: 1px solid #26262F; border-radius: 18px; padding: 18px 20px;
    transition: transform .15s ease, border-color .15s ease;
}}
.kartu:hover {{ transform: translateY(-2px); border-color: {MERAH}; }}
.kartu .lbl {{ color: #9A9AA8; font-size: 12.5px; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; }}
.kartu .val {{ color: #fff; font-size: 30px; font-weight: 800; margin-top: 4px; }}
.kartu .sub {{ color: #6F6F7D; font-size: 12px; margin-top: 2px; }}

/* ---------- tabs ---------- */
.stTabs [data-baseweb="tab-list"], .stTabs [role="tablist"] {{ gap: 10px; border-bottom: none !important; }}
.stTabs [role="tab"] {{
    background: #16161C !important; border: 1px solid #26262F !important; border-radius: 12px !important;
    padding: 10px 20px !important; margin: 0 !important; height: auto !important;
}}
.stTabs [role="tab"] p {{ color: #C9C9D3; font-weight: 600; font-size: 14.5px; }}
.stTabs [role="tab"][aria-selected="true"] {{
    background: linear-gradient(90deg, {MERAH}, {MERAH_GELAP}) !important; border-color: {MERAH} !important;
    box-shadow: 0 6px 18px rgba(229,9,20,.35);
}}
.stTabs [role="tab"][aria-selected="true"] p {{ color: #fff; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none !important; }}

/* ---------- form ---------- */
[data-testid="stForm"] {{
    background: #121217; border: 1px solid #26262F; border-radius: 20px; padding: 22px 24px;
}}
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {{
    border-radius: 12px; font-weight: 700; padding: .65rem 1rem;
}}
.stFormSubmitButton > button {{
    background: linear-gradient(90deg, {MERAH}, {MERAH_GELAP}); border: none; color: #fff;
    box-shadow: 0 8px 24px rgba(229,9,20,.35);
}}
.stFormSubmitButton > button:hover {{ filter: brightness(1.1); color: #fff; }}
.judul-bagian {{ color: #fff; font-size: 20px; font-weight: 800; margin: 6px 0 12px; }}
.judul-bagian span {{ color: {MERAH}; }}

/* ---------- hasil ---------- */
.hasil {{
    border-radius: 22px; padding: 26px 28px; margin-top: 18px;
    border: 1px solid #2A2A33; background: #121217;
    display: grid; grid-template-columns: 220px 1fr; gap: 26px; align-items: center;
}}
@media (max-width: 800px) {{ .hasil {{ grid-template-columns: 1fr; }} }}
.hasil .ikon {{
    border-radius: 18px; height: 170px; display: flex; flex-direction: column;
    align-items: center; justify-content: center; color: #fff;
}}
.hasil .ikon .e {{ font-size: 58px; line-height: 1; }}
.hasil .ikon .t {{ font-size: 26px; font-weight: 900; margin-top: 10px; }}
.hasil .judul {{ color: #9A9AA8; font-size: 13px; text-transform: uppercase; letter-spacing: .08em; font-weight: 700; }}
.hasil .kalimat {{ color: #fff; font-size: 22px; font-weight: 700; margin: 4px 0 16px; }}
.barprob {{ display: flex; height: 16px; border-radius: 999px; overflow: hidden; background: #22222A; }}
.barprob div {{ height: 100%; }}
.legenda {{ display: flex; justify-content: space-between; margin-top: 8px; font-size: 13.5px; color: #C9C9D3; }}
.legenda b {{ color: #fff; }}
.yakin {{ display: inline-block; margin-top: 14px; padding: 6px 12px; border-radius: 999px; font-size: 12.5px; font-weight: 700; }}

/* ---------- confusion matrix ---------- */
.cm {{ display: grid; grid-template-columns: 120px 1fr 1fr; gap: 8px; }}
.cm div {{ border-radius: 12px; padding: 14px; text-align: center; }}
.cm .h {{ color: #9A9AA8; font-size: 12.5px; font-weight: 700; display: flex; align-items: center; justify-content: center; }}
.cm .sel {{ color: #fff; font-weight: 800; font-size: 26px; }}
.cm .sel small {{ display: block; font-size: 11.5px; font-weight: 600; opacity: .8; }}

.info {{ background: #121217; border: 1px solid #26262F; border-radius: 18px; padding: 18px 22px; color: #C9C9D3; }}
.info b {{ color: #fff; }}
.footer {{ text-align: center; color: #6F6F7D; font-size: 12.5px; margin-top: 40px; }}
</style>
""", unsafe_allow_html=True)


# ====================================================================== MODEL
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


def angka(x, d=4):
    return f"{x:.{d}f}".replace(".", ",")


# ====================================================================== HERO
st.markdown(f"""
<div class="hero">
  <div class="kicker">Praktikum Machine Learning · Random Forest</div>
  <h1>Movie atau TV Show?</h1>
  <p>Tebak jenis sebuah judul di katalog Netflix hanya dari metadatanya: tahun rilis, rating usia,
     negara produksi, genre, dan sinopsis cerita.</p>
  <span class="chip">🌲 300 pohon keputusan</span>
  <span class="chip">🧩 {m['n_fitur']:,} fitur</span>
  <span class="chip">🎞️ 8.807 judul Netflix</span>
  <span class="chip">⚙️ Tuning GridSearchCV</span>
</div>
""".replace("1,270", "1.270"), unsafe_allow_html=True)

st.markdown(f"""
<div class="grid4">
  <div class="kartu"><div class="lbl">Accuracy</div><div class="val">{angka(m['accuracy'])}</div><div class="sub">pada {m['n_uji']:,} data uji</div></div>
  <div class="kartu"><div class="lbl">F1-score TV Show</div><div class="val">{angka(m['f1'])}</div><div class="sub">kelas minoritas</div></div>
  <div class="kartu"><div class="lbl">Recall TV Show</div><div class="val">{angka(m['recall'])}</div><div class="sub">TV Show yang ditemukan</div></div>
  <div class="kartu"><div class="lbl">ROC-AUC</div><div class="val">{angka(m['roc_auc'])}</div><div class="sub">daya pembeda kelas</div></div>
</div>
""".replace("1,762", "1.762"), unsafe_allow_html=True)


def kartu_hasil(label, p, judul=""):
    tv = label == "TV Show"
    warna = MERAH if tv else BIRU
    latar = (f"linear-gradient(135deg,{MERAH},{MERAH_GELAP})" if tv
             else "linear-gradient(135deg,#3DA9FC,#1F6FB2)")
    p_kelas = p if tv else 1 - p
    if p_kelas >= .85:
        teks, bg = "Sangat yakin", "rgba(46,204,113,.15); color:#2ECC71"
    elif p_kelas >= .65:
        teks, bg = "Cukup yakin", "rgba(241,196,15,.15); color:#F1C40F"
    else:
        teks, bg = "Kurang yakin, dekat ambang 0,5", "rgba(230,126,34,.15); color:#E67E22"
    nama = f"“{html.escape(judul)}”" if judul.strip() else "Judul ini"
    st.markdown(f"""
    <div class="hasil" style="border-color:{warna}55; box-shadow:0 18px 50px {warna}22;">
      <div class="ikon" style="background:{latar};">
        <div class="e">{'📺' if tv else '🎞️'}</div><div class="t">{label}</div>
      </div>
      <div>
        <div class="judul">Hasil prediksi</div>
        <div class="kalimat">{nama} diprediksi sebagai <span style="color:{warna}">{label}</span></div>
        <div class="barprob">
          <div style="width:{(1 - p) * 100:.1f}%; background:{BIRU};"></div>
          <div style="width:{p * 100:.1f}%; background:{MERAH};"></div>
        </div>
        <div class="legenda">
          <span>🎞️ Movie <b>{(1 - p) * 100:.1f}%</b></span>
          <span>TV Show <b>{p * 100:.1f}%</b> 📺</span>
        </div>
        <span class="yakin" style="background:{bg};">● {teks} ({p_kelas * 100:.1f}%)</span>
      </div>
    </div>
    """, unsafe_allow_html=True)


tab1, tab2, tab3 = st.tabs(["🔮  Prediksi Satu Judul", "📄  Prediksi Banyak (CSV)", "📊  Tentang Model"])

# ====================================================================== TAB 1
CONTOH = {
    "✏️ Isi sendiri": dict(judul="", tahun=2020, rating="TV-MA", negara=["United States"], genre=["Dramas"], desk=""),
    "📺 Contoh TV Show": dict(
        judul="Hometown Secrets", tahun=2019, rating="TV-MA", negara=["South Korea"],
        genre=["International", "Romance", "Dramas"], desk=(
            "In this series, a young detective and her estranged family uncover secrets "
            "across a small town over the course of one turbulent season.")),
    "🎞️ Contoh Movie": dict(
        judul="One Last Heist", tahun=2008, rating="PG-13", negara=["United States"],
        genre=["Action & Adventure", "Comedies"], desk=(
            "When a retired cop is pulled back for one last job, he teams up with an "
            "unlikely partner to stop a heist before the night is over.")),
}

with tab1:
    st.markdown('<div class="judul-bagian">Masukkan metadata <span>judul</span></div>', unsafe_allow_html=True)
    pilih = st.radio("Isi otomatis dengan:", list(CONTOH), horizontal=True, label_visibility="collapsed")
    c = CONTOH[pilih]
    with st.form("form_prediksi"):
        kiri, kanan = st.columns(2, gap="large")
        with kiri:
            judul = st.text_input("🎬 Judul", c["judul"], placeholder="Opsional, tidak dipakai sebagai fitur")
            a, b = st.columns(2)
            tahun = a.number_input("📅 Tahun rilis", 1925, 2030, c["tahun"], step=1)
            rating = b.selectbox("🔞 Rating usia", daftar_rating,
                                 index=daftar_rating.index(c["rating"]) if c["rating"] in daftar_rating else 0)
            negara = st.multiselect("🌍 Negara produksi", daftar_negara,
                                    [n for n in c["negara"] if n in daftar_negara],
                                    placeholder="Pilih satu atau lebih negara")
            negara_lain = st.text_input("➕ Negara lain (opsional)", placeholder="Pisahkan dengan koma, contoh: Indonesia, Thailand")
        with kanan:
            genre = st.multiselect("🎭 Genre", daftar_genre, [g for g in c["genre"] if g in daftar_genre],
                                   placeholder="Pilih genre")
            desk = st.text_area("📝 Sinopsis (bahasa Inggris)", c["desk"], height=205,
                                placeholder="Tempel deskripsi cerita dari Netflix atau IMDb...")
        kirim = st.form_submit_button("🔮  Prediksi Sekarang", width="stretch")

    if kirim:
        semua_negara = negara + [n.strip() for n in negara_lain.split(",") if n.strip()]
        baris = pd.DataFrame([{
            "title": judul, "release_year": tahun, "rating": rating,
            "country": ", ".join(semua_negara) if semua_negara else None,
            "listed_in": ", ".join(genre) if genre else None,
            "description": desk,
        }])
        label, prob = prediksi(artefak, baris)
        kartu_hasil(label[0], float(prob[0]), judul)
        if not desk.strip():
            st.warning("Sinopsis kosong. TF-IDF deskripsi adalah kelompok fitur paling berpengaruh "
                       "(37,38%), jadi prediksi tanpa sinopsis kurang akurat.")

# ====================================================================== TAB 2
with tab2:
    st.markdown('<div class="judul-bagian">Prediksi <span>banyak judul</span> sekaligus</div>', unsafe_allow_html=True)
    st.markdown('<div class="info">Unggah CSV berformat sama dengan <b>netflix_titles.csv</b>. '
                'Kolom yang dipakai: <b>release_year, rating, country, listed_in, description</b>. '
                'Kolom <b>title</b> dan <b>type</b> opsional. Kalau ada kolom <b>type</b>, '
                'aplikasi juga menghitung accuracy-nya.</div>', unsafe_allow_html=True)
    st.write("")
    contoh_csv = pd.DataFrame([
        {"title": "Village of Three", "type": "TV Show", "release_year": 2021, "rating": "TV-14", "country": "India",
         "listed_in": "International TV Shows, TV Dramas",
         "description": "A family saga follows three generations as they fight to keep their village alive across two seasons."},
        {"title": "Motel Nine", "type": "Movie", "release_year": 1999, "rating": "R", "country": "United States",
         "listed_in": "Thrillers, Independent Movies",
         "description": "A troubled man wakes up in a motel with no memory and a stranger's gun."},
    ])
    k1, k2 = st.columns([1, 2])
    k1.download_button("⬇️  Unduh template CSV", contoh_csv.to_csv(index=False),
                       "template_prediksi.csv", "text/csv", width="stretch")
    berkas = st.file_uploader("Pilih berkas CSV", type="csv", label_visibility="collapsed")
    if berkas is not None:
        df_in = pd.read_csv(berkas)
        label, prob = prediksi(artefak, df_in)
        df_out = df_in.copy()
        df_out["prediksi"] = label
        df_out["prob_tv_show"] = prob.round(4)
        n_movie, n_tv = int((label == "Movie").sum()), int((label == "TV Show").sum())
        ada_type = "type" in df_out.columns and df_out["type"].isin(["Movie", "TV Show"]).all()
        akurasi = (df_out["type"] == df_out["prediksi"]).mean() if ada_type else None
        st.markdown(f"""
        <div class="grid4">
          <div class="kartu"><div class="lbl">Total judul</div><div class="val">{len(df_out)}</div></div>
          <div class="kartu"><div class="lbl">🎞️ Movie</div><div class="val" style="color:{BIRU}">{n_movie}</div></div>
          <div class="kartu"><div class="lbl">📺 TV Show</div><div class="val" style="color:{MERAH}">{n_tv}</div></div>
          <div class="kartu"><div class="lbl">Accuracy berkas</div><div class="val">{angka(akurasi) if akurasi is not None else '–'}</div></div>
        </div>""", unsafe_allow_html=True)
        kolom = [k for k in ["title", "type", "prediksi", "prob_tv_show", "release_year", "rating"] if k in df_out]
        st.dataframe(df_out[kolom], width="stretch", hide_index=True,
                     column_config={"prob_tv_show": st.column_config.ProgressColumn(
                         "Prob. TV Show", min_value=0, max_value=1, format="%.3f")})
        st.download_button("⬇️  Unduh hasil prediksi", df_out.to_csv(index=False),
                           "hasil_prediksi.csv", "text/csv")

# ====================================================================== TAB 3
with tab3:
    kiri, kanan = st.columns(2, gap="large")
    with kiri:
        st.markdown('<div class="judul-bagian">Metrik pada <span>data uji</span></div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame({
            "Metrik": ["Accuracy", "Precision (TV Show)", "Recall (TV Show)", "F1-score (TV Show)",
                       "F1 macro", "ROC-AUC", "Average Precision"],
            "Nilai": [m[k] for k in ["accuracy", "precision", "recall", "f1", "f1_macro", "roc_auc", "avg_precision"]],
        }), hide_index=True, width="stretch",
            column_config={"Nilai": st.column_config.ProgressColumn("Nilai", min_value=0, max_value=1, format="%.4f")})

        st.markdown('<div class="judul-bagian">Confusion <span>matrix</span></div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="cm">
          <div></div><div class="h">Prediksi Movie</div><div class="h">Prediksi TV Show</div>
          <div class="h">Aktual Movie</div>
          <div class="sel" style="background:#1F6FB2">{m['tn']:,}<small>TN · benar</small></div>
          <div class="sel" style="background:#2A2A33">{m['fp']}<small>FP · salah</small></div>
          <div class="h">Aktual TV Show</div>
          <div class="sel" style="background:#2A2A33">{m['fn']}<small>FN · salah</small></div>
          <div class="sel" style="background:{MERAH_GELAP}">{m['tp']}<small>TP · benar</small></div>
        </div>""".replace(",", "."), unsafe_allow_html=True)

    with kanan:
        st.markdown('<div class="judul-bagian">15 fitur <span>paling berpengaruh</span></div>', unsafe_allow_html=True)
        penting = pd.Series(artefak["fitur_penting"]).rename("importance").reset_index()
        penting.columns = ["fitur", "importance"]
        st.bar_chart(penting, x="fitur", y="importance", horizontal=True, color=MERAH,
                     sort="-importance", height=470)

    st.markdown('<div class="judul-bagian">Alur <span>model</span></div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="info">
    <b>1. Cleaning</b>: durasi yang salah masuk kolom rating dipindahkan, NR/UR menjadi Unrated, negara kosong menjadi Unknown,
    dan genre varian Movies/TV Shows disatukan supaya tidak membocorkan target.<br>
    <b>2. Fitur ({m['n_fitur']:,})</b>: 4 numerik (tahun rilis, jumlah genre, jumlah negara, jumlah kata), one-hot rating,
    multi-hot genre dan negara, serta TF-IDF sinopsis (maks. 1.200 kata).<br>
    <b>3. Model</b>: Random Forest dengan <code>n_estimators=300</code>, <code>min_samples_leaf=2</code>,
    <code>max_features='sqrt'</code>, <code>class_weight='balanced_subsample'</code>, dan ambang keputusan 0,5.<br>
    <b>4. Data</b>: {m['n_latih']:,} data latih dan {m['n_uji']:,} data uji (stratified 80:20, random_state=2026).
    Kolom <code>duration</code> tidak dipakai karena membocorkan target.<br>
    <span style="color:#6F6F7D">Sumber model: {sumber} · scikit-learn {artefak['versi_sklearn']}</span>
    </div>""".replace("1,270", "1.270").replace("7,045", "7.045").replace("1,762", "1.762"),
        unsafe_allow_html=True)

st.markdown("""
<div class="footer">
  Dibuat oleh <b>Yolanda Isabella Sriratu Rosari</b> · 2455301197 · Politeknik Caltex Riau<br>
  Dataset: Netflix Movies and TV Shows (Shivam Bansal, Kaggle) · Praktikum Machine Learning 2026/2027
</div>""", unsafe_allow_html=True)
