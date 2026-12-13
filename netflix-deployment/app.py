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

st.set_page_config(page_title="Movie atau TV Show? · Klasifikasi Netflix", page_icon="🎬",
                   layout="wide", initial_sidebar_state="collapsed")

FOLDER_APP = os.path.dirname(os.path.abspath(__file__))
PATH_MODEL = os.path.join(FOLDER_APP, "model_netflix.joblib")
PATH_CSV = os.path.join(FOLDER_APP, "netflix_titles.csv")

MERAH, MERAH_TUA, EMAS, KRIM, TEAL = "#E50914", "#8C0A10", "#E8B04A", "#F3EBDD", "#5EC8C0"


def tampil(teks):
    """Render HTML tanpa baris kosong/indentasi agar tidak dibaca sebagai blok kode Markdown."""
    st.markdown(" ".join(b.strip() for b in teks.splitlines() if b.strip()), unsafe_allow_html=True)


# ====================================================================== STYLE
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Serif+Display:ital@0;1&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, .stApp, .stMarkdown, p, label, input, textarea, button, [data-baseweb] {{
    font-family: 'Plus Jakarta Sans', sans-serif;
}}
.stApp {{
    background:
        radial-gradient(900px 520px at 100% 0%, rgba(229,9,20,.20), transparent 62%),
        radial-gradient(700px 420px at 0% 30%, rgba(232,176,74,.07), transparent 60%),
        #0E0B0A;
}}
.stApp::before {{
    content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0; opacity: .06;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='160' height='160'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='3'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
}}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1180px; position: relative; z-index: 1; }}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {{ visibility: hidden; }}
[data-testid="stHeader"] {{ background: transparent; }}

/* ---------- nav ---------- */
.nav {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 26px; }}
.logo {{ font-family: 'Bebas Neue'; font-size: 30px; letter-spacing: .06em; color: {MERAH}; line-height: 1; }}
.logo span {{ color: {KRIM}; }}
.nav .meta {{ color: #8E857A; font-size: 12.5px; letter-spacing: .08em; text-transform: uppercase; }}
.nav .meta b {{ color: {KRIM}; font-weight: 700; }}

/* ---------- hero ---------- */
.hero {{ display: grid; grid-template-columns: 1.15fr .85fr; gap: 30px; align-items: center; margin-bottom: 26px; }}
.eyebrow {{ display: inline-flex; gap: 8px; align-items: center; color: {EMAS}; font-size: 12px; font-weight: 700;
           letter-spacing: .22em; text-transform: uppercase; }}
.eyebrow::before {{ content: ""; width: 26px; height: 1px; background: {EMAS}; }}
.hero h1 {{ font-family: 'Bebas Neue'; font-weight: 400; color: {KRIM}; font-size: 104px; line-height: .86;
           letter-spacing: .01em; margin: 14px 0 6px; padding: 0; }}
.hero h1 em {{ font-family: 'DM Serif Display'; font-style: italic; color: {MERAH}; font-size: 74px;
              letter-spacing: 0; text-transform: none; padding: 0 6px; }}
.hero p.lead {{ color: #B9AFA3; font-size: 16.5px; line-height: 1.65; max-width: 540px; margin: 14px 0 20px; }}
.pill {{ display: inline-block; margin: 0 8px 8px 0; padding: 7px 14px; border-radius: 999px; font-size: 12.5px;
        font-weight: 600; color: {KRIM}; background: rgba(243,235,221,.05); border: 1px solid rgba(243,235,221,.14); }}

.posters {{ position: relative; height: 330px; }}
.poster {{ position: absolute; width: 150px; height: 250px; border-radius: 14px; padding: 16px;
          display: flex; flex-direction: column; justify-content: flex-end; color: #fff;
          box-shadow: 0 24px 50px rgba(0,0,0,.55); border: 1px solid rgba(255,255,255,.08); overflow: hidden; }}
.poster::before {{ content: ""; position: absolute; inset: 0;
                  background: linear-gradient(180deg, transparent 35%, rgba(0,0,0,.65)); }}
.poster > * {{ position: relative; }}
.poster .tag {{ font-size: 10px; font-weight: 800; letter-spacing: .18em; opacity: .85; }}
.poster .nm {{ font-family: 'Bebas Neue'; font-size: 30px; line-height: .95; letter-spacing: .02em; }}
.poster .big {{ position: absolute; top: 12px; right: 14px; left: auto; font-size: 44px; opacity: .9; }}
.p1 {{ left: 0;  top: 46px; transform: rotate(-9deg); background: linear-gradient(160deg,#5B1013,#1B0B0C); }}
.p2 {{ left: calc(50% - 75px); top: 0;  transform: rotate(2deg);  z-index: 2; background: linear-gradient(160deg,{MERAH},#5A0408); }}
.p3 {{ right: 0; top: 52px; text-align: right; align-items: flex-end; transform: rotate(10deg); background: linear-gradient(160deg,#2A4A4C,#0F1A1B); }}
.p3 .big {{ left: 14px; right: auto; }}
.poster:hover {{ transform: rotate(0) translateY(-6px); transition: transform .25s ease; z-index: 3; }}

/* ---------- marquee ---------- */
.marquee {{ overflow: hidden; border-top: 1px solid #2A2320; border-bottom: 1px solid #2A2320;
           padding: 12px 0; margin: 4px 0 26px; mask-image: linear-gradient(90deg,transparent,#000 8%,#000 92%,transparent); }}
.marquee .track {{ display: inline-flex; gap: 34px; white-space: nowrap; animation: geser 38s linear infinite; }}
.marquee span {{ font-family: 'Bebas Neue'; font-size: 22px; letter-spacing: .08em; color: #5E554D; }}
.marquee span.on {{ color: {EMAS}; }}
@keyframes geser {{ from {{ transform: translateX(0); }} to {{ transform: translateX(-50%); }} }}

/* ---------- metrik film strip ---------- */
.strip {{ display: grid; grid-template-columns: repeat(4,1fr); gap: 0; margin-bottom: 30px; border-radius: 18px;
         background: #151110; border: 1px solid #2A2320; position: relative; overflow: hidden; }}
.strip::before, .strip::after {{ content: ""; position: absolute; left: 0; right: 0; height: 10px;
         background: radial-gradient(circle at 9px 5px, #0E0B0A 3.2px, transparent 3.6px) 0 0/18px 10px repeat-x; }}
.strip::before {{ top: 4px; }} .strip::after {{ bottom: 4px; }}
.frame {{ padding: 26px 24px 24px; border-right: 1px dashed #2A2320; }}
.frame:last-child {{ border-right: none; }}
.frame .lbl {{ color: #8E857A; font-size: 11.5px; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; }}
.frame .val {{ font-family: 'DM Serif Display'; color: {KRIM}; font-size: 40px; line-height: 1.05; margin-top: 6px; }}
.frame .val small {{ font-size: 20px; color: #8E857A; }}
.frame .sub {{ color: #6E655C; font-size: 12px; margin-top: 4px; }}
.frame .bar {{ height: 3px; background: #2A2320; border-radius: 9px; margin-top: 12px; overflow: hidden; }}
.frame .bar div {{ height: 100%; background: linear-gradient(90deg,{MERAH},{EMAS}); }}

@media (max-width: 860px) {{
  .hero {{ grid-template-columns: 1fr; }} .hero h1 {{ font-size: 72px; }} .hero h1 em {{ font-size: 52px; }}
  .posters {{ display: none; }} .strip {{ grid-template-columns: repeat(2,1fr); }}
  .frame:nth-child(2) {{ border-right: none; }}
}}

/* ---------- tabs ---------- */
.stTabs [role="tablist"] {{ gap: 6px; border-bottom: 1px solid #2A2320 !important; padding-bottom: 0; }}
.stTabs [role="tab"] {{ background: transparent !important; border: none !important; padding: 12px 18px !important;
                       height: auto !important; border-radius: 0 !important; }}
.stTabs [role="tab"] p {{ color: #8E857A; font-weight: 700; font-size: 14.5px; letter-spacing: .02em; }}
.stTabs [role="tab"][aria-selected="true"] p {{ color: {KRIM}; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {MERAH} !important; height: 3px !important; border-radius: 3px; }}
.stTabs [data-baseweb="tab-border"] {{ display: none !important; }}
.stTabs [role="tabpanel"] {{ padding-top: 22px; }}

/* ---------- judul bagian ---------- */
.sec {{ display: flex; align-items: baseline; gap: 12px; margin: 4px 0 14px; }}
.sec .no {{ font-family: 'Bebas Neue'; color: {MERAH}; font-size: 22px; letter-spacing: .06em; }}
.sec .t {{ font-family: 'DM Serif Display'; color: {KRIM}; font-size: 28px; }}
.sec .t i {{ color: {EMAS}; }}
.hint {{ color: #8E857A; font-size: 13.5px; margin: -6px 0 14px; }}

/* ---------- widget ---------- */
[data-testid="stForm"] {{ background: linear-gradient(180deg,#17120F,#120E0C); border: 1px solid #2A2320;
                         border-radius: 22px; padding: 26px 28px 22px; }}
[data-testid="stWidgetLabel"] p {{ color: #CFC5B8 !important; font-weight: 600; font-size: 13.5px; }}
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"], .stNumberInput > div > div {{
    background: #0E0B0A !important; border-color: #2F2724 !important; border-radius: 12px !important; }}
[data-baseweb="tag"] {{ background: rgba(229,9,20,.16) !important; border: 1px solid rgba(229,9,20,.45); border-radius: 999px !important; }}
[data-baseweb="tag"] span {{ color: #FFD9DB !important; }}
[role="radiogroup"] {{ gap: 8px; flex-wrap: wrap; }}
[role="radiogroup"] label {{ background: #17120F; border: 1px solid #2A2320; border-radius: 999px;
                            padding: 6px 14px 6px 10px !important; margin: 0 !important; }}
[role="radiogroup"] label:has(input:checked) {{ border-color: {EMAS}; background: rgba(232,176,74,.08); }}
.stFormSubmitButton > button {{ background: linear-gradient(90deg,{MERAH},#B20710) !important; color: #fff !important;
    border: none !important; border-radius: 14px !important; padding: .8rem 1rem !important; font-weight: 800 !important;
    letter-spacing: .04em; box-shadow: 0 12px 30px rgba(229,9,20,.35); transition: transform .15s ease; }}
.stFormSubmitButton > button:hover {{ transform: translateY(-1px); filter: brightness(1.08); }}
.stDownloadButton > button {{ background: transparent !important; border: 1px solid {EMAS} !important; color: {EMAS} !important;
    border-radius: 12px !important; font-weight: 700 !important; }}
[data-testid="stFileUploaderDropzone"] {{ background: #120E0C; border: 1.5px dashed #3A302B; border-radius: 18px; }}

/* ---------- tiket hasil ---------- */
.tiket {{ display: grid; grid-template-columns: 250px 1fr; margin-top: 22px; border-radius: 22px; overflow: hidden;
         background: #17120F; border: 1px solid #2A2320; box-shadow: 0 28px 60px rgba(0,0,0,.45);
         animation: muncul .5s cubic-bezier(.2,.8,.2,1); }}
@keyframes muncul {{ from {{ opacity: 0; transform: translateY(14px) scale(.98); }} to {{ opacity: 1; transform: none; }} }}
.stub {{ position: relative; padding: 26px 24px; color: #fff; display: flex; flex-direction: column; justify-content: space-between; }}
.stub::after {{ content: ""; position: absolute; right: -9px; top: 0; bottom: 0; width: 18px;
               background: radial-gradient(circle, #0E0B0A 6px, transparent 6.5px) 0 0/18px 22px repeat-y; }}
.stub .k {{ font-size: 10.5px; font-weight: 800; letter-spacing: .24em; opacity: .8; }}
.stub .lab {{ font-family: 'Bebas Neue'; font-size: 58px; line-height: .9; letter-spacing: .02em; margin: 14px 0 6px; }}
.stub .ic {{ font-size: 44px; }}
.stub .seri {{ font-family: monospace; font-size: 11px; opacity: .7; letter-spacing: .1em; }}
.isi {{ padding: 26px 30px; display: grid; grid-template-columns: 1fr 150px; gap: 24px; align-items: center; }}
.isi .k {{ color: #8E857A; font-size: 11px; font-weight: 800; letter-spacing: .2em; text-transform: uppercase; }}
.isi .kal {{ font-family: 'DM Serif Display'; color: {KRIM}; font-size: 26px; line-height: 1.25; margin: 6px 0 18px; }}
.isi .kal i {{ color: {EMAS}; }}
.prob {{ display: flex; height: 10px; border-radius: 99px; overflow: hidden; background: #2A2320; }}
.leg {{ display: flex; justify-content: space-between; color: #B9AFA3; font-size: 13px; margin-top: 8px; }}
.leg b {{ color: {KRIM}; }}
.badge {{ display: inline-block; margin-top: 16px; padding: 6px 14px; border-radius: 999px; font-size: 12px; font-weight: 800; letter-spacing: .04em; }}
.ring {{ width: 140px; height: 140px; border-radius: 50%; display: grid; place-items: center; }}
.ring > div {{ width: 108px; height: 108px; border-radius: 50%; background: #17120F; display: grid; place-items: center; text-align: center; }}
.ring b {{ font-family: 'DM Serif Display'; color: {KRIM}; font-size: 30px; line-height: 1; display: block; }}
.ring small {{ color: #8E857A; font-size: 10.5px; letter-spacing: .14em; font-weight: 700; }}
@media (max-width: 860px) {{ .tiket {{ grid-template-columns: 1fr; }} .stub::after {{ display: none; }}
                            .isi {{ grid-template-columns: 1fr; }} }}

/* ---------- lain-lain ---------- */
.kartu {{ background: #17120F; border: 1px solid #2A2320; border-radius: 18px; padding: 18px 20px; }}
.kartu .lbl {{ color: #8E857A; font-size: 11.5px; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; }}
.kartu .val {{ font-family: 'DM Serif Display'; color: {KRIM}; font-size: 34px; margin-top: 4px; }}
.g4 {{ display: grid; grid-template-columns: repeat(4,1fr); gap: 12px; margin: 18px 0; }}
@media (max-width: 860px) {{ .g4 {{ grid-template-columns: repeat(2,1fr); }} }}
.info {{ background: #17120F; border: 1px solid #2A2320; border-radius: 18px; padding: 18px 22px;
        color: #B9AFA3; font-size: 14px; line-height: 1.7; }}
.info b {{ color: {KRIM}; }}
.info code {{ color: {EMAS}; background: rgba(232,176,74,.08); }}
.cm {{ display: grid; grid-template-columns: 110px 1fr 1fr; gap: 8px; }}
.cm div {{ border-radius: 14px; padding: 16px 10px; text-align: center; }}
.cm .h {{ color: #8E857A; font-size: 12px; font-weight: 700; display: flex; align-items: center; justify-content: center; }}
.cm .c {{ font-family: 'DM Serif Display'; color: #fff; font-size: 32px; line-height: 1; }}
.cm .c small {{ display: block; font-family: 'Plus Jakarta Sans'; font-size: 11px; font-weight: 700; opacity: .8; margin-top: 6px; letter-spacing: .08em; }}
.langkah {{ display: grid; grid-template-columns: repeat(4,1fr); gap: 12px; margin-top: 6px; }}
.langkah div {{ background: #17120F; border: 1px solid #2A2320; border-radius: 18px; padding: 18px; color: #B9AFA3; font-size: 13px; line-height: 1.6; }}
.langkah b {{ display: block; font-family: 'Bebas Neue'; color: {EMAS}; font-size: 30px; font-weight: 400; line-height: 1; margin-bottom: 6px; }}
.langkah strong {{ color: {KRIM}; display: block; margin-bottom: 4px; font-size: 14px; }}
@media (max-width: 860px) {{ .langkah {{ grid-template-columns: 1fr 1fr; }} }}
.footer {{ display: flex; justify-content: space-between; flex-wrap: wrap; gap: 10px; color: #6E655C; font-size: 12.5px;
          margin-top: 48px; padding-top: 18px; border-top: 1px solid #2A2320; }}
.footer b {{ color: #B9AFA3; }}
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


def ribuan(x):
    return f"{x:,}".replace(",", ".")


# ====================================================================== HERO
tampil(f"""
<div class="nav">
  <div class="logo">NETFLIX<span>·ML</span></div>
  <div class="meta">Proyek Akhir Machine Learning · <b>Random Forest</b></div>
</div>
<div class="hero">
  <div>
    <div class="eyebrow">Klasifikasi jenis konten</div>
    <h1>MOVIE<br><em>atau</em>TV SHOW?</h1>
    <p class="lead">Masukkan tahun rilis, rating usia, negara, genre, dan sinopsis sebuah judul.
    Model Random Forest yang dilatih dari {ribuan(8807)} judul Netflix akan menebak apakah judul itu film atau serial.</p>
    <span class="pill">🌲 300 pohon keputusan</span>
    <span class="pill">🧩 {ribuan(m['n_fitur'])} fitur</span>
    <span class="pill">⚙️ Tuning GridSearchCV</span>
  </div>
  <div class="posters">
    <div class="poster p1"><div class="big">🎞️</div><div class="tag">MOVIE</div><div class="nm">Indie<br>Drama</div></div>
    <div class="poster p2"><div class="big">🍿</div><div class="tag">?</div><div class="nm">Judul<br>Kamu</div></div>
    <div class="poster p3"><div class="big">📺</div><div class="tag">TV SHOW</div><div class="nm">British<br>Crime</div></div>
  </div>
</div>
""")

genre_marquee = "".join(f'<span class="{"on" if i % 4 == 0 else ""}">{html.escape(g)}</span><span>✦</span>'
                        for i, g in enumerate(daftar_genre))
tampil(f'<div class="marquee"><div class="track">{genre_marquee}{genre_marquee}</div></div>')


def frame(lbl, nilai, sub):
    return (f'<div class="frame"><div class="lbl">{lbl}</div><div class="val">{angka(nilai, 3)}</div>'
            f'<div class="sub">{sub}</div><div class="bar"><div style="width:{nilai * 100:.1f}%"></div></div></div>')


tampil('<div class="strip">'
       + frame("Accuracy", m["accuracy"], f"{ribuan(m['n_uji'])} data uji")
       + frame("F1-score TV Show", m["f1"], "kelas minoritas")
       + frame("Recall TV Show", m["recall"], "TV Show yang ditemukan")
       + frame("ROC-AUC", m["roc_auc"], "daya pembeda kelas")
       + '</div>')


def judul_bagian(no, teks, hint=""):
    tampil(f'<div class="sec"><span class="no">{no}</span><span class="t">{teks}</span></div>'
           + (f'<div class="hint">{hint}</div>' if hint else ""))


def tiket(label, p, judul=""):
    tv = label == "TV Show"
    warna = MERAH if tv else TEAL
    latar = (f"linear-gradient(160deg,{MERAH},{MERAH_TUA})" if tv
             else "linear-gradient(160deg,#3E8F89,#163B39)")
    p_kelas = p if tv else 1 - p
    if p_kelas >= .85:
        teks, gaya = "SANGAT YAKIN", "background:rgba(94,200,120,.12);color:#7BD88F"
    elif p_kelas >= .65:
        teks, gaya = "CUKUP YAKIN", f"background:rgba(232,176,74,.12);color:{EMAS}"
    else:
        teks, gaya = "KURANG YAKIN · DEKAT AMBANG 0,5", "background:rgba(230,126,34,.14);color:#F0A35E"
    nama = f"“{html.escape(judul)}”" if judul.strip() else "Judul ini"
    seri = f"NFX-{abs(hash((judul, round(p, 4)))) % 100000:05d}"
    tampil(f"""
    <div class="tiket">
      <div class="stub" style="background:{latar};">
        <div class="k">ADMIT ONE · HASIL</div>
        <div><div class="ic">{'📺' if tv else '🎞️'}</div><div class="lab">{label.upper()}</div></div>
        <div class="seri">{seri}</div>
      </div>
      <div class="isi">
        <div>
          <div class="k">Hasil prediksi Random Forest</div>
          <div class="kal">{nama} diprediksi sebagai <i>{label}</i>.</div>
          <div class="prob">
            <div style="width:{(1 - p) * 100:.1f}%;background:{TEAL};"></div>
            <div style="width:{p * 100:.1f}%;background:{MERAH};"></div>
          </div>
          <div class="leg"><span>🎞️ Movie <b>{(1 - p) * 100:.1f}%</b></span><span>TV Show <b>{p * 100:.1f}%</b> 📺</span></div>
          <span class="badge" style="{gaya}">● {teks}</span>
        </div>
        <div class="ring" style="background:conic-gradient({warna} {p_kelas * 360:.0f}deg, #2A2320 0);">
          <div><span><b>{p_kelas * 100:.0f}%</b><small>KEYAKINAN</small></span></div>
        </div>
      </div>
    </div>
    """)


tab1, tab2, tab3 = st.tabs(["🍿  Prediksi Satu Judul", "🗂️  Prediksi Banyak (CSV)", "📊  Tentang Model"])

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
    judul_bagian("01", "Ceritakan <i>judulnya</i>", "Pilih contoh untuk mengisi otomatis, atau isi sendiri.")
    pilih = st.radio("Isi otomatis dengan:", list(CONTOH), horizontal=True, label_visibility="collapsed")
    c = CONTOH[pilih]
    with st.form("form_prediksi", border=False):
        kiri, kanan = st.columns(2, gap="large")
        with kiri:
            judul = st.text_input("Judul", c["judul"], placeholder="Opsional, tidak dipakai sebagai fitur")
            a, b = st.columns(2)
            tahun = a.number_input("Tahun rilis", 1925, 2030, c["tahun"], step=1)
            rating = b.selectbox("Rating usia", daftar_rating,
                                 index=daftar_rating.index(c["rating"]) if c["rating"] in daftar_rating else 0)
            negara = st.multiselect("Negara produksi", daftar_negara,
                                    [n for n in c["negara"] if n in daftar_negara],
                                    placeholder="Pilih satu atau lebih negara")
            negara_lain = st.text_input("Negara lain (opsional)", placeholder="Pisahkan dengan koma, contoh: Indonesia, Thailand")
        with kanan:
            genre = st.multiselect("Genre", daftar_genre, [g for g in c["genre"] if g in daftar_genre],
                                   placeholder="Pilih genre")
            desk = st.text_area("Sinopsis (bahasa Inggris)", c["desk"], height=212,
                                placeholder="Tempel deskripsi cerita dari Netflix atau IMDb...")
        kirim = st.form_submit_button("🎬  PREDIKSI SEKARANG", width="stretch")

    if kirim:
        semua_negara = negara + [n.strip() for n in negara_lain.split(",") if n.strip()]
        baris = pd.DataFrame([{
            "title": judul, "release_year": tahun, "rating": rating,
            "country": ", ".join(semua_negara) if semua_negara else None,
            "listed_in": ", ".join(genre) if genre else None,
            "description": desk,
        }])
        label, prob = prediksi(artefak, baris)
        tiket(label[0], float(prob[0]), judul)
        if not desk.strip():
            st.warning("Sinopsis kosong. TF-IDF deskripsi adalah kelompok fitur paling berpengaruh "
                       "(37,38%), jadi prediksi tanpa sinopsis kurang akurat.")

# ====================================================================== TAB 2
with tab2:
    judul_bagian("02", "Banyak judul <i>sekaligus</i>")
    tampil('<div class="info">Unggah CSV berformat sama dengan <b>netflix_titles.csv</b>. '
           'Kolom yang dipakai: <code>release_year</code>, <code>rating</code>, <code>country</code>, '
           '<code>listed_in</code>, dan <code>description</code>. Kolom <code>title</code> dan <code>type</code> '
           'opsional. Kalau ada kolom <code>type</code>, aplikasi juga menghitung accuracy-nya.</div>')
    st.write("")
    contoh_csv = pd.DataFrame([
        {"title": "Village of Three", "type": "TV Show", "release_year": 2021, "rating": "TV-14", "country": "India",
         "listed_in": "International TV Shows, TV Dramas",
         "description": "A family saga follows three generations as they fight to keep their village alive across two seasons."},
        {"title": "Motel Nine", "type": "Movie", "release_year": 1999, "rating": "R", "country": "United States",
         "listed_in": "Thrillers, Independent Movies",
         "description": "A troubled man wakes up in a motel with no memory and a stranger's gun."},
    ])
    k1, _ = st.columns([1, 2])
    k1.download_button("⬇  Unduh template CSV", contoh_csv.to_csv(index=False),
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
        tampil(f"""
        <div class="g4">
          <div class="kartu"><div class="lbl">Total judul</div><div class="val">{len(df_out)}</div></div>
          <div class="kartu"><div class="lbl">🎞️ Movie</div><div class="val" style="color:{TEAL}">{n_movie}</div></div>
          <div class="kartu"><div class="lbl">📺 TV Show</div><div class="val" style="color:{MERAH}">{n_tv}</div></div>
          <div class="kartu"><div class="lbl">Accuracy berkas</div><div class="val">{angka(akurasi) if akurasi is not None else '–'}</div></div>
        </div>""")
        kolom = [k for k in ["title", "type", "prediksi", "prob_tv_show", "release_year", "rating"] if k in df_out]
        st.dataframe(df_out[kolom], width="stretch", hide_index=True,
                     column_config={"prob_tv_show": st.column_config.ProgressColumn(
                         "Prob. TV Show", min_value=0, max_value=1, format="%.3f")})
        st.download_button("⬇  Unduh hasil prediksi", df_out.to_csv(index=False),
                           "hasil_prediksi.csv", "text/csv")

# ====================================================================== TAB 3
with tab3:
    kiri, kanan = st.columns(2, gap="large")
    with kiri:
        judul_bagian("03", "Metrik pada <i>data uji</i>")
        st.dataframe(pd.DataFrame({
            "Metrik": ["Accuracy", "Precision (TV Show)", "Recall (TV Show)", "F1-score (TV Show)",
                       "F1 macro", "ROC-AUC", "Average Precision"],
            "Nilai": [m[k] for k in ["accuracy", "precision", "recall", "f1", "f1_macro", "roc_auc", "avg_precision"]],
        }), hide_index=True, width="stretch",
            column_config={"Nilai": st.column_config.ProgressColumn("Nilai", min_value=0, max_value=1, format="%.4f")})

        judul_bagian("04", "Confusion <i>matrix</i>")
        tampil(f"""
        <div class="cm">
          <div></div><div class="h">Prediksi Movie</div><div class="h">Prediksi TV Show</div>
          <div class="h">Aktual Movie</div>
          <div class="c" style="background:linear-gradient(160deg,#3E8F89,#163B39)">{ribuan(m['tn'])}<small>TN · BENAR</small></div>
          <div class="c" style="background:#241D1A">{m['fp']}<small>FP · SALAH</small></div>
          <div class="h">Aktual TV Show</div>
          <div class="c" style="background:#241D1A">{m['fn']}<small>FN · SALAH</small></div>
          <div class="c" style="background:linear-gradient(160deg,{MERAH},{MERAH_TUA})">{m['tp']}<small>TP · BENAR</small></div>
        </div>""")

    with kanan:
        judul_bagian("05", "15 fitur <i>paling berpengaruh</i>")
        penting = pd.Series(artefak["fitur_penting"]).rename("importance").reset_index()
        penting.columns = ["fitur", "importance"]
        st.bar_chart(penting, x="fitur", y="importance", horizontal=True, color=MERAH,
                     sort="-importance", height=500)

    judul_bagian("06", "Di balik <i>layar</i>")
    tampil(f"""
    <div class="langkah">
      <div><b>01</b><strong>Cleaning</strong>Durasi yang salah masuk kolom rating dipindahkan, NR/UR menjadi Unrated,
      negara kosong menjadi Unknown, dan genre varian Movies/TV Shows disatukan agar tidak membocorkan target.</div>
      <div><b>02</b><strong>{ribuan(m['n_fitur'])} fitur</strong>4 numerik, one-hot rating, multi-hot genre dan negara,
      serta TF-IDF sinopsis (maksimal 1.200 kata).</div>
      <div><b>03</b><strong>Random Forest</strong><code>n_estimators=300</code>, <code>min_samples_leaf=2</code>,
      <code>max_features='sqrt'</code>, <code>class_weight='balanced_subsample'</code>, ambang 0,5.</div>
      <div><b>04</b><strong>Data</strong>{ribuan(m['n_latih'])} data latih dan {ribuan(m['n_uji'])} data uji
      (stratified 80:20, random_state=2026). Kolom <code>duration</code> tidak dipakai.</div>
    </div>
    <div class="hint" style="margin-top:12px">Sumber model: {sumber} · scikit-learn {artefak['versi_sklearn']}</div>
    """)

tampil("""
<div class="footer">
  <span>Dibuat oleh <b>Yolanda Isabella Sriratu Rosari</b> · 2455301197 · Politeknik Caltex Riau</span>
  <span>Dataset: Netflix Movies and TV Shows (Shivam Bansal, Kaggle)</span>
</div>""")
