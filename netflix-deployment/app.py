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
