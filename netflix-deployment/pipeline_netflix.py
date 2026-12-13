"""
pipeline_netflix.py
Pipeline klasifikasi Movie vs TV Show (dataset Netflix Movies and TV Shows).

Isi modul ini mengikuti laporan praktikum:
- Bab IV  Data Cleaning        : perbaikan rating, negara, penyatuan genre
- Bab V   Transformation & FE  : label biner, fitur turunan, one-hot, multi-hot, TF-IDF
- Bab VI  Modeling             : Random Forest hasil GridSearchCV

Modul ini dipakai oleh latih_dan_simpan.py (training) dan app.py (deployment),
sehingga data yang masuk ke aplikasi diolah dengan cara yang sama persis
seperti saat model dilatih.
"""

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score,
                             confusion_matrix)

SEED = 2026
LABEL_NAMA = {0: "Movie", 1: "TV Show"}

# ---------------------------------------------------------------- 4.2 Rating
KAMUS_RATING = {
    "NR": "Unrated", "UR": "Unrated",
    "NC-17": "Other", "TV-Y7-FV": "Other",
}

# ---------------------------------------------------------------- 4.4 Genre
# Varian Movies dan TV Shows yang bermakna sama disatukan.
# Label umum "Movies" dan "TV Shows" dibuang karena identik dengan target.
KAMUS_GENRE = {
    "Action & Adventure": "Action & Adventure",
    "TV Action & Adventure": "Action & Adventure",
    "Anime Features": "Anime",
    "Anime Series": "Anime",
    "Children & Family Movies": "Kids & Family",
    "Kids' TV": "Kids & Family",
    "Classic Movies": "Classic & Cult",
    "Cult Movies": "Classic & Cult",
    "Classic & Cult TV": "Classic & Cult",
    "Comedies": "Comedies",
    "TV Comedies": "Comedies",
    "Documentaries": "Documentaries",
    "Docuseries": "Documentaries",
    "Dramas": "Dramas",
    "TV Dramas": "Dramas",
    "Horror Movies": "Horror",
    "TV Horror": "Horror",
    "International Movies": "International",
    "International TV Shows": "International",
    "Romantic Movies": "Romantic",
    "Romantic TV Shows": "Romantic",
    "Sci-Fi & Fantasy": "Sci-Fi & Fantasy",
    "TV Sci-Fi & Fantasy": "Sci-Fi & Fantasy",
    "Stand-Up Comedy": "Stand-Up Comedy",
    "Stand-Up Comedy & Talk Shows": "Stand-Up Comedy",
    "Thrillers": "Thrillers",
    "TV Thrillers": "Thrillers",
    # genre yang memang khas satu format
    "Faith & Spirituality": "Faith & Spirituality",
    "Independent Movies": "Independent",
    "LGBTQ Movies": "LGBTQ",
    "Music & Musicals": "Music & Musicals",
    "Sports Movies": "Sports",
    "British TV Shows": "British",
    "Crime TV Shows": "Crime",
    "Korean TV Shows": "Korean",
    "Reality TV": "Reality",
    "Science & Nature TV": "Science & Nature",
    "Spanish-Language TV Shows": "Spanish-Language",
    "Teen TV Shows": "Teen",
    "TV Mysteries": "Mysteries",
}
LABEL_UMUM = {"Movies", "TV Shows"}


def seragamkan_rating(nilai):
    if pd.isna(nilai) or str(nilai).strip() == "":
        return "Unknown"
    nilai = str(nilai).strip()
    return KAMUS_RATING.get(nilai, nilai)


def bersihkan_negara(teks):
    """'Germany, Czech Republic' -> 'Germany|Czech Republic'; kosong -> 'Unknown'."""
    if pd.isna(teks):
        return "Unknown"
    hasil = []
    for n in str(teks).split(","):
        n = n.strip()
        if n and n not in hasil:
            hasil.append(n)
    return "|".join(hasil) if hasil else "Unknown"


def bersihkan_genre(teks):
    """Pisah listed_in, satukan varian Movies/TV Shows, buang label umum."""
    if pd.isna(teks):
        return "Unknown"
    hasil = []
    for g in str(teks).split(","):
        g = g.strip()
        if not g or g in LABEL_UMUM:
            continue
        g = KAMUS_GENRE.get(g, g)
        if g not in hasil:
            hasil.append(g)
    return "|".join(hasil) if hasil else "Unknown"


def siapkan_data(df):
    """Cleaning (Bab IV) + fitur turunan (Bab V.2). Menerima format CSV asli Netflix."""
    df = df.copy()
    for kol in ["release_year", "rating", "country", "listed_in", "description"]:
        if kol not in df.columns:
            df[kol] = np.nan

    # 4.1 durasi yang salah masuk kolom rating
    salah = df["rating"].astype(str).str.contains("min", na=False)
    if "duration" in df.columns:
        df.loc[salah, "duration"] = df.loc[salah, "rating"]
    df.loc[salah, "rating"] = np.nan

    df["rating"] = df["rating"].apply(seragamkan_rating)                  # 4.2
    df["negara"] = df["country"].apply(bersihkan_negara)                   # 4.3
    df["genre"] = df["listed_in"].apply(bersihkan_genre)                   # 4.4
    df["description"] = df["description"].fillna("").astype(str).str.strip()
    df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce").fillna(2021).astype(int)

    # 5.2 rekayasa fitur
    df["jml_genre"] = df["genre"].str.split("|").str.len()
    df["jml_negara"] = df["negara"].str.split("|").str.len()
    df["kata_deskripsi"] = df["description"].str.split().str.len().fillna(0).astype(int)
    return df


KOLOM_NUMERIK = ["release_year", "jml_genre", "jml_negara", "kata_deskripsi"]


def latih_pengubah(df_latih):
    """Encoder dipelajari dari data latih saja (Bab V.6 - V.7)."""
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    ohe.fit(df_latih[["rating"]])
    # token_pattern '[^|]+' = pemisah "|", tanpa fungsi custom (aman di-pickle)
    cv_genre = CountVectorizer(token_pattern=r"[^|]+", lowercase=False, binary=True, min_df=20)
    cv_genre.fit(df_latih["genre"])
    cv_negara = CountVectorizer(token_pattern=r"[^|]+", lowercase=False, binary=True, min_df=50)
    cv_negara.fit(df_latih["negara"])
    tfidf = TfidfVectorizer(stop_words="english", min_df=8, sublinear_tf=True, max_features=1200)
    tfidf.fit(df_latih["description"])
    nama = (KOLOM_NUMERIK
            + [f"rating_{c}" for c in ohe.categories_[0]]
            + [f"genre_{g}" for g in cv_genre.get_feature_names_out()]
            + [f"negara_{n}" for n in cv_negara.get_feature_names_out()]
            + [f"tfidf_{k}" for k in tfidf.get_feature_names_out()])
    return {"ohe": ohe, "cv_genre": cv_genre, "cv_negara": cv_negara,
            "tfidf": tfidf, "nama_fitur": nama}


def ubah_fitur(peng, df):
    """Gabungkan semua blok fitur menjadi satu matriks jarang (Bab V.8)."""
    return hstack([
        csr_matrix(df[KOLOM_NUMERIK].astype(float).values),
        peng["ohe"].transform(df[["rating"]]),
        peng["cv_genre"].transform(df["genre"]),
        peng["cv_negara"].transform(df["negara"]),
        peng["tfidf"].transform(df["description"]),
    ]).tocsr().astype(np.float64)


def buat_model():
    """Parameter terbaik hasil GridSearchCV (Bab VI.5)."""
    return RandomForestClassifier(
        n_estimators=300, max_depth=None, min_samples_leaf=2,
        max_features="sqrt", class_weight="balanced_subsample",
        random_state=SEED, n_jobs=-1,
    )


def latih_dari_csv(path_csv):
    """Ulangi pipeline penuh dari netflix_titles.csv dan kembalikan artefak siap deploy."""
    mentah = pd.read_csv(path_csv)
    df = siapkan_data(mentah)
    y = df["type"].map({"Movie": 0, "TV Show": 1}).values

    df_latih, df_uji, y_latih, y_uji = train_test_split(
        df, y, test_size=0.2, stratify=y, random_state=SEED)

    peng = latih_pengubah(df_latih)
    X_latih, X_uji = ubah_fitur(peng, df_latih), ubah_fitur(peng, df_uji)

    model = buat_model().fit(X_latih, y_latih)
    prob = model.predict_proba(X_uji)[:, 1]
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_uji, pred).ravel()
    metrik = {
        "accuracy": accuracy_score(y_uji, pred),
        "precision": precision_score(y_uji, pred),
        "recall": recall_score(y_uji, pred),
        "f1": f1_score(y_uji, pred),
        "f1_macro": f1_score(y_uji, pred, average="macro"),
        "roc_auc": roc_auc_score(y_uji, prob),
        "avg_precision": average_precision_score(y_uji, prob),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "n_latih": int(X_latih.shape[0]), "n_uji": int(X_uji.shape[0]),
        "n_fitur": int(X_latih.shape[1]),
    }
    penting = (pd.Series(model.feature_importances_, index=peng["nama_fitur"])
               .sort_values(ascending=False).head(15))

    import sklearn
    return {**peng, "model": model, "ambang": 0.5, "metrik": metrik,
            "fitur_penting": penting.to_dict(), "versi_sklearn": sklearn.__version__}


def prediksi(artefak, df_mentah):
    """Terima DataFrame berformat CSV Netflix, kembalikan label dan probabilitas TV Show."""
    df = siapkan_data(df_mentah)
    X = ubah_fitur(artefak, df)
    prob = artefak["model"].predict_proba(X)[:, 1]
    label = np.where(prob >= artefak["ambang"], "TV Show", "Movie")
    return label, prob
