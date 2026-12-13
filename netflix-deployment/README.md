# Netflix: Movie atau TV Show? (Deployment Random Forest)

Aplikasi web Streamlit untuk model klasifikasi Movie vs TV Show dari dataset
*Netflix Movies and TV Shows* (Kaggle, Shivam Bansal).
Proyek Praktikum Machine Learning, Yolanda Isabella Sriratu Rosari (2455301197).

## Isi folder

| Berkas | Fungsi |
|---|---|
| `app.py` | Aplikasi web (prediksi satu judul, prediksi banyak lewat CSV, info model) |
| `pipeline_netflix.py` | Cleaning, feature engineering, dan training, sama dengan Bab IV–VI laporan |
| `latih_dan_simpan.py` | Melatih model final dan menyimpannya ke `model_netflix.joblib` |
| `requirements.txt` | Library yang dipasang oleh Streamlit Cloud |
| `netflix_titles.csv` | **Tambahkan sendiri**: dataset dari Kaggle (sekitar 3,4 MB) |

## Langkah 1: Buat file model

Di Google Colab (atau di laptop):

```python
from google.colab import files
files.upload()   # unggah pipeline_netflix.py, latih_dan_simpan.py, netflix_titles.csv
!python latih_dan_simpan.py netflix_titles.csv
import sklearn; print(sklearn.__version__)
files.download("model_netflix.joblib")
```

Angka yang dicetak sebaiknya mendekati Bab VII laporan (accuracy sekitar 0,91,
F1 TV Show sekitar 0,85, ROC-AUC sekitar 0,965).

> Supaya file model pasti bisa dibuka di server, ubah baris `scikit-learn` di
> `requirements.txt` menjadi versi yang dicetak Colab, misalnya `scikit-learn==1.6.1`.
> Kalaupun versinya beda, aplikasi tetap jalan: ia otomatis melatih ulang dari
> `netflix_titles.csv` saat pertama dibuka (sekitar 1 menit).

## Langkah 2: Unggah ke GitHub

1. Buat repository baru (Public), misalnya `netflix-type-classifier`.
2. Klik **Add file → Upload files**, lalu unggah `app.py`, `pipeline_netflix.py`,
   `latih_dan_simpan.py`, `requirements.txt`, `README.md`, `netflix_titles.csv`,
   `model_netflix.joblib`, dan file `.ipynb` milikmu.
3. Klik **Commit changes**.

## Langkah 3: Deploy di Streamlit Community Cloud

1. Buka https://share.streamlit.io lalu masuk dengan akun GitHub.
2. Klik **Create app → Deploy a public app from GitHub**.
3. Pilih repository, branch `main`, main file `app.py`.
4. Di **Advanced settings** pilih Python 3.11 atau 3.12.
5. Klik **Deploy**. Beberapa menit kemudian aplikasi muncul di
   `https://<nama-app>.streamlit.app`. Link ini yang dikumpulkan sebagai link deployment.

## Menjalankan di laptop

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Bahan penjelasan bagian deployment di video (sekitar 2–3 menit)

1. **Tujuan deployment**: model dari notebook dijadikan aplikasi web supaya orang
   lain bisa langsung mencoba tanpa membuka Colab.
2. **Alur**: notebook → `latih_dan_simpan.py` menyimpan model, encoder, dan TF-IDF
   ke `model_netflix.joblib` → GitHub → Streamlit Cloud.
3. **Konsistensi pipeline**: `pipeline_netflix.py` memakai aturan cleaning yang sama
   dengan laporan (rating NR/UR → Unrated, negara kosong → Unknown, penyatuan genre
   Movies/TV Shows), jadi input dari pengguna diolah sama persis seperti data latih.
   Encoder dan TF-IDF hanya dipelajari dari data latih.
4. **Demo tab Prediksi satu judul**: pilih "Contoh TV Show", klik Prediksi, lalu
   jelaskan probabilitas dan ambang 0,5. Ulangi dengan "Contoh Movie".
5. **Demo tab Prediksi banyak**: unduh template, unggah, tunjukkan hasil dan tombol unduh.
6. **Tab Tentang model**: metrik data uji, confusion matrix, dan fitur paling berpengaruh,
   lalu hubungkan dengan Bab VII laporan.
7. **Catatan**: kolom `duration` sengaja tidak dipakai karena membocorkan target,
   dan model hanya mengenal katalog sampai 2021.
