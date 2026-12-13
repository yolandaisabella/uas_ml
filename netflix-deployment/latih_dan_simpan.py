"""
Latih ulang model final dan simpan sebagai model_netflix.joblib.

Cara pakai (lokal atau Google Colab, satu folder dengan pipeline_netflix.py):
    python latih_dan_simpan.py netflix_titles.csv
Di Colab:
    !python latih_dan_simpan.py netflix_titles.csv
"""
import sys
import joblib
from pipeline_netflix import latih_dari_csv

path_csv = sys.argv[1] if len(sys.argv) > 1 else "netflix_titles.csv"
print(f"Melatih model dari {path_csv} ...")
artefak = latih_dari_csv(path_csv)

m = artefak["metrik"]
print(f"Data latih {m['n_latih']} | data uji {m['n_uji']} | fitur {m['n_fitur']}")
for k in ["accuracy", "precision", "recall", "f1", "f1_macro", "roc_auc", "avg_precision"]:
    print(f"{k:>14}: {m[k]:.4f}")
print(f"Confusion matrix -> TN {m['tn']}  FP {m['fp']}  FN {m['fn']}  TP {m['tp']}")

joblib.dump(artefak, "model_netflix.joblib", compress=3)
print("Tersimpan: model_netflix.joblib  (scikit-learn", artefak["versi_sklearn"], ")")
