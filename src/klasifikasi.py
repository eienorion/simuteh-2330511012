"""klasifikasi.py: data tahap 2, pembagian data, dan model klasifikasi SIMUTEH (P11-P12)."""
import os
import re
import sys
import json
import subprocess
import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from praproses import praproses
import fitur
import segmentasi

KELAS = ["sehat", "ringan", "berat"]
FITUR_TERPILIH = ["persen_bercak", "jumlah_bercak", "persen_kuning", "rerata_luas_bercak", "simpang_H", "simpang_R"]


def buat_tahap2(root, seed, n_per_kelas=100):
    """Dataset tahap 2 (pemotretan lanjutan): generator yang sama, SEED berbeda, 100 daun per kelas.
    Disimpan di data/tahap2 dengan struktur folder yang sama seperti data/sintetis."""
    out = os.path.join(root, "data", "tahap2")
    if os.path.exists(os.path.join(out, "label.csv")):
        return out
    kode = open(os.path.join(root, "src", "buat_dataset_sintetis.py")).read()
    kode = re.sub(r"^SEED = \d+", f"SEED = {seed}", kode, count=1, flags=re.M)
    kode = re.sub(r"^N_PER_KELAS = \d+", f"N_PER_KELAS = {n_per_kelas}", kode, count=1, flags=re.M)
    kode = kode.replace('os.path.join("data", "sintetis")', 'os.path.join("data", "tahap2")')
    path = os.path.join(root, "src", "_buat_tahap2.py")
    open(path, "w").write(kode)
    subprocess.run([sys.executable, path], cwd=root, check=True, capture_output=True)
    return out


def tabel_fitur(folder, param, pb, cache=None):
    """Fitur skalar (fitur.ekstrak_fitur) semua citra dalam folder; disimpan ke cache CSV bila diberikan."""
    if cache and os.path.exists(cache):
        return pd.read_csv(cache)
    lab = pd.read_csv(os.path.join(folder, "label.csv"))
    baris = []
    for _, d in lab.iterrows():
        img = cv2.imread(os.path.join(folder, "citra", d.nama_file))
        baris.append({"nama_file": d.nama_file, "kelas": d.kelas, "kondisi": d.kondisi_cahaya,
                      **fitur.ekstrak_fitur(praproses(img, param), pb)})
    df = pd.DataFrame(baris)
    if cache:
        df.to_csv(cache, index=False)
    return df


def bagi_data(label_df, seed, uji=0.2, validasi=0.2):
    """Pembagian berstrata 60/20/20. Menambah kolom 'bagian' (latih, validasi, uji).
    Karena setiap citra tahap 2 adalah daun yang berbeda, pembagian per citra sama dengan per objek."""
    idx = np.arange(len(label_df))
    i_lv, i_uji = train_test_split(idx, test_size=uji, stratify=label_df.kelas, random_state=seed)
    i_lat, i_val = train_test_split(i_lv, test_size=validasi / (1 - uji),
                                    stratify=label_df.kelas.iloc[i_lv], random_state=seed)
    bagian = np.empty(len(idx), dtype=object)
    bagian[i_lat], bagian[i_val], bagian[i_uji] = "latih", "validasi", "uji"
    return label_df.assign(bagian=bagian)


def simpan_model(model, kolom, path="../hasil/model_svm_p11.joblib", info=None):
    joblib.dump({"model": model, "fitur": list(kolom), "kelas": KELAS, "info": info or {}}, path)


def prediksi_citra(img_bgr, paket, param, pb):
    """Citra mentah -> praproses -> fitur -> model. Mengembalikan (kelas, kamus peluang)."""
    f = fitur.ekstrak_fitur(praproses(img_bgr, param), pb)
    x = pd.DataFrame([f])[paket["fitur"]]
    m = paket["model"]
    kelas = m.predict(x)[0]
    p = dict(zip(m.classes_, m.predict_proba(x)[0])) if hasattr(m, "predict_proba") else {}
    peluang = {k: round(float(p[k]), 3) for k in KELAS if k in p}
    return kelas, peluang


def potong_daun_cnn(img_bgr, param, ukuran=128, tepi=12):
    """Masukan CNN (P12): citra praproses, kotak daun dijadikan persegi (+ tepi), diubah ke ukuran x ukuran, RGB."""
    pra = praproses(img_bgr, param)
    x, y, w, h = cv2.boundingRect(segmentasi.mask_daun(pra))
    cx, cy, s = x + w / 2, y + h / 2, max(w, h) / 2 + tepi
    k = ukuran / (2 * s)
    M = np.float32([[k, 0, ukuran / 2 - cx * k], [0, k, ukuran / 2 - cy * k]])
    out = cv2.warpAffine(pra, M, (ukuran, ukuran), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def muat_citra_cnn(folder, nama_file, param, ukuran=128):
    return np.stack([potong_daun_cnn(cv2.imread(os.path.join(folder, "citra", n)), param, ukuran) for n in nama_file])
