"""fitur.py: ekstraksi fitur daun SIMUTEH (P9, dipakai untuk klasifikasi P11)."""
import json
import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern, hog
import segmentasi


def kontur_utama(mask):
    kontur, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(kontur, key=cv2.contourArea)


def fitur_bentuk(mask):
    """Luas, keliling, rasio aspek, kebulatan, soliditas, dan 7 momen Hu (skala log)."""
    c = kontur_utama(mask)
    A, P = cv2.contourArea(c), cv2.arcLength(c, True)
    w, h = cv2.minAreaRect(c)[1]
    hull = cv2.contourArea(cv2.convexHull(c))
    hu = cv2.HuMoments(cv2.moments(c)).flatten()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    f = {"luas": A, "keliling": P, "rasio_aspek": max(w, h) / max(min(w, h), 1),
         "kebulatan": 4 * np.pi * A / P ** 2, "soliditas": A / max(hull, 1)}
    f.update({f"hu{i + 1}": float(hu[i]) for i in range(7)})
    return f


def fitur_warna(img_bgr, mask, bin_hue=16):
    """Rerata dan simpangan baku H, S, V serta R di dalam mask, dan histogram hue ternormalisasi."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    m = (mask > 0).astype(np.uint8)
    rerata, simpang = cv2.meanStdDev(hsv, mask=m)
    f = {}
    for i, k in enumerate("HSV"):
        f[f"rerata_{k}"] = float(rerata[i, 0]); f[f"simpang_{k}"] = float(simpang[i, 0])
    r = img_bgr[:, :, 2][m > 0].astype(float)
    f["rerata_R"], f["simpang_R"] = float(r.mean()), float(r.std())
    hh = cv2.calcHist([hsv], [0], m, [bin_hue], [0, 180]).ravel()
    hh = hh / max(hh.sum(), 1)
    f.update({f"hue{i:02d}": float(hh[i]) for i in range(bin_hue)})
    return f


def fitur_tekstur(gray, mask, erosi=15, level=32):
    """GLCM (jarak 1, arah 0 derajat) dan histogram LBP uniform P = 8, R = 1 di bagian dalam daun.
    Mask dierosi agar tepi daun dan latar tidak ikut terhitung."""
    dalam = cv2.erode((mask > 0).astype(np.uint8), np.ones((erosi, erosi), np.uint8))
    x, y, w, h = cv2.boundingRect(dalam)
    g = (gray // (256 // level)).astype(np.uint8) + 1           # level 1..level; 0 = di luar daun
    g[dalam == 0] = 0
    G = graycomatrix(g[y:y + h, x:x + w], [1], [0], levels=level + 1, symmetric=True, normed=False).astype(float)
    G[0, :, :, :] = 0; G[:, 0, :, :] = 0                     # buang pasangan yang melibatkan luar daun
    G /= max(G.sum(), 1)
    f = {f"glcm_{k}": float(graycoprops(G, k)[0, 0]) for k in ["contrast", "homogeneity", "energy", "correlation"]}
    lbp = local_binary_pattern(gray, 8, 1, "uniform")
    hl, _ = np.histogram(lbp[dalam > 0], bins=10, range=(0, 10))
    hl = hl / max(hl.sum(), 1)
    f.update({f"lbp{i}": float(hl[i]) for i in range(10)})
    return f


def potong_daun(img, mask, ukuran=(128, 64)):
    """Kotak pembatas daun diubah ke ukuran tetap (lebar, tinggi) untuk HOG."""
    x, y, w, h = cv2.boundingRect((mask > 0).astype(np.uint8))
    return cv2.resize(img[y:y + h, x:x + w], ukuran, interpolation=cv2.INTER_AREA)


def fitur_hog(gray, mask):
    """HOG 9 arah, sel 8 x 8, blok 2 x 2 pada potongan daun 128 x 64 (3.780 dimensi)."""
    return hog(potong_daun(gray, mask), orientations=9, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2), block_norm="L2-Hys")


def fitur_bercak(img_bgr, hasil):
    """Fitur turunan proyek dari hasil analisis_daun_v2 (P7)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    m = hasil["mask_daun"] > 0
    kuning = (hsv[:, :, 0] < 30) & (hsv[:, :, 1] > 60) & m
    lbl = hasil["label_bercak"]
    luas = [int((lbl == i).sum()) for i in np.unique(lbl[lbl > 0])]
    return {"persen_bercak": hasil["persen_bercak"], "jumlah_bercak": hasil["jumlah_bercak"],
            "persen_kuning": 100 * kuning.sum() / max(m.sum(), 1),
            "rerata_luas_bercak": float(np.mean(luas)) if luas else 0.0}


def ekstrak_fitur(img_praproses, pb=None, ps=None):
    """Semua fitur skalar satu daun (tanpa HOG) dalam satu kamus."""
    hasil = segmentasi.analisis_daun_v2(img_praproses, pb, ps)
    m = hasil["mask_daun"]
    gray = cv2.cvtColor(img_praproses, cv2.COLOR_BGR2GRAY)
    f = {}
    for bagian in (fitur_bentuk(m), fitur_warna(img_praproses, m), fitur_tekstur(gray, m),
                   fitur_bercak(img_praproses, hasil)):
        f.update(bagian)
    return f


def fisher(df, kolom, kelompok):
    """Rasio Fisher multikelas = varians antarkelompok / varians dalam kelompok."""
    g = df.groupby(kelompok)[kolom]
    n, mu = g.size(), df[kolom].mean()
    dalam = (n * g.var(ddof=0)).sum()
    antar = (n * (g.mean() - mu) ** 2).sum()
    if dalam == 0:                      # fitur konstan di setiap kelompok
        return 0.0 if antar == 0 else np.inf
    return float(antar / dalam)


def fisher_dua(a, b):
    """Rasio Fisher dua kelas = (mu1 - mu2)^2 / (sigma1^2 + sigma2^2)."""
    penyebut, pembilang = np.var(a) + np.var(b), (np.mean(a) - np.mean(b)) ** 2
    if penyebut == 0:
        return 0.0 if pembilang == 0 else np.inf
    return float(pembilang / penyebut)


def latih_skala(df_latih, kolom):
    """mu dan sigma dihitung dari data latih saja."""
    return {k: (float(df_latih[k].mean()), float(df_latih[k].std(ddof=0)) or 1.0) for k in kolom}


def terapkan_skala(df, skala):
    out = df.copy()
    for k, (mu, sd) in skala.items():
        out[k] = (df[k] - mu) / sd
    return out


def simpan_skala(skala, path="../hasil/skala_fitur.json"):
    with open(path, "w") as f:
        json.dump(skala, f, indent=2)
