"""segmentasi.py: segmentasi daun dan pemisahan bercak SIMUTEH (P7, dipakai ulang mulai P9)."""
import json
import cv2
import numpy as np
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
import bercak
from utils_tepi import bercak_awal

PARAM_SEG = {
    "se_buka_daun": 7,      # opening mask daun: buang bintik latar
    "se_tutup_daun": 15,    # closing mask daun: tutup celah di tepi daun
    "jarak_min": 7,         # jarak minimum antarpusat bercak untuk watershed (piksel)
}


def _elips(uk):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (uk, uk))


def mask_daun(img_praproses, p=None):
    """Otsu pada kanal saturasi, lalu dirapikan: opening, closing, ambil komponen
    terbesar, dan isi lubang (bercak di dalam daun tidak boleh menjadi lubang)."""
    p = {**PARAM_SEG, **(p or {})}
    s = cv2.cvtColor(img_praproses, cv2.COLOR_BGR2HSV)[:, :, 1]
    _, m = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _elips(p["se_buka_daun"]))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _elips(p["se_tutup_daun"]))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:                                             # komponen terbesar = daun
        m = ((lbl == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])) * 255).astype(np.uint8)
    isi = m.copy()
    h, w = m.shape
    cv2.floodFill(isi, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 255)   # banjiri latar dari pojok
    return m | cv2.bitwise_not(isi)                       # piksel yang tidak terbanjiri = lubang


def pisah_bercak(mask_bercak, jarak_min=7):
    """Watershed berbasis jarak di dalam mask: pusat bercak = puncak distance transform.
    Mengembalikan citra label (0 = latar, 1..n = bercak)."""
    b = mask_bercak > 0
    if not b.any():
        return np.zeros(b.shape, np.int32)
    jarak = cv2.distanceTransform(b.astype(np.uint8), cv2.DIST_L2, 5)
    _, lbl = cv2.connectedComponents(b.astype(np.uint8))
    puncak = peak_local_max(jarak, min_distance=jarak_min, labels=lbl, exclude_border=False)
    marker = np.zeros(jarak.shape, np.int32)
    marker[tuple(puncak.T)] = np.arange(1, len(puncak) + 1)
    return watershed(-jarak, marker, mask=b)


def analisis_daun_v2(img_praproses, pb=None, ps=None):
    """Rangkaian P7: mask daun tersegmentasi, bercak (P6), lalu watershed untuk menghitung."""
    pb = {**bercak.PARAM_BERCAK, **(pb or {})}
    ps = {**PARAM_SEG, **(ps or {})}
    m_daun = mask_daun(img_praproses, ps)
    biner = bercak_awal(img_praproses, m_daun, kanal=pb["kanal"], k=pb["k"])
    m_bercak, _ = bercak.ukur_dan_saring(bercak.bersihkan(biner, pb), pb)
    label = pisah_bercak(m_bercak, ps["jarak_min"])
    persen = 100 * (m_bercak > 0).sum() / max((m_daun > 0).sum(), 1)
    kelas = ("Sehat" if persen < pb["batas_ringan"] else
             "Bercak Ringan" if persen < pb["batas_berat"] else "Bercak Berat")
    return {"mask_daun": m_daun, "mask_bercak": m_bercak, "label_bercak": label,
            "jumlah_bercak": int(len(np.unique(label[label > 0]))),
            "persen_bercak": round(float(persen), 3), "kelas": kelas}


def simpan_param(p, path="../hasil/param_segmentasi.json"):
    with open(path, "w") as f:
        json.dump({**PARAM_SEG, **p}, f, indent=2)
