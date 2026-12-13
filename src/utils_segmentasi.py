"""utils_segmentasi.py: fungsi bantu evaluasi segmentasi SIMUTEH (P7)."""
import os
import tempfile
import cv2
import numpy as np


def iou(prediksi, acuan):
    """Intersection over Union = irisan / gabungan."""
    p, a = prediksi > 0, acuan > 0
    gabungan = (p | a).sum()
    return 1.0 if gabungan == 0 else float((p & a).sum() / gabungan)


def dice(prediksi, acuan):
    """Dice = 2 x irisan / (|prediksi| + |acuan|)."""
    p, a = prediksi > 0, acuan > 0
    total = p.sum() + a.sum()
    return 1.0 if total == 0 else float(2 * (p & a).sum() / total)


def overlay(img_bgr, mask_daun=None, label_bercak=None, teks=None):
    """Menumpuk kontur daun (hijau) dan bercak (merah) di atas citra untuk validasi mitra."""
    out = img_bgr.copy()
    if mask_daun is not None:
        k, _ = cv2.findContours((mask_daun > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, k, -1, (0, 200, 0), 2)
    if label_bercak is not None:
        for i in np.unique(label_bercak[label_bercak > 0]):
            k, _ = cv2.findContours((label_bercak == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, k, -1, (0, 0, 255), 2)
    if teks:
        cv2.rectangle(out, (0, 0), (out.shape[1], 30), (255, 255, 255), -1)
        cv2.putText(out, teks, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 1, cv2.LINE_AA)
    return out


def bercak_asli(path_gen="../src/buat_dataset_sintetis.py"):
    """Jumlah dan letak bercak yang SEBENARNYA digambar generator (mask acuan menyatukan
    bercak yang bertumpuk, sehingga jumlah komponennya lebih sedikit). Dataset dibangkitkan
    ulang ke folder sementara dengan SEED yang sama sambil mencatat (x, y, r) setiap bercak.
    Hasil: {nama_file: [(x, y, r), ...]}."""
    kode = open(path_gen).read()
    kode = kode.replace('    """Menambahkan bercak cacar daun (pucat kekuningan, tepi kecokelatan)."""',
                        '    """Menambahkan bercak cacar daun (pucat kekuningan, tepi kecokelatan)."""\n    CATAT.append([])')
    kode = kode.replace("        pusat = (int(xs[i]), int(ys[i]))",
                        "        pusat = (int(xs[i]), int(ys[i]))\n        CATAT[-1].append((pusat[0], pusat[1], r))")
    ruang = {"__name__": "gen_ulang", "CATAT": []}
    exec(compile(kode, "buat_dataset_sintetis", "exec"), ruang)
    ruang["OUT"] = os.path.join(tempfile.mkdtemp(), "sintetis")
    ruang["print"] = lambda *a, **k: None
    ruang["main"]()
    return {f"teh_{i + 1:03d}.png": b for i, b in enumerate(ruang["CATAT"])}
