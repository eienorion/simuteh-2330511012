"""simulasi.py: membuat foto kedua, foto miring, dan nampan panjang dari dataset SIMUTEH (P10).
Karena transformasinya dibuat sendiri, matriks sebenarnya diketahui sehingga galat dapat diukur."""
import cv2
import numpy as np


def H_acak(w, h, rng, putar=20, skala=(0.85, 1.1), perspektif=2e-4, geser=40):
    """Homografi acak: putar dan skala di pusat citra, sedikit perspektif, lalu geser."""
    a = np.deg2rad(rng.uniform(-putar, putar)); s = rng.uniform(*skala)
    C = np.array([[1, 0, w / 2], [0, 1, h / 2], [0, 0, 1]])
    R = np.array([[s * np.cos(a), -s * np.sin(a), 0], [s * np.sin(a), s * np.cos(a), 0], [0, 0, 1]])
    Pp = np.array([[1, 0, 0], [0, 1, 0], [rng.uniform(-perspektif, perspektif), rng.uniform(-perspektif, perspektif), 1]])
    T = np.array([[1, 0, rng.uniform(-geser, geser)], [0, 1, rng.uniform(-geser, geser)], [0, 0, 1]])
    return T @ C @ Pp @ R @ np.linalg.inv(C)


def foto_kedua(img, H, rng):
    """Memotret ulang: posisi berubah (H), pencahayaan berubah (gamma), dan derau sensor baru."""
    h, w = img.shape[:2]
    out = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(float)
    out = 255 * (out / 255) ** rng.uniform(0.8, 1.25) + rng.normal(0, 6, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def beri_pola(img, seed=0):
    """Pola acuan bertitik di keempat sudut nampan (misalnya stiker berpola)."""
    r = np.random.default_rng(seed); out = img.copy(); h, w = out.shape[:2]
    for x0, y0 in [(10, 10), (w - 110, 10), (10, h - 110), (w - 110, h - 110)]:
        for _ in range(60):
            x, y = x0 + int(r.integers(0, 100)), y0 + int(r.integers(0, 100))
            warna = (30, 30, 30) if r.random() < 0.5 else (240, 240, 240)
            cv2.circle(out, (x, y), int(r.integers(2, 7)), warna, -1)
    return out


def tambah_bercak(img, mask_daun, n, rng):
    """Bercak baru (minggu berikutnya). Mengembalikan citra dan daftar (x, y, r)."""
    out = img.copy(); ys, xs = np.where(mask_daun > 0); baru = []
    for _ in range(n):
        i = int(rng.integers(0, len(xs))); r = int(rng.integers(6, 12)); p = (int(xs[i]), int(ys[i]))
        cv2.circle(out, p, r + 2, (40, 80, 110), -1)
        cv2.circle(out, p, r, (int(rng.integers(70, 100)), int(rng.integers(165, 190)), int(rng.integers(185, 210))), -1)
        baru.append((p[0], p[1], r))
    return cv2.GaussianBlur(out, (3, 3), 0.8), baru


def foto_miring(img, rng, ukuran=(900, 700)):
    """Nampan (seluruh citra) diletakkan di meja gelap dan difoto miring.
    Mengembalikan foto dan posisi empat sudut nampan sebenarnya (kiri atas, kanan atas, kanan bawah, kiri bawah)."""
    h, w = img.shape[:2]; W, Hh = ukuran
    meja = np.full((Hh, W, 3), (40, 55, 75), np.uint8)
    meja = cv2.add(meja, rng.integers(0, 20, meja.shape).astype(np.uint8))
    j = lambda: rng.uniform(-60, 60)
    sudut = np.float32([[130 + j(), 110 + j()], [770 + j(), 120 + j()], [800 + j(), 600 + j()], [100 + j(), 580 + j()]])
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), sudut)
    nampan = cv2.warpPerspective(img, H, (W, Hh))
    m = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (W, Hh))
    meja[m > 0] = nampan[m > 0]
    return meja, sudut


def nampan_panjang(citra_bersih, mask_daun, seed=0, lebar=1600):
    """Satu nampan panjang berisi beberapa daun berjajar (untuk panorama)."""
    r = np.random.default_rng(seed); h = citra_bersih[0].shape[0]
    kanvas = np.ones((h, lebar, 3), np.float32) * np.array([175, 190, 200], np.float32) + r.integers(0, 14, (h, lebar, 3))
    for i, (b, m) in enumerate(zip(citra_bersih, mask_daun)):
        x0 = 60 + i * 500; lb = min(b.shape[1], lebar - x0)
        sub = kanvas[:, x0:x0 + lb]; mm = m[:, :lb] > 0
        sub[mm] = b[:, :lb][mm]
    return np.clip(kanvas, 0, 255).astype(np.uint8)


def bidikan(kanvas, x0, lebar, rng):
    """Satu bidikan dari nampan panjang, dengan eksposur dan derau sedikit berbeda."""
    p = kanvas[:, x0:x0 + lebar].astype(np.float32) * rng.uniform(0.9, 1.1) + rng.normal(0, 4, (kanvas.shape[0], lebar, 3))
    return np.clip(p, 0, 255).astype(np.uint8)
