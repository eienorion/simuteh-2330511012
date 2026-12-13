# SIMUTEH: Sistem Pemeriksaan Mutu Daun Teh Berbasis Citra

Repository praktikum **Computer Vision** (Teknik Informatika, Universitas Muhammadiyah Sukabumi, TA 2026/2027) untuk studi kasus SIMUTEH, sistem pemeriksaan mutu daun teh bagi kelompok tani teh rakyat di Kabupaten Sukabumi.

|                |                                                 |
| -------------- | ----------------------------------------------- |
| Nama           | Muchamad Alfaidzin                              |
| NIM            | 2330511012                                      |
| SEED dataset   | 1012 (4 digit terakhir NIM)                     |
| Dosen pengampu | Asriyanik, M.T.                                 |
| Repository     | https://github.com/eienorion/simuteh-2330511012 |

## Status versi

| Tag              | Pertemuan | Isi                                                                             |
| ---------------- | --------- | ------------------------------------------------------------------------------- |
| `v0.1-praproses` | P1–P4     | Akuisisi dan rangkaian praproses (`praproses.py`)                               |
| `v0.2-tepi`      | P5        | Gradien, Sobel, Prewitt, LoG, Canny, ambang persentil, keputusan pemakaian tepi |
| `v0.3-morfologi` | P6        | Operasi morfologi, komponen terhubung, modul `bercak.py`, evaluasi 60 citra     |

## Ringkasan P5–P6

Pertemuan 5 mencari batas objek melalui deteksi tepi. Pertemuan 6 mengubah citra biner kasar menjadi bercak yang bersih, berlabel, dan terukur. Luaran akhirnya adalah modul `src/bercak.py` yang menghitung jumlah, luas, dan persentase bercak serta menebak kelas mutu daun (Sehat, Bercak Ringan, Bercak Berat).

Alur analisis `analisis_daun`:

```
citra hasil praproses
  -> mask daun awal (Otsu pada kanal saturasi)
  -> bercak awal (median + k x MAD pada kanal R)
  -> bersihkan (opening lalu closing, SE elips)
  -> komponen terhubung (konektivitas 8) dan pengukuran
  -> saring (luas, kebulatan, rasio aspek)
  -> persen bercak = luas bercak / luas daun x 100  ->  kelas mutu
```

### Temuan utama

1. **Kanal R sesudah praproses adalah yang terbaik untuk tepi.** Canny (30/90, sigma 2) mencapai F1 0,981 dan LoG 0,935. Praproses menaikkan F1 Sobel dan Prewitt kanal R sekitar 0,30 karena meredam derau.
2. **Tepi saja tidak cukup untuk mengukur luas.** Kombinasi ambang, morfologi, komponen terhubung, dan penyaringan bentuk menghasilkan korelasi persen bercak 0,958 dan akurasi kelas 88,3%.
3. **Kegagalan terpusat pada kontras rendah.** Bercak hilang total pada 2 citra, dan batas kelas untuk bercak ringan yang sangat kecil rapuh.

### Keputusan pemakaian deteksi tepi

| Keperluan                | Dipakai?            | Operator                                                            |
| ------------------------ | ------------------- | ------------------------------------------------------------------- |
| Batas daun               | Ya (cadangan)       | Gradien morfologi pada mask; Canny kanal R sigma 2 sebagai cadangan |
| Batas bercak             | Terbatas (validasi) | Canny kanal R, sigma 1–2, 30/90                                     |
| Isi wilayah bercak       | Tidak               | Ambang + morfologi + komponen terhubung                             |
| Fitur bentuk bercak (P9) | Ya                  | Kontur komponen: kebulatan dan rasio aspek                          |

### Hasil evaluasi `bercak.py` (60 citra, parameter bawaan)

| Ukuran                             | Nilai                                  |
| ---------------------------------- | -------------------------------------- |
| Galat absolut rerata persen bercak | 0,367 poin persen                      |
| Korelasi persen prediksi dan acuan | 0,958                                  |
| Akurasi kelas                      | 0,883 (53 dari 60)                     |
| Daun sehat dinilai berbercak       | 2 (teh_003, teh_008)                   |
| Daun berbercak dinilai sehat       | 4 (teh_022, teh_024, teh_025, teh_059) |
| Kondisi cahaya akurasi terendah    | kontras rendah (0,750)                 |

Matriks kekeliruan (baris = acuan, kolom = prediksi):

| Acuan \ Prediksi | Sehat | Ringan | Berat |
| ---------------- | ----- | ------ | ----- |
| Sehat            | 18    | 2      | 0     |
| Ringan           | 3     | 17     | 0     |
| Berat            | 1     | 1      | 18    |

> Akurasi ini diukur pada data sintetis, dan batas kelas ditentukan dari `label.csv` seluruh dataset sehingga hasilnya optimistis. Angka ini tidak boleh dibaca sebagai akurasi di lapangan.

## Struktur repository

```
simuteh-2330511012/
|-- notebook/
|   |-- B1..B5            notebook Evaluasi P1-P4
|   |-- P5_tepi.ipynb     Bagian 1 dan 2 (deteksi tepi)
|   |-- P6_morfologi.ipynb Bagian 3, 4, dan 5 (morfologi, komponen terhubung, evaluasi)
|-- src/
|   |-- praproses.py      rangkaian praproses (P1-P4)
|   |-- utils_tepi.py     tepi_acuan, skor_tepi, iou, mask_daun_awal, bercak_awal
|   |-- bercak.py         modul analisis bercak (P6)
|-- hasil/
|   |-- param_praproses.json
|   |-- param_bercak.json
|   |-- p5_*.csv, p6_*.csv, gambar hasil
|-- requirements.txt
|-- README.md
```

Folder `data/` (dataset sintetis) tidak disertakan di repository. Dataset dibangkitkan dengan SEED 1012 seperti pada Evaluasi P1–P4 dan berisi 60 citra: 20 sehat, 20 bercak ringan, dan 20 bercak berat, dengan lima kondisi cahaya (normal, gelap, terang, kontras rendah, bayangan).

## Lingkungan

- Python 3.13.7
- opencv-python 5.1.0.95
- numpy 2.5.5
- pandas 3.1.1
- matplotlib 3.11.2

Instalasi:

```bash
git clone https://github.com/eienorion/simuteh-2330511012.git
cd simuteh-2330511012
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Cara memakai `analisis_daun`

Letakkan dataset di `data/sintetis/` (subfolder `citra/`, `mask_daun/`, `mask_bercak/`, dan berkas `label.csv`), lalu jalankan dari folder utama repository:

```python
import sys, json, cv2
sys.path.append("src")
from praproses import praproses
from bercak import analisis_daun

PARAM = json.load(open("hasil/param_praproses.json"))
img = cv2.imread("data/sintetis/citra/teh_041.png")

hasil = analisis_daun(praproses(img, PARAM))
print(hasil["jumlah_bercak"], hasil["persen_bercak"], hasil["kelas"])
# keluaran: 7 3.823 Bercak Berat

for b in hasil["bercak"]:        # daftar ukuran setiap bercak
    print(b)
```

Kamus hasil berisi `mask_daun`, `mask_bercak`, `jumlah_bercak`, `persen_bercak`, `kelas`, dan `bercak` (daftar ukuran: luas, keliling, kebulatan, rasio aspek). Parameter dapat diganti dengan argumen kedua, misalnya `analisis_daun(pra, {"se_open": 7})`. Gunakan `simpan_param(p)` untuk menyimpan parameter ke `hasil/param_bercak.json`.

## Parameter akhir `bercak.py`

| Parameter                          | Nilai       | Dasar                                                                         |
| ---------------------------------- | ----------- | ----------------------------------------------------------------------------- |
| `kanal`                            | 2 (R)       | Kanal R terbaik untuk empat operator tepi sesudah praproses                   |
| `k`                                | 4,0         | IoU rerata tertinggi (0,666) dari k = 3, 4, 6                                 |
| `se_bentuk`, `se_open`, `se_close` | elips, 5, 5 | Kompromi: bercak palsu tersaring tanpa menghapus bercak kecil                 |
| `luas_min`                         | 20 piksel   | Di bawah komponen benar terkecil (39 piksel); naikkan ke ±40 bila diuji di P7 |
| `bulat_min`, `rasio_maks`          | 0,5; 1,8    | Komponen palsu tulang daun berkebulatan rendah dan rasio aspek tinggi         |
| `batas_ringan`, `batas_berat`      | 0,1%; 2,0%  | Dari sebaran `label.csv` (rapuh, lihat keterbatasan)                          |
| `mm_per_px`                        | 0,4375      | Jarak kamera 200 mm, lebar kerja 640 piksel                                   |

## Menjalankan ulang notebook

1. Siapkan dataset di `data/sintetis/` dan pastikan `src/praproses.py` serta `hasil/param_praproses.json` tersedia.
2. Buka `notebook/P5_tepi.ipynb`, jalankan **Restart & Run All**.
3. Buka `notebook/P6_morfologi.ipynb`, jalankan **Restart & Run All**.

Notebook harus berjalan dari awal sampai akhir tanpa galat. Keluaran tabel disimpan ke `hasil/` (`p5_tabel_tepi.csv`, `p6_eksperimen_se.csv`, `p6_evaluasi_bercak.csv`, dan lainnya).

## Keterbatasan

- Dataset sintetis dengan bercak berbentuk lingkaran sempurna. Aturan kebulatan dan rasio aspek kemungkinan terlalu cocok dengan data ini dan perlu diuji pada foto bercak nyata yang tidak beraturan.
- Batas kelas 0,1% dan 2,0% disetel pada seluruh data tanpa data uji terpisah.
- Skala 0,4375 mm per piksel hanya berlaku pada jarak 200 mm. Luas dalam mm² keliru bila jarak foto berbeda, sedangkan persen bercak tidak terpengaruh.
- Hasil cenderung memperkecil bercak berat, dan bercak hilang total pada citra kontras rendah.

## Rencana Pertemuan 7

Mengganti `mask_daun_awal` dan `bercak_awal` dengan segmentasi yang lebih kuat (ambang global dan adaptif, Otsu, region growing, watershed, klaster), mengevaluasinya dengan IoU, lalu meneruskannya ke `bersihkan` dan `ukur_dan_saring`. Batas kelas akan ditetapkan dengan pembagian data latih, validasi, dan uji.

## Catatan etika dan pemakaian AI

Keputusan SIMUTEH memengaruhi petani, sehingga kesalahan dianalisis menurut biayanya: daun berbercak yang dinilai sehat lebih merugikan daripada daun sehat yang dinilai berbercak. Hasil sebaiknya ditampilkan bersama mask bercak, persen, jumlah, dan penanda "perlu dicek petugas" agar keputusan akhir tetap pada manusia.

Alat bantu AI generatif (Claude, Anthropic) dipakai untuk menyusun kerangka notebook P5 dan P6 serta memeriksa jawaban lembar hitung.

## Referensi

- Canny, J. (1986). A computational approach to edge detection. _IEEE TPAMI_, 8(6), 679–698.
- Marr, D., & Hildreth, E. (1980). Theory of edge detection. _Proc. Royal Society of London B_, 207, 187–217.
- Haralick, R. M., Sternberg, S. R., & Zhuang, X. (1987). Image analysis using mathematical morphology. _IEEE TPAMI_, 9(4), 532–550.
- Gonzalez, R. C., & Woods, R. E. (2018). _Digital Image Processing_ (4th ed.). Pearson.
- Bradski, G. (2000). The OpenCV Library. _Dr. Dobb's Journal of Software Tools_.
- Program Studi Teknik Informatika UMMI. (2026). _Petunjuk Praktikum Pertemuan 5–6 Computer Vision_.
