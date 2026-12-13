# Progress Report Pra-UTS SIMUTEH | Muchamad Alfaidzin (2330511012)

1. Masalah dan pengguna: penilaian mutu daun teh oleh petugas sortir kelompok tani; keluaran kelas mutu, persen bercak, dan jumlah bercak.
2. Data citra dan izinnya: 60 citra sintetis (SEED 1012), 3 kelas x 5 kondisi cahaya; rencana akuisisi foto nyata dan izin: foto diambil di kebun kelompok tani mitra pada pagi, siang, dan kondisi teduh agar kelima kondisi cahaya terwakili; izin tertulis dari mitra diminta sebelum pemotretan dan sebelum data dipresentasikan; wajah atau identitas orang disamarkan
3. Rangkaian praproses: {"lebar": 640, "gamma": "auto", "clahe_clip": 1.0, "clahe_tile": 4, "clahe_otomatis": true, "batas_tidak_rata": 0.65, "penapis": "median", "kernel": 3, "sigma": 1.0, "tajam_k": 0.0}
4. Hasil segmentasi: metode mask daun terbaik = Otsu S + dirapikan (rerata IoU 0.993,
   kondisi terburuk kontras_rendah = 0.979);
   rangkaian P7: akurasi kelas 0.967, galat persen bercak 0.208,
   galat jumlah bercak 0.23, IoU bercak 0.791.
5. Umpan balik mitra atas overlay (hasil/p7_overlay_panel.png): belum ada pada saat notebook ini dijalankan; overlay akan diperlihatkan kepada mitra pada sesi presentasi dan umpan baliknya dicatat di logbook.
6. Risiko dan rencana sesudah UTS: risiko utama (a) data sintetis lebih bersih daripada foto nyata (bayangan daun lain, daun bertumpuk, bercak tidak bulat), (b) bercak dan mask daun bergantung pada kualitas praproses pada kondisi kontras rendah, (c) ambang kelas mutu belum dicocokkan dengan standar sortir mitra. Rencana: uji pada foto nyata, setel ulang jarak_min dan batas persen kelas bersama mitra, lalu lanjut ke ekstraksi fitur (P9).
