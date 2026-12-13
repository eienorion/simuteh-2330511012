# Pedoman Anotasi Daun Teh SIMUTEH

| Kelas | Kriteria utama | Kasus meragukan |
|---|---|---|
| sehat | Tidak ada bercak cacar daun yang terlihat | Bintik kotoran atau pantulan cahaya bukan bercak; bila ragu, periksa citra bersih |
| ringan | 1 sampai 3 bercak kecil (diameter sekitar 6 sampai 18 px pada citra 640 x 480) | Bercak di tepi daun tetap dihitung; bila ada 4 sampai 5 bercak, diskusikan dan catat keputusan |
| berat | 6 bercak atau lebih, atau bercak besar yang menutupi bagian daun | Bercak yang bergabung dihitung satu per pusat bercak |

## Aturan pembagian data
- Pembagian berstrata 60/20/20 (latih/validasi/uji), random_state = 1012; berkas: hasil/pembagian_data.csv
- Satu daun hanya boleh berada di satu bagian (foto ulang daun yang sama ikut bagian daunnya)
- Data uji dibuka sekali setelah parameter dikunci (hasil/param_klasifikasi.json)

## Izin dan privasi
- Dataset sintetis; untuk data proyek nyata catat pemilik kebun, tanggal, izin tertulis, dan samarkan wajah atau identitas pekerja
