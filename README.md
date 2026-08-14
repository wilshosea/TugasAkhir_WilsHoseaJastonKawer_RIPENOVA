# Perbandingan Arsitektur MobileNetV2 dan EfficientNet-B0 untuk Klasifikasi Tingkat Kematangan Buah Pepaya (Citra RGB)

Proyek Tugas Akhir dengan dua fokus utama: (1) pembersihan dataset Kaggle pepaya (deduplikasi + split anti‑kebocoran), dan (2) perbandingan adil MobileNetV2 vs EfficientNet‑B0 pada dataset bersih.

## Sumber Dataset
- Dataset Kaggle: `dataset_pepaya` (kelas: `mature`, `partiallymature`, `unmature`).

## Prasyarat
- Python 3.10+
- TensorFlow 2.20, Keras 3 (menggunakan format `.keras`)

## Cara Menjalankan
1. Aktivasi virtual environment (contoh Windows):
   - `D:\Tugas_Akhir_Klasifikasi_Pepaya\env\Scripts\activate.bat`
2. Instal dependensi:
   - `pip install -r requirements.txt`
3. Bangun dataset bersih (dedup + group-wise split):
   - `python utilitas/bersihkan_dan_bagi_dataset.py`
   - Output: folder `dataset_pepaya_bersih/` dan laporan `laporan/ringkasan_dataset.json`, `laporan/audit_split.json`.
4. (Opsional) Audit ulang:
   - `python utilitas/audit_dataset.py` (assert tidak ada intersection hash antar split).
5. Latih ulang model:
   - `python train_pepaya.py`
   - Output: `models/mobilenetv2_pepaya.keras`, `models/efficientnetb0_pepaya.keras`, dan `models/*_history.json`.
6. Evaluasi model pada test set bersih:
   - `python evaluasi_model.py`
   - Output: `laporan/mobilenetv2_metrics.json`, `laporan/efficientnetb0_metrics.json`, `laporan/*_cm.png`, dan `laporan/perbandingan_ringkas.json`.
7. Jalankan aplikasi Streamlit (Bahasa Indonesia):
   - `streamlit run app_pepaya.py`

Opsional (ROI pepaya otomatis)
- Siapkan dataset ROI (crop buah pepaya) untuk melatih model pada objek utama:
  - `python utilitas/siapkan_dataset_roi.py`
  - Script ini membuat `dataset_pepaya_bersih_roi/` dari `dataset_pepaya_bersih/`.
- Training akan otomatis menggunakan folder ROI jika tersedia.

## Struktur Folder (akhir)
```
Tugas_Akhir_Klasifikasi_Pepaya/
  dataset_pepaya/              # dataset Kaggle (sumber)
  dataset_pepaya_bersih/       # hasil dedup + group-wise split (train/val/test)
  utilitas/
    bersihkan_dan_bagi_dataset.py
    audit_dataset.py
    buat_daftar_uji.py
    manifest_sumber.csv
    manifest_split.csv
  laporan/
    ringkasan_dataset.json
    audit_split.json
    mobilenetv2_metrics.json
    efficientnetb0_metrics.json
    mobilenetv2_cm.png
    efficientnetb0_cm.png
    perbandingan_ringkas.json
  models/
    mobilenetv2_pepaya.keras
    efficientnetb0_pepaya.keras
    mobilenetv2_history.json
    efficientnetb0_history.json
  app_pepaya.py
  train_pepaya.py
  evaluasi_model.py
  gradcam_utils.py
  requirements.txt
  README.md
```

## Catatan Batasan
- Kelas terbatas pada tiga label: `mature`, `partiallymature`, `unmature`.
- Model dilatih dari dataset Kaggle pepaya; performa di luar domain tersebut bisa menurun.
- Aplikasi akan menolak memberikan kesimpulan bila kepercayaan prediksi rendah (< 0.60) untuk menjaga validitas.

## Metodologi Data (Ringkas)
- Dedup konten menggunakan hash SHA‑256 pada seluruh gambar `dataset_pepaya`.
- Group‑wise stratified split (60/20/20) di level hash unik. Guard rails memastikan intersection hash antar train/val/test = 0.
- Seluruh metrik evaluasi dihitung dari test set bersih.
