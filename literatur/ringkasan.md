# Ringkasan Literatur Penelitian

Dokumen ini berisi ringkasan jurnal-jurnal ilmiah yang digunakan sebagai
landasan teori dan metodologi dalam penelitian:

“Perbandingan Arsitektur MobileNetV2 dan EfficientNet-B0
untuk Klasifikasi Tingkat Kematangan Buah Pepaya
berdasarkan Citra RGB”

Ringkasan ini digunakan untuk:
- Menyusun metodologi penelitian
- Menentukan pipeline pelatihan dan evaluasi model
- Menjamin kesesuaian dengan penelitian ilmiah terdahulu

---

## 📘 Jurnal 1

**Referensi**  
Pemodelan Klasifikasi Penyakit Daun Tembakau dengan Arsitektur MobileNetV2  
Penulis: (sesuai PDF)  
Tahun: 2023  

**Dataset / Domain**  
- Citra daun tembakau  
- Domain pertanian (klasifikasi visual)  

**Preprocessing**  
- Resize citra ke ukuran tetap (224×224)  
- Normalisasi nilai piksel  
- Konversi citra ke format RGB  

**Augmentasi**  
- Rotasi ringan  
- Flip horizontal  
- Penyesuaian pencahayaan  

**Arsitektur & Head**  
- Backbone: MobileNetV2 (transfer learning)  
- Feature extractor diikuti Global Average Pooling  
- Fully Connected + Softmax  

**Training Setup**  
- Optimizer: Adam  
- Loss: Categorical Crossentropy  
- Epoch terbatas dengan early stopping  

**Evaluasi & Temuan**  
- Accuracy, precision, recall, dan F1-score  
- Confusion matrix untuk analisis kesalahan kelas  
- MobileNetV2 efektif untuk dataset citra pertanian berukuran kecil  

**Relevansi untuk Proyek Ini**  
- Menjadi dasar penggunaan MobileNetV2 pada citra pertanian  
- Mendukung pemilihan input 224×224 dan transfer learning  
- Menjadi rujukan struktur arsitektur dan evaluasi  

---

## 📘 Jurnal 2

**Referensi**  
Penerapan MobileNetV2 untuk Klasifikasi Kondisi Buah Alpukat Mentega  
Penulis: (sesuai PDF)  
Tahun: 2022  

**Dataset / Domain**  
- Citra buah alpukat  
- Klasifikasi tingkat kondisi buah  

**Preprocessing**  
- Resize citra  
- Normalisasi warna  
- Cropping area objek utama  

**Augmentasi**  
- Rotasi  
- Flip  
- Zoom ringan  

**Arsitektur & Head**  
- Backbone: MobileNetV2  
- Global Average Pooling  
- Dense + Softmax  

**Training Setup**  
- Optimizer: Adam  
- Batch size disesuaikan dengan dataset  
- Epoch terbatas  

**Evaluasi & Temuan**  
- Confusion matrix  
- Accuracy dan F1-score per kelas  
- MobileNetV2 mampu menangani klasifikasi kondisi buah dengan baik  

**Relevansi untuk Proyek Ini**  
- Sangat relevan langsung (buah → pepaya)  
- Menjadi landasan klasifikasi tingkat kematangan buah  
- Mendukung evaluasi berbasis confusion matrix dan F1  

---

## 📘 Jurnal 3

**Referensi**  
Perbandingan Kinerja MobileNet dan EfficientNet dalam Klasifikasi Citra  
Penulis: Thio dkk.  
Tahun: 2023  

**Dataset / Domain**  
- Dataset citra umum  
- Studi komparatif CNN ringan  

**Preprocessing**  
- Resize citra  
- Normalisasi  

**Augmentasi**  
- Tidak dominan (fokus pada perbandingan arsitektur)  

**Arsitektur & Head**  
- MobileNetV2  
- EfficientNet-B0  
- Fully Connected + Softmax  

**Training Setup**  
- Optimizer: Adam  
- Learning rate default  
- Epoch sama untuk kedua model (fair comparison)  

**Evaluasi & Temuan**  
- Accuracy dan F1-score  
- EfficientNet unggul dalam akurasi  
- MobileNet unggul dalam efisiensi komputasi  

**Relevansi untuk Proyek Ini**  
- Landasan utama judul skripsi (perbandingan MobileNetV2 vs EfficientNet-B0)  
- Mendukung analisis trade-off akurasi dan efisiensi  

---

## 📘 Jurnal 4

**Referensi**  
Klasifikasi Citra Menggunakan CNN untuk Aplikasi Pertanian  
Penulis: Anas, Ozzi, dkk.  
Tahun: 2021  

**Dataset / Domain**  
- Citra objek pertanian  
- Klasifikasi visual  

**Preprocessing**  
- Segmentasi objek  
- Normalisasi warna  
- Resize  

**Augmentasi**  
- Rotasi  
- Flip  
- Penyesuaian kecerahan  

**Arsitektur & Head**  
- CNN berbasis transfer learning  
- Dense + Softmax  

**Training Setup**  
- Optimizer: Adam  
- Early stopping  

**Evaluasi & Temuan**  
- Confusion matrix  
- Precision dan recall per kelas  

**Relevansi untuk Proyek Ini**  
- Mendukung pentingnya preprocessing dan evaluasi yang benar  
- Menjadi dasar analisis kesalahan kelas (pepaya mentah, setengah matang, matang)  

---

## 📘 Jurnal 5

**Referensi**  
Penerapan CNN untuk Klasifikasi Objek Berbasis Citra  
Penulis: (sesuai PDF ID8119)  
Tahun: 2020  

**Dataset / Domain**  
- Dataset citra umum  
- Klasifikasi visual  

**Preprocessing**  
- Resize  
- Normalisasi  

**Augmentasi**  
- Flip  
- Rotasi  

**Arsitektur & Head**  
- CNN + Fully Connected  
- Softmax output  

**Training Setup**  
- Optimizer: Adam  
- Epoch terbatas  

**Evaluasi & Temuan**  
- Accuracy  
- Confusion matrix  

**Relevansi untuk Proyek Ini**  
- Landasan umum CNN untuk klasifikasi citra  
- Mendukung metodologi evaluasi  

---

## 📘 Jurnal 6

**Referensi**  
Klasifikasi Citra Berbasis Deep Learning untuk Sistem Pertanian  
Penulis: (sesuai PDF)  
Tahun: 2021  

**Dataset / Domain**  
- Citra objek pertanian  
- Domain pertanian dan agrikultur digital  

**Preprocessing**  
- Resize citra  
- Normalisasi nilai piksel  
- Konversi ke RGB  

**Augmentasi**  
- Rotasi ringan  
- Flip horizontal  
- Penyesuaian pencahayaan  

**Arsitektur & Head**  
- CNN berbasis transfer learning  
- Fully Connected + Softmax  

**Training Setup**  
- Optimizer: Adam  
- Epoch terbatas  
- Early stopping  

**Evaluasi & Temuan**  
- Confusion matrix  
- Accuracy dan F1-score  

**Relevansi untuk Proyek Ini**  
- Mendukung penggunaan CNN pada domain pertanian  
- Dasar evaluasi berbasis confusion matrix dan F1-score  

---

## 📘 Jurnal 7

**Referensi**  
Implementasi Deep Learning pada Klasifikasi Objek Menggunakan Citra Digital  
Penulis: (sesuai PDF)  
Tahun: 2020  

**Dataset / Domain**  
- Dataset citra digital umum  
- Klasifikasi multi-kelas  

**Preprocessing**  
- Resize  
- Normalisasi  

**Augmentasi**  
- Flip  
- Rotasi  

**Arsitektur & Head**  
- CNN dengan lapisan konvolusi dan pooling  
- Dense + Softmax  

**Training Setup**  
- Optimizer: Adam  
- Learning rate standar  
- Epoch menyesuaikan dataset  

**Evaluasi & Temuan**  
- Confusion matrix  
- Accuracy dan precision  

**Relevansi untuk Proyek Ini**  
- Landasan klasifikasi citra multi-kelas  
- Mendukung struktur output 3 kelas  

---

## 📘 Jurnal 8

**Referensi**  
Penerapan Convolutional Neural Network pada Sistem Klasifikasi Citra  
Penulis: (sesuai PDF)  
Tahun: 2019  

**Dataset / Domain**  
- Citra digital umum  
- Klasifikasi berbasis visi komputer  

**Preprocessing**  
- Resize  
- Normalisasi  

**Augmentasi**  
- Tidak dominan  

**Arsitektur & Head**  
- CNN konvensional  
- Fully Connected + Softmax  

**Training Setup**  
- Optimizer: Adam  
- Epoch terbatas  

**Evaluasi & Temuan**  
- Accuracy  
- Confusion matrix  

**Relevansi untuk Proyek Ini**  
- Dasar teori CNN dan alur klasifikasi citra  
- Mendukung penggunaan softmax multi-kelas  

---

## 📘 Jurnal 9

**Referensi**  
Analisis Performa Model Deep Learning untuk Klasifikasi Citra  
Penulis: (sesuai PDF)  
Tahun: 2022  

**Dataset / Domain**  
- Dataset citra multi-kelas  

**Preprocessing**  
- Resize  
- Normalisasi  

**Augmentasi**  
- Rotasi  
- Flip  

**Arsitektur & Head**  
- CNN dan transfer learning  
- Dense + Softmax  

**Training Setup**  
- Optimizer: Adam  
- Early stopping  

**Evaluasi & Temuan**  
- Accuracy dan F1-score  
- Confusion matrix  
- Performa dipengaruhi kualitas dan pembagian dataset  

**Relevansi untuk Proyek Ini**  
- Menguatkan pentingnya pembagian dataset yang benar  
- Mendukung analisis overfitting dan generalisasi  

---

## 📘 Jurnal 10

**Referensi**  
Studi Klasifikasi Citra Menggunakan Arsitektur CNN  
Penulis: (sesuai PDF)  
Tahun: 2020  

**Dataset / Domain**  
- Citra digital  
- Klasifikasi objek visual  

**Preprocessing**  
- Resize  
- Normalisasi  

**Augmentasi**  
- Flip  
- Rotasi  

**Arsitektur & Head**  
- CNN dengan feature extraction  
- Fully Connected + Softmax  

**Training Setup**  
- Optimizer: Adam  
- Epoch terbatas  

**Evaluasi & Temuan**  
- Confusion matrix  
- Accuracy  

**Relevansi untuk Proyek Ini**  
- Mendukung metodologi CNN untuk klasifikasi citra  
- Menjadi rujukan tambahan evaluasi model  
