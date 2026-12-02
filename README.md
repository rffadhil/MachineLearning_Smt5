<!-- @format -->

# Praktikum Machine Learning - Semester 5

Repository ini berisi kumpulan latihan praktikum, eksperimen algoritma _machine learning_, dan proyek tugas untuk mata kuliah Machine Learning Semester 5.

## Identitas Mahasiswa

- **Nama:** Rafi Fadhil Amanullah
- **NIM:** 241011400893
- **Program Studi:** Teknik Informatika - Universitas Pamulang

---

## Tugas Utama

### Prediksi Hasil Pertandingan Mobile Legends Berdasarkan Kombinasi Draft Pick

Proyek utama terdapat di folder [`Tugas_Machine_Learning`](./Tugas_Machine_Learning/).

**[Buka notebook tugas utama: `mlbb_match_prediction.ipynb`](./Tugas_Machine_Learning/mlbb_match_prediction.ipynb)**

- **Tujuan:** Memprediksi status pertandingan (Victory/Defeat) berdasarkan kombinasi lima hero yang dipilih oleh tim.
- **Dataset:** Data riwayat pertandingan pemain _Mythic/Top Global_ dari Kaggle (Patch 1.7.68), dengan lebih dari 5.000 baris data bersih.
- **Tahapan:** _Data cleaning_, pencegahan _data leakage_, _one-hot encoding_, dan pembagian data (_data splitting_) dengan rasio 80:20.
- **Algoritma:** Random Forest Classifier.
- **Hasil evaluasi:** Akurasi 63,88%.

---

## Daftar Praktikum dan Latihan

### 1. `Latihan`

Folder untuk menyimpan notebook dan berkas pendukung dari latihan praktikum mingguan, eksperimen kode, serta pembelajaran konsep dasar _machine learning_.

### 2. `Latihan_SKLearn_SVR`

Latihan menggunakan **Support Vector Regression (SVR)** dengan Scikit-learn untuk mempelajari pemodelan dan prediksi nilai kontinu.

- Notebook: [`latihan_svr.ipynb`](./Latihan_SKLearn_SVR/latihan_svr.ipynb)
- Dataset: `Salary_Data.csv`

### 3. `Latihan_SVM_Klasifikasi_Diabetes`

Latihan klasifikasi menggunakan algoritma **Support Vector Machine (SVM)** pada dataset diabetes.

- Notebook: [`latihan_svm.ipynb`](./Latihan_SVM_Klasifikasi_Diabetes/latihan_svm.ipynb)
- Dataset: `diabetes.csv`

### 4. `Latihan_SVM_Linear_Kernel`

Latihan penerapan algoritma **Support Vector Machine (SVM)** dengan kernel linear untuk memahami proses klasifikasi menggunakan pemisah linear.

- Notebook: [`latihan_svm_linear.ipynb`](./Latihan_SVM_Linear_Kernel/latihan_svm_linear.ipynb)

### 5. `Latihan_TensorFlow_Klasifikasi_Gambar`

Latihan membangun model klasifikasi gambar menggunakan **TensorFlow** dan **Convolutional Neural Network (CNN)**. Model dilatih untuk membedakan gambar ruangan rapi (_clean_) dan ruangan berantakan (_messy_).

- Notebook: [`latihan_tensorflow.ipynb`](./Latihan_TensorFlow_Klasifikasi_Gambar/latihan_tensorflow.ipynb)
- Dataset: gambar ruangan pada folder `dataset/`, yang dibagi menjadi data latih (`train`) dan data validasi (`val`).
- Preprocessing: normalisasi nilai piksel dan _image augmentation_ pada data latih.
- Arsitektur: empat blok Conv2D dan MaxPooling2D, diikuti Flatten dan Dense.
- **Hasil training terakhir:** akurasi data latih 81,77% dan akurasi validasi 75%.
- **Pengujian:** model dicoba menggunakan gambar kamar baru untuk memprediksi kategori `clean` atau `messy`.

### 6. `Tugas_ML_Klasifikasi`

Folder untuk menyimpan berkas dan notebook tugas klasifikasi _machine learning_ lainnya.

### 7. `Tugas_Machine_Learning`

Folder yang berisi proyek tugas utama mata kuliah, yaitu prediksi hasil pertandingan Mobile Legends berdasarkan kombinasi _draft pick_.

---

## Catatan

- Notebook dikerjakan menggunakan Python dan Jupyter Notebook.
- Beberapa latihan menggunakan library seperti NumPy, Pandas, Matplotlib, Scikit-learn, dan TensorFlow.
- Dataset dan berkas pendukung disimpan di folder masing-masing latihan.
- Folder environment lokal seperti `.venv/` tidak perlu diunggah ke repository GitHub.
