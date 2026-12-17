# Sistem Pengenalan Alfabet SIBI Menggunakan Ekstraksi Titik Kunci MediaPipe Hands dan Algoritma Long Short-Term Memory (LSTM)

Repositori proyek akhir mata kuliah **Pengenalan Pola** — **Kelompok 2**, Departemen Sistem Komputer, Fakultas Ilmu Komputer, Universitas Sriwijaya (2026).

## Anggota Kelompok 2
* **Muhammad Farhan Munandar** (09011282429088)
* **Ahmad Maulana Azhari** (09011282429095)
* **Angga Putra Pratama** (09011282429099)
* **Naufalista Gemilang** (09011282429104)
* **Muhammad Raihan Arsyad** (09011282429112)

**Dosen Pengampu:** Huda Ubaya, S.T., M.T.

---

## Struktur Proyek
* `dataset/`: Data urutan titik kunci tangan (`signer_01` – `signer_10`) untuk 26 huruf alfabet SIBI (A–Z), masing-masing urutan terdiri atas 30 frame × 21 titik kunci × `(x, y, z)` (63 fitur per frame).
* `models/`: Model terlatih (`lstm_sibi.h5`, `lstm_sibi.onnx`), kelas label (`label_classes.npy`), serta visualisasi evaluasi (`confusion_matrix_lstm.png`).
* `src/`:
  * `preprocess.py`: Modul normalisasi relatif terhadap pergelangan tangan dan skala tangan.
  * `1_rekam_data.py`: Skrip akuisisi data urutan 30 frame melalui webcam dan MediaPipe Hands.
  * `buat_signer_sintetis.py`: Skrip pembangkitan data penanda sintetis/tambahan.
  * `2_train_dan_evaluasi.py`: Pelatihan dan evaluasi model utama (LSTM 2 lapis × 64 unit), baseline klasik (SVM RBF, Random Forest), ablasi MLP (1-frame), evaluasi 3 seed, uji McNemar, dan adaptasi *fine-tuning*.
  * `3_uji_webcam.py`: Aplikasi pengenalan kata SIBI waktu nyata berbasis OpenCV, MediaPipe Hands, dan model terlatih.
  * `4_hasil_laporan.py`: Skrip rekapitulasi hasil dan metrik evaluasi laporan.
  * `5_ekspor_onnx.py`: Skrip ekspor model ke format ONNX.
* `requirements.txt`: Daftar dependensi pustaka Python.

---

## Cara Instalasi & Menjalankan

1. **Aktifkan lingkungan virtual (`venv`) dan pasang dependensi:**
   ```bash
   .\venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Latih dan evaluasi model:**
   ```bash
   python src/2_train_dan_evaluasi.py
   ```

3. **Jalankan uji pengenalan waktu nyata via webcam:**
   ```bash
   python src/3_uji_webcam.py
   ```

4. **Ekspor model ke ONNX (opsional):**
   ```bash
   python src/5_ekspor_onnx.py
   ```

---

## Ringkasan Hasil Utama
* **Evaluasi uji tunggal *subject-independent* (`n = 518`):** Model LSTM meraih **Akurasi 99,23%** dan **Macro-F1 99,23%** (skor F1 = `1,000` pada huruf dinamis **J** dan **Z**).
* **Evaluasi multi-seed (3 benih acak):** Rerata **Macro-F1 95,90% ± 1,96%** dan **Akurasi 96,07% ± 1,83%** pada LSTM, dibandingkan Random Forest (**97,86% ± 0,33%** Macro-F1) dan SVM (**97,64% ± 0,00%** Macro-F1).
* **Uji McNemar (α = 0,05, nilai kritis 3,84):** Signifikan terhadap SVM (χ² = 5,263), belum signifikan terhadap Random Forest (χ² = 1,786).
* **Adaptasi penanda baru (*fine-tuning* 3–5 urutan/huruf):** Meningkatkan Macro-F1 dari **95,54%** menjadi **96,72%** (+1,18 poin).
* **Kinerja waktu nyata pada CPU laptop:** Ukuran berkas `lstm_sibi.h5` sebesar **0,81 MB** (batas ≤ 5 MB), latensi inferensi **29,9 ms/frame**, dan latensi total *end-to-end* **32,1 ms/frame** (batas ≤ 50 ms).
