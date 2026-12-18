# Sistem Rekomendasi Anime – Neural Collaborative Filtering (NeuMF)

Repository: https://github.com/abidfadhil/SPR_Tubes

Proyek Tugas Kelompok CLO 2 Mata Kuliah **Sistem Pemberi Rekomendasi**.  
Menggunakan metode **Model-Based Collaborative Filtering** selain Matrix Factorization klasik, yaitu **Neural Matrix Factorization (NeuMF = GMF + MLP)** dengan dataset Kaggle **Anime Recommendations Database**.

---

## 1. Cara Mencari & Mengunduh Dataset Sendiri

Dataset yang digunakan:  
🔗 **Anime Recommendations Database (CooperUnion)**:  
https://www.kaggle.com/datasets/CooperUnion/anime-recommendations-database

Langkah mencari dan mengunduh secara manual:
1. Buka situs [https://www.kaggle.com](https://www.kaggle.com) lalu login ke akun Kaggle Anda.
2. Pada kolom pencarian (*Search*), ketik **`Anime Recommendations Database`**.
3. Pilih dataset yang dipublikasikan oleh **CooperUnion** (berisi `anime.csv` dan `rating.csv`).
4. Klik tombol **Download** untuk mengunduh arsip `.zip`.
5. Ekstrak kedua file (`anime.csv` dan `rating.csv`) lalu letakkan ke dalam folder `data/raw/` pada proyek ini.

> **Catatan:** Anda juga bisa mengunduh otomatis via script `python -m src.download_data` menggunakan `kagglehub`. Karena ukuran `rating.csv` (~107 MB) melebihi batas file normal GitHub, folder `data/raw/` dimasukkan ke `.gitignore`.

---

## 2. Struktur Proyek

```text
TUBES_SPR/
├── app.py                  # Antarmuka web Streamlit RAJAKUH (Horizontal Carousel + Detail Anime)
├── requirements.txt        # Daftar pustaka Python
├── .gitignore
├── .streamlit/
│   └── config.toml         # Tema gelap Netflix untuk Streamlit
├── src/
│   ├── config.py           # Konfigurasi path, seed, dan hiperparameter
│   ├── download_data.py    # Unduh & verifikasi dataset Kaggle
│   ├── preprocess.py       # Pembersihan data, filter, sampling, & plot distribusi
│   ├── model.py            # Arsitektur NeuMF (GMF + MLP)
│   ├── metrics.py          # RMSE, MAE, Precision@10, Recall@10, NDCG@10
│   ├── train_utils.py      # Dataset, loop training, dan prediksi batch
│   ├── cross_validate.py   # Evaluasi 5-Fold Cross Validation & grafik
│   ├── train_final.py      # Pelatihan model final untuk antarmuka UI
│   ├── recommend.py        # Inferensi rekomendasi Top-N, genre favorit, & anime serupa
│   └── posters.py          # Pengambil & cache poster, banner, serta sinopsis anime
├── tests/
│   └── test_app.py         # Pengujian UI Streamlit secara headless (AppTest)
├── data/
│   ├── raw/                # anime.csv & rating.csv (tidak di-commit)
│   └── processed/          # ratings_filtered.csv, anime_filtered.csv, & poster_cache.json
├── models/                 # mappings.pkl & ncf_final.pt
└── results/                # data_stats.json, cv_results.csv, cv_summary.csv, & grafik PNG
```

---

## 3. Setup Environment (Windows / Python 3.12)

Pastikan menggunakan Python 3.12 resmi (bukan Python MSYS2 jika terpasang).

```powershell
# 0. Clone repository (jika mengunduh dari GitHub)
git clone https://github.com/abidfadhil/SPR_Tubes.git
cd SPR_Tubes

# 1. Buat virtual environment
python -m venv .venv

# 2. Instal PyTorch versi CPU terlebih dahulu
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu

# 3. Instal dependensi lainnya
.\.venv\Scripts\python.exe -m pip install pandas numpy scikit-learn matplotlib streamlit kagglehub requests
```

---

## 4. Urutan Menjalankan Program

Jalankan perintah berikut secara berurutan dari root folder proyek:

```powershell
# 1. Unduh dan verifikasi dataset
.\.venv\Scripts\python.exe -m src.download_data

# 2. Preprocessing data & statistik
.\.venv\Scripts\python.exe -m src.preprocess

# 3. Evaluasi 5-Fold Cross Validation (5 metrik + baseline)
.\.venv\Scripts\python.exe -m src.cross_validate

# 4. Latih model final pada seluruh data terfilter
.\.venv\Scripts\python.exe -m src.train_final

# 5. Jalankan pengujian UI otomatis (opsional verifikasi)
.\.venv\Scripts\python.exe tests\test_app.py

# 6. Jalankan antarmuka web Streamlit
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Setelah menjalankan perintah terakhir, buka browser ke `http://localhost:8501`.

---

## 5. Cara Upload Source Code & Memberikan Akses ke Dosen

Sesuai ketentuan tugas, tautan source code wajib diberikan akses ke **`yesy.diah@ittelkom-pwt.ac.id`**:

### Opsi A: GitHub (Disarankan)
1. Buat repository baru di GitHub (boleh Public atau Private).
2. Inisialisasi Git dan push proyek (file mentah `data/raw/` otomatis terabaikan oleh `.gitignore`):
   ```powershell
   git init
   git add .
   git commit -m "Implementasi Sistem Rekomendasi Anime dengan NCF (NeuMF)"
   git branch -M main
   git remote add origin https://github.com/<username>/<nama-repo>.git
   git push -u origin main
   ```
3. Buka halaman repository di GitHub → masuk ke menu **Settings** → **Collaborators** → klik **Add people** → masukkan email **`yesy.diah@ittelkom-pwt.ac.id`** lalu kirim undangan.

### Opsi B: Google Drive
1. Kompres folder proyek (kecuali `.venv/` agar ringan) menjadi file `.zip` atau unggah langsung ke Google Drive.
2. Klik kanan folder/file → **Share** → tambahkan email **`yesy.diah@ittelkom-pwt.ac.id`** dengan akses **Viewer** (atau **Editor**), lalu salin tautannya ke dalam laporan.
