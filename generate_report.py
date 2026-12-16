"""Generator dokumen laporan tugas (.docx) otomatis dari hasil eksperimen NCF."""

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

from src.config import (
    BASE_DIR,
    BATCH_SIZE,
    CV_RESULTS_PATH,
    CV_SUMMARY_PATH,
    DATA_STATS_PATH,
    DATASET_URL,
    DROPOUT,
    EMBEDDING_DIM,
    EPOCHS,
    LOSS_CURVE_PLOT_PATH,
    LR,
    METRICS_PLOT_PATH,
    MLP_HIDDEN_DIMS,
    N_SPLITS,
    RATING_DIST_PLOT_PATH,
    RELEVANCE_THRESHOLD,
    REPORT_DOCX_PATH,
    TOP_K,
    WEIGHT_DECAY,
    ensure_directories,
)


def _add_heading(doc: Document, text: str, level: int = 1) -> None:
    heading = doc.add_heading(text, level=level)
    for run in heading.runs:
        run.font.name = "Calibri"


def _add_code_block(doc: Document, title: str, code_text: str) -> None:
    p_title = doc.add_paragraph()
    r_title = p_title.add_run(title)
    r_title.bold = True
    r_title.font.size = Pt(10)

    p_code = doc.add_paragraph()
    p_code.paragraph_format.left_indent = Inches(0.25)
    p_code.paragraph_format.space_before = Pt(2)
    p_code.paragraph_format.space_after = Pt(6)
    run = p_code.add_run(code_text.strip())
    run.font.name = "Consolas"
    run.font.size = Pt(8.5)
    run.font.color.rgb = RGBColor(30, 41, 59)


def _add_placeholder(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.italic = True
    run.bold = True
    run.font.color.rgb = RGBColor(180, 83, 9)


def _add_table(doc: Document, headers: list, rows: list) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    hdr_cells = table.rows[0].cells
    for idx, header in enumerate(headers):
        hdr_cells[idx].text = str(header)
        for p in hdr_cells[idx].paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9.5)

    for row_data in rows:
        row_cells = table.add_row().cells
        for idx, val in enumerate(row_data):
            row_cells[idx].text = str(val)
            for p in row_cells[idx].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9.5)

    doc.add_paragraph()


def _extract_snippet(rel_path: str, max_lines: int = 35) -> str:
    path = BASE_DIR / rel_path
    if not path.exists():
        return f"# File {rel_path} tidak ditemukan"
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) > max_lines:
        return "\n".join(lines[:max_lines]) + "\n# ... (kode dipersingkat)"
    return "\n".join(lines)


def generate_report() -> None:
    """Membuat file docs/Laporan_NCF_Anime.docx dengan hasil eksperimen nyata."""
    ensure_directories()

    with open(DATA_STATS_PATH, "r", encoding="utf-8") as f:
        stats = json.load(f)
    cv_results = pd.read_csv(CV_RESULTS_PATH)
    cv_summary = pd.read_csv(CV_SUMMARY_PATH)
    summary_map = {
        row["metric"]: (float(row["mean"]), float(row["std"]))
        for _, row in cv_summary.iterrows()
    }

    doc = Document()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)

    # 1. Halaman Sampul
    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = title_p.add_run("TUGAS KELOMPOK CLO 2\nSISTEM PEMBERI REKOMENDASI\n\n")
    r1.bold = True
    r1.font.size = Pt(16)

    r2 = title_p.add_run(
        "Implementasi Sistem Rekomendasi Anime Menggunakan Metode\n"
        "Neural Collaborative Filtering (NeuMF)\n\n"
    )
    r2.bold = True
    r2.font.size = Pt(14)
    r2.font.color.rgb = RGBColor(37, 99, 235)

    r3 = title_p.add_run("Kelompok [Isi Nomor Kelompok]\n")
    r3.bold = True
    r3.font.size = Pt(12)

    _add_table(
        doc,
        ["No", "Nama Lengkap Anggota", "NIM"],
        [
            ["1", "[Isi Nama Anggota 1]", "[Isi NIM 1]"],
            ["2", "[Isi Nama Anggota 2]", "[Isi NIM 2]"],
            ["3", "[Isi Nama Anggota 3]", "[Isi NIM 3]"],
            ["4", "[Isi Nama Anggota 4 (hapus jika tidak ada)]", "[Isi NIM 4]"],
        ],
    )

    inst_p = doc.add_paragraph()
    inst_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r4 = inst_p.add_run(
        "Mata Kuliah Sistem Pemberi Rekomendasi\n"
        "Dosen Pengampu: Yesy Diah Rosita, S.Kom., M.Kom. (yesy.diah@ittelkom-pwt.ac.id)\n"
        "2025/2026"
    )
    r4.font.size = Pt(11)
    doc.add_page_break()

    # 2. Penjelasan Aplikasi
    _add_heading(doc, "1. Penjelasan Aplikasi", level=1)
    doc.add_paragraph(
        "Aplikasi yang dikembangkan adalah Sistem Rekomendasi Anime berbasis web menggunakan "
        "framework Streamlit dan model deep learning Neural Collaborative Filtering (NeuMF). "
        "Aplikasi ini bertujuan membantu pengguna aktif (active user) menemukan judul anime baru "
        "yang sesuai dengan preferensi tontonan mereka berdasarkan pola rating historis."
    )
    doc.add_paragraph(
        "Alur kerja aplikasi terdiri dari empat tahap utama: "
        "(1) pengguna memasukkan User ID aktif dan memilih jumlah rekomendasi Top-N (5 sampai 20) pada antarmuka web; "
        "(2) sistem memvalidasi apakah User ID termasuk user aktif yang ada dalam model; "
        "(3) sistem menampilkan profil ringkas serta daftar 10 anime dengan rating tertinggi yang pernah ditonton user tersebut sebagai referensi konteks; dan "
        "(4) model NeuMF memprediksi skor rating untuk seluruh anime yang belum pernah dirating oleh user tersebut, lalu menampilkan Top-N anime dengan prediksi rating tertinggi beserta metadata (judul, genre, tipe, episode, rating rata-rata global, dan jumlah members)."
    )

    # 3. Dataset
    _add_heading(doc, "2. Dataset dan Preprocessing", level=1)
    doc.add_paragraph(
        f"Dataset yang digunakan adalah Anime Recommendations Database (CooperUnion) yang tersedia secara publik di Kaggle pada tautan:\n{DATASET_URL}"
    )
    doc.add_paragraph(
        "Dataset terdiri dari dua berkas CSV utama:\n"
        "- anime.csv: berisi metadata anime dengan kolom anime_id, name, genre, type, episodes, rating (rata-rata komunitas MyAnimeList), dan members.\n"
        "- rating.csv: berisi interaksi pengguna terhadap anime dengan kolom user_id, anime_id, dan rating (skala 1–10; nilai -1 menandakan pengguna sudah menonton anime tersebut tetapi belum memberikan skor rating)."
    )
    doc.add_paragraph(
        "Cara memperoleh dataset secara mandiri: buka situs kaggle.com, masuk ke akun Kaggle, "
        "lalu cari 'Anime Recommendations Database' oleh CooperUnion. Klik tombol Download untuk mengunduh arsip ZIP, "
        "kemudian ekstrak anime.csv dan rating.csv ke folder data/raw/ di dalam direktori proyek (atau jalankan skrip python -m src.download_data)."
    )

    _add_table(
        doc,
        ["Tahap / Metrik Data", "Nilai"],
        [
            ["Jumlah baris anime.csv awal", f"{stats['raw_anime_rows']:,}"],
            ["Jumlah baris rating.csv awal", f"{stats['raw_rating_rows']:,}"],
            ["Baris rating bernilai -1 (dibuang)", f"{stats['raw_minus_one_rows']:,}"],
            ["Jumlah rating eksplisit (1–10)", f"{stats['raw_explicit_rows']:,}"],
            ["Ambang minimum rating per anime / user", f"{stats['min_item_ratings']} / {stats['min_user_ratings']}"],
            ["Jumlah user aktif tersaring (sampel)", f"{stats['filtered_users']:,}"],
            ["Jumlah anime tersaring", f"{stats['filtered_items']:,}"],
            ["Total interaksi rating setelah preprocessing", f"{stats['filtered_ratings']:,}"],
            ["Rata-rata rating ± std dev", f"{stats['mean_rating']:.4f} ± {stats['std_rating']:.4f}"],
            ["Sparsity matriks user–item", f"{stats['sparsity'] * 100:.2f}%"],
        ],
    )

    if Path(RATING_DIST_PLOT_PATH).exists():
        doc.add_picture(str(RATING_DIST_PLOT_PATH), width=Inches(5.8))
        cap = doc.add_paragraph("Gambar 1. Distribusi Skor Rating Eksplisit (1–10) Setelah Preprocessing")
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # 4. Metode NCF
    _add_heading(doc, "3. Metode Neural Collaborative Filtering (NeuMF)", level=1)
    doc.add_paragraph(
        "Metode yang digunakan merupakan kategori Model-Based Collaborative Filtering selain Matrix Factorization klasik, "
        "yaitu Neural Collaborative Filtering (NCF) dengan arsitektur Neural Matrix Factorization (NeuMF) yang diperkenalkan oleh He et al. (2017). "
        "Berbeda dengan Matrix Factorization konvensional yang hanya mengandalkan perkalian titik (inner product) linear antara vektor laten user dan item, "
        "NeuMF menggabungkan dua jalur paralel: Generalized Matrix Factorization (GMF) yang menangkap interaksi linear, dan Multi-Layer Perceptron (MLP) yang mempelajari interaksi non-linear berdimensi tinggi."
    )
    doc.add_paragraph(
        "Secara matematis, untuk pasangan indeks pengguna u dan item i:\n"
        "- Jalur GMF: phi_GMF = p_u^G * q_i^G (perkalian elemen-per-elemen vektor embedding berdimensi 32).\n"
        "- Jalur MLP: phi_MLP = ReLU(W_3 * Dropout(ReLU(W_2 * Dropout(ReLU(W_1 * [p_u^M || q_i^M]))))) dengan dimensi lapisan tersembunyi [64, 32, 16].\n"
        "- Fusi NeuMF: y_hat = 1 + 9 * sigmoid(h^T [phi_GMF || phi_MLP]), sehingga keluaran model selalu berada pada rentang rating eksplisit [1, 10]."
    )

    _add_table(
        doc,
        ["Parameter / Komponen", "Nilai / Konfigurasi"],
        [
            ["Arsitektur Model", "NeuMF (GMF + MLP)"],
            ["Dimensi Embedding (GMF & MLP)", str(EMBEDDING_DIM)],
            ["Lapisan Tersembunyi MLP", f"{MLP_HIDDEN_DIMS} + ReLU + Dropout({DROPOUT})"],
            ["Fungsi Aktivasi Output", "1 + 9 * Sigmoid (rentang 1–10)"],
            ["Fungsi Loss", "Mean Squared Error (MSELoss)"],
            ["Optimizer", f"Adam (lr={LR}, weight_decay={WEIGHT_DECAY})"],
            ["Batch Size & Epoch", f"Batch Size = {BATCH_SIZE}, Epochs = {EPOCHS}"],
            ["Skema Validasi", f"{N_SPLITS}-Fold Cross Validation"],
        ],
    )

    # 5. Tahapan Penting Program
    _add_heading(doc, "4. Tahapan Penting dalam Program", level=1)
    doc.add_paragraph(
        "Program disusun secara modular agar mudah dipelihara dan diuji ulang:"
    )
    doc.add_paragraph(
        "1. Unduh Data (src/download_data.py): Mengunduh dataset CooperUnion melalui kagglehub dan memverifikasi struktur kolom anime.csv dan rating.csv.\n"
        "2. Preprocessing (src/preprocess.py): Menghapus rating -1, menyaring anime dan user dengan minimal 50 interaksi, mengambil sampel deterministik user aktif, melakukan encoding user_idx dan item_idx, serta menyimpan matriks terfilter dan kamus pemetaan.\n"
        "3. Definisi Model NeuMF (src/model.py): Membangun kelas PyTorch NeuMF yang menggabungkan embedding GMF dan MLP.\n"
        "4. Evaluasi Cross Validation (src/cross_validate.py & src/metrics.py): Membagi data menjadi 5 fold menggunakan KFold(shuffle=True, random_state=42), melatih model dari awal di tiap fold, dan menghitung RMSE, MAE, Precision@10, Recall@10, dan NDCG@10 serta membandingkannya dengan baseline rata-rata global.\n"
        "5. Pelatihan Model Final & Inferensi (src/train_final.py & src/recommend.py): Melatih model final pada seluruh data terfilter, menyimpan bobot ke models/ncf_final.pt, dan menyediakan fungsi recommend(user_id, n).\n"
        "6. Antarmuka Web (app.py): Menyajikan UI Streamlit untuk input active user ID, menampilkan riwayat tontonan favorit, serta daftar Top-N rekomendasi anime."
    )

    _add_code_block(doc, "Potongan Kode 1: Arsitektur NeuMF (src/model.py)", _extract_snippet("src/model.py", max_lines=75))
    _add_code_block(doc, "Potongan Kode 2: Fungsi Rekomendasi Top-N (src/recommend.py)", _extract_snippet("src/recommend.py", max_lines=65))
    _add_code_block(doc, "Potongan Kode 3: Antarmuka Streamlit (app.py)", _extract_snippet("app.py", max_lines=75))

    _add_placeholder(doc, "[Sisipkan Screenshot 1: Output Terminal Preprocessing & 5-Fold Cross Validation]")
    _add_placeholder(doc, "[Sisipkan Screenshot 2: Antarmuka Streamlit - Input Active User ID & Profil User]")
    _add_placeholder(doc, "[Sisipkan Screenshot 3: Antarmuka Streamlit - Tabel Riwayat & Top-N Rekomendasi Anime]")

    # 6. Hasil Pengujian
    _add_heading(doc, "5. Hasil Pengujian (5-Fold Cross Validation)", level=1)
    doc.add_paragraph(
        f"Pengujian dilakukan dengan skema {N_SPLITS}-Fold Cross Validation menggunakan lima metrik utama: "
        f"RMSE dan MAE untuk akurasi prediksi rating, serta Precision@{TOP_K}, Recall@{TOP_K}, dan NDCG@{TOP_K} "
        f"(dengan ambang item relevan rating asli >= {int(RELEVANCE_THRESHOLD)}) untuk kualitas pengurutan Top-{TOP_K} rekomendasi."
    )

    fold_headers = [
        "Fold",
        "NCF RMSE",
        "Baseline RMSE",
        "NCF MAE",
        "Baseline MAE",
        f"Precision@{TOP_K}",
        f"Recall@{TOP_K}",
        f"NDCG@{TOP_K}",
    ]
    fold_rows = []
    for _, row in cv_results.iterrows():
        fold_rows.append(
            [
                int(row["fold"]),
                f"{row['rmse']:.4f}",
                f"{row['baseline_rmse']:.4f}",
                f"{row['mae']:.4f}",
                f"{row['baseline_mae']:.4f}",
                f"{row[f'precision@{TOP_K}']:.4f}",
                f"{row[f'recall@{TOP_K}']:.4f}",
                f"{row[f'ndcg@{TOP_K}']:.4f}",
            ]
        )
    _add_table(doc, fold_headers, fold_rows)

    summary_headers = ["Metrik Evaluasi", "Rata-rata (Mean)", "Standar Deviasi (Std)"]
    summary_rows = []
    for _, row in cv_summary.iterrows():
        summary_rows.append(
            [row["metric"], f"{row['mean']:.4f}", f"{row['std']:.4f}"]
        )
    _add_table(doc, summary_headers, summary_rows)

    if Path(LOSS_CURVE_PLOT_PATH).exists():
        doc.add_picture(str(LOSS_CURVE_PLOT_PATH), width=Inches(5.8))
        cap2 = doc.add_paragraph("Gambar 2. Kurva Penurunan Training MSE Loss per Epoch pada 5-Fold CV")
        cap2.alignment = WD_ALIGN_PARAGRAPH.CENTER

    if Path(METRICS_PLOT_PATH).exists():
        doc.add_picture(str(METRICS_PLOT_PATH), width=Inches(6.2))
        cap3 = doc.add_paragraph("Gambar 3. Perbandingan Metrik Error dan Ranking Top-10 Antar Fold")
        cap3.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # 7. Analisa Berdasarkan Hasil Pengujian
    _add_heading(doc, "6. Analisa Berdasarkan Hasil Pengujian", level=1)
    rmse_mean, rmse_std = summary_map["rmse"]
    mae_mean, mae_std = summary_map["mae"]
    b_rmse_mean, _ = summary_map["baseline_rmse"]
    b_mae_mean, _ = summary_map["baseline_mae"]
    p_mean, p_std = summary_map[f"precision@{TOP_K}"]
    r_mean, r_std = summary_map[f"recall@{TOP_K}"]
    n_mean, n_std = summary_map[f"ndcg@{TOP_K}"]

    rmse_improve = ((b_rmse_mean - rmse_mean) / b_rmse_mean) * 100.0
    mae_improve = ((b_mae_mean - mae_mean) / b_mae_mean) * 100.0

    doc.add_paragraph(
        f"1. Perbandingan terhadap Baseline: Model NeuMF memperoleh rata-rata RMSE sebesar {rmse_mean:.4f} (± {rmse_std:.4f}) "
        f"dan MAE sebesar {mae_mean:.4f} (± {mae_std:.4f}). Nilai ini jauh lebih baik dibandingkan baseline rata-rata global "
        f"(Baseline RMSE = {b_rmse_mean:.4f}, Baseline MAE = {b_mae_mean:.4f}), dengan penurunan error RMSE sebesar {rmse_improve:.2f}% "
        f"dan MAE sebesar {mae_improve:.2f}%. Hal ini membuktikan bahwa penggabungan jalur linear GMF dan non-linear MLP berhasil mempelajari preferensi personal tiap pengguna."
    )
    doc.add_paragraph(
        f"2. Stabilitas Antar Fold: Standar deviasi antar lima fold sangat kecil (RMSE std = {rmse_std:.4f}, MAE std = {mae_std:.4f}, "
        f"NDCG@{TOP_K} std = {n_std:.4f}), yang menunjukkan model konvergen secara konsisten dan tidak mengalami overfitting ekstrem terhadap lipatan data tertentu."
    )
    doc.add_paragraph(
        f"3. Interpretasi Metrik Ranking Top-{TOP_K}: Dengan ambang relevansi rating >= {int(RELEVANCE_THRESHOLD)}, "
        f"model mencapai rata-rata Precision@{TOP_K} = {p_mean:.4f} (± {p_std:.4f}), Recall@{TOP_K} = {r_mean:.4f} (± {r_std:.4f}), "
        f"dan NDCG@{TOP_K} = {n_mean:.4f} (± {n_std:.4f}). Skor NDCG@{TOP_K} di atas {n_mean:.2f} menandakan bahwa item yang disukai pengguna "
        f"umumnya berhasil ditempatkan pada posisi peringkat teratas dalam daftar rekomendasi."
    )
    doc.add_paragraph(
        f"4. Pengaruh Preprocessing dan Sparsity: Penyaringan pengguna dan anime aktif (>= {stats['min_user_ratings']} rating) "
        f"menghasilkan matriks dengan sparsity {stats['sparsity'] * 100:.2f}% ({stats['filtered_users']:,} user × {stats['filtered_items']:,} anime). "
        f"Kepadatan interaksi per user (rata-rata {stats['mean_ratings_per_user']:.1f} rating/user) membantu lapisan embedding mempelajari representasi laten secara akurat."
    )
    doc.add_paragraph(
        "5. Keterbatasan dan Saran Pengembangan: Model NeuMF berbasis ID memiliki keterbatasan cold-start (belum dapat memprediksi pengguna baru atau anime baru yang tidak masuk ke data latih). "
        "Sebagai pengembangan lanjutan, dapat dilakukan penyetelan dimensi embedding, penambahan negative sampling untuk skenario implicit feedback (memanfaatkan entri rating -1), "
        "atau pendekatan hybrid yang menggabungkan fitur konten genre dan sinopsis anime."
    )

    # 8. Link Source Code
    _add_heading(doc, "7. Link Source Code", level=1)
    doc.add_paragraph("Repository GitHub: https://github.com/abidfadhil/SPR_Tubes")
    doc.add_paragraph(
        "Catatan Akses: Akses repository / folder source code telah (atau harus) dibagikan kepada "
        "yesy.diah@ittelkom-pwt.ac.id dengan hak akses melihat/kolaborator."
    )

    # 9. Kesimpulan
    _add_heading(doc, "8. Kesimpulan", level=1)
    doc.add_paragraph(
        f"Sistem pemberi rekomendasi anime menggunakan metode Neural Collaborative Filtering (NeuMF) telah berhasil dibangun, dievaluasi, "
        f"dan diintegrasikan ke dalam antarmuka web Streamlit. Berdasarkan hasil 5-Fold Cross Validation, model NeuMF menghasilkan "
        f"RMSE = {rmse_mean:.4f}, MAE = {mae_mean:.4f}, Precision@{TOP_K} = {p_mean:.4f}, Recall@{TOP_K} = {r_mean:.4f}, dan NDCG@{TOP_K} = {n_mean:.4f}, "
        f"mengungguli baseline rata-rata global sebesar {rmse_improve:.2f}% pada metrik RMSE. "
        f"Antarmuka web memungkinkan pengguna memasukkan active user ID dan langsung melihat riwayat tontonan serta Top-N anime yang direkomendasikan."
    )

    doc.save(REPORT_DOCX_PATH)
    print(f"Laporan Word berhasil dibuat di: {REPORT_DOCX_PATH}")


if __name__ == "__main__":
    generate_report()
