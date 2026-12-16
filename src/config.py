"""Konfigurasi pusat untuk proyek Sistem Rekomendasi Anime dengan NCF (NeuMF)."""

from pathlib import Path
import os
import random
import numpy as np
import torch

# Direktori proyek
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
DOCS_DIR = BASE_DIR / "docs"

# File data mentah & hasil preprocessing
ANIME_RAW_PATH = RAW_DIR / "anime.csv"
RATING_RAW_PATH = RAW_DIR / "rating.csv"
RATINGS_FILTERED_PATH = PROCESSED_DIR / "ratings_filtered.csv"
ANIME_FILTERED_PATH = PROCESSED_DIR / "anime_filtered.csv"
POSTER_CACHE_PATH = PROCESSED_DIR / "poster_cache.json"

# File model & artefak
MAPPINGS_PATH = MODELS_DIR / "mappings.pkl"
FINAL_MODEL_PATH = MODELS_DIR / "ncf_final.pt"

# File hasil evaluasi & laporan
DATA_STATS_PATH = RESULTS_DIR / "data_stats.json"
RATING_DIST_PLOT_PATH = RESULTS_DIR / "rating_distribution.png"
CV_RESULTS_PATH = RESULTS_DIR / "cv_results.csv"
CV_SUMMARY_PATH = RESULTS_DIR / "cv_summary.csv"
LOSS_CURVE_PLOT_PATH = RESULTS_DIR / "loss_curve.png"
METRICS_PLOT_PATH = RESULTS_DIR / "metrics_per_fold.png"
REPORT_DOCX_PATH = DOCS_DIR / "Laporan_NCF_Anime.docx"

# Informasi dataset Kaggle
DATASET_SLUG = "CooperUnion/anime-recommendations-database"
DATASET_URL = "https://www.kaggle.com/datasets/CooperUnion/anime-recommendations-database"

# Parameter reproduktibilitas
SEED = 42

# Parameter preprocessing
MIN_ITEM_RATINGS = 50
MIN_USER_RATINGS = 50
N_USERS_SAMPLE = 8000
N_USERS_FALLBACK = 5000
MAX_RATINGS_TARGET = 2_000_000
MIN_ITEM_RATINGS_SAMPLE = 10

# Arsitektur & hiperparameter model NeuMF
EMBEDDING_DIM = 32
MLP_HIDDEN_DIMS = [64, 32, 16]
DROPOUT = 0.2
BATCH_SIZE = 2048
EPOCHS = 10
LR = 1e-3
WEIGHT_DECAY = 1e-6

# Parameter evaluasi & Cross Validation
N_SPLITS = 5
TOP_K = 10
RELEVANCE_THRESHOLD = 8.0


def ensure_directories() -> None:
    """Memastikan seluruh direktori output tersedia."""
    for directory in [RAW_DIR, PROCESSED_DIR, MODELS_DIR, RESULTS_DIR, DOCS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    """Mengatur random seed agar hasil eksperimen dapat direproduksi."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def configure_torch_threads() -> int:
    """Mengoptimalkan jumlah thread CPU untuk PyTorch."""
    n_threads = os.cpu_count() or 4
    torch.set_num_threads(n_threads)
    return n_threads
