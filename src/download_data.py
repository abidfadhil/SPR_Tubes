"""Script untuk mengunduh dan memverifikasi dataset Anime Recommendations Database dari Kaggle."""

import shutil
import sys
from pathlib import Path

import kagglehub
import pandas as pd

from src.config import (
    ANIME_RAW_PATH,
    DATASET_SLUG,
    DATASET_URL,
    RATING_RAW_PATH,
    RAW_DIR,
    ensure_directories,
)


def download_dataset() -> None:
    """Mengunduh dataset dari Kaggle menggunakan kagglehub dan menyalinnya ke data/raw/."""
    ensure_directories()

    if ANIME_RAW_PATH.exists() and RATING_RAW_PATH.exists():
        print(f"Dataset sudah tersedia di {RAW_DIR}. Melewati proses unduhan.")
        return

    print(f"Mengunduh dataset '{DATASET_SLUG}' dari Kaggle...")
    try:
        downloaded_dir = Path(kagglehub.dataset_download(DATASET_SLUG))
    except Exception as exc:
        print(f"\n[GAGAL] Tidak dapat mengunduh dataset otomatis: {exc}")
        print(
            f"Unduh manual dari {DATASET_URL} dan taruh anime.csv & rating.csv di data/raw/"
        )
        sys.exit(1)

    for filename, target_path in [
        ("anime.csv", ANIME_RAW_PATH),
        ("rating.csv", RATING_RAW_PATH),
    ]:
        src_file = downloaded_dir / filename
        if not src_file.exists():
            # Cari secara rekursif jika berada di subfolder
            matches = list(downloaded_dir.rglob(filename))
            if matches:
                src_file = matches[0]
        if not src_file.exists():
            print(f"\n[GAGAL] File {filename} tidak ditemukan pada hasil unduhan.")
            print(
                f"Unduh manual dari {DATASET_URL} dan taruh anime.csv & rating.csv di data/raw/"
            )
            sys.exit(1)
        print(f"Menyalin {src_file} -> {target_path}...")
        shutil.copy2(src_file, target_path)

    print("Unduhan dan penyalinan dataset selesai.")


def verify_dataset() -> None:
    """Memverifikasi keberadaan, ukuran, dan kolom anime.csv serta rating.csv."""
    if not ANIME_RAW_PATH.exists() or not RATING_RAW_PATH.exists():
        print(
            f"Unduh manual dari {DATASET_URL} dan taruh anime.csv & rating.csv di data/raw/"
        )
        sys.exit(1)

    anime_df = pd.read_csv(ANIME_RAW_PATH)
    rating_df = pd.read_csv(RATING_RAW_PATH)

    print("\n=== Verifikasi Dataset ===")
    print(f"anime.csv  -> shape: {anime_df.shape}, kolom: {list(anime_df.columns)}")
    print(f"rating.csv -> shape: {rating_df.shape}, kolom: {list(rating_df.columns)}")

    expected_anime_cols = {"anime_id", "name", "genre", "type", "episodes", "rating", "members"}
    expected_rating_cols = {"user_id", "anime_id", "rating"}

    if not expected_anime_cols.issubset(anime_df.columns):
        raise ValueError(f"Kolom anime.csv tidak sesuai harapan: {anime_df.columns}")
    if not expected_rating_cols.issubset(rating_df.columns):
        raise ValueError(f"Kolom rating.csv tidak sesuai harapan: {rating_df.columns}")

    print("Verifikasi kolom dan format dataset berhasil.")


if __name__ == "__main__":
    download_dataset()
    verify_dataset()
