"""Preprocessing dataset Anime Recommendations Database untuk pelatihan NeuMF."""

import json
import pickle
import sys
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    ANIME_FILTERED_PATH,
    ANIME_RAW_PATH,
    DATA_STATS_PATH,
    DATASET_URL,
    MAPPINGS_PATH,
    MAX_RATINGS_TARGET,
    MIN_ITEM_RATINGS,
    MIN_ITEM_RATINGS_SAMPLE,
    MIN_USER_RATINGS,
    N_USERS_FALLBACK,
    N_USERS_SAMPLE,
    RATING_DIST_PLOT_PATH,
    RATING_RAW_PATH,
    RATINGS_FILTERED_PATH,
    SEED,
    ensure_directories,
)


def _filter_and_sample(
    rating_explicit: pd.DataFrame,
    n_users_target: int,
) -> Tuple[pd.DataFrame, int]:
    """Memfilter item/user aktif lalu mengambil sampel user secara deterministik."""
    # Filter item dengan jumlah rating >= MIN_ITEM_RATINGS
    item_counts = rating_explicit["anime_id"].value_counts()
    valid_items = item_counts[item_counts >= MIN_ITEM_RATINGS].index
    df = rating_explicit[rating_explicit["anime_id"].isin(valid_items)].copy()

    # Filter user dengan jumlah rating >= MIN_USER_RATINGS
    user_counts = df["user_id"].value_counts()
    valid_users = np.sort(user_counts[user_counts >= MIN_USER_RATINGS].index.to_numpy())

    # Sampel user secara acak namun deterministik
    actual_n_users = min(n_users_target, len(valid_users))
    if len(valid_users) > actual_n_users:
        rng = np.random.RandomState(SEED)
        sampled_users = rng.choice(valid_users, size=actual_n_users, replace=False)
    else:
        sampled_users = valid_users

    df = df[df["user_id"].isin(sampled_users)].copy()

    # Filter ulang item pada sampel dengan minimal MIN_ITEM_RATINGS_SAMPLE rating
    sample_item_counts = df["anime_id"].value_counts()
    valid_sample_items = sample_item_counts[
        sample_item_counts >= MIN_ITEM_RATINGS_SAMPLE
    ].index
    df = df[df["anime_id"].isin(valid_sample_items)].copy()

    return df, actual_n_users


def plot_rating_distribution(ratings: pd.Series) -> Dict[str, int]:
    """Membuat histogram distribusi rating eksplisit (1-10) dan menyimpannya ke PNG."""
    counts = ratings.value_counts().sort_index()
    rating_scores = list(range(1, 11))
    values = [int(counts.get(score, 0)) for score in rating_scores]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(rating_scores, values, color="#2563EB", edgecolor="#1E3A8A", width=0.72)
    ax.set_title("Distribusi Rating Eksplisit Anime (Setelah Preprocessing)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Skor Rating", fontsize=10)
    ax.set_ylabel("Jumlah Interaksi", fontsize=10)
    ax.set_xticks(rating_scores)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.tight_layout()
    fig.savefig(RATING_DIST_PLOT_PATH, dpi=150)
    plt.close(fig)

    return {str(score): val for score, val in zip(rating_scores, values)}


def run_preprocessing() -> None:
    """Menjalankan seluruh alur preprocessing, encoding indeks, dan ekspor statistik."""
    ensure_directories()

    if not ANIME_RAW_PATH.exists() or not RATING_RAW_PATH.exists():
        print(
            f"[ERROR] File dataset mentah tidak ditemukan.\n"
            f"Unduh manual dari {DATASET_URL} dan taruh anime.csv & rating.csv di data/raw/"
        )
        sys.exit(1)

    print("Membaca data mentah anime.csv dan rating.csv...")
    anime_df = pd.read_csv(ANIME_RAW_PATH)
    rating_df = pd.read_csv(RATING_RAW_PATH)

    raw_rows = int(len(rating_df))
    raw_minus_one = int((rating_df["rating"] == -1).sum())
    raw_unique_users = int(rating_df["user_id"].nunique())
    raw_unique_items = int(rating_df["anime_id"].nunique())
    raw_anime_rows = int(len(anime_df))

    # 1. Buang rating == -1 dan pastikan anime_id tersedia di metadata anime.csv
    rating_explicit = rating_df[rating_df["rating"] != -1].copy()
    explicit_rows = int(len(rating_explicit))
    rating_explicit = rating_explicit[
        rating_explicit["anime_id"].isin(anime_df["anime_id"])
    ].copy()

    # 2-4. Filter & sampel user dengan batas target maksimum MAX_RATINGS_TARGET
    n_users_used = N_USERS_SAMPLE
    filtered_df, actual_sampled = _filter_and_sample(rating_explicit, N_USERS_SAMPLE)
    if len(filtered_df) > MAX_RATINGS_TARGET:
        print(
            f"Jumlah rating ({len(filtered_df):,}) melebihi {MAX_RATINGS_TARGET:,}. "
            f"Menurunkan sampel user ke {N_USERS_FALLBACK}..."
        )
        n_users_used = N_USERS_FALLBACK
        filtered_df, actual_sampled = _filter_and_sample(rating_explicit, N_USERS_FALLBACK)

    # 5. Encode user_idx dan item_idx (0..n-1) secara deterministik
    unique_users = np.sort(filtered_df["user_id"].unique())
    unique_items = np.sort(filtered_df["anime_id"].unique())

    user2idx = {int(uid): idx for idx, uid in enumerate(unique_users)}
    idx2user = {idx: int(uid) for uid, idx in user2idx.items()}
    item2idx = {int(aid): idx for idx, aid in enumerate(unique_items)}
    idx2item = {idx: int(aid) for aid, idx in item2idx.items()}

    filtered_df["user_idx"] = filtered_df["user_id"].map(user2idx).astype(np.int64)
    filtered_df["item_idx"] = filtered_df["anime_id"].map(item2idx).astype(np.int64)
    filtered_df["rating"] = filtered_df["rating"].astype(np.float32)
    filtered_df = filtered_df[["user_id", "anime_id", "rating", "user_idx", "item_idx"]].reset_index(drop=True)

    anime_filtered = anime_df[anime_df["anime_id"].isin(unique_items)].copy()
    anime_filtered["item_idx"] = anime_filtered["anime_id"].map(item2idx).astype(np.int64)
    anime_filtered = anime_filtered.sort_values("item_idx").reset_index(drop=True)

    # Simpan hasil preprocessing
    filtered_df.to_csv(RATINGS_FILTERED_PATH, index=False)
    anime_filtered.to_csv(ANIME_FILTERED_PATH, index=False)
    with open(MAPPINGS_PATH, "wb") as f:
        pickle.dump(
            {
                "user2idx": user2idx,
                "idx2user": idx2user,
                "item2idx": item2idx,
                "idx2item": idx2item,
            },
            f,
        )

    # 6. Plot distribusi & simpan statistik
    rating_dist = plot_rating_distribution(filtered_df["rating"].astype(int))
    n_users = len(unique_users)
    n_items = len(unique_items)
    n_ratings = len(filtered_df)
    sparsity = 1.0 - (n_ratings / (n_users * n_items))

    stats = {
        "raw_anime_rows": raw_anime_rows,
        "raw_rating_rows": raw_rows,
        "raw_minus_one_rows": raw_minus_one,
        "raw_explicit_rows": explicit_rows,
        "raw_unique_users": raw_unique_users,
        "raw_unique_items": raw_unique_items,
        "min_item_ratings": MIN_ITEM_RATINGS,
        "min_user_ratings": MIN_USER_RATINGS,
        "n_users_sample_target": n_users_used,
        "n_users_sampled": int(actual_sampled),
        "min_item_ratings_sample": MIN_ITEM_RATINGS_SAMPLE,
        "filtered_users": int(n_users),
        "filtered_items": int(n_items),
        "filtered_ratings": int(n_ratings),
        "mean_rating": float(filtered_df["rating"].mean()),
        "std_rating": float(filtered_df["rating"].std()),
        "min_ratings_per_user": int(filtered_df.groupby("user_idx").size().min()),
        "mean_ratings_per_user": float(filtered_df.groupby("user_idx").size().mean()),
        "sparsity": float(sparsity),
        "rating_distribution": rating_dist,
    }

    with open(DATA_STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print("\n=== Statistik Preprocessing ===")
    print(f"Data mentah       : {raw_rows:,} baris rating ({raw_minus_one:,} bernilai -1)")
    print(f"Rating eksplisit  : {explicit_rows:,} baris")
    print(f"User tersaring    : {n_users:,}")
    print(f"Anime tersaring   : {n_items:,}")
    print(f"Total interaksi   : {n_ratings:,}")
    print(f"Rata-rata rating  : {stats['mean_rating']:.4f} (std: {stats['std_rating']:.4f})")
    print(f"Sparsity matriks  : {sparsity * 100:.2f}%")
    print(f"Tersimpan di      : {RATINGS_FILTERED_PATH}")
    print(f"Plot distribusi   : {RATING_DIST_PLOT_PATH}")


if __name__ == "__main__":
    run_preprocessing()
