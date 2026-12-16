"""Modul inferensi untuk memuat model final dan menghasilkan rekomendasi top-N."""

import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from src.config import (
    ANIME_FILTERED_PATH,
    FINAL_MODEL_PATH,
    MAPPINGS_PATH,
    RATINGS_FILTERED_PATH,
)
from src.model import NeuMF
from src.train_utils import predict


def load_artifacts() -> Tuple[NeuMF, Dict, pd.DataFrame, pd.DataFrame]:
    """Memuat model terlatih, pemetaan ID, metadata anime, dan riwayat rating."""
    with open(MAPPINGS_PATH, "rb") as f:
        mappings = pickle.load(f)

    checkpoint = torch.load(FINAL_MODEL_PATH, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    model = NeuMF(
        n_users=cfg["n_users"],
        n_items=cfg["n_items"],
        embedding_dim=cfg["embedding_dim"],
        mlp_hidden_dims=cfg["mlp_hidden_dims"],
        dropout=cfg["dropout"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    anime_df = pd.read_csv(ANIME_FILTERED_PATH)
    ratings_df = pd.read_csv(RATINGS_FILTERED_PATH)
    return model, mappings, anime_df, ratings_df


def active_users(ratings_df: Optional[pd.DataFrame] = None) -> List[int]:
    """Mengembalikan daftar user_id aktif terurut yang ada pada data latih."""
    if ratings_df is None:
        ratings_df = pd.read_csv(RATINGS_FILTERED_PATH, usecols=["user_id"])
    return sorted(int(uid) for uid in ratings_df["user_id"].unique())


def get_user_stats(user_id: int, ratings_df: Optional[pd.DataFrame] = None) -> Dict[str, float]:
    """Mengambil ringkasan statistik rating untuk seorang user aktif."""
    if ratings_df is None:
        ratings_df = pd.read_csv(RATINGS_FILTERED_PATH)
    user_rows = ratings_df[ratings_df["user_id"] == int(user_id)]
    if user_rows.empty:
        raise ValueError(f"User ID {user_id} tidak ditemukan dalam daftar user aktif.")
    return {
        "n_rated": int(len(user_rows)),
        "mean_rating": float(user_rows["rating"].mean()),
        "min_rating": float(user_rows["rating"].min()),
        "max_rating": float(user_rows["rating"].max()),
    }


def get_history(
    user_id: int,
    n: int = 10,
    ratings_df: Optional[pd.DataFrame] = None,
    anime_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Mengembalikan daftar N anime dengan rating tertinggi yang pernah ditonton user."""
    if ratings_df is None:
        ratings_df = pd.read_csv(RATINGS_FILTERED_PATH)
    if anime_df is None:
        anime_df = pd.read_csv(ANIME_FILTERED_PATH)

    user_rows = ratings_df[ratings_df["user_id"] == int(user_id)].copy()
    if user_rows.empty:
        raise ValueError(f"User ID {user_id} tidak ditemukan dalam daftar user aktif.")

    merged = user_rows.merge(
        anime_df[["anime_id", "name", "genre", "type", "episodes", "rating", "members"]],
        on="anime_id",
        how="left",
        suffixes=("_user", "_global"),
    )
    merged = merged.rename(
        columns={
            "rating_user": "user_rating",
            "rating_global": "global_rating",
        }
    )
    merged = merged.sort_values(
        by=["user_rating", "global_rating"], ascending=[False, False]
    ).head(n)
    cols = ["anime_id", "name", "genre", "type", "episodes", "user_rating", "global_rating", "members"]
    return merged[cols].reset_index(drop=True)


def recommend(
    user_id: int,
    n: int = 10,
    artifacts: Optional[Tuple[NeuMF, Dict, pd.DataFrame, pd.DataFrame]] = None,
) -> pd.DataFrame:
    """Menghasilkan Top-N rekomendasi anime yang belum pernah dirating oleh user."""
    if artifacts is None:
        artifacts = load_artifacts()
    model, mappings, anime_df, ratings_df = artifacts

    user_id = int(user_id)
    user2idx = mappings["user2idx"]
    if user_id not in user2idx:
        raise ValueError(
            f"User ID {user_id} bukan merupakan user aktif pada dataset terlatih."
        )

    user_idx = user2idx[user_id]
    rated_item_indices = set(
        ratings_df.loc[ratings_df["user_idx"] == user_idx, "item_idx"].astype(int).tolist()
    )

    all_item_indices = anime_df["item_idx"].to_numpy(dtype=np.int64)
    unseen_mask = np.array([int(idx) not in rated_item_indices for idx in all_item_indices])
    candidate_items = all_item_indices[unseen_mask]

    if len(candidate_items) == 0:
        return pd.DataFrame(
            columns=["rank", "anime_id", "name", "genre", "type", "episodes", "rating", "members", "pred_rating"]
        )

    user_array = np.full(len(candidate_items), user_idx, dtype=np.int64)
    pred_scores = predict(model, user_array, candidate_items)

    candidates_df = anime_df.loc[unseen_mask].copy()
    candidates_df["pred_rating"] = np.round(pred_scores, 3)
    candidates_df = candidates_df.sort_values(
        by=["pred_rating", "rating"], ascending=[False, False]
    ).head(n)
    candidates_df = candidates_df.reset_index(drop=True)
    candidates_df.insert(0, "rank", range(1, len(candidates_df) + 1))

    cols = ["rank", "anime_id", "name", "genre", "type", "episodes", "rating", "members", "pred_rating"]
    return candidates_df[cols]
