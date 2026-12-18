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


def _parse_genre_set(genre_val: object) -> set:
    """Mengubah teks genre dipisahkan koma menjadi himpunan (set) nama genre."""
    if pd.isna(genre_val) or not str(genre_val).strip():
        return set()
    return {g.strip() for g in str(genre_val).split(",") if g.strip()}


def recommend_similar_by_genre(
    anime_id: int,
    user_id: Optional[int] = None,
    stars: int = 5,
    n: int = 10,
    artifacts: Optional[Tuple[NeuMF, Dict, pd.DataFrame, pd.DataFrame]] = None,
) -> pd.DataFrame:
    """Menghasilkan Top-N rekomendasi anime serupa berdasarkan genre + prediksi NCF setelah user memberi rating bintang."""
    if artifacts is None:
        artifacts = load_artifacts()
    model, mappings, anime_df, ratings_df = artifacts

    target_id = int(anime_id)
    target_rows = anime_df[anime_df["anime_id"] == target_id]
    if target_rows.empty:
        raise ValueError(f"Anime ID {target_id} tidak ditemukan pada katalog anime.")

    source_genres = _parse_genre_set(target_rows.iloc[0]["genre"])
    candidates = anime_df[anime_df["anime_id"] != target_id].copy()

    # Utamakan anime yang belum pernah dirating user aktif
    user_idx = None
    if user_id is not None and int(user_id) in mappings["user2idx"]:
        user_idx = mappings["user2idx"][int(user_id)]
        rated_items = set(
            ratings_df.loc[ratings_df["user_idx"] == user_idx, "item_idx"].astype(int).tolist()
        )
        unseen_candidates = candidates[~candidates["item_idx"].isin(rated_items)]
        if len(unseen_candidates) >= n:
            candidates = unseen_candidates.copy()

    # Hitung kemiripan genre (Jaccard & jumlah genre sama)
    overlaps = []
    jaccards = []
    coverages = []
    shared_list = []
    for g_val in candidates["genre"]:
        cand_genres = _parse_genre_set(g_val)
        shared = sorted(source_genres & cand_genres)
        union_len = len(source_genres | cand_genres)
        ov = len(shared)
        overlaps.append(ov)
        jaccards.append(ov / union_len if union_len > 0 else 0.0)
        coverages.append(ov / len(source_genres) if source_genres else 0.0)
        shared_list.append(", ".join(shared))

    candidates["overlap"] = overlaps
    candidates["jaccard"] = jaccards
    candidates["coverage"] = coverages
    candidates["genre_match_pct"] = (candidates["jaccard"] * 100.0).round(0).astype(int)
    candidates["shared_genres"] = shared_list

    # Hitung prediksi rating NCF untuk Active User (jika tersedia)
    if user_idx is not None:
        item_arr = candidates["item_idx"].to_numpy(dtype=np.int64)
        user_arr = np.full(len(item_arr), user_idx, dtype=np.int64)
        candidates["pred_rating"] = np.round(predict(model, user_arr, item_arr), 3)
    else:
        candidates["pred_rating"] = candidates["rating"].fillna(7.0).round(3)

    if int(stars) >= 3 and source_genres:
        # Rating bintang tinggi (3-5): tampilkan anime bergenre serupa dengan prediksi NCF tertinggi
        similar = candidates[candidates["overlap"] >= 1].copy()
        if similar.empty:
            similar = candidates.copy()
        genre_sim = 0.55 * similar["jaccard"] + 0.45 * similar["coverage"]
        similar["sort_score"] = 0.65 * genre_sim + 0.35 * (similar["pred_rating"] / 10.0)
        top_df = similar.sort_values(
            by=["sort_score", "pred_rating", "rating"], ascending=[False, False, False]
        ).head(n)
    else:
        # Rating bintang rendah (1-2): tawarkan anime dengan genre berbeda & prediksi NCF tertinggi
        different = candidates[candidates["overlap"] == 0].copy()
        if len(different) < n:
            different = candidates.sort_values(by=["overlap", "pred_rating"], ascending=[True, False]).copy()
        top_df = different.sort_values(
            by=["pred_rating", "rating"], ascending=[False, False]
        ).head(n)

    top_df = top_df.reset_index(drop=True)
    top_df.insert(0, "rank", range(1, len(top_df) + 1))
    cols = [
        "rank",
        "anime_id",
        "name",
        "genre",
        "type",
        "episodes",
        "rating",
        "members",
        "pred_rating",
        "genre_match_pct",
        "shared_genres",
    ]
    return top_df[cols]


def get_anime_detail_scores(
    anime_id: int,
    user_id: Optional[int] = None,
    artifacts: Optional[Tuple[NeuMF, Dict, pd.DataFrame, pd.DataFrame]] = None,
) -> Dict[str, Optional[float]]:
    """Menghitung skor prediksi NCF dan mengecek apakah Active User pernah memberi rating pada anime ini."""
    if artifacts is None:
        artifacts = load_artifacts()
    model, mappings, anime_df, ratings_df = artifacts

    target_id = int(anime_id)
    item2idx = mappings["item2idx"]
    user2idx = mappings["user2idx"]

    pred_rating: Optional[float] = None
    actual_rating: Optional[float] = None

    if user_id is not None and int(user_id) in user2idx and target_id in item2idx:
        u_idx = user2idx[int(user_id)]
        i_idx = item2idx[target_id]
        pred_val = predict(
            model,
            np.array([u_idx], dtype=np.int64),
            np.array([i_idx], dtype=np.int64),
        )[0]
        pred_rating = round(float(pred_val), 3)

        user_row = ratings_df[
            (ratings_df["user_idx"] == u_idx) & (ratings_df["item_idx"] == i_idx)
        ]
        if not user_row.empty:
            actual_rating = float(user_row.iloc[0]["rating"])

    return {"pred_rating": pred_rating, "actual_rating": actual_rating}


def recommend_by_favorite_genre(
    user_id: int,
    exclude_anime_ids: Optional[List[int]] = None,
    n: int = 10,
    artifacts: Optional[Tuple[NeuMF, Dict, pd.DataFrame, pd.DataFrame]] = None,
) -> Tuple[str, pd.DataFrame]:
    """Menemukan genre favorit Active User lalu merekomendasikan Top-N anime belum ditonton di genre tersebut."""
    if artifacts is None:
        artifacts = load_artifacts()
    model, mappings, anime_df, ratings_df = artifacts

    user_id = int(user_id)
    user2idx = mappings["user2idx"]
    if user_id not in user2idx:
        raise ValueError(f"User ID {user_id} bukan merupakan user aktif pada dataset terlatih.")

    user_idx = user2idx[user_id]
    user_rows = ratings_df[ratings_df["user_idx"] == user_idx].copy()
    rated_item_indices = set(user_rows["item_idx"].astype(int).tolist())

    # Hitung genre terfavorit berdasarkan rating tinggi (>= 8, atau seluruh riwayat user)
    high_rated = user_rows[user_rows["rating"] >= 8.0]
    source_rows = high_rated if len(high_rated) >= 5 else user_rows
    merged = source_rows.merge(anime_df[["anime_id", "genre"]], on="anime_id", how="left")

    genre_scores: Dict[str, float] = {}
    for _, r in merged.iterrows():
        score_w = float(r["rating"])
        for g in _parse_genre_set(r["genre"]):
            genre_scores[g] = genre_scores.get(g, 0.0) + score_w

    ranked_genres = [
        g for g, _ in sorted(genre_scores.items(), key=lambda x: x[1], reverse=True)
    ]
    fav_genre = ranked_genres[0] if ranked_genres else "Action"

    exclude_set = {int(aid) for aid in (exclude_anime_ids or [])}
    unseen_df = anime_df[
        (~anime_df["item_idx"].isin(rated_item_indices))
        & (~anime_df["anime_id"].isin(exclude_set))
    ].copy()

    # Saring anime yang mengandung genre favorit (fallback ke 2 genre teratas jika kurang dari n)
    fav_mask = unseen_df["genre"].apply(lambda val: fav_genre in _parse_genre_set(val))
    candidates_df = unseen_df[fav_mask].copy()
    genre_label = fav_genre
    if len(candidates_df) < n and len(ranked_genres) >= 2:
        top2 = set(ranked_genres[:2])
        fav_mask_2 = unseen_df["genre"].apply(lambda val: bool(top2 & _parse_genre_set(val)))
        candidates_df = unseen_df[fav_mask_2].copy()
        genre_label = f"{ranked_genres[0]} & {ranked_genres[1]}"
    if candidates_df.empty:
        candidates_df = unseen_df.copy()

    item_arr = candidates_df["item_idx"].to_numpy(dtype=np.int64)
    user_arr = np.full(len(item_arr), user_idx, dtype=np.int64)
    candidates_df["pred_rating"] = np.round(predict(model, user_arr, item_arr), 3)

    top_df = candidates_df.sort_values(
        by=["pred_rating", "rating", "members"], ascending=[False, False, False]
    ).head(n)
    top_df = top_df.reset_index(drop=True)
    top_df.insert(0, "rank", range(1, len(top_df) + 1))

    cols = ["rank", "anime_id", "name", "genre", "type", "episodes", "rating", "members", "pred_rating"]
    return genre_label, top_df[cols]


def recommend_from_live_ratings(
    live_ratings: Dict[int, float],
    user_id: Optional[int] = None,
    mode: str = "custom_only",
    n: int = 10,
    artifacts: Optional[Tuple[NeuMF, Dict, pd.DataFrame, pd.DataFrame]] = None,
) -> pd.DataFrame:
    """Mengadaptasi vektor embedding user pada model NeuMF dari pola rating baru, lalu memprediksi Top-N NCF."""
    if not live_ratings:
        return pd.DataFrame(
            columns=["rank", "anime_id", "name", "genre", "type", "episodes", "rating", "members", "pred_rating"]
        )

    if artifacts is None:
        artifacts = load_artifacts()
    model, mappings, anime_df, ratings_df = artifacts

    item2idx = mappings["item2idx"]
    user2idx = mappings["user2idx"]

    valid_live = [
        (int(item2idx[int(aid)]), float(score))
        for aid, score in live_ratings.items()
        if int(aid) in item2idx
    ]
    if not valid_live:
        return pd.DataFrame(
            columns=["rank", "anime_id", "name", "genre", "type", "episodes", "rating", "members", "pred_rating"]
        )

    torch.manual_seed(42)
    model.eval()

    live_items_t = torch.tensor([x[0] for x in valid_live], dtype=torch.long)
    live_y_t = torch.tensor([x[1] for x in valid_live], dtype=torch.float32)

    use_active_history = (
        mode == "active_user" and user_id is not None and int(user_id) in user2idx
    )

    if use_active_history:
        u_idx = user2idx[int(user_id)]
        gmf_anchor = model.gmf_user_emb.weight[u_idx].detach().clone()
        mlp_anchor = model.mlp_user_emb.weight[u_idx].detach().clone()

        user_rows = ratings_df[ratings_df["user_idx"] == u_idx]
        hist_items_t = torch.tensor(user_rows["item_idx"].to_numpy(copy=True), dtype=torch.long)
        hist_y_t = torch.tensor(user_rows["rating"].to_numpy(copy=True), dtype=torch.float32)

        all_items_t = torch.cat([hist_items_t, live_items_t])
        all_y_t = torch.cat([hist_y_t, live_y_t])
        live_weight = max(15.0, (len(hist_items_t) * 0.65) / max(1, len(valid_live)))
        weights_t = torch.cat(
            [torch.ones_like(hist_y_t), torch.full_like(live_y_t, live_weight)]
        )
        reg_lambda = 0.08
        lr = 0.05
        steps = 40
        exclude_item_indices = set(all_items_t.tolist())
    else:
        # Mode murni pola rating baru: mulai dari rata-rata embedding user di model terlatih
        gmf_anchor = model.gmf_user_emb.weight.detach().mean(dim=0)
        mlp_anchor = model.mlp_user_emb.weight.detach().mean(dim=0)
        all_items_t = live_items_t
        all_y_t = live_y_t
        weights_t = torch.ones_like(live_y_t)
        reg_lambda = 0.16
        lr = 0.06
        steps = 45
        exclude_item_indices = set(live_items_t.tolist())

    gmf_u = gmf_anchor.clone().requires_grad_(True)
    mlp_u = mlp_anchor.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([gmf_u, mlp_u], lr=lr)

    with torch.no_grad():
        gmf_i_train = model.gmf_item_emb(all_items_t)
        mlp_i_train = model.mlp_item_emb(all_items_t)

    # Fine-tuning hanya vektor embedding user (item embedding & layer MLP tetap dibekukan)
    for _ in range(steps):
        optimizer.zero_grad()
        gmf_vec = gmf_u.unsqueeze(0) * gmf_i_train
        mlp_in = torch.cat([mlp_u.unsqueeze(0).expand_as(mlp_i_train), mlp_i_train], dim=-1)
        mlp_vec = model.mlp(mlp_in)
        logits = model.output_layer(torch.cat([gmf_vec, mlp_vec], dim=-1)).squeeze(-1)
        preds = 1.0 + 9.0 * torch.sigmoid(logits)

        mse_loss = (weights_t * (preds - all_y_t) ** 2).sum() / weights_t.sum()
        reg_loss = (gmf_u - gmf_anchor).pow(2).sum() + (mlp_u - mlp_anchor).pow(2).sum()
        loss = mse_loss + reg_lambda * reg_loss
        loss.backward()
        optimizer.step()

    # Prediksi seluruh anime kandidat yang belum dirating menggunakan embedding NeuMF hasil adaptasi
    cand_mask = ~anime_df["item_idx"].isin(exclude_item_indices)
    candidates_df = anime_df.loc[cand_mask].copy()
    if candidates_df.empty:
        return pd.DataFrame(
            columns=["rank", "anime_id", "name", "genre", "type", "episodes", "rating", "members", "pred_rating"]
        )

    cand_items_t = torch.tensor(candidates_df["item_idx"].to_numpy(copy=True), dtype=torch.long)
    with torch.no_grad():
        gmf_ci = model.gmf_item_emb(cand_items_t)
        mlp_ci = model.mlp_item_emb(cand_items_t)
        gmf_vec = gmf_u.unsqueeze(0) * gmf_ci
        mlp_vec = model.mlp(torch.cat([mlp_u.unsqueeze(0).expand_as(mlp_ci), mlp_ci], dim=-1))
        logits = model.output_layer(torch.cat([gmf_vec, mlp_vec], dim=-1)).squeeze(-1)
        pred_scores = (1.0 + 9.0 * torch.sigmoid(logits)).cpu().numpy()

    candidates_df["pred_rating"] = np.round(pred_scores, 3)
    candidates_df = candidates_df.sort_values(
        by=["pred_rating", "rating"], ascending=[False, False]
    ).head(n)
    candidates_df = candidates_df.reset_index(drop=True)
    candidates_df.insert(0, "rank", range(1, len(candidates_df) + 1))

    cols = ["rank", "anime_id", "name", "genre", "type", "episodes", "rating", "members", "pred_rating"]
    return candidates_df[cols]
