"""Metrik evaluasi prediksi rating dan top-K ranking per user."""

from collections import defaultdict
from typing import Dict
import math
import numpy as np

from src.config import RELEVANCE_THRESHOLD, TOP_K


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Menghitung Root Mean Squared Error."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Menghitung Mean Absolute Error."""
    return float(np.mean(np.abs(y_true - y_pred)))


def compute_ranking_metrics(
    user_indices: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    k: int = TOP_K,
    rel_threshold: float = RELEVANCE_THRESHOLD,
) -> Dict[str, float]:
    """Menghitung Precision@K, Recall@K, dan NDCG@K rata-rata antar user pada data uji."""
    user_items = defaultdict(list)
    for u, yt, yp in zip(user_indices, y_true, y_pred):
        user_items[int(u)].append((float(yp), float(yt)))

    precisions = []
    recalls = []
    ndcgs = []

    for items in user_items.values():
        # Urutkan item uji milik user berdasarkan skor prediksi tertinggi
        items.sort(key=lambda x: x[0], reverse=True)
        top_items = items[:k]
        relevances_top = [1.0 if yt >= rel_threshold else 0.0 for _, yt in top_items]

        hits = sum(relevances_top)
        denom_prec = min(k, len(items))
        if denom_prec > 0:
            precisions.append(hits / denom_prec)

        total_rel = sum(1 for _, yt in items if yt >= rel_threshold)
        if total_rel > 0:
            recalls.append(hits / total_rel)

            dcg = sum(
                rel / math.log2(rank + 2)
                for rank, rel in enumerate(relevances_top)
                if rel > 0
            )
            ideal_hits = min(k, total_rel)
            idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
            ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    return {
        f"precision@{k}": float(np.mean(precisions)) if precisions else 0.0,
        f"recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"ndcg@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
    }


def evaluate_predictions(
    user_indices: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    k: int = TOP_K,
    rel_threshold: float = RELEVANCE_THRESHOLD,
) -> Dict[str, float]:
    """Menggabungkan seluruh metrik regresi dan ranking dalam satu kamus."""
    results = {
        "rmse": compute_rmse(y_true, y_pred),
        "mae": compute_mae(y_true, y_pred),
    }
    results.update(
        compute_ranking_metrics(
            user_indices=user_indices,
            y_true=y_true,
            y_pred=y_pred,
            k=k,
            rel_threshold=rel_threshold,
        )
    )
    return results
