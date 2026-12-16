"""Melatih model NeuMF final pada seluruh data terfilter untuk aplikasi UI."""

import pickle
import sys

import numpy as np
import pandas as pd
import torch

from src.config import (
    BATCH_SIZE,
    DROPOUT,
    EMBEDDING_DIM,
    EPOCHS,
    FINAL_MODEL_PATH,
    LR,
    MAPPINGS_PATH,
    MLP_HIDDEN_DIMS,
    RATINGS_FILTERED_PATH,
    SEED,
    WEIGHT_DECAY,
    configure_torch_threads,
    ensure_directories,
    set_seed,
)
from src.model import NeuMF
from src.train_utils import train_model


def train_final_model() -> None:
    """Melatih model NeuMF pada seluruh data terfilter dan menyimpan bobot ke disk."""
    ensure_directories()
    if not RATINGS_FILTERED_PATH.exists() or not MAPPINGS_PATH.exists():
        print("[ERROR] Data preprocessing belum ditemukan. Jalankan src/preprocess.py terlebih dahulu.")
        sys.exit(1)

    set_seed(SEED)
    n_threads = configure_torch_threads()
    print(f"Melatih model NeuMF final pada seluruh data (CPU threads: {n_threads})...")

    df = pd.read_csv(RATINGS_FILTERED_PATH)
    with open(MAPPINGS_PATH, "rb") as f:
        mappings = pickle.load(f)

    n_users = len(mappings["user2idx"])
    n_items = len(mappings["item2idx"])

    users = df["user_idx"].to_numpy(dtype=np.int64)
    items = df["item_idx"].to_numpy(dtype=np.int64)
    ratings = df["rating"].to_numpy(dtype=np.float32)

    model = NeuMF(
        n_users=n_users,
        n_items=n_items,
        embedding_dim=EMBEDDING_DIM,
        mlp_hidden_dims=MLP_HIDDEN_DIMS,
        dropout=DROPOUT,
    )

    train_info = train_model(
        model=model,
        train_users=users,
        train_items=items,
        train_ratings=ratings,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        verbose=True,
    )

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": {
            "n_users": n_users,
            "n_items": n_items,
            "embedding_dim": EMBEDDING_DIM,
            "mlp_hidden_dims": list(MLP_HIDDEN_DIMS),
            "dropout": DROPOUT,
        },
        "loss_history": train_info["loss_history"],
    }
    torch.save(checkpoint, FINAL_MODEL_PATH)
    print(f"\nModel final berhasil disimpan ke: {FINAL_MODEL_PATH}")


if __name__ == "__main__":
    train_final_model()
