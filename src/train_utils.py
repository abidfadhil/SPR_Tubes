"""Utilitas Dataset PyTorch, pelatihan model NeuMF, dan inferensi batch."""

import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from src.config import BATCH_SIZE, EPOCHS, LR, WEIGHT_DECAY


class RatingDataset(Dataset):
    """Dataset interaksi user-item beserta rating eksplisit."""

    def __init__(
        self,
        users: np.ndarray,
        items: np.ndarray,
        ratings: np.ndarray,
    ) -> None:
        self.users = torch.as_tensor(users, dtype=torch.long)
        self.items = torch.as_tensor(items, dtype=torch.long)
        self.ratings = torch.as_tensor(ratings, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.ratings)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.users[idx], self.items[idx], self.ratings[idx]


def train_model(
    model: nn.Module,
    train_users: np.ndarray,
    train_items: np.ndarray,
    train_ratings: np.ndarray,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    device: torch.device = None,
    verbose: bool = True,
) -> Dict[str, List[float]]:
    """Melatih model NeuMF dengan MSELoss dan Adam optimizer."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    dataset = RatingDataset(train_users, train_items, train_ratings)
    users_t = dataset.users.to(device)
    items_t = dataset.items.to(device)
    ratings_t = dataset.ratings.to(device)
    n_samples = len(dataset)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    loss_history: List[float] = []
    epoch_times: List[float] = []

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()

        # Pengacakan indeks batch langsung pada tensor untuk efisiensi CPU
        perm = torch.randperm(n_samples, device=device)
        total_loss = 0.0

        for start in range(0, n_samples, batch_size):
            batch_idx = perm[start : start + batch_size]
            b_users = users_t[batch_idx]
            b_items = items_t[batch_idx]
            b_ratings = ratings_t[batch_idx]

            optimizer.zero_grad(set_to_none=True)
            preds = model(b_users, b_items)
            loss = criterion(preds, b_ratings)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item()) * len(batch_idx)

        avg_loss = total_loss / n_samples
        elapsed = time.perf_counter() - t0
        loss_history.append(avg_loss)
        epoch_times.append(elapsed)

        if verbose:
            print(
                f"  Epoch {epoch:02d}/{epochs:02d} | MSE Loss: {avg_loss:.4f} | Waktu: {elapsed:.2f}s",
                flush=True,
            )

    return {"loss_history": loss_history, "epoch_times": epoch_times}


@torch.no_grad()
def predict(
    model: nn.Module,
    users: np.ndarray,
    items: np.ndarray,
    batch_size: int = 8192,
    device: torch.device = None,
) -> np.ndarray:
    """Menghasilkan prediksi rating secara batch dalam mode evaluasi."""
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    users_t = torch.tensor(np.array(users, copy=True), dtype=torch.long)
    items_t = torch.tensor(np.array(items, copy=True), dtype=torch.long)
    preds_list = []

    for start in range(0, len(users_t), batch_size):
        b_u = users_t[start : start + batch_size].to(device)
        b_i = items_t[start : start + batch_size].to(device)
        preds = model(b_u, b_i)
        preds_list.append(preds.cpu().numpy())

    return np.concatenate(preds_list, axis=0)
