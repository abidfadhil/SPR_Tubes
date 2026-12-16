"""Evaluasi 5-Fold Cross Validation untuk model NeuMF pada dataset Anime."""

import pickle
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from src.config import (
    BATCH_SIZE,
    CV_RESULTS_PATH,
    CV_SUMMARY_PATH,
    DROPOUT,
    EMBEDDING_DIM,
    EPOCHS,
    LOSS_CURVE_PLOT_PATH,
    LR,
    MAPPINGS_PATH,
    METRICS_PLOT_PATH,
    MLP_HIDDEN_DIMS,
    N_SPLITS,
    RATINGS_FILTERED_PATH,
    RELEVANCE_THRESHOLD,
    SEED,
    TOP_K,
    WEIGHT_DECAY,
    configure_torch_threads,
    ensure_directories,
    set_seed,
)
from src.metrics import compute_mae, compute_rmse, evaluate_predictions
from src.model import NeuMF
from src.train_utils import predict, train_model


def plot_loss_curves(fold_losses: dict) -> None:
    """Membuat grafik kurva MSE loss per epoch untuk setiap fold."""
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for fold_num, losses in fold_losses.items():
        epochs = list(range(1, len(losses) + 1))
        ax.plot(epochs, losses, marker="o", linewidth=1.8, markersize=4, label=f"Fold {fold_num}")

    ax.set_title("Kurva Training Loss (MSE) per Epoch - 5-Fold CV", fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=10)
    ax.set_ylabel("Mean Squared Error (MSE)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(title="Lipatan (Fold)")
    plt.tight_layout()
    fig.savefig(LOSS_CURVE_PLOT_PATH, dpi=150)
    plt.close(fig)


def plot_metrics_per_fold(results_df: pd.DataFrame) -> None:
    """Membuat grafik batang perbandingan metrik pengujian per fold."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    folds = results_df["fold"].astype(str).tolist()
    x = np.arange(len(folds))
    width = 0.25

    # Subplot 1: Metrik Error (RMSE, MAE vs Baseline)
    ax1 = axes[0]
    ax1.bar(x - width * 1.5, results_df["rmse"], width, label="NCF RMSE", color="#2563EB")
    ax1.bar(x - width * 0.5, results_df["baseline_rmse"], width, label="Baseline RMSE", color="#93C5FD")
    ax1.bar(x + width * 0.5, results_df["mae"], width, label="NCF MAE", color="#059669")
    ax1.bar(x + width * 1.5, results_df["baseline_mae"], width, label="Baseline MAE", color="#A7F3D0")
    ax1.set_title("Perbandingan Error Prediksi (Lebih Kecil Lebih Baik)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Fold", fontsize=10)
    ax1.set_ylabel("Nilai Error", fontsize=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Fold {f}" for f in folds])
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8)

    # Subplot 2: Metrik Ranking Top-10
    ax2 = axes[1]
    p_col = f"precision@{TOP_K}"
    r_col = f"recall@{TOP_K}"
    n_col = f"ndcg@{TOP_K}"
    ax2.bar(x - width, results_df[p_col], width, label=f"Precision@{TOP_K}", color="#7C3AED")
    ax2.bar(x, results_df[r_col], width, label=f"Recall@{TOP_K}", color="#D97706")
    ax2.bar(x + width, results_df[n_col], width, label=f"NDCG@{TOP_K}", color="#DC2626")
    ax2.set_title(f"Metrik Ranking Top-{TOP_K} (Lebih Besar Lebih Baik)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Fold", fontsize=10)
    ax2.set_ylabel("Skor Metrik", fontsize=10)
    ax2.set_ylim(0, 1.05)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Fold {f}" for f in folds])
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(METRICS_PLOT_PATH, dpi=150)
    plt.close(fig)


def run_cross_validation() -> None:
    """Menjalankan 5-Fold Cross Validation dan menyimpan seluruh hasil pengujian."""
    ensure_directories()
    if not RATINGS_FILTERED_PATH.exists() or not MAPPINGS_PATH.exists():
        print("[ERROR] Data preprocessing belum ditemukan. Jalankan src/preprocess.py terlebih dahulu.")
        sys.exit(1)

    n_threads = configure_torch_threads()
    print(f"Menjalankan 5-Fold Cross Validation (PyTorch CPU threads: {n_threads})...")

    df = pd.read_csv(RATINGS_FILTERED_PATH)
    with open(MAPPINGS_PATH, "rb") as f:
        mappings = pickle.load(f)

    n_users = len(mappings["user2idx"])
    n_items = len(mappings["item2idx"])

    users = df["user_idx"].to_numpy(dtype=np.int64)
    items = df["item_idx"].to_numpy(dtype=np.int64)
    ratings = df["rating"].to_numpy(dtype=np.float32)

    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    fold_records = []
    fold_losses = {}

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(users), start=1):
        print(f"\n--- Fold {fold_idx}/{N_SPLITS} (Train: {len(train_idx):,}, Test: {len(test_idx):,}) ---", flush=True)
        set_seed(SEED + fold_idx)

        model = NeuMF(
            n_users=n_users,
            n_items=n_items,
            embedding_dim=EMBEDDING_DIM,
            mlp_hidden_dims=MLP_HIDDEN_DIMS,
            dropout=DROPOUT,
        )

        train_info = train_model(
            model=model,
            train_users=users[train_idx],
            train_items=items[train_idx],
            train_ratings=ratings[train_idx],
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            lr=LR,
            weight_decay=WEIGHT_DECAY,
            verbose=True,
        )
        fold_losses[fold_idx] = train_info["loss_history"]

        y_test = ratings[test_idx]
        u_test = users[test_idx]
        y_pred = predict(model, u_test, items[test_idx])

        metrics = evaluate_predictions(
            user_indices=u_test,
            y_true=y_test,
            y_pred=y_pred,
            k=TOP_K,
            rel_threshold=RELEVANCE_THRESHOLD,
        )

        # Baseline: rata-rata global data latih
        global_mean = float(np.mean(ratings[train_idx]))
        baseline_pred = np.full_like(y_test, global_mean)
        baseline_rmse = compute_rmse(y_test, baseline_pred)
        baseline_mae = compute_mae(y_test, baseline_pred)

        record = {
            "fold": fold_idx,
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
            f"precision@{TOP_K}": metrics[f"precision@{TOP_K}"],
            f"recall@{TOP_K}": metrics[f"recall@{TOP_K}"],
            f"ndcg@{TOP_K}": metrics[f"ndcg@{TOP_K}"],
            "baseline_rmse": baseline_rmse,
            "baseline_mae": baseline_mae,
            "final_train_loss": train_info["loss_history"][-1],
            "avg_epoch_sec": float(np.mean(train_info["epoch_times"])),
        }
        fold_records.append(record)
        print(
            f"Hasil Fold {fold_idx}: RMSE={record['rmse']:.4f} (Baseline={baseline_rmse:.4f}), "
            f"MAE={record['mae']:.4f} (Baseline={baseline_mae:.4f}), "
            f"P@{TOP_K}={record[f'precision@{TOP_K}']:.4f}, "
            f"R@{TOP_K}={record[f'recall@{TOP_K}']:.4f}, "
            f"NDCG@{TOP_K}={record[f'ndcg@{TOP_K}']:.4f}",
            flush=True,
        )

    results_df = pd.DataFrame(fold_records)
    results_df.to_csv(CV_RESULTS_PATH, index=False)

    metric_cols = [
        "rmse",
        "mae",
        f"precision@{TOP_K}",
        f"recall@{TOP_K}",
        f"ndcg@{TOP_K}",
        "baseline_rmse",
        "baseline_mae",
    ]
    summary_rows = []
    for col in metric_cols:
        summary_rows.append(
            {
                "metric": col,
                "mean": float(results_df[col].mean()),
                "std": float(results_df[col].std(ddof=1)),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(CV_SUMMARY_PATH, index=False)

    plot_loss_curves(fold_losses)
    plot_metrics_per_fold(results_df)

    print("\n=== Ringkasan 5-Fold Cross Validation ===")
    print(summary_df.to_string(index=False))
    print(f"\nHasil per fold tersimpan di: {CV_RESULTS_PATH}")
    print(f"Ringkasan tersimpan di     : {CV_SUMMARY_PATH}")
    print(f"Grafik loss tersimpan di   : {LOSS_CURVE_PLOT_PATH}")
    print(f"Grafik metrik tersimpan di : {METRICS_PLOT_PATH}")


if __name__ == "__main__":
    run_cross_validation()
