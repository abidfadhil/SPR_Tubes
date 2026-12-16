"""Definisi arsitektur Neural Matrix Factorization (NeuMF = GMF + MLP)."""

from typing import List
import torch
import torch.nn as nn

from src.config import DROPOUT, EMBEDDING_DIM, MLP_HIDDEN_DIMS


class NeuMF(nn.Module):
    """Model Neural Collaborative Filtering (NeuMF) untuk prediksi rating eksplisit 1-10."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        embedding_dim: int = EMBEDDING_DIM,
        mlp_hidden_dims: List[int] = None,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        if mlp_hidden_dims is None:
            mlp_hidden_dims = list(MLP_HIDDEN_DIMS)

        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.mlp_hidden_dims = list(mlp_hidden_dims)
        self.dropout_rate = dropout

        # Jalur Generalized Matrix Factorization (GMF)
        self.gmf_user_emb = nn.Embedding(n_users, embedding_dim)
        self.gmf_item_emb = nn.Embedding(n_items, embedding_dim)

        # Jalur Multi-Layer Perceptron (MLP)
        self.mlp_user_emb = nn.Embedding(n_users, embedding_dim)
        self.mlp_item_emb = nn.Embedding(n_items, embedding_dim)

        mlp_layers = []
        in_dim = embedding_dim * 2
        for idx, hidden_dim in enumerate(self.mlp_hidden_dims):
            mlp_layers.append(nn.Linear(in_dim, hidden_dim))
            mlp_layers.append(nn.ReLU())
            # Dropout diterapkan setelah dua layer tersembunyi pertama
            if idx < len(self.mlp_hidden_dims) - 1 and dropout > 0:
                mlp_layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        self.mlp = nn.Sequential(*mlp_layers)

        # Layer fusi NeuMF: menggabungkan output GMF (embedding_dim) dan MLP (mlp_hidden_dims[-1])
        fusion_dim = embedding_dim + self.mlp_hidden_dims[-1]
        self.output_layer = nn.Linear(fusion_dim, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        """Inisialisasi bobot embedding dengan distribusi normal std=0.01."""
        for emb in [
            self.gmf_user_emb,
            self.gmf_item_emb,
            self.mlp_user_emb,
            self.mlp_item_emb,
        ]:
            nn.init.normal_(emb.weight, mean=0.0, std=0.01)

        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

        nn.init.xavier_uniform_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    def forward(self, user_idx: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        """Menghitung prediksi rating pada rentang [1, 10]."""
        # Cabang GMF (perkalian elemen-per-elemen)
        gmf_u = self.gmf_user_emb(user_idx)
        gmf_i = self.gmf_item_emb(item_idx)
        gmf_vector = gmf_u * gmf_i

        # Cabang MLP (konkatenasi lalu transformasi non-linear)
        mlp_u = self.mlp_user_emb(user_idx)
        mlp_i = self.mlp_item_emb(item_idx)
        mlp_vector = self.mlp(torch.cat([mlp_u, mlp_i], dim=-1))

        # Gabungkan GMF + MLP -> proyeksi ke skala rating [1, 10]
        neu_vector = torch.cat([gmf_vector, mlp_vector], dim=-1)
        logits = self.output_layer(neu_vector).squeeze(-1)
        return 1.0 + 9.0 * torch.sigmoid(logits)
