"""Antarmuka pengguna Streamlit untuk Sistem Rekomendasi Anime (NCF / NeuMF)."""

import pandas as pd
import streamlit as st

from src.config import (
    CV_SUMMARY_PATH,
    DATA_STATS_PATH,
    DROPOUT,
    EMBEDDING_DIM,
    EPOCHS,
    MLP_HIDDEN_DIMS,
)
from src.recommend import active_users, get_history, get_user_stats, load_artifacts, recommend


@st.cache_resource
def get_cached_artifacts():
    """Memuat model NeuMF, pemetaan indeks, dan dataset secara ter-cache."""
    return load_artifacts()


@st.cache_data
def get_cached_summary():
    """Memuat ringkasan hasil 5-Fold Cross Validation."""
    if CV_SUMMARY_PATH.exists():
        return pd.read_csv(CV_SUMMARY_PATH)
    return None


@st.cache_data
def get_cached_stats():
    """Memuat statistik dataset hasil preprocessing."""
    if DATA_STATS_PATH.exists():
        import json

        with open(DATA_STATS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def main() -> None:
    """Fungsi utama aplikasi Streamlit."""
    st.set_page_config(
        page_title="Sistem Rekomendasi Anime - NCF",
        page_icon="🎬",
        layout="wide",
    )

    st.title("Sistem Rekomendasi Anime – Neural Collaborative Filtering")
    st.markdown(
        "Aplikasi rekomendasi anime berbasis metode **Model-Based Collaborative Filtering** "
        "menggunakan arsitektur **Neural Matrix Factorization (NeuMF = GMF + MLP)**."
    )

    artifacts = get_cached_artifacts()
    _, _, anime_df, ratings_df = artifacts
    valid_users = active_users(ratings_df)
    sample_users = valid_users[:8]

    # Sidebar: informasi model & hasil evaluasi CV
    with st.sidebar:
        st.header("Informasi Model")
        st.markdown(
            f"- **Arsitektur**: NeuMF (GMF + MLP)\n"
            f"- **Embedding Dim**: {EMBEDDING_DIM}\n"
            f"- **MLP Layers**: {MLP_HIDDEN_DIMS}\n"
            f"- **Dropout**: {DROPOUT}\n"
            f"- **Epoch Latih**: {EPOCHS}"
        )

        stats = get_cached_stats()
        if stats:
            st.divider()
            st.subheader("Statistik Data Terfilter")
            st.markdown(
                f"- **User Aktif**: {stats['filtered_users']:,}\n"
                f"- **Jumlah Anime**: {stats['filtered_items']:,}\n"
                f"- **Total Rating**: {stats['filtered_ratings']:,}\n"
                f"- **Sparsity**: {stats['sparsity'] * 100:.2f}%"
            )

        summary_df = get_cached_summary()
        if summary_df is not None:
            st.divider()
            st.subheader("Hasil 5-Fold Cross Validation")
            display_summary = summary_df.copy()
            display_summary["mean"] = display_summary["mean"].map(lambda v: f"{v:.4f}")
            display_summary["std"] = display_summary["std"].map(lambda v: f"{v:.4f}")
            display_summary.columns = ["Metrik", "Rata-rata", "Std Dev"]
            st.dataframe(display_summary, width="stretch", hide_index=True)

    # Panel input Active User
    col_input, col_slider = st.columns([2, 1])
    with col_input:
        user_id = st.number_input(
            "Masukkan User ID (Active User)",
            min_value=1,
            step=1,
            value=int(sample_users[0]) if sample_users else 1,
            help="Masukkan ID pengguna aktif yang terdapat pada data latih (>= 50 rating).",
        )
        st.caption(
            f"Contoh User ID aktif yang tersedia ({len(valid_users):,} user): "
            + ", ".join(str(u) for u in sample_users)
        )

    with col_slider:
        top_n = st.slider(
            "Jumlah Rekomendasi (Top-N)",
            min_value=5,
            max_value=20,
            value=10,
            step=1,
        )

    if st.button("Tampilkan Rekomendasi", type="primary"):
        user_id_int = int(user_id)
        if user_id_int not in set(valid_users):
            st.error(
                f"User ID {user_id_int} tidak ditemukan sebagai user aktif dalam data latih. "
                f"Silakan pilih salah satu User ID aktif, misalnya: {', '.join(str(u) for u in sample_users[:5])}."
            )
            return

        user_stats = get_user_stats(user_id_int, ratings_df=ratings_df)

        st.subheader(f"Profil Active User #{user_id_int}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Jumlah Anime Dirating", f"{user_stats['n_rated']:,}")
        m2.metric("Rata-rata Rating User", f"{user_stats['mean_rating']:.2f}")
        m3.metric(
            "Rentang Rating User",
            f"{user_stats['min_rating']:.0f} – {user_stats['max_rating']:.0f}",
        )

        # Tabel riwayat rating tertinggi user
        st.subheader("Riwayat Anime Favorit User (Top 10 Rating Tertinggi)")
        history_df = get_history(
            user_id_int, n=10, ratings_df=ratings_df, anime_df=anime_df
        )
        history_display = history_df[
            ["name", "genre", "type", "episodes", "user_rating", "global_rating", "members"]
        ].rename(
            columns={
                "name": "Judul",
                "genre": "Genre",
                "type": "Tipe",
                "episodes": "Episode",
                "user_rating": "Rating User",
                "global_rating": "Rating Rata-rata",
                "members": "Members",
            }
        )
        st.dataframe(history_display, width="stretch", hide_index=True)

        # Tabel rekomendasi item dari model NeuMF
        st.subheader(f"Top-{top_n} Rekomendasi Anime untuk User #{user_id_int}")
        rec_df = recommend(user_id_int, n=top_n, artifacts=artifacts)
        rec_display = rec_df[
            ["rank", "name", "genre", "type", "episodes", "rating", "members", "pred_rating"]
        ].rename(
            columns={
                "rank": "Peringkat",
                "name": "Judul",
                "genre": "Genre",
                "type": "Tipe",
                "episodes": "Episode",
                "rating": "Rating Rata-rata",
                "members": "Members",
                "pred_rating": "Prediksi Rating",
            }
        )
        st.dataframe(rec_display, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
