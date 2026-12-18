"""Antarmuka web Streamlit bergaya Netflix untuk Sistem Rekomendasi Anime (NCF / NeuMF)."""

import html
import json
import random
from typing import Dict, List, Optional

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
from src.posters import fallback_poster_data_uri, fetch_posters
from src.recommend import (
    active_users,
    get_history,
    get_user_stats,
    load_artifacts,
    recommend,
    recommend_similar_by_genre,
)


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
        with open(DATA_STATS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


@st.cache_data(ttl=3600, show_spinner=False)
def get_cached_posters(anime_ids: tuple) -> Dict[int, Dict[str, Optional[str]]]:
    """Mengambil poster anime dengan cache memori + cache file lokal."""
    return fetch_posters(anime_ids)


def _format_genres(genre_str: object, max_tags: int = 3) -> List[str]:
    if pd.isna(genre_str) or not str(genre_str).strip():
        return ["Anime"]
    parts = [g.strip() for g in str(genre_str).split(",") if g.strip()]
    return parts[:max_tags] if parts else ["Anime"]


def _format_episodes(ep_val: object) -> str:
    if pd.isna(ep_val) or str(ep_val).strip() in ("", "Unknown"):
        return "? eps"
    return f"{str(ep_val).strip()} eps"


def _format_rating(val: object) -> str:
    if pd.isna(val):
        return "-"
    try:
        return f"{float(val):.2f}"
    except Exception:
        return str(val)


def _format_members(val: object) -> str:
    if pd.isna(val):
        return "-"
    try:
        return f"{int(float(val)):,}"
    except Exception:
        return str(val)


def _render_html(markup: str) -> None:
    """Merender HTML murni lewat st.markdown tanpa indentasi/baris kosong agar tidak dibaca sebagai code block."""
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def _inject_netflix_css() -> None:
    """Menyuntikkan CSS kustom bertema streaming Netflix modern."""
    _render_html(
        """
        <style>
        /* Latar belakang utama dan tata letak */
        .stApp {
            background-color: #141414;
            color: #FFFFFF;
        }
        [data-testid="stHeader"] {
            background-color: rgba(20, 20, 20, 0.92);
        }
        .block-container,
        [data-testid="stMainBlockContainer"] {
            padding-top: 4.5rem !important;
            padding-bottom: 3rem;
            max-width: 1320px;
        }
        [data-testid="stSidebar"] {
            background-color: #0F0F0F;
            border-right: 1px solid #262626;
        }

        /* Header Brand ala Netflix */
        .nf-topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
            padding: 0.5rem 0 1.1rem 0;
            margin-top: 0.25rem;
            border-bottom: 1px solid #262626;
            margin-bottom: 1.25rem;
        }
        .nf-brand-group {
            display: flex;
            align-items: center;
            gap: 14px;
            flex-wrap: wrap;
        }
        .nf-logo {
            font-size: 2rem;
            font-weight: 900;
            letter-spacing: 2px;
            color: #E50914;
            line-height: 1.15;
            text-transform: uppercase;
        }
        .nf-pill {
            background: rgba(229, 9, 20, 0.16);
            color: #FF6B6B;
            border: 1px solid rgba(229, 9, 20, 0.45);
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.6px;
        }
        .nf-subtitle {
            color: #B3B3B3;
            font-size: 0.92rem;
            margin-top: 4px;
        }

        /* Panel Active User */
        .nf-control-header {
            background: linear-gradient(180deg, #1E1E1E 0%, #181818 100%);
            border: 1px solid #2E2E2E;
            border-top: 3px solid #E50914;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.9rem;
        }
        .nf-control-title {
            font-size: 1.08rem;
            font-weight: 800;
            color: #FFFFFF;
            margin-bottom: 4px;
        }
        .nf-control-desc {
            font-size: 0.87rem;
            color: #B3B3B3;
            line-height: 1.45;
        }
        .nf-count-callout {
            background: rgba(229, 9, 20, 0.12);
            border: 1px solid rgba(229, 9, 20, 0.4);
            border-radius: 10px;
            padding: 0.65rem 0.9rem;
            margin-top: 0.35rem;
        }
        .nf-count-main {
            font-size: 0.95rem;
            font-weight: 800;
            color: #FFFFFF;
        }
        .nf-count-sub {
            font-size: 0.8rem;
            color: #D4D4D4;
            margin-top: 2px;
        }

        /* Strip profil Active User */
        .nf-user-strip {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 12px;
            margin: 1rem 0 1.4rem 0;
        }
        .nf-stat-box {
            background: #1C1C1C;
            border: 1px solid #2B2B2B;
            border-radius: 10px;
            padding: 0.85rem 1rem;
        }
        .nf-stat-label {
            font-size: 0.74rem;
            color: #9CA3AF;
            text-transform: uppercase;
            letter-spacing: 0.8px;
            font-weight: 700;
        }
        .nf-stat-value {
            font-size: 1.35rem;
            font-weight: 800;
            color: #FFFFFF;
            margin-top: 4px;
        }
        .nf-stat-accent {
            color: #46D369;
            font-size: 0.78rem;
            font-weight: 700;
            margin-left: 6px;
        }

        /* Hero Spotlight #1 ala Netflix */
        .nf-hero {
            position: relative;
            border-radius: 14px;
            overflow: hidden;
            border: 1px solid #2F2F2F;
            margin-bottom: 2rem;
            background-size: cover;
            background-position: center;
            box-shadow: 0 14px 36px rgba(0, 0, 0, 0.55);
        }
        .nf-hero-overlay {
            background: linear-gradient(95deg, rgba(16,16,16,0.97) 0%, rgba(16,16,16,0.90) 56%, rgba(16,16,16,0.62) 100%);
            padding: 1.6rem 1.8rem;
            display: flex;
            gap: 1.6rem;
            align-items: center;
        }
        .nf-hero-poster {
            width: 168px;
            min-width: 168px;
            aspect-ratio: 2 / 3;
            object-fit: cover;
            border-radius: 10px;
            border: 2px solid rgba(255, 255, 255, 0.16);
            box-shadow: 0 10px 26px rgba(0, 0, 0, 0.75);
        }
        .nf-hero-content {
            flex: 1;
            min-width: 0;
        }
        .nf-hero-kicker {
            display: inline-block;
            background: #E50914;
            color: #FFFFFF;
            font-size: 0.74rem;
            font-weight: 800;
            letter-spacing: 1px;
            padding: 4px 10px;
            border-radius: 4px;
            margin-bottom: 10px;
            text-transform: uppercase;
        }
        .nf-hero-title {
            font-size: 1.95rem;
            font-weight: 900;
            color: #FFFFFF;
            line-height: 1.15;
            margin: 0 0 10px 0;
        }
        .nf-hero-meta {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 10px;
            margin-bottom: 12px;
            font-size: 0.92rem;
            color: #E5E5E5;
        }
        .nf-match-score {
            color: #46D369;
            font-weight: 800;
            background: rgba(70, 211, 105, 0.14);
            border: 1px solid rgba(70, 211, 105, 0.4);
            padding: 3px 10px;
            border-radius: 6px;
        }
        .nf-meta-chip {
            background: rgba(255, 255, 255, 0.08);
            padding: 3px 9px;
            border-radius: 6px;
            font-size: 0.84rem;
        }
        .nf-genre-row {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin-bottom: 12px;
        }
        .nf-genre-tag {
            background: #262626;
            border: 1px solid #3A3A3A;
            color: #D4D4D4;
            font-size: 0.75rem;
            padding: 2px 9px;
            border-radius: 999px;
        }
        .nf-hero-note {
            font-size: 0.88rem;
            color: #BDBDBD;
            line-height: 1.5;
            max-width: 720px;
        }

        /* Header Seksi Rak Poster */
        .nf-section-head {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
            margin: 1.4rem 0 0.9rem 0;
            padding-left: 12px;
            border-left: 4px solid #E50914;
        }
        .nf-section-head.gold {
            border-left-color: #F59E0B;
        }
        .nf-section-title {
            font-size: 1.32rem;
            font-weight: 800;
            color: #FFFFFF;
            margin: 0;
        }
        .nf-section-sub {
            font-size: 0.85rem;
            color: #A3A3A3;
        }

        /* Grid Top 1-10 ala Netflix */
        .nf-grid {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 18px 16px;
            margin-bottom: 1.1rem;
        }
        .nf-card {
            background: #1B1B1B;
            border: 1px solid #2A2A2A;
            border-radius: 10px;
            overflow: hidden;
            transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
            display: flex;
            flex-direction: column;
        }
        .nf-card:hover {
            transform: translateY(-5px) scale(1.015);
            border-color: #E50914;
            box-shadow: 0 12px 28px rgba(0, 0, 0, 0.7);
        }
        .nf-poster-wrap {
            position: relative;
            width: 100%;
            aspect-ratio: 2 / 3;
            background: #0F0F0F;
            overflow: hidden;
        }
        .nf-poster-img {
            width: 100%;
            height: 100%;
            object-fit: cover;
            display: block;
        }
        .nf-poster-grad {
            position: absolute;
            inset: 0;
            background: linear-gradient(180deg, rgba(0,0,0,0.48) 0%, rgba(0,0,0,0.0) 35%, rgba(0,0,0,0.88) 100%);
            pointer-events: none;
        }
        .nf-rank-pill {
            position: absolute;
            top: 8px;
            left: 8px;
            background: #E50914;
            color: #FFFFFF;
            font-size: 0.76rem;
            font-weight: 900;
            padding: 3px 8px;
            border-radius: 5px;
            letter-spacing: 0.4px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.6);
        }
        .nf-rank-giant {
            position: absolute;
            bottom: 2px;
            left: 10px;
            font-size: 3.6rem;
            font-weight: 900;
            line-height: 0.95;
            color: rgba(20, 20, 20, 0.88);
            -webkit-text-stroke: 2.2px #FFFFFF;
            text-shadow: 0 4px 14px rgba(0, 0, 0, 0.95);
            pointer-events: none;
            user-select: none;
        }
        .nf-score-badge {
            position: absolute;
            top: 8px;
            right: 8px;
            background: rgba(15, 15, 15, 0.88);
            border: 1px solid rgba(70, 211, 105, 0.65);
            color: #46D369;
            font-size: 0.78rem;
            font-weight: 800;
            padding: 3px 8px;
            border-radius: 6px;
            backdrop-filter: blur(4px);
        }
        .nf-score-badge.gold {
            border-color: rgba(245, 158, 11, 0.75);
            color: #FBBF24;
        }
        .nf-card-body {
            padding: 10px 11px 12px 11px;
            display: flex;
            flex-direction: column;
            gap: 5px;
            flex: 1;
        }
        .nf-card-title {
            font-size: 0.9rem;
            font-weight: 700;
            color: #FFFFFF;
            line-height: 1.3;
            display: -webkit-box;
            -webkit-line-clamp: 2;
            -webkit-box-orient: vertical;
            overflow: hidden;
            min-height: 2.34em;
        }
        .nf-card-meta {
            font-size: 0.75rem;
            color: #A3A3A3;
        }
        .nf-card-genres {
            display: flex;
            flex-wrap: wrap;
            gap: 4px;
            margin-top: auto;
            padding-top: 2px;
        }
        .nf-mini-tag {
            background: #262626;
            color: #CCCCCC;
            font-size: 0.68rem;
            padding: 2px 6px;
            border-radius: 4px;
        }
        .nf-mini-tag.match {
            background: rgba(229, 9, 20, 0.24);
            border: 1px solid rgba(229, 9, 20, 0.55);
            color: #FFC1C1;
            font-weight: 700;
        }
        .nf-match-pill {
            position: absolute;
            top: 8px;
            left: 8px;
            background: linear-gradient(135deg, #7C3AED 0%, #E50914 100%);
            color: #FFFFFF;
            font-size: 0.72rem;
            font-weight: 900;
            padding: 3px 8px;
            border-radius: 5px;
            letter-spacing: 0.3px;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.65);
        }
        .nf-rate-box {
            background: linear-gradient(180deg, #1F1B18 0%, #171717 100%);
            border: 1px solid #302A24;
            border-top: 3px solid #F59E0B;
            border-radius: 12px;
            padding: 1rem 1.25rem;
            margin: 1.8rem 0 1rem 0;
        }
        .nf-rate-title {
            font-size: 1.15rem;
            font-weight: 800;
            color: #FFFFFF;
            margin-bottom: 4px;
        }
        .nf-rate-desc {
            font-size: 0.87rem;
            color: #BDBDBD;
            line-height: 1.45;
        }
        .nf-rate-preview {
            display: flex;
            gap: 14px;
            align-items: center;
            background: #1B1B1B;
            border: 1px solid #2C2C2C;
            border-radius: 10px;
            padding: 10px 12px;
            margin-top: 8px;
        }
        .nf-rate-poster {
            width: 78px;
            min-width: 78px;
            aspect-ratio: 2 / 3;
            object-fit: cover;
            border-radius: 7px;
            border: 1px solid rgba(255, 255, 255, 0.14);
        }
        .nf-rate-info-title {
            font-size: 1rem;
            font-weight: 800;
            color: #FFFFFF;
            line-height: 1.25;
            margin-bottom: 4px;
        }
        .nf-rate-info-meta {
            font-size: 0.8rem;
            color: #A3A3A3;
            margin-bottom: 6px;
        }
        .nf-star-status {
            background: rgba(245, 158, 11, 0.14);
            border: 1px solid rgba(245, 158, 11, 0.5);
            border-radius: 10px;
            padding: 0.7rem 0.95rem;
            margin-top: 0.45rem;
        }
        .nf-star-status.low {
            background: rgba(148, 163, 184, 0.14);
            border-color: rgba(148, 163, 184, 0.45);
        }
        .nf-star-label {
            font-size: 0.96rem;
            font-weight: 800;
            color: #FBBF24;
        }
        .nf-star-status.low .nf-star-label {
            color: #E2E8F0;
        }
        .nf-star-sub {
            font-size: 0.81rem;
            color: #D4D4D4;
            margin-top: 2px;
        }
        .nf-session-chips {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin-top: 8px;
        }
        .nf-session-chip {
            background: #232323;
            border: 1px solid #3A3A3A;
            color: #E5E5E5;
            font-size: 0.76rem;
            padding: 3px 9px;
            border-radius: 999px;
        }
        .nf-prompt-empty {
            background: #1A1A1A;
            border: 1px dashed #3A3A3A;
            border-radius: 10px;
            padding: 1rem 1.2rem;
            color: #B3B3B3;
            font-size: 0.88rem;
            margin-top: 0.75rem;
        }
        .nf-section-head.purple {
            border-left-color: #A855F7;
        }

        /* Responsif untuk layar lebih kecil */
        @media (max-width: 1100px) {
            .nf-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
            .nf-user-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        @media (max-width: 700px) {
            .nf-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
            .nf-hero-overlay { flex-direction: column; align-items: flex-start; }
            .nf-hero-poster { width: 135px; min-width: 135px; }
            .nf-hero-title { font-size: 1.4rem; }
        }
        </style>
        """
    )


def _render_hero_card(
    top_row: pd.Series,
    poster_info: Dict[str, Optional[str]],
    user_id: int,
    top_n: int,
) -> None:
    """Merender banner Hero Spotlight untuk rekomendasi peringkat #1 tertinggi."""
    title = html.escape(str(top_row["name"]))
    poster_url = poster_info.get("poster") or fallback_poster_data_uri(
        str(top_row["name"]), poster_info.get("color") or "#E50914"
    )
    banner_url = poster_info.get("banner") or poster_url
    pred_score = _format_rating(top_row["pred_rating"])
    mal_score = _format_rating(top_row["rating"])
    anime_type = html.escape(str(top_row["type"]) if pd.notna(top_row["type"]) else "Anime")
    episodes = html.escape(_format_episodes(top_row["episodes"]))
    members = html.escape(_format_members(top_row["members"]))
    genres_html = "".join(
        f'<span class="nf-genre-tag">{html.escape(g)}</span>'
        for g in _format_genres(top_row["genre"], max_tags=5)
    )

    hero_html = f"""
    <div class="nf-hero" style="background-image: url('{html.escape(banner_url, quote=True)}');">
      <div class="nf-hero-overlay">
        <img class="nf-hero-poster" src="{html.escape(poster_url, quote=True)}" alt="{title}" />
        <div class="nf-hero-content">
          <div class="nf-hero-kicker">TOP #1 • Prediksi Rating Tertinggi</div>
          <div class="nf-hero-title">{title}</div>
          <div class="nf-hero-meta">
            <span class="nf-match-score">★ {pred_score} / 10 Prediksi NCF</span>
            <span class="nf-meta-chip">MAL ★ {mal_score}</span>
            <span class="nf-meta-chip">{anime_type} • {episodes}</span>
            <span class="nf-meta-chip">👥 {members} Members</span>
          </div>
          <div class="nf-genre-row">{genres_html}</div>
          <div class="nf-hero-note">
            Rekomendasi peringkat <b>#1 tertinggi</b> dari <b>Top {top_n}</b> anime yang belum pernah ditonton
            oleh <b>Active User #{user_id}</b>, dihitung menggunakan arsitektur Neural Matrix Factorization (GMF + MLP).
          </div>
        </div>
      </div>
    </div>
    """
    _render_html(hero_html)


def _render_recommendation_grid(
    rec_df: pd.DataFrame,
    posters_map: Dict[int, Dict[str, Optional[str]]],
) -> None:
    """Merender grid kartu poster Top 1-N bergaya Netflix Top 10."""
    cards_html = []
    for _, row in rec_df.iterrows():
        rank = int(row["rank"])
        aid = int(row["anime_id"])
        raw_title = str(row["name"])
        title = html.escape(raw_title)
        pinfo = posters_map.get(aid) or {}
        poster_url = pinfo.get("poster") or fallback_poster_data_uri(
            raw_title, pinfo.get("color") or "#E50914"
        )
        pred_score = _format_rating(row["pred_rating"])
        mal_score = _format_rating(row["rating"])
        anime_type = html.escape(str(row["type"]) if pd.notna(row["type"]) else "Anime")
        episodes = html.escape(_format_episodes(row["episodes"]))
        genres_html = "".join(
            f'<span class="nf-mini-tag">{html.escape(g)}</span>'
            for g in _format_genres(row["genre"], max_tags=2)
        )

        card = f"""
        <div class="nf-card">
          <div class="nf-poster-wrap">
            <img class="nf-poster-img" src="{html.escape(poster_url, quote=True)}" alt="{title}" loading="lazy" />
            <div class="nf-poster-grad"></div>
            <div class="nf-rank-pill">TOP #{rank}</div>
            <div class="nf-score-badge">★ {pred_score}</div>
            <div class="nf-rank-giant">{rank}</div>
          </div>
          <div class="nf-card-body">
            <div class="nf-card-title" title="{title}">{title}</div>
            <div class="nf-card-meta">{anime_type} • {episodes} • MAL {mal_score}</div>
            <div class="nf-card-genres">{genres_html}</div>
          </div>
        </div>
        """
        cards_html.append(card)

    _render_html(f'<div class="nf-grid">{"".join(cards_html)}</div>')


def _render_history_grid(
    history_df: pd.DataFrame,
    posters_map: Dict[int, Dict[str, Optional[str]]],
) -> None:
    """Merender grid poster riwayat anime dengan rating tertinggi milik user."""
    cards_html = []
    for _, row in history_df.iterrows():
        aid = int(row["anime_id"])
        raw_title = str(row["name"])
        title = html.escape(raw_title)
        pinfo = posters_map.get(aid) or {}
        poster_url = pinfo.get("poster") or fallback_poster_data_uri(
            raw_title, pinfo.get("color") or "#F59E0B"
        )
        user_rating = f"{float(row['user_rating']):.0f}/10"
        mal_score = _format_rating(row["global_rating"])
        anime_type = html.escape(str(row["type"]) if pd.notna(row["type"]) else "Anime")
        episodes = html.escape(_format_episodes(row["episodes"]))
        genres_html = "".join(
            f'<span class="nf-mini-tag">{html.escape(g)}</span>'
            for g in _format_genres(row["genre"], max_tags=2)
        )

        card = f"""
        <div class="nf-card">
          <div class="nf-poster-wrap">
            <img class="nf-poster-img" src="{html.escape(poster_url, quote=True)}" alt="{title}" loading="lazy" />
            <div class="nf-poster-grad"></div>
            <div class="nf-score-badge gold">★ User {user_rating}</div>
          </div>
          <div class="nf-card-body">
            <div class="nf-card-title" title="{title}">{title}</div>
            <div class="nf-card-meta">{anime_type} • {episodes} • MAL {mal_score}</div>
            <div class="nf-card-genres">{genres_html}</div>
          </div>
        </div>
        """
        cards_html.append(card)

    _render_html(f'<div class="nf-grid">{"".join(cards_html)}</div>')


def _render_similar_grid(
    sim_df: pd.DataFrame,
    posters_map: Dict[int, Dict[str, Optional[str]]],
    source_genres: set,
    is_positive_rating: bool = True,
) -> None:
    """Merender grid poster anime serupa berdasarkan genre setelah user memberi rating bintang."""
    cards_html = []
    for _, row in sim_df.iterrows():
        rank = int(row["rank"])
        aid = int(row["anime_id"])
        raw_title = str(row["name"])
        title = html.escape(raw_title)
        pinfo = posters_map.get(aid) or {}
        poster_url = pinfo.get("poster") or fallback_poster_data_uri(
            raw_title, pinfo.get("color") or "#7C3AED"
        )
        pred_score = _format_rating(row["pred_rating"])
        mal_score = _format_rating(row["rating"])
        anime_type = html.escape(str(row["type"]) if pd.notna(row["type"]) else "Anime")
        episodes = html.escape(_format_episodes(row["episodes"]))
        match_pct = int(row["genre_match_pct"])

        # Prioritaskan menampilkan genre yang cocok terlebih dahulu
        all_genres = _format_genres(row["genre"], max_tags=6)
        matched = [g for g in all_genres if g in source_genres]
        others = [g for g in all_genres if g not in source_genres]
        display_genres = (matched + others)[:3]
        genres_html = "".join(
            f'<span class="nf-mini-tag{" match" if g in source_genres else ""}">{html.escape(g)}</span>'
            for g in display_genres
        )

        badge_text = (
            f"🎯 {match_pct}% Cocok"
            if (is_positive_rating and match_pct > 0)
            else f"✨ Alternatif #{rank}"
        )

        card = f"""
        <div class="nf-card">
          <div class="nf-poster-wrap">
            <img class="nf-poster-img" src="{html.escape(poster_url, quote=True)}" alt="{title}" loading="lazy" />
            <div class="nf-poster-grad"></div>
            <div class="nf-match-pill">{badge_text}</div>
            <div class="nf-score-badge">★ {pred_score}</div>
            <div class="nf-rank-giant">{rank}</div>
          </div>
          <div class="nf-card-body">
            <div class="nf-card-title" title="{title}">{title}</div>
            <div class="nf-card-meta">{anime_type} • {episodes} • MAL {mal_score}</div>
            <div class="nf-card-genres">{genres_html}</div>
          </div>
        </div>
        """
        cards_html.append(card)

    _render_html(f'<div class="nf-grid">{"".join(cards_html)}</div>')


def _set_selected_user(uid: int) -> None:
    """Callback untuk memperbarui User ID terpilih dari tombol pilih cepat."""
    st.session_state["user_id_input"] = int(uid)


def _set_random_user(valid_users: List[int]) -> None:
    """Callback untuk memilih satu Active User secara acak."""
    current = st.session_state.get("user_id_input")
    choices = [u for u in valid_users if u != current] or valid_users
    st.session_state["user_id_input"] = int(random.choice(choices))


def main() -> None:
    """Fungsi utama aplikasi Streamlit bergaya Netflix."""
    st.set_page_config(
        page_title="Rajakuh • Rekomendasi Anime",
        page_icon="🎬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_netflix_css()

    artifacts = get_cached_artifacts()
    _, _, anime_df, ratings_df = artifacts
    valid_users = active_users(ratings_df)
    valid_users_set = set(valid_users)
    quick_users = valid_users[:5]

    if "user_id_input" not in st.session_state:
        st.session_state["user_id_input"] = int(quick_users[0]) if quick_users else 1

    # Header utama bergaya Netflix
    _render_html(
        """
        <div class="nf-topbar">
          <div>
            <div class="nf-brand-group">
              <div class="nf-logo">RAJAKUH</div>
              <span class="nf-pill">NEURAL COLLABORATIVE FILTERING (NeuMF)</span>
            </div>
            <div class="nf-subtitle">
              Sistem Pemberi Rekomendasi Anime Model-Based Collaborative Filtering — Menampilkan Top Rekomendasi dari Prediksi Rating Tertinggi
            </div>
          </div>
        </div>
        """
    )

    # Sidebar: informasi model & evaluasi 5-Fold CV
    with st.sidebar:
        st.markdown("### 🧠 Informasi Model")
        st.markdown(
            f"- **Metode**: Neural Collaborative Filtering\n"
            f"- **Arsitektur**: NeuMF (GMF + MLP)\n"
            f"- **Embedding Dim**: `{EMBEDDING_DIM}`\n"
            f"- **MLP Layers**: `{MLP_HIDDEN_DIMS}`\n"
            f"- **Dropout**: `{DROPOUT}`\n"
            f"- **Epoch Latih**: `{EPOCHS}`"
        )

        stats = get_cached_stats()
        if stats:
            st.divider()
            st.markdown("### 📊 Statistik Dataset")
            st.markdown(
                f"- **User Aktif**: `{stats['filtered_users']:,}`\n"
                f"- **Jumlah Anime**: `{stats['filtered_items']:,}`\n"
                f"- **Total Rating**: `{stats['filtered_ratings']:,}`\n"
                f"- **Sparsity**: `{stats['sparsity'] * 100:.2f}%`"
            )

        summary_df = get_cached_summary()
        if summary_df is not None:
            st.divider()
            st.markdown("### ✅ Hasil 5-Fold CV")
            display_summary = summary_df.copy()
            display_summary["mean"] = display_summary["mean"].map(lambda v: f"{v:.4f}")
            display_summary["std"] = display_summary["std"].map(lambda v: f"{v:.4f}")
            display_summary.columns = ["Metrik", "Rata-rata", "Std Dev"]
            st.dataframe(display_summary, width="stretch", hide_index=True)

    # Panel Pemilihan Active User ID & Jumlah Rekomendasi yang Jelas
    _render_html(
        f"""
        <div class="nf-control-header">
          <div class="nf-control-title">👤 Pilih Active User (Pengguna Aktif) &amp; Jumlah Rekomendasi</div>
          <div class="nf-control-desc">
            <b>Active User</b> adalah pengguna yang terdaftar pada data latih dengan minimal 50 rating anime
            (tersedia <b>{len(valid_users):,}</b> User ID aktif). Ketik nomor User ID secara manual atau gunakan tombol pilih cepat di bawah.
          </div>
        </div>
        """
    )

    col_user, col_topn = st.columns([1.45, 1], gap="large")
    with col_user:
        user_id = st.number_input(
            f"Masukkan User ID Aktif (contoh: {', '.join(str(u) for u in quick_users)})",
            min_value=1,
            step=1,
            key="user_id_input",
            help="Masukkan ID angka dari pengguna aktif yang ada di dataset latih.",
        )

        st.caption("Pilih cepat Active User:")
        btn_cols = st.columns(len(quick_users) + 1)
        for idx, qid in enumerate(quick_users):
            btn_cols[idx].button(
                f"User #{qid}",
                key=f"quick_user_{qid}",
                on_click=_set_selected_user,
                args=(qid,),
                width="stretch",
            )
        btn_cols[-1].button(
            "🎲 Acak",
            key="random_user_btn",
            on_click=_set_random_user,
            args=(valid_users,),
            width="stretch",
        )

    with col_topn:
        top_n = st.slider(
            "Jumlah Rekomendasi Ditampilkan (Top-N)",
            min_value=5,
            max_value=20,
            value=10,
            step=1,
            help="Default 10 (Top 1–10 ala Netflix), diurutkan dari prediksi rating tertinggi.",
        )
        _render_html(
            f"""
            <div class="nf-count-callout">
              <div class="nf-count-main">🎬 Menampilkan Top {top_n} Rekomendasi</div>
              <div class="nf-count-sub">Diurutkan dari prediksi rating tertinggi: Peringkat <b>#1</b> sampai <b>#{top_n}</b></div>
            </div>
            """
        )

    st.write("")
    st.button("▶ Tampilkan Rekomendasi", type="primary", width="stretch")

    # Validasi Active User ID
    user_id_int = int(user_id)
    if user_id_int not in valid_users_set:
        st.error(
            f"❌ User ID **{user_id_int}** tidak ditemukan dalam daftar {len(valid_users):,} Active User pada data latih. "
            f"Silakan masukkan ID aktif yang valid atau klik salah satu tombol pilih cepat di atas "
            f"(misalnya: {', '.join(str(u) for u in quick_users)})."
        )
        return

    # Ambil statistik, riwayat, rekomendasi, dan poster
    user_stats = get_user_stats(user_id_int, ratings_df=ratings_df)
    history_df = get_history(user_id_int, n=10, ratings_df=ratings_df, anime_df=anime_df)
    rec_df = recommend(user_id_int, n=top_n, artifacts=artifacts)

    all_ids = tuple(
        int(x)
        for x in pd.concat([rec_df["anime_id"], history_df["anime_id"]]).drop_duplicates().tolist()
    )
    with st.spinner("Memuat poster anime..."):
        posters_map = get_cached_posters(all_ids)

    # Strip Profil Active User
    _render_html(
        f"""
        <div class="nf-user-strip">
          <div class="nf-stat-box">
            <div class="nf-stat-label">Active User ID</div>
            <div class="nf-stat-value">#{user_id_int}<span class="nf-stat-accent">● Aktif</span></div>
          </div>
          <div class="nf-stat-box">
            <div class="nf-stat-label">Anime Pernah Dirating</div>
            <div class="nf-stat-value">{user_stats['n_rated']:,} Judul</div>
          </div>
          <div class="nf-stat-box">
            <div class="nf-stat-label">Rata-rata Rating User</div>
            <div class="nf-stat-value">★ {user_stats['mean_rating']:.2f} / 10</div>
          </div>
          <div class="nf-stat-box">
            <div class="nf-stat-label">Rentang Rating User</div>
            <div class="nf-stat-value">{user_stats['min_rating']:.0f} – {user_stats['max_rating']:.0f}</div>
          </div>
        </div>
        """
    )

    # 1. Hero Spotlight untuk Peringkat #1 Prediksi Tertinggi
    if not rec_df.empty:
        top1_row = rec_df.iloc[0]
        _render_hero_card(
            top_row=top1_row,
            poster_info=posters_map.get(int(top1_row["anime_id"])) or {},
            user_id=user_id_int,
            top_n=top_n,
        )

    # 2. Grid Rekomendasi Top 1 - N ala Netflix
    _render_html(
        f"""
        <div class="nf-section-head">
          <div class="nf-section-title">🔥 Top {len(rec_df)} Rekomendasi Anime Untuk Active User #{user_id_int}</div>
          <div class="nf-section-sub">Urutan Peringkat #1 sampai #{len(rec_df)} • Prediksi Rating Tertinggi (Skala 1–10)</div>
        </div>
        """
    )
    _render_recommendation_grid(rec_df, posters_map)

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
    with st.expander(f"📋 Lihat Tabel Detail Top-{len(rec_df)} Rekomendasi"):
        st.dataframe(rec_display, width="stretch", hide_index=True)

    # 2B. Fitur Rating Bintang Interaktif & Rekomendasi Anime Serupa Berdasarkan Genre (Ala Netflix)
    if "session_ratings" not in st.session_state:
        st.session_state["session_ratings"] = {}

    _render_html(
        """
        <div class="nf-rate-box">
          <div class="nf-rate-title">⭐ Beri Rating Bintang Anime — Rekomendasi Serupa Berdasarkan Genre</div>
          <div class="nf-rate-desc">
            Pilih judul anime dari daftar rekomendasi atau cari dari <b>5.105 anime</b>, lalu klik <b>rating bintang (1–5 ★)</b>
            seperti di Netflix. Sistem akan langsung memunculkan <b>Top 10 anime dengan genre serupa</b> beserta skor prediksi NCF di bawahnya!
          </div>
        </div>
        """
    )

    # Susun pilihan anime: Top rekomendasi user di paling atas, lalu katalog anime populer lainnya
    rec_id_order = rec_df["anime_id"].astype(int).tolist()
    rec_rank_map = {int(r["anime_id"]): int(r["rank"]) for _, r in rec_df.iterrows()}
    catalog_sorted = anime_df.sort_values(by=["members", "rating"], ascending=[False, False])
    other_ids = [
        int(aid) for aid in catalog_sorted["anime_id"].tolist() if int(aid) not in rec_rank_map
    ]
    ordered_anime_ids = rec_id_order + other_ids
    anime_lookup = anime_df.set_index("anime_id")

    def _format_anime_option(aid: int) -> str:
        row_info = anime_lookup.loc[aid]
        name = str(row_info["name"])
        g_short = ", ".join(_format_genres(row_info["genre"], max_tags=2))
        if aid in rec_rank_map:
            return f"⭐ [Top #{rec_rank_map[aid]}] {name} ({g_short})"
        return f"🎬 {name} ({g_short})"

    col_pick, col_star = st.columns([1.35, 1], gap="large")
    with col_pick:
        selected_rate_id = st.selectbox(
            "Pilih atau cari judul anime yang ingin kamu beri rating bintang:",
            options=ordered_anime_ids,
            format_func=_format_anime_option,
            key="rate_anime_selectbox",
        )
        sel_row = anime_lookup.loc[selected_rate_id]
        sel_poster_info = get_cached_posters((int(selected_rate_id),)).get(int(selected_rate_id)) or {}
        sel_poster_url = sel_poster_info.get("poster") or fallback_poster_data_uri(
            str(sel_row["name"]), sel_poster_info.get("color") or "#F59E0B"
        )
        sel_genres_list = _format_genres(sel_row["genre"], max_tags=5)
        sel_genres_html = "".join(
            f'<span class="nf-mini-tag">{html.escape(g)}</span>' for g in sel_genres_list
        )
        _render_html(
            f"""
            <div class="nf-rate-preview">
              <img class="nf-rate-poster" src="{html.escape(sel_poster_url, quote=True)}" alt="{html.escape(str(sel_row['name']))}" />
              <div>
                <div class="nf-rate-info-title">{html.escape(str(sel_row['name']))}</div>
                <div class="nf-rate-info-meta">
                  {html.escape(str(sel_row['type']) if pd.notna(sel_row['type']) else 'Anime')} •
                  {html.escape(_format_episodes(sel_row['episodes']))} •
                  MAL ★ {_format_rating(sel_row['rating'])} •
                  👥 {_format_members(sel_row['members'])} Members
                </div>
                <div class="nf-card-genres">{sel_genres_html}</div>
              </div>
            </div>
            """
        )

    with col_star:
        st.markdown("**Klik Bintang untuk Memberi Rating (1 – 5 ★):**")
        star_idx = st.feedback("stars", key=f"star_feedback_{selected_rate_id}")

        star_labels = {
            1: ("Tidak Suka", "setara skor 2/10"),
            2: ("Kurang Suka", "setara skor 4/10"),
            3: ("Cukup Suka", "setara skor 6/10"),
            4: ("Suka", "setara skor 8/10"),
            5: ("Sangat Suka!", "setara skor 10/10"),
        }

        if star_idx is not None:
            stars_val = int(star_idx) + 1
            st.session_state["session_ratings"][int(selected_rate_id)] = {
                "name": str(sel_row["name"]),
                "stars": stars_val,
                "genre": str(sel_row["genre"]) if pd.notna(sel_row["genre"]) else "",
            }
            st.session_state["last_rated_anime_id"] = int(selected_rate_id)
            label_text, equiv_text = star_labels[stars_val]
            stars_visual = "★" * stars_val + "☆" * (5 - stars_val)
            status_cls = "nf-star-status" if stars_val >= 3 else "nf-star-status low"
            desc_msg = (
                "Menampilkan Top 10 anime dengan genre serupa di bawah ini!"
                if stars_val >= 3
                else "Menampilkan Top 10 rekomendasi alternatif dengan genre berbeda di bawah ini!"
            )
            _render_html(
                f"""
                <div class="{status_cls}">
                  <div class="nf-star-label">{stars_visual} ({stars_val}/5 — {label_text}, {equiv_text})</div>
                  <div class="nf-star-sub">{desc_msg}</div>
                </div>
                """
            )
        else:
            _render_html(
                """
                <div class="nf-prompt-empty">
                  👆 Klik <b>1 sampai 5 bintang</b> di atas untuk memberi rating pada anime ini.
                  Rekomendasi anime dengan <b>genre serupa</b> akan langsung muncul otomatis di bawah!
                </div>
                """
            )

        # Tampilkan daftar judul yang sudah diberi rating bintang pada sesi ini
        if st.session_state["session_ratings"]:
            chips = "".join(
                f'<span class="nf-session-chip">{html.escape(info["name"])} '
                f'<b style="color:#FBBF24;">{"★" * info["stars"]}</b></span>'
                for info in list(st.session_state["session_ratings"].values())[-5:]
            )
            _render_html(
                f"""
                <div style="margin-top:10px; font-size:0.78rem; color:#9CA3AF;">Baru kamu beri rating di sesi ini:</div>
                <div class="nf-session-chips">{chips}</div>
                """
            )

    # Tampilkan rak poster anime serupa jika anime aktif (atau terakhir dirating) sudah diberi bintang
    active_rated_id = None
    if int(selected_rate_id) in st.session_state["session_ratings"]:
        active_rated_id = int(selected_rate_id)
    elif st.session_state.get("last_rated_anime_id") in st.session_state["session_ratings"]:
        active_rated_id = int(st.session_state["last_rated_anime_id"])

    if active_rated_id is not None:
        rated_meta = st.session_state["session_ratings"][active_rated_id]
        rated_stars = int(rated_meta["stars"])
        rated_name = rated_meta["name"]
        rated_genres = {
            g.strip() for g in rated_meta["genre"].split(",") if g.strip()
        }
        is_positive = rated_stars >= 3
        stars_visual_hdr = "★" * rated_stars + "☆" * (5 - rated_stars)

        sim_df = recommend_similar_by_genre(
            anime_id=active_rated_id,
            user_id=user_id_int,
            stars=rated_stars,
            n=10,
            artifacts=artifacts,
        )
        sim_ids = tuple(int(x) for x in sim_df["anime_id"].tolist())
        with st.spinner("Memuat poster anime serupa..."):
            sim_posters = get_cached_posters(sim_ids)

        if is_positive:
            sec_title = f'🎯 Karena Kamu Memberi {stars_visual_hdr} ({rated_stars}/5) untuk "{html.escape(rated_name)}"'
            sec_sub = (
                f"Top 10 Anime Serupa Berdasarkan Genre ({html.escape(', '.join(sorted(rated_genres)) or 'Anime')}) "
                f"• Gabungan Kemiripan Genre & Prediksi NCF User #{user_id_int}"
            )
        else:
            sec_title = f'🔄 Karena Kamu Memberi {stars_visual_hdr} ({rated_stars}/5) untuk "{html.escape(rated_name)}"'
            sec_sub = (
                f"Top 10 Alternatif Genre Berbeda dengan Prediksi Rating NCF Tertinggi untuk User #{user_id_int}"
            )

        _render_html(
            f"""
            <div class="nf-section-head purple">
              <div class="nf-section-title">{sec_title}</div>
              <div class="nf-section-sub">{sec_sub}</div>
            </div>
            """
        )
        _render_similar_grid(
            sim_df=sim_df,
            posters_map=sim_posters,
            source_genres=rated_genres,
            is_positive_rating=is_positive,
        )

        sim_display = sim_df[
            ["rank", "name", "genre", "shared_genres", "genre_match_pct", "type", "episodes", "rating", "pred_rating"]
        ].rename(
            columns={
                "rank": "Peringkat",
                "name": "Judul",
                "genre": "Genre",
                "shared_genres": "Genre Sama",
                "genre_match_pct": "Kecocokan Genre (%)",
                "type": "Tipe",
                "episodes": "Episode",
                "rating": "Rating MAL",
                "pred_rating": "Prediksi NCF",
            }
        )
        with st.expander(f'📋 Lihat Tabel Detail Anime Serupa untuk "{rated_name}"'):
            st.dataframe(sim_display, width="stretch", hide_index=True)

    # 3. Rak Poster Riwayat Anime Favorit User
    _render_html(
        f"""
        <div class="nf-section-head gold">
          <div class="nf-section-title">⭐ Karena Active User #{user_id_int} Menyukai (Top 10 Riwayat Tertinggi)</div>
          <div class="nf-section-sub">Referensi preferensi asli user dari riwayat tontonan dengan skor tertinggi</div>
        </div>
        """
    )
    _render_history_grid(history_df, posters_map)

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
    with st.expander("📋 Lihat Tabel Detail Riwayat Anime Favorit User"):
        st.dataframe(history_display, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
