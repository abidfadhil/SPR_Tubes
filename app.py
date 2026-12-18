"""Antarmuka web Streamlit RAJAKUH bergaya Netflix (Horizontal Carousel + Detail Anime & Genre Serupa)."""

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
    get_anime_detail_scores,
    get_history,
    get_user_stats,
    load_artifacts,
    recommend,
    recommend_by_favorite_genre,
    recommend_from_live_ratings,
    recommend_similar_by_genre,
)


@st.cache_resource
def get_cached_artifacts():
    """Memuat model NeuMF, pemetaan indeks, dan dataset secara ter-cache (beserta pembersihan HTML judul)."""
    model, mappings, anime_df, ratings_df = load_artifacts()
    anime_df = anime_df.copy()
    anime_df["name"] = anime_df["name"].map(
        lambda x: html.unescape(str(x)) if pd.notna(x) else ""
    )
    return model, mappings, anime_df, ratings_df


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
def get_cached_posters(
    anime_ids: tuple,
    need_details: bool = False,
    titles_pairs: tuple = (),
) -> Dict[int, Dict[str, Optional[str]]]:
    """Mengambil poster, banner, dan deskripsi anime dengan cache memori + file lokal."""
    titles_map = dict(titles_pairs) if titles_pairs else None
    return fetch_posters(anime_ids, need_details=need_details, titles_map=titles_map)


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
    if pd.isna(val) or val is None:
        return "-"
    try:
        return f"{float(val):.2f}"
    except Exception:
        return str(val)


def _format_members(val: object) -> str:
    if pd.isna(val) or val is None:
        return "-"
    try:
        return f"{int(float(val)):,}"
    except Exception:
        return str(val)


def _render_html(markup: str) -> None:
    """Merender HTML murni lewat st.markdown tanpa indentasi/baris kosong agar tidak dibaca sebagai code block."""
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def _encode_live_ratings(live_ratings: Dict[int, float]) -> str:
    """Mengubah kamus pola rating sesi {anime_id: skor} menjadi string ringkas query param."""
    if not live_ratings:
        return ""
    items = list(live_ratings.items())[-20:]
    return ",".join(f"{int(aid)}:{int(round(float(score)))}" for aid, score in items)


def _decode_live_ratings(raw: Optional[str]) -> Dict[int, float]:
    """Membaca kembali pola rating sesi dari query param ?r=id:skor,..."""
    parsed: Dict[int, float] = {}
    if not raw:
        return parsed
    for part in str(raw).split(","):
        if ":" not in part:
            continue
        aid_s, score_s = part.split(":", 1)
        try:
            aid_i = int(aid_s.strip())
            score_f = float(score_s.strip())
            if 1.0 <= score_f <= 10.0:
                parsed[aid_i] = score_f
        except ValueError:
            continue
    return parsed


def _build_detail_href(anime_id: int, user_id: int, top_n: int) -> str:
    """Membuat URL query param untuk membuka halaman detail anime sambil menjaga pola rating sesi."""
    base = f"?anime={int(anime_id)}&user={int(user_id)}&top_n={int(top_n)}"
    encoded_r = _encode_live_ratings(st.session_state.get("live_ratings") or {})
    if encoded_r:
        return f"{base}&r={encoded_r}"
    return base


def _inject_netflix_css() -> None:
    """Menyuntikkan CSS kustom bertema streaming Netflix dengan Horizontal Carousel."""
    _render_html(
        """
        <style>
        /* Latar belakang utama & padding aman di bawah header Streamlit */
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
            padding-bottom: 3.5rem;
            max-width: 1360px;
        }
        [data-testid="stSidebar"] {
            background-color: #0F0F0F;
            border-right: 1px solid #262626;
        }

        /* Header Brand RAJAKUH */
        .nf-topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
            padding: 0.5rem 0 1.1rem 0;
            margin-top: 0.2rem;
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
            font-size: 2.05rem;
            font-weight: 900;
            letter-spacing: 2.5px;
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
            font-size: 0.74rem;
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

        /* Hero Spotlight #1 & Banner Detail Film ala Netflix */
        .nf-hero {
            position: relative;
            border-radius: 14px;
            overflow: hidden;
            border: 1px solid #2F2F2F;
            margin-bottom: 1.8rem;
            background-size: cover;
            background-position: center;
            box-shadow: 0 14px 36px rgba(0, 0, 0, 0.6);
        }
        .nf-hero-overlay {
            background: linear-gradient(95deg, rgba(14,14,14,0.98) 0%, rgba(14,14,14,0.91) 58%, rgba(14,14,14,0.62) 100%);
            padding: 1.7rem 1.9rem;
            display: flex;
            gap: 1.7rem;
            align-items: flex-start;
        }
        .nf-hero-poster {
            width: 185px;
            min-width: 185px;
            aspect-ratio: 2 / 3;
            object-fit: cover;
            border-radius: 10px;
            border: 2px solid rgba(255, 255, 255, 0.16);
            box-shadow: 0 12px 28px rgba(0, 0, 0, 0.78);
        }
        .nf-detail-poster {
            width: 225px;
            min-width: 225px;
            aspect-ratio: 2 / 3;
            object-fit: cover;
            border-radius: 12px;
            border: 2px solid rgba(255, 255, 255, 0.18);
            box-shadow: 0 14px 32px rgba(0, 0, 0, 0.85);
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
            font-size: 2rem;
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
            font-size: 0.9rem;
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
        .nf-user-rated-score {
            color: #FBBF24;
            font-weight: 800;
            background: rgba(245, 158, 11, 0.15);
            border: 1px solid rgba(245, 158, 11, 0.45);
            padding: 3px 10px;
            border-radius: 6px;
        }
        .nf-meta-chip {
            background: rgba(255, 255, 255, 0.09);
            padding: 3px 9px;
            border-radius: 6px;
            font-size: 0.84rem;
        }
        .nf-genre-row {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin-bottom: 14px;
        }
        .nf-genre-tag {
            background: #262626;
            border: 1px solid #3C3C3C;
            color: #E0E0E0;
            font-size: 0.77rem;
            padding: 3px 10px;
            border-radius: 999px;
        }
        .nf-hero-note {
            font-size: 0.9rem;
            color: #CCCCCC;
            line-height: 1.55;
            max-width: 780px;
            margin-bottom: 14px;
        }
        .nf-desc-box {
            background: rgba(20, 20, 20, 0.72);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-left: 3px solid #E50914;
            border-radius: 8px;
            padding: 12px 15px;
            margin-top: 8px;
        }
        .nf-desc-heading {
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 1px;
            text-transform: uppercase;
            color: #FF7A7A;
            margin-bottom: 6px;
        }
        .nf-desc-text {
            font-size: 0.93rem;
            color: #E5E5E5;
            line-height: 1.62;
            white-space: pre-line;
        }
        .nf-hero-btn {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: #E50914;
            color: #FFFFFF !important;
            text-decoration: none !important;
            font-weight: 800;
            font-size: 0.92rem;
            padding: 9px 18px;
            border-radius: 7px;
            transition: background 0.18s ease, transform 0.18s ease;
            box-shadow: 0 4px 16px rgba(229, 9, 20, 0.42);
        }
        .nf-hero-btn:hover {
            background: #F6121D;
            transform: translateY(-1px);
        }

        /* Breadcrumb Detail Page */
        .nf-breadcrumb {
            font-size: 0.84rem;
            color: #9CA3AF;
            margin-bottom: 0.85rem;
        }
        .nf-breadcrumb b {
            color: #FFFFFF;
        }

        /* Header Seksi Horizontal Carousel */
        .nf-section-head {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
            margin: 1.5rem 0 0.6rem 0;
            padding-left: 12px;
            border-left: 4px solid #E50914;
        }
        .nf-section-head.gold {
            border-left-color: #F59E0B;
        }
        .nf-section-head.purple {
            border-left-color: #A855F7;
        }
        .nf-section-head.cyan {
            border-left-color: #06B6D4;
        }
        .nf-genre-pill-badge {
            position: absolute;
            top: 8px;
            left: 8px;
            background: linear-gradient(135deg, #0891B2 0%, #2563EB 100%);
            color: #FFFFFF;
            font-size: 0.72rem;
            font-weight: 900;
            padding: 3px 8px;
            border-radius: 5px;
            letter-spacing: 0.3px;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.65);
        }
        .nf-pattern-box {
            background: linear-gradient(180deg, #1E1A16 0%, #171717 100%);
            border: 1px solid #332B22;
            border-top: 3px solid #F59E0B;
            border-radius: 12px;
            padding: 1rem 1.25rem;
            margin-bottom: 1rem;
        }
        .nf-pattern-title {
            font-size: 1.12rem;
            font-weight: 800;
            color: #FFFFFF;
            margin-bottom: 4px;
        }
        .nf-pattern-desc {
            font-size: 0.87rem;
            color: #BDBDBD;
            line-height: 1.48;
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
            width: 74px;
            min-width: 74px;
            aspect-ratio: 2 / 3;
            object-fit: cover;
            border-radius: 7px;
            border: 1px solid rgba(255, 255, 255, 0.14);
        }
        .nf-rate-chips {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin: 8px 0 12px 0;
        }
        .nf-rate-chip {
            background: #1F1F1F;
            border: 1px solid #383838;
            border-radius: 999px;
            padding: 5px 12px;
            font-size: 0.82rem;
            color: #F3F4F6;
        }
        .nf-rate-chip b {
            color: #FBBF24;
            margin-left: 4px;
        }
        .nf-rate-chip.low b {
            color: #F87171;
        }
        .nf-detail-rate-bar {
            background: #1A1A1A;
            border: 1px solid #2F2F2F;
            border-left: 4px solid #F59E0B;
            border-radius: 10px;
            padding: 0.85rem 1.1rem;
            margin: 0.2rem 0 1.2rem 0;
        }
        .nf-empty-pattern {
            background: #1A1A1A;
            border: 1px dashed #3D3D3D;
            border-radius: 12px;
            padding: 1.4rem;
            text-align: center;
            color: #B3B3B3;
            margin: 1rem 0;
        }
        .nf-section-title {
            font-size: 1.32rem;
            font-weight: 800;
            color: #FFFFFF;
            margin: 0;
        }
        .nf-section-sub {
            font-size: 0.84rem;
            color: #A3A3A3;
        }
        .nf-carousel-hint {
            font-size: 0.78rem;
            color: #8C8C8C;
            margin-bottom: 6px;
        }

        /* Horizontal Carousel 1 baris ala Netflix */
        .nf-carousel {
            display: flex;
            flex-direction: row;
            flex-wrap: nowrap;
            gap: 16px;
            overflow-x: auto;
            overflow-y: hidden;
            scroll-snap-type: x proximity;
            scroll-behavior: smooth;
            padding: 8px 4px 18px 4px;
            margin-bottom: 0.65rem;
            -webkit-overflow-scrolling: touch;
        }
        .nf-carousel::-webkit-scrollbar {
            height: 9px;
        }
        .nf-carousel::-webkit-scrollbar-track {
            background: #1E1E1E;
            border-radius: 999px;
        }
        .nf-carousel::-webkit-scrollbar-thumb {
            background: #4A4A4A;
            border-radius: 999px;
        }
        .nf-carousel::-webkit-scrollbar-thumb:hover {
            background: #E50914;
        }
        .nf-card-link {
            flex: 0 0 210px;
            width: 210px;
            scroll-snap-align: start;
            text-decoration: none !important;
            color: inherit !important;
            display: flex;
        }
        .nf-card {
            width: 100%;
            background: #1B1B1B;
            border: 1px solid #2A2A2A;
            border-radius: 10px;
            overflow: hidden;
            transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
            display: flex;
            flex-direction: column;
        }
        .nf-card-link:hover .nf-card {
            transform: translateY(-6px) scale(1.02);
            border-color: #E50914;
            box-shadow: 0 14px 30px rgba(0, 0, 0, 0.78);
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
            background: linear-gradient(180deg, rgba(0,0,0,0.48) 0%, rgba(0,0,0,0.0) 38%, rgba(0,0,0,0.9) 100%);
            pointer-events: none;
        }
        .nf-hover-cta {
            position: absolute;
            bottom: 10px;
            right: 8px;
            background: rgba(229, 9, 20, 0.92);
            color: #FFFFFF;
            font-size: 0.7rem;
            font-weight: 800;
            padding: 4px 8px;
            border-radius: 5px;
            opacity: 0;
            transform: translateY(4px);
            transition: opacity 0.18s ease, transform 0.18s ease;
            pointer-events: none;
        }
        .nf-card-link:hover .nf-hover-cta {
            opacity: 1;
            transform: translateY(0);
        }
        .nf-rank-pill {
            position: absolute;
            top: 8px;
            left: 8px;
            background: #E50914;
            color: #FFFFFF;
            font-size: 0.74rem;
            font-weight: 900;
            padding: 3px 8px;
            border-radius: 5px;
            letter-spacing: 0.4px;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.65);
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
        .nf-rank-giant {
            position: absolute;
            bottom: 2px;
            left: 10px;
            font-size: 3.5rem;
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
            font-size: 0.76rem;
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
            font-size: 0.74rem;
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
            font-size: 0.67rem;
            padding: 2px 6px;
            border-radius: 4px;
        }
        .nf-mini-tag.match {
            background: rgba(229, 9, 20, 0.24);
            border: 1px solid rgba(229, 9, 20, 0.55);
            color: #FFC1C1;
            font-weight: 700;
        }

        /* Responsif untuk layar kecil */
        @media (max-width: 900px) {
            .nf-user-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
            .nf-hero-overlay { flex-direction: column; align-items: flex-start; }
            .nf-hero-poster, .nf-detail-poster { width: 150px; min-width: 150px; }
            .nf-hero-title { font-size: 1.45rem; }
            .nf-card-link { flex: 0 0 175px; width: 175px; }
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
    """Merender banner Hero Spotlight #1 dengan tombol masuk ke Halaman Detail Anime."""
    aid = int(top_row["anime_id"])
    raw_title = str(top_row["name"])
    title = html.escape(raw_title)
    poster_url = poster_info.get("poster") or fallback_poster_data_uri(
        raw_title, poster_info.get("color") or "#E50914"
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

    raw_desc = poster_info.get("description")
    if raw_desc:
        short_desc = raw_desc if len(raw_desc) <= 230 else raw_desc[:227].rsplit(" ", 1)[0] + "..."
        desc_html = html.escape(short_desc)
    else:
        desc_html = (
            f"Rekomendasi peringkat <b>#1 tertinggi</b> dari <b>Top {top_n}</b> anime yang belum pernah "
            f"ditonton oleh <b>Active User #{user_id}</b> berdasarkan prediksi model NeuMF (GMF + MLP)."
        )

    detail_href = _build_detail_href(aid, user_id, top_n)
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
          <div class="nf-hero-note">{desc_html}</div>
          <a class="nf-hero-btn" href="{detail_href}" target="_self">▶ Lihat Detail, Deskripsi &amp; Anime Serupa</a>
        </div>
      </div>
    </div>
    """
    _render_html(hero_html)


def _render_recommendation_carousel(
    rec_df: pd.DataFrame,
    posters_map: Dict[int, Dict[str, Optional[str]]],
    user_id: int,
    top_n: int,
) -> None:
    """Merender Horizontal Carousel 1 baris Top 1-N bergaya Netflix (tiap kartu bisa diklik)."""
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
        href = _build_detail_href(aid, user_id, top_n)

        card = f"""
        <a class="nf-card-link" href="{href}" target="_self" title="Klik untuk melihat detail {title}">
          <div class="nf-card">
            <div class="nf-poster-wrap">
              <img class="nf-poster-img" src="{html.escape(poster_url, quote=True)}" alt="{title}" loading="lazy" />
              <div class="nf-poster-grad"></div>
              <div class="nf-rank-pill">TOP #{rank}</div>
              <div class="nf-score-badge">★ {pred_score}</div>
              <div class="nf-rank-giant">{rank}</div>
              <div class="nf-hover-cta">Detail →</div>
            </div>
            <div class="nf-card-body">
              <div class="nf-card-title">{title}</div>
              <div class="nf-card-meta">{anime_type} • {episodes} • MAL {mal_score}</div>
              <div class="nf-card-genres">{genres_html}</div>
            </div>
          </div>
        </a>
        """
        cards_html.append(card)

    _render_html(
        f'<div class="nf-carousel-hint">◀ Geser ke kanan/kiri untuk melihat Peringkat #1 – #{len(rec_df)} • Klik poster mana saja untuk membuka deskripsi &amp; rekomendasi anime serupa ▶</div>'
        f'<div class="nf-carousel">{"".join(cards_html)}</div>'
    )


def _render_history_carousel(
    history_df: pd.DataFrame,
    posters_map: Dict[int, Dict[str, Optional[str]]],
    user_id: int,
    top_n: int,
) -> None:
    """Merender Horizontal Carousel riwayat anime dengan rating tertinggi milik user."""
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
        href = _build_detail_href(aid, user_id, top_n)

        card = f"""
        <a class="nf-card-link" href="{href}" target="_self" title="Klik untuk melihat detail {title}">
          <div class="nf-card">
            <div class="nf-poster-wrap">
              <img class="nf-poster-img" src="{html.escape(poster_url, quote=True)}" alt="{title}" loading="lazy" />
              <div class="nf-poster-grad"></div>
              <div class="nf-score-badge gold">★ User {user_rating}</div>
              <div class="nf-hover-cta">Detail →</div>
            </div>
            <div class="nf-card-body">
              <div class="nf-card-title">{title}</div>
              <div class="nf-card-meta">{anime_type} • {episodes} • MAL {mal_score}</div>
              <div class="nf-card-genres">{genres_html}</div>
            </div>
          </div>
        </a>
        """
        cards_html.append(card)

    _render_html(
        '<div class="nf-carousel-hint">◀ Geser ke kanan/kiri • Klik poster untuk melihat deskripsi &amp; rekomendasi anime serupa ▶</div>'
        f'<div class="nf-carousel">{"".join(cards_html)}</div>'
    )


def _render_favorite_genre_carousel(
    genre_df: pd.DataFrame,
    genre_label: str,
    posters_map: Dict[int, Dict[str, Optional[str]]],
    user_id: int,
    top_n: int,
) -> None:
    """Merender Horizontal Carousel pilihan anime terbaik di genre favorit Active User."""
    highlight_genres = {g.strip() for g in genre_label.split("&") if g.strip()}
    cards_html = []
    for _, row in genre_df.iterrows():
        aid = int(row["anime_id"])
        raw_title = str(row["name"])
        title = html.escape(raw_title)
        pinfo = posters_map.get(aid) or {}
        poster_url = pinfo.get("poster") or fallback_poster_data_uri(
            raw_title, pinfo.get("color") or "#0891B2"
        )
        pred_score = _format_rating(row["pred_rating"])
        mal_score = _format_rating(row["rating"])
        anime_type = html.escape(str(row["type"]) if pd.notna(row["type"]) else "Anime")
        episodes = html.escape(_format_episodes(row["episodes"]))

        all_genres = _format_genres(row["genre"], max_tags=5)
        matched = [g for g in all_genres if g in highlight_genres]
        others = [g for g in all_genres if g not in highlight_genres]
        display_genres = (matched + others)[:3]
        genres_html = "".join(
            f'<span class="nf-mini-tag{" match" if g in highlight_genres else ""}">{html.escape(g)}</span>'
            for g in display_genres
        )
        href = _build_detail_href(aid, user_id, top_n)
        short_badge = html.escape(genre_label.split("&")[0].strip())

        card = f"""
        <a class="nf-card-link" href="{href}" target="_self" title="Klik untuk melihat detail {title}">
          <div class="nf-card">
            <div class="nf-poster-wrap">
              <img class="nf-poster-img" src="{html.escape(poster_url, quote=True)}" alt="{title}" loading="lazy" />
              <div class="nf-poster-grad"></div>
              <div class="nf-genre-pill-badge">🎭 {short_badge}</div>
              <div class="nf-score-badge">★ {pred_score}</div>
              <div class="nf-hover-cta">Detail →</div>
            </div>
            <div class="nf-card-body">
              <div class="nf-card-title">{title}</div>
              <div class="nf-card-meta">{anime_type} • {episodes} • MAL {mal_score}</div>
              <div class="nf-card-genres">{genres_html}</div>
            </div>
          </div>
        </a>
        """
        cards_html.append(card)

    _render_html(
        '<div class="nf-carousel-hint">◀ Geser ke kanan/kiri • Klik poster untuk melihat deskripsi &amp; rekomendasi anime serupa ▶</div>'
        f'<div class="nf-carousel">{"".join(cards_html)}</div>'
    )


def _render_similar_carousel(
    sim_df: pd.DataFrame,
    posters_map: Dict[int, Dict[str, Optional[str]]],
    source_genres: set,
    user_id: int,
    top_n: int,
) -> None:
    """Merender Horizontal Carousel anime serupa berdasarkan genre di bawah deskripsi anime."""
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

        all_genres = _format_genres(row["genre"], max_tags=6)
        matched = [g for g in all_genres if g in source_genres]
        others = [g for g in all_genres if g not in source_genres]
        display_genres = (matched + others)[:3]
        genres_html = "".join(
            f'<span class="nf-mini-tag{" match" if g in source_genres else ""}">{html.escape(g)}</span>'
            for g in display_genres
        )
        href = _build_detail_href(aid, user_id, top_n)

        card = f"""
        <a class="nf-card-link" href="{href}" target="_self" title="Klik untuk melihat detail {title}">
          <div class="nf-card">
            <div class="nf-poster-wrap">
              <img class="nf-poster-img" src="{html.escape(poster_url, quote=True)}" alt="{title}" loading="lazy" />
              <div class="nf-poster-grad"></div>
              <div class="nf-match-pill">🎯 {match_pct}% Cocok</div>
              <div class="nf-score-badge">★ {pred_score}</div>
              <div class="nf-rank-giant">{rank}</div>
              <div class="nf-hover-cta">Detail →</div>
            </div>
            <div class="nf-card-body">
              <div class="nf-card-title">{title}</div>
              <div class="nf-card-meta">{anime_type} • {episodes} • MAL {mal_score}</div>
              <div class="nf-card-genres">{genres_html}</div>
            </div>
          </div>
        </a>
        """
        cards_html.append(card)

    _render_html(
        '<div class="nf-carousel-hint">◀ Geser ke kanan/kiri • Klik poster mana saja untuk pindah ke halaman detail anime tersebut ▶</div>'
        f'<div class="nf-carousel">{"".join(cards_html)}</div>'
    )


def _render_anime_detail_view(
    anime_id: int,
    user_id: int,
    top_n: int,
    artifacts,
) -> None:
    """Merender Halaman Detail Film/Anime ala Netflix: Banner, Deskripsi/Sinopsis, & Carousel Anime Serupa."""
    _, _, anime_df, _ = artifacts
    matches = anime_df[anime_df["anime_id"] == int(anime_id)]
    if matches.empty:
        st.error(f"Anime dengan ID {anime_id} tidak ditemukan dalam katalog.")
        if st.button("← Kembali ke Beranda RAJAKUH", type="primary"):
            st.query_params.pop("anime", None)
            st.rerun()
        return

    row = matches.iloc[0]
    raw_title = str(row["name"])
    title = html.escape(raw_title)
    genres_list = _format_genres(row["genre"], max_tags=10)
    source_genres = {g for g in genres_list if g != "Anime"}

    # Tombol kembali ke beranda
    if st.button("← Kembali ke Beranda RAJAKUH", type="primary"):
        st.query_params.pop("anime", None)
        st.rerun()

    _render_html(
        f'<div class="nf-breadcrumb">Beranda RAJAKUH › Active User #{user_id} › Detail Anime › <b>{title}</b></div>'
    )

    # Ambil detail sinopsis + poster + skor NCF
    with st.spinner("Memuat detail & deskripsi anime..."):
        detail_info = (
            get_cached_posters(
                (int(anime_id),),
                need_details=True,
                titles_pairs=((int(anime_id), raw_title),),
            ).get(int(anime_id))
            or {}
        )
    scores = get_anime_detail_scores(int(anime_id), user_id=user_id, artifacts=artifacts)

    poster_url = detail_info.get("poster") or fallback_poster_data_uri(
        raw_title, detail_info.get("color") or "#E50914"
    )
    banner_url = detail_info.get("banner") or poster_url
    anime_type = html.escape(str(row["type"]) if pd.notna(row["type"]) else "Anime")
    episodes = html.escape(_format_episodes(row["episodes"]))
    mal_score = _format_rating(row["rating"])
    members = html.escape(_format_members(row["members"]))

    extra_chips = []
    if detail_info.get("year"):
        extra_chips.append(f"📅 {html.escape(str(detail_info['year']))}")
    if detail_info.get("duration"):
        extra_chips.append(f"⏱ {html.escape(str(detail_info['duration']))} mnt/eps")
    if detail_info.get("studio"):
        extra_chips.append(f"🎬 {html.escape(str(detail_info['studio']))}")

    score_chips_html = ""
    if scores.get("pred_rating") is not None:
        score_chips_html += (
            f'<span class="nf-match-score">★ {scores["pred_rating"]:.2f} / 10 Prediksi NCF (User #{user_id})</span>'
        )
    if scores.get("actual_rating") is not None:
        score_chips_html += (
            f'<span class="nf-user-rated-score">★ Rating Asli User #{user_id}: {scores["actual_rating"]:.0f}/10</span>'
        )
    score_chips_html += f'<span class="nf-meta-chip">MAL ★ {mal_score}</span>'
    score_chips_html += f'<span class="nf-meta-chip">{anime_type} • {episodes}</span>'
    score_chips_html += f'<span class="nf-meta-chip">👥 {members} Members</span>'
    for chip in extra_chips:
        score_chips_html += f'<span class="nf-meta-chip">{chip}</span>'

    genres_html = "".join(
        f'<span class="nf-genre-tag">{html.escape(g)}</span>' for g in genres_list
    )

    synopsis_raw = detail_info.get("description")
    if synopsis_raw:
        synopsis_html = html.escape(synopsis_raw)
    else:
        synopsis_html = html.escape(
            f"{raw_title} adalah anime bertipe {row['type'] if pd.notna(row['type']) else 'Anime'} "
            f"dengan genre {', '.join(genres_list)} ({_format_episodes(row['episodes'])}, "
            f"skor komunitas MyAnimeList {_format_rating(row['rating'])} dari {_format_members(row['members'])} anggota)."
        )

    detail_banner_html = f"""
    <div class="nf-hero" style="background-image: url('{html.escape(banner_url, quote=True)}');">
      <div class="nf-hero-overlay">
        <img class="nf-detail-poster" src="{html.escape(poster_url, quote=True)}" alt="{title}" />
        <div class="nf-hero-content">
          <div class="nf-hero-kicker">Detail Anime • RAJAKUH</div>
          <div class="nf-hero-title">{title}</div>
          <div class="nf-hero-meta">{score_chips_html}</div>
          <div class="nf-genre-row">{genres_html}</div>
          <div class="nf-desc-box">
            <div class="nf-desc-heading">📖 Deskripsi / Sinopsis</div>
            <div class="nf-desc-text">{synopsis_html}</div>
          </div>
        </div>
      </div>
    </div>
    """
    _render_html(detail_banner_html)

    # Panel Beri Rating cepat langsung dari Halaman Detail untuk masuk ke Pola Rating NCF
    live_ratings: Dict[int, float] = st.session_state.setdefault("live_ratings", {})
    existing_live_score = int(round(live_ratings[int(anime_id)])) if int(anime_id) in live_ratings else 9
    _render_html(
        f"""
        <div class="nf-detail-rate-bar">
          <div style="font-size:0.95rem; font-weight:800; color:#FFFFFF;">
            ⭐ Beri Rating untuk "{title}" (Masuk ke Pola Rating NCF Kamu)
          </div>
          <div style="font-size:0.82rem; color:#B3B3B3; margin-top:2px;">
            Rating yang kamu simpan di sini langsung dipakai model <b>NeuMF (NCF)</b> di tab <i>Pola Rating Kamu</i> pada Beranda untuk menghitung rekomendasi baru.
          </div>
        </div>
        """
    )
    d_col1, d_col2 = st.columns([3, 1], vertical_alignment="bottom")
    with d_col1:
        detail_score = st.slider(
            "Pilih skor rating (1 = Tidak Suka, 10 = Sangat Suka):",
            min_value=1,
            max_value=10,
            value=existing_live_score,
            step=1,
            key=f"detail_rate_slider_{int(anime_id)}",
        )
    with d_col2:
        if st.button(f"💾 Simpan Rating ({detail_score}/10)", type="primary", width="stretch"):
            live_ratings[int(anime_id)] = float(detail_score)
            st.session_state["live_ratings"] = live_ratings
            st.query_params["r"] = _encode_live_ratings(live_ratings)
            st.success(
                f'Rating **{detail_score}/10** untuk "{raw_title}" tersimpan ke Pola Rating NCF ({len(live_ratings)} anime dinilai)! '
                f'Klik **← Kembali ke Beranda RAJAKUH** lalu buka tab **⭐ Pola Rating Kamu → Rekomendasi NCF**.'
            )

    # Tepat di bawah deskripsi: Horizontal Carousel Anime Serupa Berdasarkan Genre ("More Like This")
    sim_df = recommend_similar_by_genre(
        anime_id=int(anime_id),
        user_id=user_id,
        stars=5,
        n=10,
        artifacts=artifacts,
    )
    sim_ids = tuple(int(x) for x in sim_df["anime_id"].tolist())
    sim_titles = tuple(
        (int(r["anime_id"]), str(r["name"])) for _, r in sim_df.iterrows()
    )
    with st.spinner("Memuat poster rekomendasi anime serupa..."):
        sim_posters = get_cached_posters(sim_ids, titles_pairs=sim_titles)

    _render_html(
        f"""
        <div class="nf-section-head purple">
          <div class="nf-section-title">🎯 Rekomendasi Anime Serupa dengan "{title}"</div>
          <div class="nf-section-sub">Genre mirip ({html.escape(', '.join(genres_list[:5]))}) • Diurutkan dari kemiripan genre &amp; prediksi rating NCF User #{user_id}</div>
        </div>
        """
    )
    _render_similar_carousel(
        sim_df=sim_df,
        posters_map=sim_posters,
        source_genres=source_genres,
        user_id=user_id,
        top_n=top_n,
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
    with st.expander(f'📋 Lihat Tabel Detail Anime Serupa untuk "{raw_title}"'):
        st.dataframe(sim_display, width="stretch", hide_index=True)


def _apply_preset_ratings(anime_df: pd.DataFrame, preset_map: Dict[str, float]) -> None:
    """Mengisi contoh pola rating cepat untuk demo langsung metode NCF."""
    lookup = dict(zip(anime_df["name"].astype(str), anime_df["anime_id"].astype(int)))
    new_ratings: Dict[int, float] = {}
    for title_name, score in preset_map.items():
        if title_name in lookup:
            new_ratings[int(lookup[title_name])] = float(score)
    st.session_state["live_ratings"] = new_ratings
    if new_ratings:
        st.query_params["r"] = _encode_live_ratings(new_ratings)


def _clear_live_ratings() -> None:
    """Menghapus seluruh pola rating sesi saat ini."""
    st.session_state["live_ratings"] = {}
    st.query_params.pop("r", None)


def _render_live_rating_ncf_tab(
    active_uid: int,
    top_n: int,
    valid_users_set: set,
    artifacts,
) -> None:
    """Merender Tab Pola Rating interaktif -> Rekomendasi Anime dengan metode NCF (Online NeuMF Adaptation)."""
    _, _, anime_df, _ = artifacts
    live_ratings: Dict[int, float] = st.session_state.setdefault("live_ratings", {})

    _render_html(
        """
        <div class="nf-pattern-box">
          <div class="nf-pattern-title">⭐ Pola Rating Kamu → Rekomendasi Langsung Menggunakan Metode NCF (NeuMF)</div>
          <div class="nf-pattern-desc">
            Beri rating (skala <b>1–10</b>) pada beberapa judul anime di bawah ini (atau coba tombol preset demo).
            Model <b>Neural Collaborative Filtering (NeuMF = GMF + MLP)</b> akan langsung menyesuaikan vektor <i>embedding</i> user
            berdasarkan pola rating yang kamu masukkan, lalu memprediksi <b>Top-N anime terbaik</b> secara real-time!
          </div>
        </div>
        """
    )

    catalog_sorted = anime_df.sort_values(by=["members", "rating"], ascending=[False, False])
    anime_lookup = anime_df.set_index("anime_id")
    popular_ids = catalog_sorted["anime_id"].astype(int).tolist()

    # Tombol preset demo cepat & reset
    p_col1, p_col2, p_col3 = st.columns(3)
    p_col1.button(
        "⚡ Contoh Pola Rating: Action / Shounen",
        key="preset_action_btn",
        on_click=_apply_preset_ratings,
        args=(
            anime_df,
            {
                "Naruto": 10.0,
                "Fullmetal Alchemist: Brotherhood": 10.0,
                "Hunter x Hunter (2011)": 9.0,
                "Clannad": 4.0,
            },
        ),
        width="stretch",
    )
    p_col2.button(
        "⚡ Contoh Pola Rating: Romance / Drama",
        key="preset_romance_btn",
        on_click=_apply_preset_ratings,
        args=(
            anime_df,
            {
                "Clannad: After Story": 10.0,
                "Toradora!": 9.0,
                "Shigatsu wa Kimi no Uso": 10.0,
                "Naruto": 4.0,
            },
        ),
        width="stretch",
    )
    p_col3.button(
        "↺ Reset Semua Pola Rating",
        key="reset_live_ratings_btn",
        on_click=_clear_live_ratings,
        disabled=(len(live_ratings) == 0),
        width="stretch",
    )

    st.write("")
    col_pick, col_score = st.columns([1.4, 1], gap="large")
    with col_pick:
        chosen_rate_id = st.selectbox(
            "Pilih atau cari anime yang ingin kamu beri rating (5.105 judul):",
            options=popular_ids,
            format_func=lambda aid: (
                f"{anime_lookup.loc[aid, 'name']} "
                f"({', '.join(_format_genres(anime_lookup.loc[aid, 'genre'], max_tags=2))})"
                + (f" — [Sudah dirating: {int(live_ratings[aid])}/10]" if aid in live_ratings else "")
            ),
            key="live_ncf_anime_select",
        )
        sel_row = anime_lookup.loc[chosen_rate_id]
        sel_poster_info = (
            get_cached_posters(
                (int(chosen_rate_id),),
                titles_pairs=((int(chosen_rate_id), str(sel_row["name"])),),
            ).get(int(chosen_rate_id))
            or {}
        )
        sel_poster_url = sel_poster_info.get("poster") or fallback_poster_data_uri(
            str(sel_row["name"]), sel_poster_info.get("color") or "#F59E0B"
        )
        sel_genres_html = "".join(
            f'<span class="nf-mini-tag">{html.escape(g)}</span>'
            for g in _format_genres(sel_row["genre"], max_tags=4)
        )
        _render_html(
            f"""
            <div class="nf-rate-preview">
              <img class="nf-rate-poster" src="{html.escape(sel_poster_url, quote=True)}" alt="{html.escape(str(sel_row['name']))}" />
              <div>
                <div style="font-size:0.98rem; font-weight:800; color:#FFFFFF; margin-bottom:3px;">{html.escape(str(sel_row['name']))}</div>
                <div style="font-size:0.79rem; color:#A3A3A3; margin-bottom:6px;">
                  {html.escape(str(sel_row['type']) if pd.notna(sel_row['type']) else 'Anime')} •
                  {html.escape(_format_episodes(sel_row['episodes']))} •
                  MAL ★ {_format_rating(sel_row['rating'])}
                </div>
                <div class="nf-card-genres">{sel_genres_html}</div>
              </div>
            </div>
            """
        )

    with col_score:
        default_slider_val = int(round(live_ratings[int(chosen_rate_id)])) if int(chosen_rate_id) in live_ratings else 9
        chosen_score = st.slider(
            "Skor Rating Kamu (1 – 10):",
            min_value=1,
            max_value=10,
            value=default_slider_val,
            step=1,
            key=f"live_ncf_score_slider_{int(chosen_rate_id)}",
        )
        score_desc = (
            "Sangat Suka!" if chosen_score >= 9
            else "Suka" if chosen_score >= 7
            else "Cukup / Biasa" if chosen_score >= 5
            else "Kurang Suka"
        )
        st.caption(f"Penilaian: **★ {chosen_score}/10 ({score_desc})**")
        if st.button("➕ Simpan Rating & Hitung Rekomendasi NCF", type="primary", width="stretch"):
            live_ratings[int(chosen_rate_id)] = float(chosen_score)
            st.session_state["live_ratings"] = live_ratings
            st.query_params["r"] = _encode_live_ratings(live_ratings)
            st.rerun()

        if int(chosen_rate_id) in live_ratings:
            if st.button("🗑 Hapus Rating Anime Ini", width="stretch"):
                live_ratings.pop(int(chosen_rate_id), None)
                st.session_state["live_ratings"] = live_ratings
                if live_ratings:
                    st.query_params["r"] = _encode_live_ratings(live_ratings)
                else:
                    st.query_params.pop("r", None)
                st.rerun()

    # Jika belum ada pola rating
    if not live_ratings:
        _render_html(
            """
            <div class="nf-empty-pattern">
              <div style="font-size:1.05rem; font-weight:800; color:#FFFFFF; margin-bottom:6px;">
                Belum Ada Pola Rating yang Dimasukkan
              </div>
              Pilih minimal 1–3 anime di atas (atau klik tombol <b>⚡ Contoh Pola Rating</b>) lalu klik
              <b>➕ Simpan Rating &amp; Hitung Rekomendasi NCF</b> untuk melihat model <b>NeuMF</b> menyarankan anime secara langsung!
            </div>
            """
        )
        return

    # Tampilkan ringkasan Pola Rating Kamu
    scores_vals = list(live_ratings.values())
    chips_html = "".join(
        f'<span class="nf-rate-chip{" low" if sc <= 5 else ""}">'
        f'{html.escape(str(anime_lookup.loc[aid, "name"]))} <b>★ {int(round(sc))}/10</b></span>'
        for aid, sc in live_ratings.items()
        if aid in anime_lookup.index
    )
    _render_html(
        f"""
        <div class="nf-section-head gold">
          <div class="nf-section-title">📋 Pola Rating Kamu ({len(live_ratings)} Anime • Rata-rata ★ {sum(scores_vals)/len(scores_vals):.2f}/10)</div>
          <div class="nf-section-sub">Model NeuMF mempelajari pola rating tinggi &amp; rendah di bawah ini untuk memprediksi rekomendasi</div>
        </div>
        <div class="nf-rate-chips">{chips_html}</div>
        """
    )

    # Mode NCF & slider jumlah rekomendasi
    m_col1, m_col2 = st.columns([1.6, 1])
    with m_col1:
        can_combine = active_uid in valid_users_set
        mode_options = (
            [
                "Murni dari Pola Rating Baru (Adaptasi NeuMF)",
                f"Gabungkan dengan Riwayat Active User #{active_uid}",
            ]
            if can_combine
            else ["Murni dari Pola Rating Baru (Adaptasi NeuMF)"]
        )
        selected_mode_label = st.radio(
            "Mode Perhitungan NCF:",
            options=mode_options,
            horizontal=True,
            key="live_ncf_mode_radio",
        )
        ncf_mode = "active_user" if selected_mode_label.startswith("Gabungkan") else "custom_only"

    with m_col2:
        live_top_n = st.slider(
            "Jumlah Rekomendasi NCF:",
            min_value=5,
            max_value=20,
            value=int(top_n),
            step=1,
            key="live_ncf_top_n",
        )

    # Jalankan adaptasi embedding NeuMF & prediksi Top-N
    with st.spinner("Mengadaptasi vektor embedding NeuMF (GMF + MLP) berdasarkan pola ratingmu..."):
        live_rec_df = recommend_from_live_ratings(
            live_ratings=live_ratings,
            user_id=active_uid if ncf_mode == "active_user" else None,
            mode=ncf_mode,
            n=live_top_n,
            artifacts=artifacts,
        )

    if live_rec_df.empty:
        st.warning("Tidak ada kandidat anime tersisa untuk direkomendasikan.")
        return

    live_ids = tuple(int(x) for x in live_rec_df["anime_id"].tolist())
    live_titles = tuple((int(r["anime_id"]), str(r["name"])) for _, r in live_rec_df.iterrows())
    with st.spinner("Memuat poster rekomendasi NCF..."):
        live_posters = get_cached_posters(live_ids, titles_pairs=live_titles)

    mode_sub = (
        f"Adaptasi NeuMF murni dari {len(live_ratings)} pola rating yang baru kamu masukkan"
        if ncf_mode == "custom_only"
        else f"Fine-tuning embedding Active User #{active_uid} + {len(live_ratings)} rating barumu"
    )
    _render_html(
        f"""
        <div class="nf-section-head">
          <div class="nf-section-title">🔥 Top {len(live_rec_df)} Anime Disarankan Metode NCF (Berdasarkan Pola Ratingmu)</div>
          <div class="nf-section-sub">Horizontal Carousel • {mode_sub} • Diurutkan dari Prediksi Rating NCF Tertinggi</div>
        </div>
        """
    )
    _render_recommendation_carousel(
        live_rec_df,
        live_posters,
        user_id=active_uid,
        top_n=live_top_n,
    )

    live_display = live_rec_df[
        ["rank", "name", "genre", "type", "episodes", "rating", "members", "pred_rating"]
    ].rename(
        columns={
            "rank": "Peringkat",
            "name": "Judul",
            "genre": "Genre",
            "type": "Tipe",
            "episodes": "Episode",
            "rating": "Rating MAL",
            "members": "Members",
            "pred_rating": "Prediksi NCF",
        }
    )
    with st.expander(f"📋 Lihat Tabel Detail Top-{len(live_rec_df)} Rekomendasi NCF Pola Ratingmu"):
        st.dataframe(live_display, width="stretch", hide_index=True)


def _set_selected_user(uid: int) -> None:
    """Callback untuk memperbarui User ID terpilih dari tombol pilih cepat."""
    st.session_state["user_id_input"] = int(uid)


def _set_random_user(valid_users: List[int]) -> None:
    """Callback untuk memilih satu Active User secara acak."""
    current = st.session_state.get("user_id_input")
    choices = [u for u in valid_users if u != current] or valid_users
    st.session_state["user_id_input"] = int(random.choice(choices))


def _render_sidebar() -> None:
    """Merender sidebar informasi model NeuMF, statistik dataset, dan hasil 5-Fold CV."""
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


def main() -> None:
    """Fungsi utama aplikasi web RAJAKUH (Beranda Horizontal Carousel + Halaman Detail Film)."""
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

    # Sinkronkan query params (jika datang dari klik kartu poster)
    qp_user = st.query_params.get("user")
    qp_top_n = st.query_params.get("top_n")
    qp_anime = st.query_params.get("anime")
    qp_ratings = st.query_params.get("r")

    if "live_ratings" not in st.session_state:
        st.session_state["live_ratings"] = _decode_live_ratings(qp_ratings)

    if "user_id_input" not in st.session_state:
        default_uid = int(quick_users[0]) if quick_users else 1
        if qp_user is not None:
            try:
                default_uid = int(qp_user)
            except ValueError:
                pass
        st.session_state["user_id_input"] = default_uid

    if "top_n_slider" not in st.session_state:
        default_top_n = 10
        if qp_top_n is not None:
            try:
                default_top_n = max(5, min(20, int(qp_top_n)))
            except ValueError:
                pass
        st.session_state["top_n_slider"] = default_top_n

    # Header utama RAJAKUH
    _render_html(
        """
        <div class="nf-topbar">
          <div>
            <div class="nf-brand-group">
              <div class="nf-logo">RAJAKUH</div>
              <span class="nf-pill">NEURAL COLLABORATIVE FILTERING (NeuMF)</span>
            </div>
            <div class="nf-subtitle">
              Sistem Pemberi Rekomendasi Anime Model-Based Collaborative Filtering — Klik Poster Anime untuk Melihat Deskripsi &amp; Rekomendasi Genre Serupa
            </div>
          </div>
        </div>
        """
    )

    _render_sidebar()

    # Jika URL memiliki parameter ?anime=<id>, tampilkan Halaman Detail Film ala Netflix
    if qp_anime is not None:
        try:
            detail_anime_id = int(qp_anime)
            current_uid = int(st.session_state["user_id_input"])
            if current_uid not in valid_users_set and valid_users:
                current_uid = int(valid_users[0])
            _render_anime_detail_view(
                anime_id=detail_anime_id,
                user_id=current_uid,
                top_n=int(st.session_state["top_n_slider"]),
                artifacts=artifacts,
            )
            return
        except ValueError:
            st.query_params.pop("anime", None)

    # 2 Tab Utama di Beranda: Active User (Dataset) & Pola Rating Kamu -> NCF Langsung
    n_live = len(st.session_state.get("live_ratings") or {})
    tab2_label = (
        f"⭐ Pola Rating Kamu ({n_live}) → Rekomendasi NCF"
        if n_live > 0
        else "⭐ Pola Rating Kamu → Rekomendasi NCF"
    )
    tab_active, tab_rating = st.tabs(
        ["🎬 Rekomendasi Active User (Dataset)", tab2_label]
    )

    with tab_rating:
        current_uid_for_tab = int(st.session_state.get("user_id_input", quick_users[0] if quick_users else 1))
        current_topn_for_tab = int(st.session_state.get("top_n_slider", 10))
        _render_live_rating_ncf_tab(
            active_uid=current_uid_for_tab,
            top_n=current_topn_for_tab,
            valid_users_set=valid_users_set,
            artifacts=artifacts,
        )

    with tab_active:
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
                step=1,
                key="top_n_slider",
                help="Default 10 (Top 1–10 Horizontal Carousel ala Netflix), diurutkan dari prediksi rating tertinggi.",
            )
            _render_html(
                f"""
                <div class="nf-count-callout">
                  <div class="nf-count-main">🎬 Menampilkan Top {top_n} Rekomendasi</div>
                  <div class="nf-count-sub">Horizontal Carousel dari prediksi rating tertinggi: Peringkat <b>#1</b> sampai <b>#{top_n}</b></div>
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

        # Ambil statistik, riwayat, rekomendasi Top-N, rekomendasi genre favorit, dan poster
        user_stats = get_user_stats(user_id_int, ratings_df=ratings_df)
        history_df = get_history(user_id_int, n=10, ratings_df=ratings_df, anime_df=anime_df)
        rec_df = recommend(user_id_int, n=top_n, artifacts=artifacts)
        fav_genre_label, fav_genre_df = recommend_by_favorite_genre(
            user_id=user_id_int,
            exclude_anime_ids=rec_df["anime_id"].astype(int).tolist(),
            n=10,
            artifacts=artifacts,
        )

        combined_rows = pd.concat(
            [
                rec_df[["anime_id", "name"]],
                fav_genre_df[["anime_id", "name"]],
                history_df[["anime_id", "name"]],
            ]
        ).drop_duplicates(subset=["anime_id"])
        all_ids = tuple(int(x) for x in combined_rows["anime_id"].tolist())
        all_titles = tuple(
            (int(r["anime_id"]), str(r["name"])) for _, r in combined_rows.iterrows()
        )
        with st.spinner("Memuat poster anime..."):
            posters_map = get_cached_posters(all_ids, titles_pairs=all_titles)
            if not rec_df.empty:
                top1_aid = int(rec_df.iloc[0]["anime_id"])
                top1_name = str(rec_df.iloc[0]["name"])
                top1_detail = get_cached_posters(
                    (top1_aid,),
                    need_details=True,
                    titles_pairs=((top1_aid, top1_name),),
                ).get(top1_aid)
                if top1_detail:
                    posters_map = dict(posters_map)
                    posters_map[top1_aid] = top1_detail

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

        # Pencarian cepat untuk langsung membuka Halaman Detail Anime mana pun
        catalog_sorted = anime_df.sort_values(by=["members", "rating"], ascending=[False, False])
        anime_lookup = anime_df.set_index("anime_id")
        search_ids = catalog_sorted["anime_id"].astype(int).tolist()
        col_search, col_go = st.columns([4, 1], vertical_alignment="bottom")
        with col_search:
            chosen_search_id = st.selectbox(
                "🔍 Atau cari & buka halaman detail dari 5.105 judul anime:",
                options=search_ids,
                format_func=lambda aid: f"{anime_lookup.loc[aid, 'name']} ({', '.join(_format_genres(anime_lookup.loc[aid, 'genre'], max_tags=2))})",
                index=None,
                placeholder="Ketik judul anime (misal: Naruto, Monster, Fate/Zero, Death Note)...",
                key="search_detail_selectbox",
            )
        with col_go:
            if st.button("📖 Buka Detail", width="stretch", disabled=(chosen_search_id is None)):
                st.query_params["anime"] = str(int(chosen_search_id))
                st.query_params["user"] = str(user_id_int)
                st.query_params["top_n"] = str(int(top_n))
                encoded_r = _encode_live_ratings(st.session_state.get("live_ratings") or {})
                if encoded_r:
                    st.query_params["r"] = encoded_r
                st.rerun()

        st.write("")

        # 1. Hero Spotlight untuk Peringkat #1 Prediksi Tertinggi
        if not rec_df.empty:
            top1_row = rec_df.iloc[0]
            _render_hero_card(
                top_row=top1_row,
                poster_info=posters_map.get(int(top1_row["anime_id"])) or {},
                user_id=user_id_int,
                top_n=top_n,
            )

        # 2. Horizontal Carousel Rekomendasi Top 1 - N ala Netflix
        _render_html(
            f"""
            <div class="nf-section-head">
              <div class="nf-section-title">🔥 Top {len(rec_df)} Rekomendasi Anime Untuk Active User #{user_id_int}</div>
              <div class="nf-section-sub">Horizontal Carousel • Peringkat #1 sampai #{len(rec_df)} berdasarkan Prediksi Rating Tertinggi</div>
            </div>
            """
        )
        _render_recommendation_carousel(rec_df, posters_map, user_id=user_id_int, top_n=top_n)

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

        # 3. Horizontal Carousel Baris ke-2: Pilihan Terbaik di Genre Favorit User
        _render_html(
            f"""
            <div class="nf-section-head cyan">
              <div class="nf-section-title">🎭 Pilihan Terbaik di Genre Favoritmu: {html.escape(fav_genre_label)}</div>
              <div class="nf-section-sub">Horizontal Carousel • Top {len(fav_genre_df)} anime {html.escape(fav_genre_label)} yang belum ditonton (diurutkan oleh NCF, di luar Top {len(rec_df)} di atas)</div>
            </div>
            """
        )
        _render_favorite_genre_carousel(
            fav_genre_df,
            fav_genre_label,
            posters_map,
            user_id=user_id_int,
            top_n=top_n,
        )

        fav_display = fav_genre_df[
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
        with st.expander(f"📋 Lihat Tabel Detail Pilihan Genre {fav_genre_label}"):
            st.dataframe(fav_display, width="stretch", hide_index=True)

        # 4. Horizontal Carousel Baris ke-3: Riwayat Anime Favorit User
        _render_html(
            f"""
            <div class="nf-section-head gold">
              <div class="nf-section-title">⭐ Karena Active User #{user_id_int} Menyukai (Top 10 Riwayat Tertinggi)</div>
              <div class="nf-section-sub">Horizontal Carousel • Referensi preferensi asli user dari riwayat tontonan tertinggi</div>
            </div>
            """
        )
        _render_history_carousel(history_df, posters_map, user_id=user_id_int, top_n=top_n)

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
