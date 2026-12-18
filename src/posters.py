"""Modul pengambil & cache poster, banner, serta deskripsi anime dari AniList GraphQL API (berdasarkan MAL ID)."""

import html
import json
import re
import urllib.parse
from typing import Dict, Iterable, List, Optional

import requests

from src.config import POSTER_CACHE_PATH

ANILIST_URL = "https://graphql.anilist.co"
ANILIST_QUERY = """
query ($ids: [Int]) {
  Page(page: 1, perPage: 50) {
    media(idMal_in: $ids, type: ANIME) {
      idMal
      seasonYear
      duration
      description(asHtml: false)
      studios(isMain: true) {
        nodes {
          name
        }
      }
      coverImage {
        extraLarge
        large
        color
      }
      bannerImage
    }
  }
}
"""
JIKAN_URL = "https://api.jikan.moe/v4/anime/{anime_id}"


def _clean_description(raw_text: Optional[str]) -> Optional[str]:
    """Membersihkan tag HTML/markup ringan dari teks sinopsis."""
    if not raw_text:
        return None
    text = re.sub(r"<br\s*/?>", "\n", str(raw_text), flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text or None


def _load_cache() -> Dict[str, Dict[str, Optional[str]]]:
    """Membaca cache poster & metadata lokal dari berkas JSON."""
    if not POSTER_CACHE_PATH.exists():
        return {}
    try:
        with open(POSTER_CACHE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_cache(cache: Dict[str, Dict[str, Optional[str]]]) -> None:
    """Menyimpan cache poster & metadata lokal ke berkas JSON."""
    try:
        POSTER_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(POSTER_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


def fallback_poster_data_uri(title: str, accent: str = "#E50914") -> str:
    """Membuat poster SVG bergaya gelap sebagai cadangan jika gambar API tidak tersedia."""
    safe_accent = accent if (accent and accent.startswith("#")) else "#E50914"
    words = str(title).split()
    lines: List[str] = []
    current = ""
    for word in words:
        if len(current) + len(word) + 1 <= 18:
            current = f"{current} {word}".strip()
        else:
            if current:
                lines.append(current)
            current = word[:18]
        if len(lines) == 4:
            break
    if current and len(lines) < 4:
        lines.append(current)
    if not lines:
        lines = ["Anime"]

    text_svg = ""
    start_y = 185 - (len(lines) - 1) * 14
    for idx, line in enumerate(lines):
        escaped = html.escape(line)
        text_svg += (
            f'<text x="150" y="{start_y + idx * 28}" text-anchor="middle" '
            f'fill="#FFFFFF" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="20" font-weight="700">{escaped}</text>'
        )

    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="300" height="450" viewBox="0 0 300 450">'
        "<defs>"
        '<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0%" stop-color="{safe_accent}" stop-opacity="0.45"/>'
        '<stop offset="55%" stop-color="#1A1A1A"/>'
        '<stop offset="100%" stop-color="#0D0D0D"/>'
        "</linearGradient>"
        "</defs>"
        '<rect width="300" height="450" fill="#141414"/>'
        '<rect width="300" height="450" fill="url(#bg)"/>'
        f'<rect x="0" y="0" width="300" height="6" fill="{safe_accent}"/>'
        '<text x="150" y="64" text-anchor="middle" fill="#A3A3A3" '
        'font-family="Segoe UI, Arial, sans-serif" font-size="13" '
        'font-weight="700" letter-spacing="3">RAJAKUH</text>'
        f"{text_svg}"
        '<text x="150" y="405" text-anchor="middle" fill="#737373" '
        'font-family="Segoe UI, Arial, sans-serif" font-size="12">Poster Cadangan</text>'
        "</svg>"
    )
    return "data:image/svg+xml;utf8," + urllib.parse.quote(svg)


def fetch_posters(
    anime_ids: Iterable[int],
    need_details: bool = False,
) -> Dict[int, Dict[str, Optional[str]]]:
    """Mengambil poster, banner, warna aksen, dan sinopsis untuk sekumpulan anime_id (MAL ID)."""
    unique_ids = []
    seen = set()
    for aid in anime_ids:
        aid_int = int(aid)
        if aid_int not in seen:
            seen.add(aid_int)
            unique_ids.append(aid_int)

    cache = _load_cache()
    missing_ids = [
        aid
        for aid in unique_ids
        if str(aid) not in cache
        or (need_details and "description" not in cache[str(aid)])
    ]
    updated = False

    if missing_ids:
        anilist_ok = False
        still_missing: List[int] = []
        for start in range(0, len(missing_ids), 40):
            chunk = missing_ids[start : start + 40]
            try:
                resp = requests.post(
                    ANILIST_URL,
                    json={"query": ANILIST_QUERY, "variables": {"ids": chunk}},
                    headers={"Content-Type": "application/json", "Accept": "application/json"},
                    timeout=8,
                )
                if resp.status_code == 200:
                    anilist_ok = True
                    payload = resp.json()
                    media_list = (
                        payload.get("data", {}).get("Page", {}).get("media", []) or []
                    )
                    found_in_chunk = set()
                    for item in media_list:
                        mal_id = item.get("idMal")
                        if mal_id is None:
                            continue
                        cover = item.get("coverImage") or {}
                        poster_url = cover.get("extraLarge") or cover.get("large")
                        studios = [
                            n.get("name")
                            for n in ((item.get("studios") or {}).get("nodes") or [])
                            if n.get("name")
                        ]
                        cache[str(int(mal_id))] = {
                            "poster": poster_url,
                            "banner": item.get("bannerImage"),
                            "color": cover.get("color"),
                            "description": _clean_description(item.get("description")),
                            "year": item.get("seasonYear"),
                            "duration": item.get("duration"),
                            "studio": ", ".join(studios) if studios else None,
                        }
                        found_in_chunk.add(int(mal_id))
                        updated = True
                    for aid in chunk:
                        if aid not in found_in_chunk:
                            still_missing.append(aid)
            except Exception:
                continue

        # Fallback ringan ke Jikan API v4 untuk maksimal 5 ID yang belum ketemu di AniList
        if anilist_ok and still_missing:
            for aid in still_missing[:5]:
                try:
                    j_resp = requests.get(
                        JIKAN_URL.format(anime_id=aid), timeout=3
                    )
                    if j_resp.status_code == 200:
                        j_data = j_resp.json().get("data") or {}
                        imgs = (j_data.get("images") or {}).get("jpg") or {}
                        poster_url = imgs.get("large_image_url") or imgs.get("image_url")
                        j_studios = [
                            s.get("name") for s in (j_data.get("studios") or []) if s.get("name")
                        ]
                        existing = cache.get(str(aid)) or {}
                        cache[str(aid)] = {
                            "poster": poster_url or existing.get("poster"),
                            "banner": existing.get("banner"),
                            "color": existing.get("color") or "#E50914",
                            "description": _clean_description(j_data.get("synopsis")),
                            "year": j_data.get("year"),
                            "duration": None,
                            "studio": ", ".join(j_studios) if j_studios else None,
                        }
                        updated = True
                    elif j_resp.status_code == 404:
                        existing = cache.get(str(aid)) or {}
                        cache[str(aid)] = {
                            "poster": existing.get("poster"),
                            "banner": existing.get("banner"),
                            "color": existing.get("color"),
                            "description": None,
                            "year": None,
                            "duration": None,
                            "studio": None,
                        }
                        updated = True
                except Exception:
                    continue

        if updated:
            _save_cache(cache)

    result: Dict[int, Dict[str, Optional[str]]] = {}
    for aid in unique_ids:
        entry = cache.get(str(aid)) or {
            "poster": None,
            "banner": None,
            "color": None,
            "description": None,
            "year": None,
            "duration": None,
            "studio": None,
        }
        result[aid] = entry
    return result
