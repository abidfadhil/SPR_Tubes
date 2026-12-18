"""Modul pengambil & cache poster, banner, serta deskripsi anime (AniList GraphQL + fallback MyAnimeList)."""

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
ANILIST_SEARCH_QUERY = """
query ($search: String) {
  Media(search: $search, type: ANIME) {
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
"""
MAL_PAGE_URL = "https://myanimelist.net/anime/{anime_id}"
REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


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


def _fetch_from_mal_page(anime_id: int) -> Optional[Dict[str, Optional[str]]]:
    """Mengambil poster & sinopsis resmi langsung dari meta tag halaman MyAnimeList (MAL ID eksak)."""
    try:
        resp = requests.get(
            MAL_PAGE_URL.format(anime_id=int(anime_id)),
            headers=REQUEST_HEADERS,
            timeout=6,
        )
        if resp.status_code != 200:
            return None

        img_match = re.search(
            r'<meta\s+property=["\']og:image["\']\s+content=["\']([^"\']+)["\']',
            resp.text,
            flags=re.IGNORECASE,
        )
        desc_match = re.search(
            r'<meta\s+property=["\']og:description["\']\s+content=["\']([^"\']+)["\']',
            resp.text,
            flags=re.IGNORECASE,
        )
        poster_url = img_match.group(1).strip() if img_match else None
        if poster_url and "apple-touch-icon" in poster_url:
            poster_url = None
        desc_text = _clean_description(desc_match.group(1)) if desc_match else None

        if not poster_url and not desc_text:
            return None

        return {
            "poster": poster_url,
            "banner": None,
            "color": "#E50914",
            "description": desc_text,
            "year": None,
            "duration": None,
            "studio": None,
        }
    except Exception:
        return None


def _fetch_from_anilist_title(title: str) -> Optional[Dict[str, Optional[str]]]:
    """Fallback sekunder mencari poster via judul di AniList jika MAL gagal."""
    clean_t = html.unescape(str(title)).strip()
    base_t = re.sub(r"\b(Remix|Recap|Specials?|OVA|Picture Drama)\b.*", "", clean_t, flags=re.IGNORECASE).strip(" :-")
    for query_term in [clean_t, base_t]:
        if not query_term:
            continue
        try:
            resp = requests.post(
                ANILIST_URL,
                json={"query": ANILIST_SEARCH_QUERY, "variables": {"search": query_term}},
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                timeout=6,
            )
            if resp.status_code == 200:
                item = (resp.json().get("data") or {}).get("Media")
                if not item:
                    continue
                cover = item.get("coverImage") or {}
                poster_url = cover.get("extraLarge") or cover.get("large")
                studios = [
                    n.get("name")
                    for n in ((item.get("studios") or {}).get("nodes") or [])
                    if n.get("name")
                ]
                if poster_url:
                    return {
                        "poster": poster_url,
                        "banner": item.get("bannerImage"),
                        "color": cover.get("color") or "#E50914",
                        "description": _clean_description(item.get("description")),
                        "year": item.get("seasonYear"),
                        "duration": item.get("duration"),
                        "studio": ", ".join(studios) if studios else None,
                    }
        except Exception:
            continue
    return None


def fallback_poster_data_uri(title: str, accent: str = "#E50914") -> str:
    """Membuat poster SVG bergaya gelap sebagai cadangan jika gambar API tidak tersedia."""
    safe_accent = accent if (accent and accent.startswith("#")) else "#E50914"
    words = html.unescape(str(title)).split()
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
    titles_map: Optional[Dict[int, str]] = None,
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
        or not (cache[str(aid)] or {}).get("poster")
        or (need_details and "description" not in cache[str(aid)])
    ]
    updated = False

    if missing_ids:
        still_missing: List[int] = []
        # 1. Batch query cepat ke AniList GraphQL API (40 ID per request)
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
                still_missing.extend(chunk)

        # 2. Fallback langsung ke halaman resmi MyAnimeList (og:image & og:description)
        for aid in still_missing[:12]:
            mal_info = _fetch_from_mal_page(aid)
            if mal_info and mal_info.get("poster"):
                existing = cache.get(str(aid)) or {}
                cache[str(aid)] = {
                    "poster": mal_info["poster"],
                    "banner": existing.get("banner"),
                    "color": existing.get("color") or mal_info["color"],
                    "description": mal_info.get("description") or existing.get("description"),
                    "year": existing.get("year"),
                    "duration": existing.get("duration"),
                    "studio": existing.get("studio"),
                }
                updated = True
                continue

            # 3. Fallback sekunder via pencarian judul di AniList jika MAL tidak mengembalikan gambar
            if titles_map and aid in titles_map:
                title_info = _fetch_from_anilist_title(titles_map[aid])
                if title_info and title_info.get("poster"):
                    cache[str(aid)] = title_info
                    updated = True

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
