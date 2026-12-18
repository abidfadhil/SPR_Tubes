"""Pengujian headless antarmuka RAJAKUH (Horizontal Carousel + Halaman Detail Anime & Genre Serupa)."""

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.recommend import (
    active_users,
    get_anime_detail_scores,
    load_artifacts,
    recommend,
    recommend_by_favorite_genre,
    recommend_similar_by_genre,
)


def _assert_clean_html(at: AppTest) -> None:
    """Memastikan tidak ada blok HTML yang berindentasi code block atau berbaris kosong."""
    for m in at.markdown:
        if "<div" in m.value:
            for line in m.value.splitlines():
                assert not line.startswith("    "), f"Terdeteksi HTML berindentasi code block: {line!r}"
            assert "\n\n" not in m.value, "Blok HTML tidak boleh memiliki baris kosong di tengah."


def test_recommend_and_detail_logic() -> None:
    """Menguji fungsi recommend_similar_by_genre dan get_anime_detail_scores."""
    arts = load_artifacts()
    uid = active_users(arts[3])[0]
    top_rec = recommend(uid, 1, arts)
    target_aid = int(top_rec.iloc[0]["anime_id"])

    scores = get_anime_detail_scores(target_aid, user_id=uid, artifacts=arts)
    assert scores["pred_rating"] is not None, "Prediksi NCF untuk anime detail harus terhitung."

    sim = recommend_similar_by_genre(target_aid, user_id=uid, stars=5, n=10, artifacts=arts)
    assert len(sim) == 10, "Harus mengembalikan 10 anime serupa berdasarkan genre."
    assert target_aid not in set(sim["anime_id"].astype(int)), "Anime sumber tidak boleh muncul ulang."
    assert (sim["genre_match_pct"] > 0).all(), "Semua anime serupa harus memiliki kecocokan genre > 0%."

    top10_ids = recommend(uid, 10, arts)["anime_id"].astype(int).tolist()
    fav_genre, fav_df = recommend_by_favorite_genre(uid, exclude_anime_ids=top10_ids, n=10, artifacts=arts)
    assert fav_genre, "Genre favorit user tidak boleh kosong."
    assert len(fav_df) == 10, "Baris genre favorit harus mengembalikan 10 anime."
    assert set(fav_df["anime_id"].astype(int)).isdisjoint(set(top10_ids)), "Baris genre favorit tidak boleh duplikat dengan Top 10."


def test_streamlit_app() -> None:
    """Menguji Beranda Horizontal Carousel, Halaman Detail Film + Deskripsi + Serupa, ganti user, & ID tidak valid."""
    arts = load_artifacts()
    valid_ids = active_users(arts[3])
    assert len(valid_ids) >= 2, "Daftar user aktif minimal harus berisi 2 user."
    first_valid_id = valid_ids[0]
    second_valid_id = valid_ids[1]
    top1_aid = int(recommend(first_valid_id, 1, arts).iloc[0]["anime_id"])

    # Uji 1: Beranda RAJAKUH dengan Horizontal Carousel Top #1-#10
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception, f"Aplikasi error saat startup: {at.exception}"
    assert len(at.error) == 0, f"Muncul pesan error tak terduga: {at.error}"
    assert len(at.dataframe) >= 3, "Tabel detail untuk 3 baris film harus tersedia."
    all_md = "\n".join(m.value for m in at.markdown)
    assert "RAJAKUH" in all_md, "Logo web RAJAKUH harus tampil."
    assert all_md.count('<div class="nf-carousel">') == 3, "Beranda harus menampilkan tepat 3 baris Horizontal Carousel."
    assert "Pilihan Terbaik di Genre Favoritmu" in all_md, "Baris genre favorit harus tampil."
    assert f"Active User #{first_valid_id}" in all_md, "Identitas Active User default harus tampil."
    assert "TOP #1" in all_md and "TOP #10" in all_md, "Peringkat Top #1 sampai #10 harus tampil."
    assert f"?anime={top1_aid}" in all_md, "Poster harus memuat link menuju halaman detail anime."
    _assert_clean_html(at)

    # Uji 2: Masuk ke Halaman Detail Anime (?anime=<id>) -> tampil Deskripsi & Carousel Anime Serupa
    at_detail = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120)
    at_detail.query_params["anime"] = str(top1_aid)
    at_detail.query_params["user"] = str(first_valid_id)
    at_detail.query_params["top_n"] = "10"
    at_detail.run()
    assert not at_detail.exception, f"Halaman detail error: {at_detail.exception}"
    assert len(at_detail.error) == 0, f"Muncul error di halaman detail: {at_detail.error}"
    detail_md = "\n".join(m.value for m in at_detail.markdown)
    assert "Detail Anime • RAJAKUH" in detail_md, "Banner detail anime harus tampil."
    assert "Deskripsi / Sinopsis" in detail_md, "Bagian Deskripsi / Sinopsis harus tampil."
    assert "Rekomendasi Anime Serupa dengan" in detail_md, "Seksi rekomendasi anime serupa harus tampil."
    assert "nf-carousel" in detail_md, "Anime serupa harus tampil dalam Horizontal Carousel."
    assert "Cocok" in detail_md, "Badge kecocokan genre harus tampil."
    assert len(at_detail.dataframe) >= 1, "Tabel detail anime serupa harus tersedia."
    _assert_clean_html(at_detail)

    # Uji 3: Mengganti ke Active User valid kedua
    at.number_input[0].set_value(second_valid_id).run()
    assert not at.exception, f"Aplikasi error saat mengganti user ID: {at.exception}"
    assert len(at.error) == 0, f"Muncul error untuk user valid kedua: {at.error}"
    all_md_2 = "\n".join(m.value for m in at.markdown)
    assert f"Active User #{second_valid_id}" in all_md_2, "User ID kedua harus tampil."

    # Uji 4: User ID tidak valid menghasilkan st.error
    invalid_id = 999999999
    while invalid_id in set(valid_ids):
        invalid_id += 1

    at2 = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120).run()
    at2.number_input[0].set_value(invalid_id).run()
    assert not at2.exception, f"Aplikasi error saat menguji ID tidak valid: {at2.exception}"
    assert len(at2.error) >= 1, "Seharusnya muncul st.error untuk user ID tidak aktif."

    print("Semua pengujian RAJAKUH (Horizontal Carousel + Detail Film + Deskripsi + Serupa) BERHASIL.")


if __name__ == "__main__":
    test_recommend_and_detail_logic()
    test_streamlit_app()
