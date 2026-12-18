"""Pengujian headless antarmuka RAJAKUH (3 Carousel Active User + Pola Rating NCF + Detail Film)."""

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
    recommend_from_live_ratings,
    recommend_similar_by_genre,
)


def _assert_clean_html(at: AppTest) -> None:
    """Memastikan tidak ada blok HTML yang berindentasi code block atau berbaris kosong."""
    for m in at.markdown:
        if "<div" in m.value:
            for line in m.value.splitlines():
                assert not line.startswith("    "), f"Terdeteksi HTML berindentasi code block: {line!r}"
            assert "\n\n" not in m.value, "Blok HTML tidak boleh memiliki baris kosong di tengah."


def test_recommend_and_ncf_live_logic() -> None:
    """Menguji seluruh fungsi rekomendasi termasuk adaptasi NCF dari pola rating baru."""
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

    # Uji adaptasi NCF dari pola rating baru (custom_only & active_user)
    sample_live = {20: 10.0, 5114: 10.0, 11061: 9.0}
    live_custom = recommend_from_live_ratings(sample_live, mode="custom_only", n=10, artifacts=arts)
    assert len(live_custom) == 10, "Mode custom_only harus mengembalikan 10 rekomendasi NCF."
    assert set(live_custom["anime_id"].astype(int)).isdisjoint(set(sample_live.keys())), "Anime yang baru dirating tidak boleh muncul di rekomendasi."

    live_combined = recommend_from_live_ratings(sample_live, user_id=uid, mode="active_user", n=10, artifacts=arts)
    assert len(live_combined) == 10, "Mode active_user harus mengembalikan 10 rekomendasi NCF."
    assert set(live_combined["anime_id"].astype(int)).isdisjoint(set(sample_live.keys())), "Anime yang baru dirating tidak boleh muncul di rekomendasi."


def test_streamlit_app() -> None:
    """Menguji Beranda (Active User + Pola Rating NCF), Halaman Detail, ganti user, & ID tidak valid."""
    arts = load_artifacts()
    valid_ids = active_users(arts[3])
    assert len(valid_ids) >= 2, "Daftar user aktif minimal harus berisi 2 user."
    first_valid_id = valid_ids[0]
    second_valid_id = valid_ids[1]
    top1_aid = int(recommend(first_valid_id, 1, arts).iloc[0]["anime_id"])

    # Uji 1: Beranda default (3 Horizontal Carousel pada tab Active User)
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception, f"Aplikasi error saat startup: {at.exception}"
    assert len(at.error) == 0, f"Muncul pesan error tak terduga: {at.error}"
    assert len(at.dataframe) >= 3, "Tabel detail untuk 3 baris film harus tersedia."
    all_md = "\n".join(m.value for m in at.markdown)
    assert "RAJAKUH" in all_md, "Logo web RAJAKUH harus tampil."
    assert all_md.count('<div class="nf-carousel">') == 3, "Beranda awal harus menampilkan tepat 3 Horizontal Carousel."
    assert "Pilihan Terbaik di Genre Favoritmu" in all_md, "Baris genre favorit harus tampil."
    assert "Pola Rating Kamu → Rekomendasi Langsung Menggunakan Metode NCF" in all_md, "Tab Pola Rating NCF harus tampil."
    assert f"Active User #{first_valid_id}" in all_md, "Identitas Active User default harus tampil."
    assert "TOP #1" in all_md and "TOP #10" in all_md, "Peringkat Top #1 sampai #10 harus tampil."
    _assert_clean_html(at)

    # Uji 2: Beranda dengan pola rating aktif (?r=20:10,5114:10) -> muncul Carousel ke-4 (hasil NCF pola rating)
    at_live = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120)
    at_live.query_params["r"] = "20:10,5114:10,11061:9"
    at_live.run()
    assert not at_live.exception, f"Aplikasi error dengan pola rating: {at_live.exception}"
    live_md = "\n".join(m.value for m in at_live.markdown)
    assert "Anime Disarankan Metode NCF (Berdasarkan Pola Ratingmu)" in live_md, "Carousel NCF pola rating harus tampil."
    assert live_md.count('<div class="nf-carousel">') == 4, "Dengan pola rating aktif, total 4 Horizontal Carousel harus tampil (3 Active User + 1 Pola Rating NCF)."
    _assert_clean_html(at_live)

    # Uji 3: Masuk ke Halaman Detail Anime (?anime=<id>) -> tampil Deskripsi, panel Rating, & Carousel Serupa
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
    assert "Masuk ke Pola Rating NCF Kamu" in detail_md, "Panel beri rating cepat di detail harus tampil."
    assert "Rekomendasi Anime Serupa dengan" in detail_md, "Seksi rekomendasi anime serupa harus tampil."
    assert "nf-carousel" in detail_md, "Anime serupa harus tampil dalam Horizontal Carousel."
    _assert_clean_html(at_detail)

    # Uji 4: Mengganti ke Active User valid kedua
    at.number_input[0].set_value(second_valid_id).run()
    assert not at.exception, f"Aplikasi error saat mengganti user ID: {at.exception}"
    assert len(at.error) == 0, f"Muncul error untuk user valid kedua: {at.error}"
    all_md_2 = "\n".join(m.value for m in at.markdown)
    assert f"Active User #{second_valid_id}" in all_md_2, "User ID kedua harus tampil."

    # Uji 5: User ID tidak valid menghasilkan st.error
    invalid_id = 999999999
    while invalid_id in set(valid_ids):
        invalid_id += 1

    at2 = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120).run()
    at2.number_input[0].set_value(invalid_id).run()
    assert not at2.exception, f"Aplikasi error saat menguji ID tidak valid: {at2.exception}"
    assert len(at2.error) >= 1, "Seharusnya muncul st.error untuk user ID tidak aktif."

    print("Semua pengujian RAJAKUH (Active User + Pola Rating NCF + Detail Film) BERHASIL.")


if __name__ == "__main__":
    test_recommend_and_ncf_live_logic()
    test_streamlit_app()
