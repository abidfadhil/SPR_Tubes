"""Pengujian headless antarmuka RAJAKUH (Beranda 3 Carousel + Detail Film Rating Bintang -> NCF)."""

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
    """Menguji seluruh fungsi rekomendasi termasuk adaptasi NCF dari rating bintang."""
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

    live_custom = recommend_from_live_ratings({target_aid: 10.0}, mode="custom_only", n=10, artifacts=arts)
    assert len(live_custom) == 10, "Adaptasi NCF dari rating bintang harus mengembalikan 10 rekomendasi."
    assert target_aid not in set(live_custom["anime_id"].astype(int)), "Anime yang baru dirating tidak boleh muncul ulang."


def test_streamlit_app() -> None:
    """Menguji Beranda (tanpa tab, 3 Carousel), Halaman Detail Rating Bintang -> NCF, ganti user, & ID tidak valid."""
    arts = load_artifacts()
    valid_ids = active_users(arts[3])
    assert len(valid_ids) >= 2, "Daftar user aktif minimal harus berisi 2 user."
    first_valid_id = valid_ids[0]
    second_valid_id = valid_ids[1]
    top1_aid = int(recommend(first_valid_id, 1, arts).iloc[0]["anime_id"])

    # Uji 1: Beranda bersih tanpa tab tambahan, menampilkan 3 Horizontal Carousel
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception, f"Aplikasi error saat startup: {at.exception}"
    assert len(at.error) == 0, f"Muncul pesan error tak terduga: {at.error}"
    assert len(at.tabs) == 0, "Beranda tidak boleh memiliki tab terpisah."
    assert len(at.dataframe) >= 3, "Tabel detail untuk 3 baris film harus tersedia."
    all_md = "\n".join(m.value for m in at.markdown)
    assert "RAJAKUH" in all_md, "Logo web RAJAKUH harus tampil."
    assert all_md.count('<div class="nf-carousel">') == 3, "Beranda harus menampilkan tepat 3 Horizontal Carousel."
    assert "Pilihan Terbaik di Genre Favoritmu" in all_md, "Baris genre favorit harus tampil."
    assert f"Active User #{first_valid_id}" in all_md, "Identitas Active User default harus tampil."
    assert "TOP #1" in all_md and "TOP #10" in all_md, "Peringkat Top #1 sampai #10 harus tampil."
    _assert_clean_html(at)

    # Uji 2: Halaman Detail Anime (?anime=<id>) -> rating bintang (bukan slider) + klik 5★ memunculkan NCF langsung di bawahnya
    at_detail = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120)
    at_detail.query_params["anime"] = str(top1_aid)
    at_detail.query_params["user"] = str(first_valid_id)
    at_detail.query_params["top_n"] = "10"
    at_detail.run()
    assert not at_detail.exception, f"Halaman detail error: {at_detail.exception}"
    assert len(at_detail.slider) == 0, "Halaman detail harus memakai bintang, bukan slider/lane."
    detail_md_before = "\n".join(m.value for m in at_detail.markdown)
    assert "Detail Anime • RAJAKUH" in detail_md_before, "Banner detail anime harus tampil."
    assert "Deskripsi / Sinopsis" in detail_md_before, "Deskripsi / Sinopsis harus tampil."
    assert "Beri Rating Bintang untuk" in detail_md_before, "Fitur rating bintang di bawah deskripsi harus tampil."
    assert detail_md_before.count('<div class="nf-carousel">') == 1, "Sebelum rating bintang, tampil 1 carousel (Anime Serupa)."
    _assert_clean_html(at_detail)

    # Simulasi klik bintang 5★ di bawah deskripsi -> langsung muncul Horizontal Carousel NCF di bawahnya
    at_detail.session_state[f"detail_star_{top1_aid}"] = 4  # 0-indexed -> 5 bintang
    at_detail.run()
    assert not at_detail.exception, f"Error setelah klik rating bintang: {at_detail.exception}"
    detail_md_after = "\n".join(m.value for m in at_detail.markdown)
    assert "★★★★★ (5/5 — Sangat Suka!)" in detail_md_after, "Status rating 5 bintang harus tampil."
    assert "Rekomendasi Anime Metode NCF (Berdasarkan Rating Bintangmu)" in detail_md_after, "Carousel NCF harus langsung muncul di bawah bintang."
    assert detail_md_after.count('<div class="nf-carousel">') == 2, "Setelah rating bintang, tampil 2 carousel (NCF + Anime Serupa)."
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

    print("Semua pengujian RAJAKUH (Beranda 3 Carousel + Detail Rating Bintang -> NCF) BERHASIL.")


if __name__ == "__main__":
    test_recommend_and_ncf_live_logic()
    test_streamlit_app()
