"""Pengujian headless antarmuka Streamlit Rajakuh (Netflix UI + Rating Bintang & Genre Serupa)."""

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.recommend import active_users, load_artifacts, recommend, recommend_similar_by_genre


def _assert_clean_html(at: AppTest) -> None:
    """Memastikan tidak ada blok HTML yang berindentasi code block atau berbaris kosong."""
    for m in at.markdown:
        if "<div" in m.value:
            for line in m.value.splitlines():
                assert not line.startswith("    "), f"Terdeteksi HTML berindentasi code block: {line!r}"
            assert "\n\n" not in m.value, "Blok HTML tidak boleh memiliki baris kosong di tengah."


def test_similar_by_genre_logic() -> None:
    """Menguji fungsi recommend_similar_by_genre untuk rating tinggi (5★) dan rendah (2★)."""
    arts = load_artifacts()
    uid = active_users(arts[3])[0]
    top_rec = recommend(uid, 1, arts)
    target_aid = int(top_rec.iloc[0]["anime_id"])

    sim_high = recommend_similar_by_genre(target_aid, user_id=uid, stars=5, n=10, artifacts=arts)
    assert len(sim_high) == 10, "Harus mengembalikan 10 anime serupa untuk rating 5 bintang."
    assert target_aid not in set(sim_high["anime_id"].astype(int)), "Anime sumber tidak boleh muncul ulang."
    assert (sim_high["genre_match_pct"] > 0).all(), "Anime serupa (5★) harus memiliki kecocokan genre > 0%."

    sim_low = recommend_similar_by_genre(target_aid, user_id=uid, stars=2, n=10, artifacts=arts)
    assert len(sim_low) == 10, "Harus mengembalikan 10 alternatif untuk rating 2 bintang."
    assert target_aid not in set(sim_low["anime_id"].astype(int)), "Anime sumber tidak boleh muncul ulang."


def test_streamlit_app() -> None:
    """Menguji tampilan awal, rating bintang -> anime serupa, ganti user valid, dan ID tidak valid."""
    valid_ids = active_users()
    assert len(valid_ids) >= 2, "Daftar user aktif minimal harus berisi 2 user."
    first_valid_id = valid_ids[0]
    second_valid_id = valid_ids[1]

    # Uji 1: Startup otomatis memuat RAJAKUH & Active User pertama dengan Top 1-10
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception, f"Aplikasi error saat startup: {at.exception}"
    assert len(at.error) == 0, f"Muncul pesan error tak terduga: {at.error}"
    assert len(at.dataframe) >= 2, "Tabel detail rekomendasi dan riwayat harus tersedia."
    all_md = "\n".join(m.value for m in at.markdown)
    assert "RAJAKUH" in all_md, "Logo web RAJAKUH harus tampil."
    assert f"Active User #{first_valid_id}" in all_md, "Identitas Active User default harus tampil."
    assert "TOP #1" in all_md and "TOP #10" in all_md, "Peringkat Top #1 sampai #10 harus tampil."
    _assert_clean_html(at)

    # Uji 2: Simulasi klik rating bintang 5★ pada anime terpilih -> memunculkan rak anime serupa genre
    selected_aid = int(at.selectbox[0].value)
    at.session_state[f"star_feedback_{selected_aid}"] = 4  # 0-indexed -> 5 bintang
    at.run()
    assert not at.exception, f"Aplikasi error setelah memberi rating bintang: {at.exception}"
    assert len(at.error) == 0, f"Muncul error setelah rating bintang: {at.error}"
    all_md_rated = "\n".join(m.value for m in at.markdown)
    assert "Karena Kamu Memberi ★★★★★ (5/5)" in all_md_rated, "Header rak anime serupa setelah rating 5★ harus tampil."
    assert "Cocok" in all_md_rated, "Badge persentase kecocokan genre harus tampil."
    assert len(at.dataframe) >= 3, "Tabel detail anime serupa harus ikut tersedia."
    _assert_clean_html(at)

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

    print("Semua pengujian (logika genre serupa + AppTest UI Rajakuh + rating bintang) BERHASIL.")


if __name__ == "__main__":
    test_similar_by_genre_logic()
    test_streamlit_app()
