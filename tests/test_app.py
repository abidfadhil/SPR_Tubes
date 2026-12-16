"""Pengujian headless antarmuka Streamlit bergaya Netflix menggunakan AppTest."""

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.recommend import active_users


def test_streamlit_app() -> None:
    """Menguji tampilan awal user aktif, ganti user aktif, dan user ID tidak valid."""
    valid_ids = active_users()
    assert len(valid_ids) >= 2, "Daftar user aktif minimal harus berisi 2 user."
    first_valid_id = valid_ids[0]
    second_valid_id = valid_ids[1]

    # Uji 1: Startup otomatis memuat Active User pertama dengan Top 1-10 ala Netflix
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception, f"Aplikasi error saat startup: {at.exception}"
    assert len(at.error) == 0, f"Muncul pesan error tak terduga: {at.error}"
    assert len(at.dataframe) >= 2, "Tabel detail rekomendasi dan riwayat harus tersedia."
    all_md = "\n".join(m.value for m in at.markdown)
    assert f"Active User #{first_valid_id}" in all_md, "Identitas Active User default harus tampil."
    assert "TOP #1" in all_md and "TOP #10" in all_md, "Peringkat Top #1 sampai #10 harus tampil."
    for m in at.markdown:
        if "<div" in m.value:
            for line in m.value.splitlines():
                assert not line.startswith("    "), f"Terdeteksi HTML berindentasi code block: {line!r}"
            assert "\n\n" not in m.value, "Blok HTML tidak boleh memiliki baris kosong di tengah."

    # Uji 2: Mengganti ke Active User valid kedua
    at.number_input[0].set_value(second_valid_id).run()
    assert not at.exception, f"Aplikasi error saat mengganti user ID: {at.exception}"
    assert len(at.error) == 0, f"Muncul error untuk user valid kedua: {at.error}"
    all_md_2 = "\n".join(m.value for m in at.markdown)
    assert f"Active User #{second_valid_id}" in all_md_2, "User ID kedua harus tampil."

    # Uji 3: User ID tidak valid menghasilkan st.error
    invalid_id = 999999999
    while invalid_id in set(valid_ids):
        invalid_id += 1

    at2 = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120).run()
    at2.number_input[0].set_value(invalid_id).run()
    assert not at2.exception, f"Aplikasi error saat menguji ID tidak valid: {at2.exception}"
    assert len(at2.error) >= 1, "Seharusnya muncul st.error untuk user ID tidak aktif."

    print("Semua pengujian AppTest Netflix UI (default, ganti user valid, & tidak valid) BERHASIL.")


if __name__ == "__main__":
    test_streamlit_app()
