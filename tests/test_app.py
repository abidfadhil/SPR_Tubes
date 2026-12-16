"""Pengujian headless antarmuka Streamlit menggunakan AppTest."""

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.recommend import active_users


def test_streamlit_app() -> None:
    """Menguji skenario user ID aktif valid dan user ID tidak valid pada app.py."""
    valid_ids = active_users()
    assert len(valid_ids) > 0, "Daftar user aktif kosong."
    first_valid_id = valid_ids[0]

    # Uji 1: User ID aktif yang valid menghasilkan riwayat dan tabel rekomendasi
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception, f"Aplikasi error saat startup: {at.exception}"

    at.number_input[0].set_value(first_valid_id)
    at.button[0].click().run()
    assert not at.exception, f"Aplikasi error saat menampilkan rekomendasi: {at.exception}"
    assert len(at.error) == 0, f"Muncul pesan error tak terduga: {at.error}"
    assert len(at.dataframe) >= 2, "Tabel riwayat dan rekomendasi harus tampil."

    # Uji 2: User ID tidak valid menghasilkan st.error
    invalid_id = 999999999
    while invalid_id in set(valid_ids):
        invalid_id += 1

    at2 = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120).run()
    at2.number_input[0].set_value(invalid_id)
    at2.button[0].click().run()
    assert not at2.exception, f"Aplikasi error saat menguji ID tidak valid: {at2.exception}"
    assert len(at2.error) >= 1, "Seharusnya muncul st.error untuk user ID tidak aktif."

    print("Semua pengujian AppTest (user valid & tidak valid) BERHASIL.")


if __name__ == "__main__":
    test_streamlit_app()
