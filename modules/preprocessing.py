"""
modules/preprocessing.py
=========================
Modul preprocessing teks untuk analisis sentimen.
Melakukan pembersihan teks sebelum proses labeling dan training.

Author  : Skripsi Analisis Sentimen Etanol
Version : 2.0
"""

import re


def clean_text(text: str) -> str:
    """
    Membersihkan teks mentah menjadi teks siap proses.

    Tahapan:
        1. Konversi ke string (antisipasi nilai NaN / numerik)
        2. Case folding → huruf kecil semua
        3. Hapus URL (http / https / www)
        4. Hapus mention Twitter (@username)
        5. Hapus hashtag (#kata)
        6. Hapus karakter non-alfabet (angka, tanda baca, emoji)
        7. Normalisasi spasi berlebih

    Parameters
    ----------
    text : str
        Teks mentah dari kolom dataset.

    Returns
    -------
    str
        Teks bersih siap digunakan untuk labeling dan TF-IDF.
    """

    # --- 1. Pastikan bertipe string ---
    text = str(text)

    # --- 2. Case folding: semua huruf kecil ---
    text = text.lower()

    # --- 3. Hapus URL ---
    text = re.sub(r"http\S+|www\.\S+", "", text)

    # --- 4. Hapus mention Twitter ---
    text = re.sub(r"@\w+", "", text)

    # --- 5. Hapus hashtag ---
    text = re.sub(r"#\w+", "", text)

    # --- 6. Hapus karakter selain huruf dan spasi ---
    text = re.sub(r"[^a-z\s]", "", text)

    # --- 7. Normalisasi spasi: hapus spasi ganda ---
    text = re.sub(r"\s+", " ", text).strip()

    return text
