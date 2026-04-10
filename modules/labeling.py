"""
modules/labeling.py
====================
Modul pelabelan sentimen otomatis berbasis leksikon.

Algoritma:
    1. Deteksi frasa (phrase) terlebih dahulu — lebih spesifik & akurat
    2. Deteksi kata tunggal (single word) pada sisa teks
    3. Terapkan negasi: membalik skor kata/frasa yang dinegasi
    4. Terapkan intensifier: kalikan skor dengan faktor penguat
    5. Tentukan label berdasarkan skor akhir

Logika negasi:
    "tidak bagus"  → kata "bagus" (+1) dinegasi → skor -1 → negatif
    "tidak buruk"  → kata "buruk" (-1) dinegasi → skor +1 → positif

Logika intensifier:
    "sangat bagus" → skor +1 × 1.5 → skor +1.5 → positif (lebih kuat)

Handle teks pendek:
    Teks hanya berisi kata kunci umum (misal "etanol", "spbu etanol")
    tanpa kata sentimen → skor 0 → netral

Author  : Skripsi Analisis Sentimen Etanol
Version : 2.0
"""

from modules.lexicon import (
    POSITIVE_WORDS,
    NEGATIVE_WORDS,
    POSITIVE_PHRASES,
    NEGATIVE_PHRASES,
    NEGATION_WORDS,
    INTENSIFIER_WORDS,
    INTENSIFIER_MULTIPLIER,
)


def _check_negation(text: str, start_pos: int, window: int = 4) -> bool:
    """
    Cek apakah kata/frasa di posisi tertentu didahului kata negasi.

    Mencari ke kiri dari start_pos hingga sejauh `window` kata.

    Parameters
    ----------
    text : str
        Teks lengkap (sudah lowercase).
    start_pos : int
        Indeks karakter awal kata/frasa yang dievaluasi.
    window : int
        Jumlah kata ke kiri yang diperiksa (default 4).

    Returns
    -------
    bool
        True jika ada kata negasi dalam window.
    """
    # Ambil substring sebelum kata/frasa, potong jadi token
    prefix = text[:start_pos].split()

    # Periksa window kata terakhir sebelum posisi
    prefix_window = prefix[-window:]

    for neg in NEGATION_WORDS:
        if neg in prefix_window:
            return True

    return False


def _check_intensifier(text: str, start_pos: int, window: int = 3) -> bool:
    """
    Cek apakah kata/frasa di posisi tertentu didahului intensifier.

    Parameters
    ----------
    text : str
        Teks lengkap.
    start_pos : int
        Indeks karakter awal kata/frasa.
    window : int
        Jumlah kata ke kiri yang diperiksa (default 3).

    Returns
    -------
    bool
        True jika ada intensifier dalam window.
    """
    prefix = text[:start_pos].split()
    prefix_window = prefix[-window:]

    for intensifier in INTENSIFIER_WORDS:
        # Intensifier bisa berupa frasa ("luar biasa"), jadi cek di string
        prefix_str = " ".join(prefix_window)
        if intensifier in prefix_str:
            return True

    return False


def calculate_sentiment_score(text: str) -> float:
    """
    Hitung skor sentimen teks berdasarkan leksikon.

    Urutan evaluasi:
        1. Frasa positif (POSITIVE_PHRASES)
        2. Frasa negatif (NEGATIVE_PHRASES)
        3. Kata positif tunggal (POSITIVE_WORDS)
        4. Kata negatif tunggal (NEGATIVE_WORDS)

    Setiap kecocokan diperiksa negasi dan intensifier-nya.

    Parameters
    ----------
    text : str
        Teks bersih (hasil preprocessing).

    Returns
    -------
    float
        Skor sentimen (positif = positif, negatif = negatif, 0 = netral).
    """
    score = 0.0

    # Simpan posisi karakter yang sudah terhitung (hindari double-count)
    counted_positions = set()

    # -----------------------------------------------------------------------
    # TAHAP 1: Cek frasa positif (prioritas utama)
    # -----------------------------------------------------------------------
    for phrase in POSITIVE_PHRASES:
        pos = text.find(phrase)
        if pos == -1:
            continue  # frasa tidak ditemukan

        # Hindari double-count pada posisi yang sama
        if pos in counted_positions:
            continue

        # Tentukan skor dasar frasa: +2 (lebih kuat dari single word)
        base_score = 2.0

        # Cek negasi → balik skor
        if _check_negation(text, pos):
            base_score *= -1

        # Cek intensifier → perkuat skor
        if _check_intensifier(text, pos):
            base_score *= INTENSIFIER_MULTIPLIER

        score += base_score
        counted_positions.add(pos)

    # -----------------------------------------------------------------------
    # TAHAP 2: Cek frasa negatif (prioritas utama)
    # -----------------------------------------------------------------------
    for phrase in NEGATIVE_PHRASES:
        pos = text.find(phrase)
        if pos == -1:
            continue

        if pos in counted_positions:
            continue

        base_score = -2.0  # frasa negatif bernilai -2

        # Cek negasi → balik skor (jadi positif)
        if _check_negation(text, pos):
            base_score *= -1

        # Cek intensifier
        if _check_intensifier(text, pos):
            base_score *= INTENSIFIER_MULTIPLIER

        score += base_score
        counted_positions.add(pos)

    # -----------------------------------------------------------------------
    # TAHAP 3: Cek kata positif tunggal
    # (hanya jika kata tidak masuk dalam frasa yang sudah dihitung)
    # -----------------------------------------------------------------------
    words = text.split()
    for i, word in enumerate(words):
        if word in POSITIVE_WORDS:
            # Cek apakah kata ini bagian dari frasa yang sudah dihitung
            word_pos = text.find(word)
            if word_pos in counted_positions:
                continue

            base_score = 1.0

            if _check_negation(text, word_pos):
                base_score *= -1

            if _check_intensifier(text, word_pos):
                base_score *= INTENSIFIER_MULTIPLIER

            score += base_score

    # -----------------------------------------------------------------------
    # TAHAP 4: Cek kata negatif tunggal
    # -----------------------------------------------------------------------
    for i, word in enumerate(words):
        if word in NEGATIVE_WORDS:
            word_pos = text.find(word)
            if word_pos in counted_positions:
                continue

            base_score = -1.0

            if _check_negation(text, word_pos):
                base_score *= -1

            if _check_intensifier(text, word_pos):
                base_score *= INTENSIFIER_MULTIPLIER

            score += base_score

    return round(score, 2)


def determine_label(score: float) -> str:
    """
    Tentukan label sentimen berdasarkan skor numerik.

    Threshold:
        score > 0  → "positif"
        score < 0  → "negatif"
        score == 0 → "netral"

    Parameters
    ----------
    score : float
        Skor sentimen dari calculate_sentiment_score().

    Returns
    -------
    str
        Label: "positif" | "negatif" | "netral"
    """
    if score > 0:
        return "positif"
    elif score < 0:
        return "negatif"
    else:
        return "netral"


def label_text(text: str) -> dict:
    """
    Fungsi utama labeling: hitung skor dan tentukan label.

    Parameters
    ----------
    text : str
        Teks bersih (sudah melalui preprocessing).

    Returns
    -------
    dict
        {
          "sentiment_score": float,
          "label": str
        }
    """
    score = calculate_sentiment_score(text)
    label = determine_label(score)

    return {
        "sentiment_score": score,
        "label": label,
    }
