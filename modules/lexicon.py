"""
modules/lexicon.py
==================
Leksikon Bahasa Indonesia untuk analisis sentimen topik etanol / BBM.

Berisi kumpulan kata dan frasa positif/negatif yang relevan dengan
konteks bahan bakar etanol, performa mesin, harga, dan lingkungan.

Desain:
    - PHRASE dievaluasi LEBIH DULU dari single word
      (frasa lebih spesifik → akurasi lebih tinggi)
    - Kata negasi dan intensifier didefinisikan secara terpisah
      agar bisa dikomposisikan secara fleksibel

Author  : Skripsi Analisis Sentimen Etanol
Version : 2.0
"""

# ===========================================================================
# SINGLE WORD LEXICON
# ===========================================================================

POSITIVE_WORDS = [
    # Kualitas umum
    "bagus", "baik", "mantap", "keren", "hebat", "canggih",
    "andal", "optimal", "prima", "unggul",

    # Performa & efisiensi
    "efisien", "hemat", "bertenaga", "kencang", "responsif",
    "lancar", "stabil", "konsisten", "irit",

    # Harga & ekonomi
    "murah", "terjangkau", "ekonomis", "menguntungkan", "laba",
    "untung", "profit", "investasi",

    # Emosi positif pengguna
    "puas", "senang", "suka", "cinta", "bangga", "nyaman",
    "aman", "terpercaya",

    # Lingkungan
    "bersih", "hijau", "alami", "ramah", "berkelanjutan",
    "terbarukan", "eco",

    # Distribusi & ketersediaan
    "tersedia", "mudah", "cepat", "siap",
]

NEGATIVE_WORDS = [
    # Kerusakan & masalah teknis
    "rusak", "macet", "seret", "bocor", "jebol", "aus",
    "korosi", "kerak", "endapan", "overheat",

    # Kualitas buruk
    "buruk", "jelek", "parah", "payah", "lemah", "loyo",
    "boros", "tidak efisien",

    # Harga & ekonomi negatif
    "mahal", "naik", "selangit", "melambung", "lonjakan",
    "rugi", "merugi", "kerugian",

    # Emosi negatif
    "kecewa", "kesal", "marah", "benci", "kapok", "jera",
    "khawatir", "takut", "curiga",

    # Keluhan distribusi
    "langka", "kosong", "habis", "antri", "antre", "susah",
    "sulit", "lambat", "lama",

    # Lingkungan negatif
    "kotor", "polusi", "cemaran", "pencemaran", "berbahaya",
    "beracun", "toksik",

    # Keraguan & penolakan
    "gagal", "tolak", "menolak", "ragu", "skeptis",
]

# ===========================================================================
# MULTI-WORD PHRASE LEXICON
# (dievaluasi LEBIH DULU karena lebih spesifik)
# ===========================================================================

POSITIVE_PHRASES = [
    # Performa mesin positif
    "mesin halus",
    "mesin lancar",
    "mesin responsif",
    "tenaga mesin bagus",
    "performa bagus",
    "performa meningkat",
    "tarikan bagus",
    "tarikan kuat",
    "akselerasi bagus",

    # Lingkungan positif
    "ramah lingkungan",
    "tidak berpolusi",
    "rendah emisi",
    "emisi rendah",
    "gas buang bersih",
    "ramah alam",

    # Harga positif
    "harga terjangkau",
    "harga murah",
    "lebih irit",
    "lebih hemat",
    "hemat bahan bakar",

    # Pengalaman positif
    "enak dipakai",
    "nyaman digunakan",
    "mudah didapat",
    "mudah ditemukan",
    "stok tersedia",
]

NEGATIVE_PHRASES = [
    # Kerusakan mesin (paling kritis untuk topik ini)
    "mesin rusak",
    "mesin mati",
    "mesin overheat",
    "mesin jebol",
    "mesin macet",
    "mesin cepat panas",
    "mesin tidak bertenaga",
    "mesin seret",
    "mesin bermasalah",
    "kerusakan mesin",

    # Tarikan negatif
    "tarik mesin turun",
    "tarikan lemah",
    "tarikan loyo",
    "akselerasi lemah",
    "tenaga mesin turun",
    "performa turun",
    "performa menurun",

    # Masalah bahan bakar
    "boros bahan bakar",
    "konsumsi bahan bakar tinggi",
    "boros bensin",
    "boros bbm",
    "irit palsu",

    # Masalah komponen
    "karet bocor",
    "seal bocor",
    "tangki bocor",
    "selang bocor",
    "korosi komponen",
    "komponen rusak",

    # Distribusi negatif
    "stok habis",
    "stok kosong",
    "langka di",
    "susah dicari",
    "susah didapat",
    "tidak tersedia",
    "antri panjang",

    # Harga negatif
    "harga naik",
    "harga mahal",
    "harga melambung",
    "harga tidak terjangkau",

    # Lingkungan negatif
    "tidak ramah lingkungan",
    "merusak lingkungan",
    "menimbulkan polusi",
]

# ===========================================================================
# KATA NEGASI
# (membalik polaritas kata/frasa yang mengikutinya)
# ===========================================================================

NEGATION_WORDS = [
    "tidak", "tak", "bukan", "belum", "jangan",
    "tanpa", "anti", "kurang",
]

# ===========================================================================
# KATA INTENSIFIER
# (memperkuat skor sentimen: score × INTENSIFIER_MULTIPLIER)
# ===========================================================================

INTENSIFIER_WORDS = [
    "sangat", "banget", "sekali", "amat", "super",
    "benar", "betul", "sungguh", "jauh lebih", "jauh",
    "ekstrem", "luar biasa",
]

# Faktor pengali untuk intensifier
INTENSIFIER_MULTIPLIER = 1.5
