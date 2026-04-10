"""
modules/modeling.py
====================
Modul training model klasifikasi sentimen.

Pipeline:
    1. TF-IDF Vectorization (mengubah teks → vektor numerik)
    2. Train/Test Split (80% train, 20% test)
    3. Training Naive Bayes Multinomial
    4. Evaluasi akurasi & classification report

Metode:
    Naive Bayes Multinomial dipilih karena:
    - Cocok untuk klasifikasi teks dengan TF-IDF
    - Ringan dan cepat (sesuai untuk dataset ±2000 data)
    - Interpretable (bisa dilihat top kata per kelas)
    - Standar akademik untuk skripsi NLP

Author  : Skripsi Analisis Sentimen Etanol
Version : 2.0
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


def train_model(texts: list, labels: list) -> dict:
    """
    Melatih model Naive Bayes dengan TF-IDF.

    Parameters
    ----------
    texts : list[str]
        Daftar teks bersih (kolom clean_text).
    labels : list[str]
        Daftar label sentimen (kolom label).

    Returns
    -------
    dict
        Berisi:
        - "model"       : MultinomialNB terlatih
        - "vectorizer"  : TfidfVectorizer terlatih
        - "accuracy"    : float (akurasi pada data test)
        - "report"      : str  (classification report)
        - "X_test"      : sparse matrix (untuk evaluasi lanjutan)
        - "y_test"      : list (label asli data test)
    """

    # --- 1. TF-IDF Vectorization ---
    # max_features=5000: batasi kosakata agar model tidak overfit
    # ngram_range=(1,2): tangkap bigram (frasa 2 kata) selain unigram
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        sublinear_tf=True,  # gunakan log(tf) untuk mengurangi dominasi kata sangat sering
    )

    X = vectorizer.fit_transform(texts)
    y = np.array(labels)

    # --- 2. Train/Test Split ---
    # test_size=0.2 → 80% train, 20% test
    # stratify=y → jaga proporsi kelas di train dan test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # --- 3. Training Naive Bayes Multinomial ---
    # alpha=1.0 → Laplace smoothing (default, mencegah probabilitas 0)
    model = MultinomialNB(alpha=1.0)
    model.fit(X_train, y_train)

    # --- 4. Evaluasi ---
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)

    return {
        "model": model,
        "vectorizer": vectorizer,
        "accuracy": accuracy,
        "report": report,
        "X_test": X_test,
        "y_test": y_test.tolist(),
    }


def get_top_words(model: MultinomialNB, vectorizer: TfidfVectorizer, n: int = 15) -> dict:
    """
    Ambil top N kata berpengaruh untuk setiap kelas sentimen.

    Menggunakan feature_log_prob_ dari Naive Bayes:
    nilai lebih tinggi = kata lebih sering muncul di kelas tersebut.

    Parameters
    ----------
    model : MultinomialNB
        Model terlatih.
    vectorizer : TfidfVectorizer
        Vectorizer terlatih (untuk mendapatkan nama fitur).
    n : int
        Jumlah top kata per kelas (default 15).

    Returns
    -------
    dict
        { "nama_kelas": [("kata", skor), ...], ... }
    """
    feature_names = vectorizer.get_feature_names_out()
    top_words = {}

    for i, class_label in enumerate(model.classes_):
        # Log-probabilitas per fitur untuk kelas ini
        log_probs = model.feature_log_prob_[i]

        # Ambil indeks N teratas
        top_indices = log_probs.argsort()[-n:][::-1]

        # Pasangkan kata dengan skornya
        top_words[class_label] = [
            (feature_names[j], round(log_probs[j], 4))
            for j in top_indices
        ]

    return top_words
