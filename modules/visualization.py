"""
modules/visualization.py
=========================
Modul visualisasi untuk analisis sentimen.

Menyediakan fungsi-fungsi untuk membuat chart yang ditampilkan
di dashboard Streamlit.

Library: Matplotlib (untuk kontrol penuh atas tampilan chart)

Author  : Skripsi Analisis Sentimen Etanol
Version : 2.0
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
import numpy as np


# Palet warna konsisten (soft & profesional)
COLOR_PALETTE = {
    "positif": "#4CAF50",   # hijau
    "negatif": "#F44336",   # merah
    "netral":  "#2196F3",   # biru
    "default": "#9E9E9E",   # abu
}


def plot_sentiment_distribution(label_series: pd.Series) -> plt.Figure:
    """
    Buat bar chart distribusi label sentimen.

    Parameters
    ----------
    label_series : pd.Series
        Kolom label dari DataFrame.

    Returns
    -------
    plt.Figure
        Objek Figure matplotlib siap ditampilkan di Streamlit.
    """
    counts = label_series.value_counts()

    # Urutkan: positif, netral, negatif
    order = [l for l in ["positif", "netral", "negatif"] if l in counts.index]
    counts = counts.reindex(order)

    colors = [COLOR_PALETTE.get(l, COLOR_PALETTE["default"]) for l in counts.index]

    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor("#F8F9FA")
    ax.set_facecolor("#F8F9FA")

    bars = ax.bar(counts.index, counts.values, color=colors, width=0.5, edgecolor="white", linewidth=1.5)

    # Label nilai di atas bar
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 5,
            f"{int(height):,}",
            ha="center", va="bottom",
            fontsize=12, fontweight="bold", color="#333333",
        )

    ax.set_title("Distribusi Label Sentimen", fontsize=14, fontweight="bold", pad=15, color="#333333")
    ax.set_xlabel("Label Sentimen", fontsize=11, color="#555555")
    ax.set_ylabel("Jumlah Data", fontsize=11, color="#555555")
    ax.tick_params(colors="#555555")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, counts.max() * 1.18)

    plt.tight_layout()
    return fig


def plot_top_words(top_words_dict: dict) -> dict:
    """
    Buat bar chart horizontal top kata per kelas sentimen.

    Parameters
    ----------
    top_words_dict : dict
        Output dari modeling.get_top_words():
        { "nama_kelas": [("kata", skor), ...] }

    Returns
    -------
    dict
        { "nama_kelas": plt.Figure }
    """
    figures = {}

    for label, word_score_pairs in top_words_dict.items():
        words  = [p[0] for p in word_score_pairs]
        scores = [p[1] for p in word_score_pairs]

        color = COLOR_PALETTE.get(label, COLOR_PALETTE["default"])

        fig, ax = plt.subplots(figsize=(7, 5))
        fig.patch.set_facecolor("#F8F9FA")
        ax.set_facecolor("#F8F9FA")

        y_pos = np.arange(len(words))
        ax.barh(y_pos, scores, color=color, alpha=0.85, edgecolor="white")

        ax.set_yticks(y_pos)
        ax.set_yticklabels(words, fontsize=10, color="#333333")
        ax.invert_yaxis()  # kata teratas di atas

        ax.set_title(f"Top Kata — Kelas: {label.capitalize()}", fontsize=13,
                     fontweight="bold", pad=12, color="#333333")
        ax.set_xlabel("Log-Probabilitas TF-IDF", fontsize=10, color="#555555")
        ax.tick_params(colors="#555555")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        plt.tight_layout()
        figures[label] = fig

    return figures


def plot_score_histogram(score_series: pd.Series) -> plt.Figure:
    """
    Histogram distribusi skor sentimen numerik.

    Parameters
    ----------
    score_series : pd.Series
        Kolom sentiment_score dari DataFrame.

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=(7, 3.5))
    fig.patch.set_facecolor("#F8F9FA")
    ax.set_facecolor("#F8F9FA")

    ax.hist(score_series, bins=20, color="#2196F3", edgecolor="white", alpha=0.85)
    ax.axvline(0, color="#F44336", linestyle="--", linewidth=1.5, label="Batas Netral (0)")

    ax.set_title("Distribusi Skor Sentimen", fontsize=13, fontweight="bold", color="#333333")
    ax.set_xlabel("Skor Sentimen", fontsize=10, color="#555555")
    ax.set_ylabel("Frekuensi", fontsize=10, color="#555555")
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    return fig
