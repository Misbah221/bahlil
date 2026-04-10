"""
app.py
=======
Dashboard Analisis Sentimen Berbasis Leksikon + Naive Bayes
Topik: Etanol sebagai Bahan Bakar Kendaraan

Struktur UI:
    Sidebar  : Upload dataset, pilih kolom
    Main     :
        1. Header & deskripsi
        2. Preview dataset
        3. Preprocessing
        4. Auto-labeling
        5. Distribusi sentimen
        6. Training model
        7. Hasil model (akurasi + top kata)
        8. Download CSV

Framework  : Streamlit
Model      : Naive Bayes Multinomial + TF-IDF
Bahasa     : Indonesia

Author  : Skripsi Analisis Sentimen Etanol
Version : 2.0
"""

import os
import streamlit as st
import pandas as pd

# ---- Impor modul internal ----
from modules.preprocessing import clean_text
from modules.labeling import label_text
from modules.modeling import train_model, get_top_words
from modules.visualization import (
    plot_sentiment_distribution,
    plot_top_words,
    plot_score_histogram,
)

# ===========================================================================
# KONFIGURASI HALAMAN
# ===========================================================================

st.set_page_config(
    page_title="Analisis Sentimen Etanol",
    page_icon="⚗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Muat CSS kustom
css_path = os.path.join(os.path.dirname(__file__), "assets", "style.css")
if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Buat folder outputs jika belum ada
os.makedirs("outputs", exist_ok=True)

# ===========================================================================
# SESSION STATE — menyimpan data antar interaksi
# ===========================================================================

if "df" not in st.session_state:
    st.session_state.df = None          # DataFrame asli

if "df_processed" not in st.session_state:
    st.session_state.df_processed = None  # setelah preprocessing

if "df_labeled" not in st.session_state:
    st.session_state.df_labeled = None    # setelah auto-labeling

if "model_result" not in st.session_state:
    st.session_state.model_result = None  # hasil training

if "text_col" not in st.session_state:
    st.session_state.text_col = None      # kolom teks yang dipilih

# ===========================================================================
# SIDEBAR — Upload & Konfigurasi
# ===========================================================================

with st.sidebar:
    st.markdown("## ⚗️ Analisis Sentimen")
    st.markdown("**Etanol sebagai BBM**")
    st.markdown("---")

    st.markdown("### 📂 Upload Dataset")
    uploaded_file = st.file_uploader(
        "Format: CSV",
        type=["csv"],
        help="Upload file CSV yang berisi kolom teks ulasan/komentar.",
    )

    if uploaded_file is not None:
        # Baca dataset
        df_raw = pd.read_csv(uploaded_file)
        st.session_state.df = df_raw

        st.success(f"✅ Dataset dimuat: **{len(df_raw):,} baris**")

        st.markdown("### 🗂️ Pilih Kolom Teks")
        text_col = st.selectbox(
            "Kolom teks yang akan dianalisis:",
            options=df_raw.columns.tolist(),
            help="Pilih kolom yang berisi teks komentar/ulasan.",
        )
        st.session_state.text_col = text_col

    st.markdown("---")
    st.markdown("### ℹ️ Panduan")
    st.markdown("""
1. Upload dataset CSV
2. Pilih kolom teks
3. Klik **Preprocessing**
4. Klik **Auto-Label**
5. Klik **Training Model**
6. Download hasil CSV
    """)
    st.markdown("---")
    st.caption("Skripsi · Analisis Sentimen · 2025")

# ===========================================================================
# MAIN CONTENT
# ===========================================================================

# ── 1. HEADER ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>⚗️ Analisis Sentimen Etanol sebagai BBM</h1>
    <p>
        Dashboard analisis sentimen otomatis berbasis <strong>Leksikon Bahasa Indonesia</strong>
        dan model klasifikasi <strong>Naive Bayes Multinomial</strong> dengan TF-IDF.
        Dataset: komentar/ulasan terkait etanol sebagai bahan bakar kendaraan.
    </p>
</div>
""", unsafe_allow_html=True)

# Guard: henti jika belum upload
if st.session_state.df is None:
    st.info("👈 Silakan **upload dataset CSV** terlebih dahulu melalui sidebar.")
    st.stop()

df = st.session_state.df
text_col = st.session_state.text_col

# ── 2. PREVIEW DATASET ─────────────────────────────────────────────────────
with st.container():
    st.markdown("### 📋 Preview Dataset")

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Total Baris", f"{len(df):,}")
    col_b.metric("Total Kolom", f"{len(df.columns)}")
    col_c.metric("Kolom Teks", text_col)

    st.dataframe(df.head(10), use_container_width=True)

st.markdown("---")

# ── 3. PREPROCESSING ───────────────────────────────────────────────────────
with st.container():
    st.markdown("### 🔧 Preprocessing Teks")
    st.markdown("""
    Proses pembersihan teks:
    - Case folding (huruf kecil)
    - Hapus URL, mention, hashtag
    - Hapus karakter non-alfabet
    """)

    if st.button("▶ Jalankan Preprocessing", key="btn_preprocess"):
        with st.spinner("Memproses teks..."):
            df_proc = df.copy()
            df_proc["clean_text"] = df_proc[text_col].apply(clean_text)
            st.session_state.df_processed = df_proc

        st.success(f"✅ Preprocessing selesai untuk **{len(df_proc):,}** baris.")

    if st.session_state.df_processed is not None:
        df_proc = st.session_state.df_processed
        st.dataframe(
            df_proc[[text_col, "clean_text"]].head(10),
            use_container_width=True,
        )

st.markdown("---")

# Guard: harus preprocessing dulu
if st.session_state.df_processed is None:
    st.warning("⚠️ Jalankan **Preprocessing** terlebih dahulu.")
    st.stop()

df_proc = st.session_state.df_processed

# ── 4. AUTO-LABELING ───────────────────────────────────────────────────────
with st.container():
    st.markdown("### 🏷️ Auto-Labeling dengan Leksikon")
    st.markdown("""
    Algoritma labeling:
    - **Prioritas frasa** (phrase) > kata tunggal
    - Support **negasi**: *tidak bagus* → negatif, *tidak buruk* → positif
    - Support **intensifier**: *sangat bagus* → skor lebih tinggi
    - Teks pendek tanpa kata sentimen → **netral**
    """)

    if st.button("▶ Jalankan Auto-Label", key="btn_label"):
        with st.spinner("Melabeli data..."):
            results = df_proc["clean_text"].apply(label_text)
            df_labeled = df_proc.copy()
            df_labeled["sentiment_score"] = results.apply(lambda x: x["sentiment_score"])
            df_labeled["label"] = results.apply(lambda x: x["label"])
            st.session_state.df_labeled = df_labeled

        st.success(f"✅ Auto-labeling selesai untuk **{len(df_labeled):,}** baris.")

    if st.session_state.df_labeled is not None:
        df_labeled = st.session_state.df_labeled

        # Tampilkan sampel hasil
        st.dataframe(
            df_labeled[["clean_text", "sentiment_score", "label"]].head(15),
            use_container_width=True,
        )

st.markdown("---")

# Guard: harus labeling dulu
if st.session_state.df_labeled is None:
    st.warning("⚠️ Jalankan **Auto-Label** terlebih dahulu.")
    st.stop()

df_labeled = st.session_state.df_labeled

# ── 5. DISTRIBUSI SENTIMEN ─────────────────────────────────────────────────
with st.container():
    st.markdown("### 📊 Distribusi Label Sentimen")

    col_chart, col_hist = st.columns(2)

    with col_chart:
        fig_dist = plot_sentiment_distribution(df_labeled["label"])
        st.pyplot(fig_dist, use_container_width=True)

    with col_hist:
        fig_hist = plot_score_histogram(df_labeled["sentiment_score"])
        st.pyplot(fig_hist, use_container_width=True)

    # Tabel ringkasan distribusi
    st.markdown("#### Ringkasan")
    dist_df = df_labeled["label"].value_counts().reset_index()
    dist_df.columns = ["Label", "Jumlah"]
    dist_df["Persentase (%)"] = (dist_df["Jumlah"] / len(df_labeled) * 100).round(2)
    st.dataframe(dist_df, use_container_width=True, hide_index=True)

    # Peringatan jika kelas tidak seimbang
    label_counts = df_labeled["label"].value_counts()
    if "positif" not in label_counts or label_counts.get("positif", 0) < 5:
        st.info(
            "ℹ️ Jumlah data positif sangat sedikit. "
            "Ini wajar untuk topik ini — model akan dilatih sesuai distribusi asli data. "
            "Jangan paksa label positif jika data tidak mendukung."
        )

st.markdown("---")

# ── 6 & 7. TRAINING MODEL ──────────────────────────────────────────────────
with st.container():
    st.markdown("### 🤖 Training Model Naive Bayes")
    st.markdown("""
    Pipeline model:
    - **TF-IDF Vectorizer** — `max_features=5000`, `ngram_range=(1,2)`
    - **Multinomial Naive Bayes** — `alpha=1.0` (Laplace smoothing)
    - **Train/Test Split** — 80% train, 20% test (stratified)
    """)

    if st.button("▶ Latih Model", key="btn_train"):
        # Cek minimal 2 kelas
        unique_labels = df_labeled["label"].nunique()
        if unique_labels < 2:
            st.error("❌ Dataset harus memiliki minimal 2 kelas sentimen untuk training.")
        else:
            with st.spinner("Melatih model Naive Bayes..."):
                texts = df_labeled["clean_text"].tolist()
                labels = df_labeled["label"].tolist()
                result = train_model(texts, labels)
                st.session_state.model_result = result

            st.success("✅ Model berhasil dilatih!")

    if st.session_state.model_result is not None:
        result = st.session_state.model_result

        # Akurasi
        st.markdown("#### 📈 Hasil Evaluasi Model")
        col_acc, col_info = st.columns([1, 2])
        with col_acc:
            acc_pct = result["accuracy"] * 100
            st.metric("Akurasi Test Set", f"{acc_pct:.2f}%")

        with col_info:
            st.info(
                f"Model dilatih dengan **{int(len(df_labeled) * 0.8):,} data** "
                f"dan diuji dengan **{int(len(df_labeled) * 0.2):,} data**."
            )

        # Classification report
        with st.expander("📄 Lihat Classification Report (Precision, Recall, F1)"):
            st.code(result["report"], language="text")

        # Top kata per kelas
        st.markdown("#### 🔑 Top Kata Berpengaruh per Kelas")
        top_words_dict = get_top_words(result["model"], result["vectorizer"], n=15)
        figs = plot_top_words(top_words_dict)

        cols = st.columns(len(figs))
        for col, (label, fig) in zip(cols, figs.items()):
            with col:
                st.pyplot(fig, use_container_width=True)

st.markdown("---")

# ── 8. DOWNLOAD HASIL CSV ──────────────────────────────────────────────────
with st.container():
    st.markdown("### 💾 Download Hasil Analisis")

    # Kolom output: clean_text, sentiment_score, label
    output_cols = [text_col, "clean_text", "sentiment_score", "label"]
    available_cols = [c for c in output_cols if c in df_labeled.columns]
    df_output = df_labeled[available_cols].copy()

    # Simpan ke folder outputs/
    output_path = os.path.join("outputs", "dataset_sentiment_result.csv")
    df_output.to_csv(output_path, index=False)

    csv_bytes = df_output.to_csv(index=False).encode("utf-8")

    col_dl, col_preview = st.columns([1, 2])

    with col_dl:
        st.download_button(
            label="⬇️ Download CSV Hasil",
            data=csv_bytes,
            file_name="dataset_sentiment_result.csv",
            mime="text/csv",
        )
        st.caption(f"File juga disimpan otomatis di: `outputs/dataset_sentiment_result.csv`")

    with col_preview:
        st.markdown("**Preview hasil (10 baris pertama):**")
        st.dataframe(df_output.head(10), use_container_width=True)

# ── FOOTER ─────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<center><small>⚗️ Dashboard Analisis Sentimen Etanol · Naive Bayes + Leksikon · Skripsi 2025</small></center>",
    unsafe_allow_html=True,
)
