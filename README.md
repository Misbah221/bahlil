# ⚗️ Analisis Sentimen Etanol sebagai BBM

Dashboard analisis sentimen berbasis **Leksikon Bahasa Indonesia** + **Naive Bayes Multinomial**,
dibangun dengan **Streamlit**. Cocok untuk kebutuhan skripsi.

---

## 📁 Struktur Project

```
project/
├── app.py                    ← Entry point Streamlit
├── requirements.txt          ← Dependensi Python
├── README.md
│
├── modules/
│   ├── __init__.py
│   ├── preprocessing.py      ← Pembersihan teks (regex, case folding)
│   ├── lexicon.py            ← Kamus kata & frasa positif/negatif
│   ├── labeling.py           ← Algoritma scoring & pelabelan otomatis
│   ├── modeling.py           ← TF-IDF + Naive Bayes training
│   └── visualization.py     ← Matplotlib charts
│
├── assets/
│   └── style.css             ← Tampilan UI kustom
│
└── outputs/                  ← Hasil CSV otomatis tersimpan di sini
```

---

## ⚙️ Cara Menjalankan

### 1. Clone / Extract project
```bash
cd sentiment_project
```

### 2. Buat virtual environment (opsional tapi disarankan)
```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 3. Install dependensi
```bash
pip install -r requirements.txt
```

### 4. Jalankan aplikasi
```bash
streamlit run app.py
```

Buka browser: `http://localhost:8501`

---

## 🚀 Alur Penggunaan

1. **Upload** dataset CSV melalui sidebar
2. **Pilih kolom** teks yang akan dianalisis
3. Klik **▶ Jalankan Preprocessing** — membersihkan teks
4. Klik **▶ Jalankan Auto-Label** — labeling otomatis berbasis leksikon
5. Lihat **distribusi sentimen** (bar chart + histogram skor)
6. Klik **▶ Latih Model** — training Naive Bayes
7. Lihat **akurasi** dan **top kata per kelas**
8. **Download** hasil CSV

---

## 🧠 Algoritma Labeling

### Prioritas evaluasi:
1. **Frasa** (multi-word phrases) → skor ±2
2. **Kata tunggal** → skor ±1

### Negasi (membalik polaritas):
| Input | Skor |
|---|---|
| "mesin rusak" | -2 (negatif) |
| "tidak rusak" | +2 (positif, dinegasi) |
| "tidak bagus" | -1 (negatif, dinegasi) |

### Intensifier (memperkuat skor × 1.5):
| Input | Skor |
|---|---|
| "sangat bagus" | +1.5 |
| "sangat rusak" | -1.5 |

### Threshold label:
- skor > 0 → **positif**
- skor < 0 → **negatif**  
- skor = 0 → **netral**

---

## 📦 Dependensi

| Library | Fungsi |
|---|---|
| `streamlit` | Framework web UI |
| `pandas` | Manipulasi data |
| `scikit-learn` | TF-IDF + Naive Bayes |
| `matplotlib` | Visualisasi chart |
| `numpy` | Operasi numerik |

---

## 📝 Catatan Skripsi

- Model **tidak dipaksa** menghasilkan label positif jika data tidak mendukung
- Distribusi data dominan **netral** adalah kondisi normal untuk topik etanol
- Leksikon bisa diperluas di `modules/lexicon.py` tanpa mengubah logika lain
- Output CSV disimpan di folder `outputs/` untuk dokumentasi skripsi
