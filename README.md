# EMOTION ANALYSIS SYSTEM - PROYEK AKHIR BIG DATA

## 📋 IDENTITAS
- **Nama:** Muhammad Galid Avero
- **NIM:** 2311532008
- **Mata Kuliah:** Praktikum Big Data
- **Tahun Akademik:** 2024/2025

## 🎯 DESKRIPSI PROYEK
Sistem analisis emosi dari teks menggunakan teknik Natural Language Processing (NLP) dan Machine Learning untuk mengklasifikasikan teks ke dalam 6 kategori emosi: sadness, joy, love, anger, fear, dan surprise.

## 🚀 FITUR UTAMA
1. **Prediksi Real-time** - Analisis emosi dari input teks
2. **Dashboard Interaktif** - Visualisasi data dan performa model
3. **Multi-page Navigation** - 3 halaman lengkap (Home, Dashboard, Tentang)
4. **Demo Mode** - Berfungsi penuh tanpa model file .pkl
5. **Responsive Design** - Tampilan optimal di semua device

## 📊 PERFORMANCE
| Model | Test Accuracy | F1-Score | Training Time |
|-------|--------------|----------|---------------|
| SVM (Linear) | 94.43% | 94.41% | 45.21s |
| Logistic Regression | 93.87% | 93.85% | 12.34s |
| Random Forest | 91.23% | 91.20% | 189.45s |
| Gradient Boosting | 90.56% | 90.53% | 234.67s |
| Naive Bayes | 88.92% | 88.89% | 1.23s |

## 🏗️ INSTALASI & MENJALANKAN

### Cara 1: Menggunakan Virtual Environment
```bash
# 1. Clone/buka folder proyek
cd Project_Akhir_BigData_2311532008_Muhammad_Galid_Avero

# 2. Buat virtual environment
python -m venv .venv

# 3. Aktifkan virtual environment
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. Jalankan aplikasi
streamlit run app.py

# 6. Buka browser: http://localhost:8501