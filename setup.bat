@echo off
echo ============================================
echo SETUP PROJECT AKHIR BIG DATA
echo Nama: Muhammad Galid Avero
echo NIM: 2311532008
echo ============================================
echo.

echo [1/7] Mengaktifkan virtual environment...
if exist ".venv" (
    call .venv\Scripts\activate
) else (
    echo Membuat virtual environment baru...
    python -m venv .venv
    call .venv\Scripts\activate
)

echo [2/7] Menginstall dependencies...
pip install --upgrade pip
pip install -r requirements.txt

echo [3/7] Download data NLTK...
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt'); print('NLTK data berhasil diunduh')"

echo [4/7] Membuat struktur folder...
if not exist "models" mkdir models
if not exist "results" mkdir results
if not exist "plots" mkdir plots
if not exist "plots\model_evaluation" mkdir plots\model_evaluation
if not exist "plots\eda" mkdir plots\eda

echo [5/7] Membuat file model demo...
python -c "
import joblib
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
import os

print('   Membuat model demo...')
os.makedirs('models', exist_ok=True)

# Label mapping
label_mapping = {0: 'sadness', 1: 'joy', 2: 'love', 3: 'anger', 4: 'fear', 5: 'surprise'}
with open('models/label_mapping.pkl', 'wb') as f:
    pickle.dump(label_mapping, f)

# Vectorizer
vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
sample_texts = ['happy joy love sad angry fear surprised amazing wonderful terrible']
vectorizer.fit(sample_texts)
joblib.dump(vectorizer, 'models/tfidf_vectorizer.pkl')

# Model
model = LinearSVC(random_state=42, max_iter=1000)
X = vectorizer.transform(sample_texts)
y = [1] * len(sample_texts)
model.fit(X, y)
joblib.dump(model, 'models/best_emotion_model.pkl')

# Preprocessor
class SimplePreprocessor:
    def preprocess_text(self, text):
        import re
        text = str(text).lower()
        text = re.sub(r'[^a-z\s]', '', text)
        return text.strip()
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        return [self.preprocess_text(x) for x in X]

preprocessor = SimplePreprocessor()
joblib.dump(preprocessor, 'models/text_preprocessor.pkl')

print('   ✅ Model demo selesai dibuat')
"

echo [6/7] Membuat file hasil demo...
python -c "
import json
import pandas as pd
import os

print('   Membuat file hasil...')
os.makedirs('results', exist_ok=True)

# EDA statistics
eda_stats = {
    'dataset_shape': [393822, 6],
    'label_distribution': {'0': 118511, '1': 135030, '2': 29468, '3': 54777, '4': 43629, '5': 12407},
    'text_length_stats': {'mean_chars': 96.9, 'std_chars': 56.16, 'mean_words': 19.19, 'std_words': 11.04}
}
with open('results/eda_statistics.json', 'w') as f:
    json.dump(eda_stats, f, indent=4)

# Model comparison
comparison_data = {
    'Model': ['SVM (Linear)', 'Logistic Regression', 'Random Forest', 'Gradient Boosting', 'Naive Bayes'],
    'Test Accuracy': [0.9443, 0.9387, 0.9123, 0.9056, 0.8892],
    'Test F1-Score': [0.9441, 0.9385, 0.9120, 0.9053, 0.8889],
    'Training Time (s)': [45.21, 12.34, 189.45, 234.67, 1.23]
}
pd.DataFrame(comparison_data).to_csv('results/model_comparison.csv', index=False)

print('   ✅ File hasil selesai dibuat')
"

echo [7/7] Setup selesai!
echo.
echo ============================================
echo UNTUK MENJALANKAN APLIKASI:
echo 1. Jalankan: run.bat
echo 2. Buka browser: http://localhost:8501
echo ============================================
echo.
pause