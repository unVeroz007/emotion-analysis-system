@echo off
echo ============================================
echo EMOTION ANALYSIS SYSTEM
echo Muhammad Galid Avero - 2311532008
echo ============================================
echo.

REM Aktifkan virtual environment
if exist ".venv\Scripts\activate" (
    call .venv\Scripts\activate
) else (
    echo ERROR: Virtual environment tidak ditemukan!
    echo Jalankan setup.bat terlebih dahulu.
    pause
    exit /b 1
)

REM Cek apakah app.py ada
if not exist "app.py" (
    echo ERROR: File app.py tidak ditemukan!
    pause
    exit /b 1
)

REM Jalankan aplikasi
echo.
echo 🚀 Memulai aplikasi Streamlit...
echo 🌐 Buka: http://localhost:8501
echo ⏸️  Tekan Ctrl+C untuk berhenti
echo.
echo ============================================
streamlit run app.py