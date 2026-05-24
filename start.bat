@echo off
cd /d "%~dp0"

echo Cleaning up old processes...
wmic process where "commandline like '%%uvicorn%%'" call terminate >nul 2>&1
wmic process where "commandline like '%%server.main%%'" call terminate >nul 2>&1
timeout /t 2 /nobreak >nul

if not exist "venv\Scripts\activate.bat" (
    echo Creating virtual environment...
    python -m venv venv
)

echo Activating venv...
call venv\Scripts\activate.bat

echo Installing dependencies...
python -c "import torch; exit(0 if torch.cuda.is_available() else 1)" 2>nul
if errorlevel 1 (
    echo Installing PyTorch with CUDA support...
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
)
pip install -r requirements.txt

echo Starting EVA...
python -m uvicorn server.main:app --host 0.0.0.0 --port 8000 --reload
