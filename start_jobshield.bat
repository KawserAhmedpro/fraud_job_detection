@echo off
setlocal
cd /d "%~dp0"

echo ==================================================
echo   Starting JobShield AI (Backend + Frontend)
echo ==================================================

if not exist ".venv\Scripts\uvicorn.exe" (
    echo [ERROR] Python virtual environment .venv not found.
    echo Run: python -m venv .venv ^&^& .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

if not exist "frontend\node_modules" (
    echo [ERROR] frontend\node_modules not found.
    echo Run: cd frontend ^&^& npm install
    pause
    exit /b 1
)

echo [1/3] Launching FastAPI backend on http://127.0.0.1:8000 ...
start "JobShield Backend (FastAPI)" cmd /k "cd /d "%~dp0" && .venv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8000"

echo [2/3] Launching React + Vite frontend on http://127.0.0.1:5173 ...
start "JobShield Frontend (Vite)" cmd /k "cd /d "%~dp0frontend" && npm run dev -- --host 127.0.0.1 --port 5173"

echo [3/3] Waiting for services to initialize...
timeout /t 4 /nobreak >nul
start "" "http://127.0.0.1:5173/"

echo JobShield AI launched! Close the spawned terminal windows to stop servers.
endlocal
