@echo off
setlocal
cd /d "%~dp0"

echo Starting FastAPI backend on http://127.0.0.1:8000 ...
start "FileFetch API" "%~dp0.venv\Scripts\python.exe" -m uvicorn api.server:app --host 127.0.0.1 --port 8000 --reload

echo Starting Vite React dev server on http://127.0.0.1:5173 ...
cd /d "%~dp0frontend"
call npm run dev
endlocal
