@echo off
setlocal
cd /d "%~dp0"

set "PYTHONW_EXE=%~dp0.venv\Scripts\pythonw.exe"
set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"

if not exist "%~dp0frontend\dist\index.html" (
    echo Frontend build not found. Building React UI...
    pushd "%~dp0frontend"
    call npm run build
    popd
    if errorlevel 1 (
        echo Failed to build frontend.
        pause
        exit /b 1
    )
)

if exist "%PYTHONW_EXE%" (
    start "" "%PYTHONW_EXE%" "%~dp0desktop_app.py"
) else if exist "%PYTHON_EXE%" (
    "%PYTHON_EXE%" "%~dp0desktop_app.py"
) else (
    python "%~dp0desktop_app.py"
)
endlocal
