<#
.SYNOPSIS
    Builds a self-contained Windows desktop distribution (~50-65 MB) and Inno Setup installer
    for FileFetch (React + FastAPI + pywebview Edge WebView2 + Embeddable Python).
#>
param(
    [string]$EmbedPythonVersion = "3.12.8",
    [switch]$SkipInstaller
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BuildDir = Join-Path $RepoRoot "build"
$StageDir = Join-Path $BuildDir "stage"
$BuildTmpDir = Join-Path $BuildDir "tmp"
$PythonDir = Join-Path $StageDir "python"
$DistInstallerDir = Join-Path $RepoRoot "dist\installer"

# Keep pip/npm/Inno temp files on the build drive instead of filling C:\Temp
New-Item -ItemType Directory -Force -Path $BuildTmpDir | Out-Null
$env:TEMP = $BuildTmpDir
$env:TMP = $BuildTmpDir

Write-Host "=== 1. Building React frontend (frontend/dist) ===" -ForegroundColor Cyan
Push-Location (Join-Path $RepoRoot "frontend")
try {
    if (-not (Test-Path "node_modules")) {
        npm install
    }
    npm run build
} finally {
    Pop-Location
}

Write-Host "=== 2. Preparing clean staging folder ===" -ForegroundColor Cyan
if (Test-Path $StageDir) {
    Remove-Item -Recurse -Force $StageDir
}
New-Item -ItemType Directory -Force -Path $PythonDir | Out-Null
New-Item -ItemType Directory -Force -Path $DistInstallerDir | Out-Null

Write-Host "=== 3. Downloading Windows Embeddable Python $EmbedPythonVersion (64-bit) ===" -ForegroundColor Cyan
$ZipUrl = "https://www.python.org/ftp/python/$EmbedPythonVersion/python-$EmbedPythonVersion-embed-amd64.zip"
$ZipCache = Join-Path $BuildDir "python-$EmbedPythonVersion-embed-amd64.zip"
if (-not (Test-Path $ZipCache)) {
    Invoke-WebRequest -Uri $ZipUrl -OutFile $ZipCache
}
Expand-Archive -Path $ZipCache -DestinationPath $PythonDir -Force

# Enable site-packages & parent directory import in python3XX._pth
$PthFile = Get-ChildItem -Path $PythonDir -Filter "python*._pth" | Select-Object -First 1
if (-not $PthFile) {
    throw "Could not find ._pth file in embedded Python directory."
}
$PthContent = Get-Content $PthFile.FullName
$PthContent = $PthContent -replace "^#import site", "import site"
$PthContent += ".."
$PthContent += "Lib\site-packages"
Set-Content -Path $PthFile.FullName -Value $PthContent -Encoding ASCII

Write-Host "=== 4. Installing slim desktop Python dependencies (no Streamlit/PyArrow) ===" -ForegroundColor Cyan
$GetPipCache = Join-Path $BuildDir "get-pip.py"
if (-not (Test-Path $GetPipCache)) {
    Invoke-WebRequest -Uri "https://bootstrap.pypa.io/get-pip.py" -OutFile $GetPipCache
}
$EmbedPy = Join-Path $PythonDir "python.exe"
& $EmbedPy $GetPipCache --no-warn-script-location
if ($LASTEXITCODE -ne 0) { throw "get-pip.py failed with exit code $LASTEXITCODE" }

& $EmbedPy -m pip install --no-cache-dir --no-warn-script-location setuptools wheel
if ($LASTEXITCODE -ne 0) { throw "Installing setuptools/wheel failed with exit code $LASTEXITCODE" }

& $EmbedPy -m pip install --prefer-binary --no-build-isolation --no-cache-dir --no-warn-script-location -r (Join-Path $RepoRoot "requirements-desktop.txt")
if ($LASTEXITCODE -ne 0) { throw "Installing requirements-desktop.txt failed with exit code $LASTEXITCODE" }

# Remove build-only pip/setuptools/wheel from staged runtime to shrink installer size
& $EmbedPy -m pip uninstall -y setuptools wheel pip
# Verify every runtime dependency imports cleanly inside the staged embedded Python
& $EmbedPy -c "import fastapi, uvicorn, webview, pypdf, pypdfium2, docx, pptx, openpyxl, xlrd, striprtf, olefile, PIL, numpy, requests; print('STAGED EMBEDDED PYTHON IMPORTS OK')"
if ($LASTEXITCODE -ne 0) { throw "Staged embedded Python import verification failed!" }

Write-Host "=== 5. Copying application files into stage ===" -ForegroundColor Cyan
Copy-Item -Path (Join-Path $RepoRoot "desktop_app.py") -Destination $StageDir
Copy-Item -Path (Join-Path $RepoRoot "README.md") -Destination $StageDir
Copy-Item -Path (Join-Path $RepoRoot "src") -Destination (Join-Path $StageDir "src") -Recurse
Copy-Item -Path (Join-Path $RepoRoot "api") -Destination (Join-Path $StageDir "api") -Recurse
if (Test-Path (Join-Path $RepoRoot "assets")) {
    Copy-Item -Path (Join-Path $RepoRoot "assets") -Destination (Join-Path $StageDir "assets") -Recurse
}
New-Item -ItemType Directory -Force -Path (Join-Path $StageDir "frontend") | Out-Null
Copy-Item -Path (Join-Path $RepoRoot "frontend\dist") -Destination (Join-Path $StageDir "frontend\dist") -Recurse
if (Test-Path (Join-Path $RepoRoot "demo_docs")) {
    Copy-Item -Path (Join-Path $RepoRoot "demo_docs") -Destination (Join-Path $StageDir "demo_docs") -Recurse
}

# Remove __pycache__ and pip wheel metadata caches to minimize installer size
Get-ChildItem -Path $StageDir -Directory -Recurse -Filter "__pycache__" | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

$StageMb = [math]::Round(((Get-ChildItem -Path $StageDir -Recurse -File | Measure-Object -Property Length -Sum).Sum / 1MB), 1)
Write-Host "Staged portable app size (uncompressed): $StageMb MB" -ForegroundColor Green

if ($SkipInstaller) {
    Write-Host "SkipInstaller set. Portable app staged at: $StageDir" -ForegroundColor Yellow
    exit 0
}

Write-Host "=== 6. Compiling Inno Setup installer ===" -ForegroundColor Cyan
$Iscc = Get-Command iscc -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
if (-not $Iscc) {
    $Candidates = @(
        "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 6\ISCC.exe",
        (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe")
    )
    foreach ($c in $Candidates) {
        if (Test-Path $c) { $Iscc = $c; break }
    }
}

if (-not $Iscc) {
    Write-Warning "Inno Setup 6 (ISCC.exe) is not installed yet."
    Write-Host "Install it with: winget install --id JRSoftware.InnoSetup -e" -ForegroundColor Yellow
    Write-Host "Then re-run: powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1" -ForegroundColor Yellow
    exit 0
}

for ($attempt = 1; $attempt -le 3; $attempt++) {
    & $Iscc (Join-Path $PSScriptRoot "FileFetch.iss")
    if ($LASTEXITCODE -eq 0) { break }
    Write-Warning "Inno Setup attempt $attempt failed (exit code $LASTEXITCODE); retrying after 2s..."
    Start-Sleep -Seconds 2
}
if ($LASTEXITCODE -ne 0) { throw "Inno Setup compilation failed with exit code $LASTEXITCODE" }
Write-Host "Installer built successfully in: $DistInstallerDir" -ForegroundColor Green
