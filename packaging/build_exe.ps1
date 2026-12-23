# Build GestureAI frontend + Windows standalone executable via PyInstaller
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "[1/3] Building React Command Center frontend..."
Push-Location (Join-Path $Root "frontend")
npm run build
Pop-Location

Write-Host "[2/3] Checking PyInstaller..."
$PyExe = Join-Path $Root "venv\Scripts\python.exe"
& $PyExe -m PyInstaller --version 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "PyInstaller not installed in venv. Install with: .\venv\Scripts\pip.exe install pyinstaller"
    exit 1
}

Write-Host "[3/3] Packaging GestureAI.exe..."
& $PyExe -m PyInstaller --noconfirm --clean (Join-Path $Root "packaging\gestureai.spec")
Write-Host "Build complete: dist\GestureAI\GestureAI.exe"
