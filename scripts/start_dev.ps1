# Launches API + frontend in two new PowerShell windows.
# Usage (from the project root e:\noon\noon\noon):
#     .\scripts\start_dev.ps1
#
# Stops cleanly with Ctrl+C in each window.

$ErrorActionPreference = 'Stop'

$root = (Resolve-Path "$PSScriptRoot\..").Path
$venvPython = Join-Path $root 'venv\Scripts\python.exe'
$frontendDir = Join-Path $root 'frontend'

if (-not (Test-Path $venvPython)) {
    Write-Host "ERROR: venv Python not found at $venvPython" -ForegroundColor Red
    Write-Host "Build it first:  py -3.11 -m venv venv ; .\venv\Scripts\Activate.ps1 ; pip install -r requirements.lock" -ForegroundColor Yellow
    exit 1
}

if (-not (Test-Path (Join-Path $root 'data\chunks.json'))) {
    Write-Host "WARNING: data\chunks.json missing. The API will fail to load." -ForegroundColor Yellow
    Write-Host "Run a scrape first:  python scripts\run_full_scrape.py --max-pages 5" -ForegroundColor Yellow
}

Write-Host "Starting API in a new window (port 8000)..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList @(
    '-NoExit',
    '-Command',
    "Set-Location '$root'; & '$venvPython' api\main.py"
)

Write-Host "Starting frontend static server in a new window (port 3000)..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList @(
    '-NoExit',
    '-Command',
    "Set-Location '$frontendDir'; python -m http.server 3000"
)

$url = 'http://localhost:3000/?api=http://localhost:8000'
Write-Host ""
Write-Host "Two windows opened." -ForegroundColor Green
Write-Host "  - API:       http://localhost:8000   (wait for 'Uvicorn running')"
Write-Host "  - Frontend:  http://localhost:3000"
Write-Host ""
Write-Host "Open this URL once the API logs 'Uvicorn running on http://0.0.0.0:8000':" -ForegroundColor Green
Write-Host "  $url" -ForegroundColor White
Write-Host ""
Write-Host "Stop each server with Ctrl+C in its window."
