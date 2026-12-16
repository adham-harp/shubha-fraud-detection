# Runs Shubha on this computer with the real console range (steps 1-250), without Docker.
# Usage (PowerShell, from this folder):   .\run_shubha.ps1            start everything
#                                         .\run_shubha.ps1 -Tests     run the test suite only
#                                         .\run_shubha.ps1 -Live      also keep scoring steps 25-250 slowly, so the console moves
#                                         .\run_shubha.ps1 -NoScore   do not score steps again (use when data\console.db already holds predictions)
#                                         .\run_shubha.ps1 -Stop      stop the API and the console
param([switch]$Tests, [switch]$Stop, [switch]$Live, [switch]$NoScore, [string]$Steps = "1-24")
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

if ($Stop) {
    foreach ($port in 5000, 5001) {
        Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
            ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
    }
    Write-Host "Stopped whatever listened on ports 5000 and 5001."
    return
}

# 1. Python 3.12 or newer
$python = $null
foreach ($candidate in @(@("py", "-3.14"), @("py", "-3.13"), @("py", "-3.12"), @("python"))) {
    try {
        $args2 = @($candidate | Select-Object -Skip 1) + @("-c", "import sys; print(sys.version_info >= (3, 12))")
        $ok = & $candidate[0] @args2 2>$null
        if ($ok -eq "True") { $python = $candidate; break }
    } catch { }
}
if (-not $python) { throw "Python 3.12 or newer was not found. Install it from python.org and run this again." }

# 2. Virtual environment and packages (once)
if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    Write-Host "Creating .venv ..."
    & $python[0] @($python | Select-Object -Skip 1) -m venv .venv
}
$py = (Resolve-Path ".\.venv\Scripts\python.exe").Path
if (-not (Test-Path ".\.venv\.installed")) {
    Write-Host "Installing packages (first run only, a few minutes) ..."
    & $py -m pip install --quiet --upgrade pip
    & $py -m pip install --quiet -r requirements.txt
    & $py -m pip install --quiet -e .
    New-Item -ItemType File -Path ".\.venv\.installed" | Out-Null
}

if ($Tests) {
    & $py -m pytest -q -p no:cacheprovider
    & $py -m ruff check .
    return
}

# 3. The console range data (steps 1-250 only; the held-out range is never used here)
New-Item -ItemType Directory -Force -Path "data\processed" | Out-Null
$csv = "data\processed\console_range.csv"
if (-not (Test-Path $csv)) {
    $other = "..\shubha-fraud-detection\data\processed\console_range.csv"
    if (Test-Path $other) { Copy-Item $other $csv } else {
        throw "console_range.csv not found. Run: python -m shubha.console_range --out data\processed\console_range.csv"
    }
}
if (-not (Test-Path "data\console.db")) {
    Write-Host "Loading the database ..."
    & $py -m shubha.db.load --input $csv --db data\console.db
}

# 4. Settings (local use only: plain http on 127.0.0.1)
function New-Secret($n) { -join ((48..57) + (97..122) | Get-Random -Count $n | ForEach-Object { [char]$_ }) }
$password = "analyst-local-2026"
$env:SHUBHA_DB = "data\console.db"
$env:SHUBHA_MODEL = "models\nb_v3.json"
$env:SHUBHA_API_KEY = (New-Secret 30)
$env:SHUBHA_API_URL = "http://127.0.0.1:5000"
$env:SHUBHA_CONSOLE_SECRET = (New-Secret 36)
$env:SHUBHA_CONSOLE_PASSWORD = $password
$env:SHUBHA_CONSOLE_INSECURE_COOKIE = "1"

# 5. API and console, each in its own window (close the window to stop it)
$root = (Get-Location).Path
Start-Process powershell -WorkingDirectory $root -ArgumentList "-NoExit", "-Command",
    "& '$py' -m flask --app shubha.web.wsgi run --port 5000"
$up = $false
for ($i = 0; $i -lt 40 -and -not $up; $i++) {
    Start-Sleep -Seconds 1
    try { $up = (Invoke-WebRequest -UseBasicParsing http://127.0.0.1:5000/health).StatusCode -eq 200 } catch { }
}
if (-not $up) { throw "The API did not start. Look at its window for the error." }
if ($NoScore) {
    Write-Host "API is up. Not scoring again (-NoScore): the console shows what the database already holds."
} else {
    Write-Host "API is up. Scoring steps $Steps through it (about 114,000 rows for 1-24; this takes a long time, use -NoScore next time) ..."
    & $py -m shubha.replay_score --db data\console.db --api-url http://127.0.0.1:5000 --model-version nb-v3 --steps $Steps
}

Start-Process powershell -WorkingDirectory $root -ArgumentList "-NoExit", "-Command",
    "& '$py' -m flask --app shubha.console.wsgi run --port 5001"
Start-Sleep -Seconds 4
Start-Process "http://127.0.0.1:5001"
if ($Live) {
    Start-Process powershell -WorkingDirectory $root -ArgumentList "-NoExit", "-Command",
        "& '$py' -m shubha.replay_score --db data\console.db --api-url http://127.0.0.1:5000 --model-version nb-v3 --steps 25-250 --pace 0.05"
    Write-Host "Live replay started in its own window (steps 25-250, one row every 0.05 s)."
}
Write-Host ""
Write-Host "Console: http://127.0.0.1:5001   password: $password"
Write-Host "Stop everything with:  .\run_shubha.ps1 -Stop"
