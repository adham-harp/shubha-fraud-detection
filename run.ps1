<#
.SYNOPSIS
  Runs the whole Shubha demo on this computer with one command.

.DESCRIPTION
  First run: creates the virtual environment, installs the packages, builds the Shubha-Sim data and the console
  database if they are missing, makes three random secrets in .env, starts the scoring API and the analyst console,
  scores the first steps through the API (only when no prediction exists yet) and opens the console in the browser.
  Later runs skip every step that is already done. Press Ctrl+C in this window to stop both servers.

  Everything stays on this computer: both servers listen on 127.0.0.1 only. The script never rebuilds an existing
  database, never touches the held-out file and never runs the final evaluation.

.PARAMETER Action
  start   (default) set everything up if needed, start the API and the console, open the browser.
  setup   only the set-up steps (environment, packages, data, database, secrets); start nothing.
  stop    stop the API and console that an earlier run left running.
  status  show whether the API and the console answer.
  test    run the automated tests (python -m pytest -q).

.PARAMETER NoBrowser
  Do not open the browser.

.PARAMETER ApiPort
  Port of the scoring API (default 5000).

.PARAMETER ConsolePort
  Port of the analyst console (default 5001).

.PARAMETER Steps
  Which steps of the console range are scored on the first run (default 1-24).

.EXAMPLE
  .\run.ps1

.EXAMPLE
  .\run.ps1 -Action test
#>
[CmdletBinding()]
param(
    [ValidateSet('start', 'setup', 'stop', 'status', 'test')]
    [string]$Action = 'start',
    [switch]$NoBrowser,
    [ValidateRange(1024, 65535)][int]$ApiPort = 5000,
    [ValidateRange(1024, 65535)][int]$ConsolePort = 5001,
    [ValidatePattern('^[0-9]+-[0-9]+$')][string]$Steps = '1-24'
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 2.0

$Root = $PSScriptRoot
Set-Location $Root
$RunDir = Join-Path $Root '.run'
$PidFile = Join-Path $RunDir 'pids.json'
$EnvFile = Join-Path $Root '.env'
$ModelFile = 'models/nb_v4.json'
$ModelVersion = 'nb-v4'
$DbFile = 'data/console.db'
$RawCsv = 'data/raw/shubha_sim.csv'
$SimDir = 'data/processed/sim'
$ConsoleRangeCsv = 'data/processed/sim/console_range.csv'

function Write-Step([string]$Text) {
    Write-Host "==> $Text" -ForegroundColor Cyan
}

function Invoke-Python([string]$Python, [string[]]$Arguments) {
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "A command failed: python $($Arguments -join ' ')"
    }
}

function Get-VenvPython {
    foreach ($candidate in @('.venv\Scripts\python.exe', '.venv/bin/python')) {
        $path = Join-Path $Root $candidate
        if (Test-Path $path) { return $path }
    }
    return $null
}

function Initialize-Venv {
    $python = Get-VenvPython
    if (-not $python) {
        Write-Step 'Creating the virtual environment (.venv)'
        if (Get-Command py -ErrorAction SilentlyContinue) {
            & py -3.12 -m venv .venv
        }
        elseif (Get-Command python -ErrorAction SilentlyContinue) {
            & python -m venv .venv
        }
        else {
            throw 'Python 3.12 or later was not found. Install it from python.org, then run this script again.'
        }
        if ($LASTEXITCODE -ne 0) { throw 'Could not create the virtual environment (.venv).' }
        $python = Get-VenvPython
        if (-not $python) { throw 'The virtual environment was created but its python was not found.' }
    }
    $recent = & $python -c "import sys; print(sys.version_info >= (3, 12))"
    if ("$recent".Trim() -ne 'True') {
        throw 'The virtual environment uses a Python older than 3.12. Delete the .venv folder and run this script again.'
    }
    return $python
}

function Install-Dependencies([string]$Python) {
    New-Item -ItemType Directory -Force $RunDir | Out-Null
    $stampFile = Join-Path $RunDir 'deps.sha256'
    $hashes = @()
    foreach ($name in @('requirements.txt', 'constraints.txt', 'pyproject.toml')) {
        if (Test-Path $name) { $hashes += (Get-FileHash $name -Algorithm SHA256).Hash }
    }
    $current = $hashes -join ''
    $saved = ''
    if (Test-Path $stampFile) { $saved = (Get-Content $stampFile -Raw).Trim() }
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $Python -c "import shubha, flask" 2>$null
    $importable = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = $previous
    if ($importable -and $saved -eq $current) { return }
    Write-Step 'Installing the packages (first run, or the requirements changed)'
    Invoke-Python $Python @('-m', 'pip', 'install', '-r', 'requirements.txt')
    Invoke-Python $Python @('-m', 'pip', 'install', '-e', '.')
    Set-Content -Path $stampFile -Value $current -Encoding ASCII
}

function Initialize-Data([string]$Python) {
    New-Item -ItemType Directory -Force 'data/raw', 'data/processed' | Out-Null
    if (-not (Test-Path $RawCsv)) {
        Write-Step 'Generating the Shubha-Sim data set (600,000 rows)'
        Invoke-Python $Python @('-m', 'shubha.sim.generator', '--out', $RawCsv)
    }
    if (-not (Test-Path $ConsoleRangeCsv)) {
        Write-Step 'Preparing the splits (the test set is cut first)'
        Invoke-Python $Python @('-m', 'shubha.sim.prepare', '--input', $RawCsv, '--out', $SimDir)
    }
    if (-not (Test-Path $DbFile)) {
        Write-Step 'Building the console database'
        Invoke-Python $Python @('-m', 'shubha.db.load', '--input', $ConsoleRangeCsv, '--db', $DbFile)
    }
    if (-not (Test-Path $ModelFile)) {
        throw "The model file $ModelFile is missing. Restore it with git (git checkout -- $ModelFile)."
    }
}

function New-Secret([int]$ByteCount) {
    $buffer = New-Object byte[] $ByteCount
    $generator = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    $generator.GetBytes($buffer)
    $generator.Dispose()
    return [Convert]::ToBase64String($buffer).TrimEnd('=').Replace('+', '-').Replace('/', '_')
}

function Initialize-Secrets {
    # The three secrets live in .env (ignored by git). Missing, too short or still REPLACE_ME: make a new one.
    $rules = [ordered]@{
        SHUBHA_API_KEY          = @{ Minimum = 16; Bytes = 32 }
        SHUBHA_CONSOLE_SECRET   = @{ Minimum = 32; Bytes = 32 }
        SHUBHA_CONSOLE_PASSWORD = @{ Minimum = 12; Bytes = 12 }
    }
    if (Test-Path $EnvFile) { $lines = @(Get-Content $EnvFile) }
    elseif (Test-Path '.env.example') { $lines = @(Get-Content '.env.example') }
    else { $lines = @() }

    $changed = $false
    foreach ($name in $rules.Keys) {
        $index = -1
        $value = ''
        for ($i = 0; $i -lt $lines.Count; $i++) {
            if ($lines[$i] -match "^$name=(.*)$") {
                $index = $i
                $value = $Matches[1].Trim().Trim('"').Trim("'")
                break
            }
        }
        if ($value -eq 'REPLACE_ME' -or $value.Length -lt $rules[$name].Minimum) {
            $value = New-Secret $rules[$name].Bytes
            if ($index -ge 0) { $lines[$index] = "$name=$value" } else { $lines += "$name=$value" }
            $changed = $true
        }
        Set-Item -Path "Env:$name" -Value $value
    }
    if ($changed) {
        Write-Step 'Writing three new random secrets to .env (ignored by git)'
        [System.IO.File]::WriteAllLines($EnvFile, [string[]]$lines, (New-Object System.Text.UTF8Encoding($false)))
    }
    # Plain http on this computer only: the login cookie must be allowed to travel without https.
    $env:SHUBHA_CONSOLE_INSECURE_COOKIE = '1'
}

function Test-PortFree([int]$Port) {
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $client.Connect('127.0.0.1', $Port)
        return $false
    }
    catch {
        return $true
    }
    finally {
        $client.Close()
    }
}

function Wait-Http([string]$Url, [int]$Seconds, $Process) {
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        if ($Process -and $Process.HasExited) { return $false }
        try {
            $response = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 3
            if ($response.StatusCode -eq 200) { return $true }
        }
        catch { }
        Start-Sleep -Milliseconds 500
    }
    return $false
}

function Start-Server([string]$Name, [string]$Python, [string[]]$Arguments) {
    New-Item -ItemType Directory -Force $RunDir | Out-Null
    return Start-Process -FilePath $Python -ArgumentList $Arguments -WorkingDirectory $Root -WindowStyle Hidden `
        -PassThru -RedirectStandardOutput (Join-Path $RunDir "$Name.out.log") `
        -RedirectStandardError (Join-Path $RunDir "$Name.err.log")
}

function Show-LogTail([string]$Name) {
    $log = Join-Path $RunDir "$Name.err.log"
    if (Test-Path $log) {
        Write-Host "Last lines of ${log}:" -ForegroundColor Yellow
        Get-Content $log -Tail 15
    }
}

function Stop-Started {
    # Stops only the processes this script started (their ids are in .run/pids.json), and only if they are python.
    if (-not (Test-Path $PidFile)) { return }
    $ids = Get-Content $PidFile -Raw | ConvertFrom-Json
    foreach ($property in $ids.PSObject.Properties) {
        $process = Get-Process -Id ([int]$property.Value) -ErrorAction SilentlyContinue
        if ($process -and $process.ProcessName -like 'python*') {
            Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
            Write-Host "Stopped the $($property.Name) (process $($process.Id))."
        }
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
}

function Show-Status {
    foreach ($item in @(@('API', "http://127.0.0.1:$ApiPort/health"), @('Console', "http://127.0.0.1:$ConsolePort/login"))) {
        if (Wait-Http $item[1] 3 $null) {
            Write-Host "$($item[0]): running at $($item[1])" -ForegroundColor Green
        }
        else {
            Write-Host "$($item[0]): not answering at $($item[1])" -ForegroundColor Yellow
        }
    }
}

function Start-Demo([string]$Python) {
    foreach ($port in @($ApiPort, $ConsolePort)) {
        if (-not (Test-PortFree $port)) {
            throw "Port $port is already in use. If an earlier run is still going, run: .\run.ps1 -Action stop"
        }
    }
    $env:SHUBHA_MODEL = $ModelFile
    $env:SHUBHA_DB = $DbFile
    $env:SHUBHA_API_URL = "http://127.0.0.1:$ApiPort"

    $api = $null
    $console = $null
    try {
        Write-Step "Starting the scoring API on port $ApiPort"
        $api = Start-Server 'api' $Python @('-m', 'flask', '--app', 'shubha.web.wsgi', 'run', '--port', "$ApiPort")
        New-Item -ItemType Directory -Force $RunDir | Out-Null
        (@{ api = $api.Id } | ConvertTo-Json) | Set-Content -Path $PidFile -Encoding ASCII
        if (-not (Wait-Http "http://127.0.0.1:$ApiPort/health" 40 $api)) {
            Show-LogTail 'api'
            throw 'The API did not start. The log is in .run/api.err.log'
        }

        $count = & $Python -c "import sqlite3; c = sqlite3.connect('file:data/console.db?mode=ro', uri=True); print(c.execute('select count(*) from predictions_log').fetchone()[0])"
        if ($LASTEXITCODE -ne 0) { throw 'Could not read the console database.' }
        if ([int]("$count".Trim()) -eq 0) {
            Write-Step "Scoring steps $Steps through the API (first run only)"
            Invoke-Python $Python @('-m', 'shubha.replay_score', '--db', $DbFile, '--api-url', "http://127.0.0.1:$ApiPort",
                '--model-version', $ModelVersion, '--steps', $Steps)
        }

        Write-Step "Starting the analyst console on port $ConsolePort"
        $console = Start-Server 'console' $Python @('-m', 'flask', '--app', 'shubha.console.wsgi', 'run', '--port', "$ConsolePort")
        (@{ api = $api.Id; console = $console.Id } | ConvertTo-Json) | Set-Content -Path $PidFile -Encoding ASCII
        if (-not (Wait-Http "http://127.0.0.1:$ConsolePort/login" 40 $console)) {
            Show-LogTail 'console'
            throw 'The console did not start. The log is in .run/console.err.log'
        }

        $url = "http://127.0.0.1:$ConsolePort"
        Write-Host ''
        Write-Host 'Shubha is running.' -ForegroundColor Green
        Write-Host "  Console:  $url"
        Write-Host "  API:      http://127.0.0.1:$ApiPort/health"
        Write-Host "  Login:    the password is SHUBHA_CONSOLE_PASSWORD in the .env file: $($env:SHUBHA_CONSOLE_PASSWORD)"
        Write-Host '  Press Ctrl+C in this window to stop everything.'
        Write-Host ''
        if (-not $NoBrowser) { Start-Process $url }

        while (-not $api.HasExited -and -not $console.HasExited) {
            Start-Sleep -Seconds 1
        }
        Write-Host 'One of the servers stopped. Check the logs in the .run folder.' -ForegroundColor Yellow
    }
    finally {
        Write-Host 'Stopping the servers...'
        foreach ($process in @($api, $console)) {
            if ($process -and -not $process.HasExited) {
                Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
            }
        }
        Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
    }
}

try {
    switch ($Action) {
        'stop' { Stop-Started; break }
        'status' { Show-Status; break }
        default {
            $python = Initialize-Venv
            Install-Dependencies $python
            if ($Action -eq 'test') {
                Invoke-Python $python @('-m', 'pytest', '-q')
                break
            }
            Initialize-Data $python
            Initialize-Secrets
            if ($Action -eq 'setup') {
                Write-Host 'Set-up finished. Start the demo with: .\run.ps1' -ForegroundColor Green
                break
            }
            Start-Demo $python
        }
    }
}
catch {
    Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
