# Runs the Docker DEMO (invented demo data, not PaySim). Needs Docker Desktop to be running.
# Usage (PowerShell, from this folder):  .\run_docker.ps1        start     |     .\run_docker.ps1 -Down   stop
# If something fails, the details are saved in docker_logs.txt in this folder.
param([switch]$Down)
Set-Location -Path $PSScriptRoot
if ($Down) { docker compose down; return }

function Save-Logs($why) {
    $ErrorActionPreference = "Continue"
    $file = Join-Path $PSScriptRoot "docker_logs.txt"
    "FAILED: $why" | Out-File $file -Encoding utf8
    "--- docker compose ps -a" | Out-File $file -Append -Encoding utf8
    docker compose ps -a 2>&1 | Out-File $file -Append -Encoding utf8
    "--- docker compose logs (last 80 lines per service)" | Out-File $file -Append -Encoding utf8
    docker compose logs --no-color --tail 80 2>&1 | Out-File $file -Append -Encoding utf8
    "--- docker version / info" | Out-File $file -Append -Encoding utf8
    docker version 2>&1 | Out-File $file -Append -Encoding utf8
    Write-Host "FAILED: $why. Details saved in $file"
}

function New-Secret($n) { -join ((48..57) + (97..122) | Get-Random -Count $n | ForEach-Object { [char]$_ }) }
$password = "analyst-demo-2026"
if (-not (Test-Path ".env")) {
    $lines = @(
        "SHUBHA_API_KEY=$(New-Secret 30)",
        "SHUBHA_CONSOLE_SECRET=$(New-Secret 36)",
        "SHUBHA_CONSOLE_PASSWORD=$password"
    )
    Set-Content -Path ".env" -Value $lines -Encoding ascii
    Write-Host "Made .env with new random secrets (it is ignored by git)."
}
docker compose build
if ($LASTEXITCODE -ne 0) { Save-Logs "docker compose build"; return }
docker compose run --rm build-db
if ($LASTEXITCODE -ne 0) { Write-Host "build-db did not finish (it refuses to run on an existing database; that is fine on a second run)." }
$upOutput = docker compose up --wait 2>&1 | ForEach-Object { "$_" }
$upOutput | ForEach-Object { Write-Host $_ }
if ($LASTEXITCODE -ne 0) {
    Save-Logs "docker compose up --wait"
    $file = Join-Path $PSScriptRoot "docker_logs.txt"
    "--- output of docker compose up --wait" | Out-File $file -Append -Encoding utf8
    $upOutput | Out-File $file -Append -Encoding utf8
    "--- state of the containers" | Out-File $file -Append -Encoding utf8
    foreach ($c in "shubha-api-1", "shubha-scorer-1", "shubha-console-1") {
        docker inspect $c --format "{{.Name}} {{json .State}}" 2>&1 | Out-File $file -Append -Encoding utf8
    }
    return
}
Start-Process "http://127.0.0.1:5001"
Write-Host "Console: http://127.0.0.1:5001   (DEMO data)   password: $password"
Write-Host "Stop with:  .\run_docker.ps1 -Down"
