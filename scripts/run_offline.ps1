<#
.SYNOPSIS
Launch HARNESS-LM 100% air-gapped on Windows (local-api on 127.0.0.1:8000 + Streamlit dashboard on 127.0.0.1:8501).
#>
[CmdletBinding()]
param(
    [string]$ApiHost = "127.0.0.1",
    [int]$ApiPort = 8000,
    [int]$UiPort = 8501,
    [int]$StartupTimeoutSec = 120,
    [switch]$ForceCpu,
    [switch]$CheckOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $PythonExe)) {
    throw "Virtual environment Python not found at '$PythonExe'."
}

function Assert-PortFree {
    param([string]$TargetHost, [int]$Port, [string]$Label)
    $Client = New-Object System.Net.Sockets.TcpClient
    $Busy = $false
    try {
        $Async = $Client.BeginConnect($TargetHost, $Port, $null, $null)
        if ($Async.AsyncWaitHandle.WaitOne(250, $false) -and $Client.Connected) {
            $Client.EndConnect($Async)
            $Busy = $true
        }
    } catch {
        $Busy = $false
    } finally {
        $Client.Close()
    }
    if ($Busy) {
        $Owner = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty OwningProcess
        $PidHint = if ($Owner) { " (PID=$Owner - run 'Stop-Process -Id $Owner -Force' if stale)" } else { "" }
        throw "${Label} port ${TargetHost}:${Port} is already in use${PidHint}."
    }
}

Assert-PortFree -TargetHost $ApiHost -Port $ApiPort -Label "local-api"
if (-not $CheckOnly) {
    Assert-PortFree -TargetHost "127.0.0.1" -Port $UiPort -Label "Streamlit UI"
}

# Strict air-gapped environment lock before launching any runtime process
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:HF_DATASETS_OFFLINE = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS = "false"
$env:HARNESS_LM_API_URL = "http://${ApiHost}:${ApiPort}"
if ($ForceCpu) {
    $env:HARNESS_LM_FORCE_CPU = "1"
}

$HealthUrl = "http://${ApiHost}:${ApiPort}/health"
$LogDir = Join-Path $RepoRoot "outputs"
if (-not (Test-Path $LogDir)) {
    New-Item -ItemType Directory -Path $LogDir | Out-Null
}
$ApiOutLog = Join-Path $LogDir "local_api_stdout.log"
$ApiErrLog = Join-Path $LogDir "local_api_stderr.log"

Write-Host "[HARNESS-LM] Starting local-api at $HealthUrl (HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1)..."
$ApiProcess = Start-Process `
    -FilePath $PythonExe `
    -ArgumentList @("-m", "harness_lm.api", "--host", $ApiHost, "--port", "$ApiPort") `
    -WorkingDirectory $RepoRoot `
    -RedirectStandardOutput $ApiOutLog `
    -RedirectStandardError $ApiErrLog `
    -PassThru `
    -NoNewWindow

try {
    $Deadline = (Get-Date).AddSeconds($StartupTimeoutSec)
    $Healthy = $false
    while ((Get-Date) -lt $Deadline) {
        if ($ApiProcess.HasExited) {
            $ErrTail = if (Test-Path $ApiErrLog) { (Get-Content $ApiErrLog -Tail 30) -join "`n" } else { "" }
            throw "local-api exited unexpectedly (code=$($ApiProcess.ExitCode)).`n$ErrTail"
        }
        try {
            $Resp = Invoke-WebRequest -Uri $HealthUrl -UseBasicParsing -TimeoutSec 2
            if ($Resp.StatusCode -eq 200) {
                $Healthy = $true
                break
            }
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }

    if (-not $Healthy) {
        throw "Timed out waiting ${StartupTimeoutSec}s for GET $HealthUrl to return HTTP 200."
    }

    Write-Host "[HARNESS-LM] local-api is healthy (200 OK)."
    if ($CheckOnly) {
        Write-Host "[HARNESS-LM] -CheckOnly succeeded; shutting down local-api cleanly."
        return
    }

    Write-Host "[HARNESS-LM] Launching offline Streamlit dashboard at http://127.0.0.1:${UiPort} ..."
    Push-Location $RepoRoot
    try {
        & $PythonExe -m streamlit run app.py `
            --server.address 127.0.0.1 `
            --server.port "$UiPort" `
            --server.headless true `
            --browser.gatherUsageStats false
    } finally {
        Pop-Location
    }
} finally {
    if ($null -ne $ApiProcess -and -not $ApiProcess.HasExited) {
        Write-Host "[HARNESS-LM] Stopping local-api (PID=$($ApiProcess.Id))..."
        Stop-Process -Id $ApiProcess.Id -Force -ErrorAction SilentlyContinue
    }
}
