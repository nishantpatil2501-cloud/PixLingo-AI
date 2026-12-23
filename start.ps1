# Starts the Darkroom Image Captioner (FastAPI + built frontend on port 8000)
# and opens a temporary public HTTPS link using a Cloudflare quick tunnel.
# Press Ctrl+C in this window to stop both cleanly.

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$DistIndex = Join-Path $Root "frontend\dist\index.html"
$TunnelLog = Join-Path $env:TEMP "darkroom-cloudflared.log"

if (-not (Test-Path $Python)) {
    Write-Host "ERROR: Virtual environment not found at $Python" -ForegroundColor Red
    Write-Host "Create it first with: python -m venv .venv"
    exit 1
}

$CloudflaredPath = $null
$CloudflaredCmd = Get-Command cloudflared -ErrorAction SilentlyContinue
if ($CloudflaredCmd) {
    $CloudflaredPath = $CloudflaredCmd.Source
} else {
    foreach ($candidate in @(
        "C:\Program Files (x86)\cloudflared\cloudflared.exe",
        "C:\Program Files\cloudflared\cloudflared.exe",
        (Join-Path $Root "cloudflared.exe")
    )) {
        if (Test-Path $candidate) {
            $CloudflaredPath = $candidate
            break
        }
    }
}
if (-not $CloudflaredPath) {
    Write-Host "ERROR: cloudflared is not installed or not found." -ForegroundColor Red
    Write-Host "Install it with: winget install --id Cloudflare.cloudflared --exact"
    exit 1
}

if (-not (Test-Path $DistIndex)) {
    Write-Host "frontend/dist not found - building frontend first..." -ForegroundColor Yellow
    Push-Location (Join-Path $Root "frontend")
    npm.cmd run build
    Pop-Location
}

if (Test-Path $TunnelLog) {
    Remove-Item $TunnelLog -Force -ErrorAction SilentlyContinue
}

$BackendProc = $null
$TunnelProc = $null

try {
    Write-Host "Starting Darkroom backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
    $BackendProc = Start-Process `
        -FilePath $Python `
        -ArgumentList "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000" `
        -WorkingDirectory $Root `
        -PassThru `
        -NoNewWindow

    # Wait for /health to respond before opening the tunnel
    $Ready = $false
    for ($i = 0; $i -lt 40; $i++) {
        if ($BackendProc.HasExited) {
            throw "Backend exited early. Check the output above."
        }
        try {
            $resp = Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -TimeoutSec 2
            if ($resp.status -eq "ok") {
                $Ready = $true
                break
            }
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }

    if (-not $Ready) {
        throw "Timed out waiting for backend /health on port 8000."
    }

    Write-Host "Backend is ready! Opening Cloudflare quick tunnel ..." -ForegroundColor Cyan
    $TunnelErrLog = Join-Path $env:TEMP "darkroom-cloudflared.err.log"
    if (Test-Path $TunnelErrLog) { Remove-Item $TunnelErrLog -Force -ErrorAction SilentlyContinue }

    $TunnelProc = Start-Process `
        -FilePath $CloudflaredPath `
        -ArgumentList "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8000" `
        -RedirectStandardOutput $TunnelLog `
        -RedirectStandardError $TunnelErrLog `
        -PassThru `
        -NoNewWindow

    $PublicUrl = $null
    for ($i = 0; $i -lt 60; $i++) {
        if ($TunnelProc.HasExited) {
            throw "cloudflared exited early. Check $TunnelErrLog"
        }
        foreach ($logFile in @($TunnelLog, $TunnelErrLog)) {
            if (Test-Path $logFile) {
                $content = Get-Content $logFile -Raw -ErrorAction SilentlyContinue
                if ($content -match "(https://[a-z0-9-]+\.trycloudflare\.com)") {
                    $PublicUrl = $Matches[1]
                    break
                }
            }
        }
        if ($PublicUrl) { break }
        Start-Sleep -Milliseconds 500
    }

    Write-Host ""
    Write-Host "==========================================================" -ForegroundColor Green
    Write-Host "  Local URL : http://127.0.0.1:8000" -ForegroundColor White
    if ($PublicUrl) {
        Write-Host "  Public URL: $PublicUrl" -ForegroundColor Green
    } else {
        Write-Host "  Public URL: still starting - check $TunnelErrLog" -ForegroundColor Yellow
    }
    Write-Host "==========================================================" -ForegroundColor Green
    Write-Host "Press Ctrl+C to stop both the backend and the tunnel." -ForegroundColor Gray
    Write-Host ""

    while (-not $BackendProc.HasExited -and -not $TunnelProc.HasExited) {
        Start-Sleep -Seconds 1
    }
}
finally {
    Write-Host "`nStopping Darkroom server and tunnel..." -ForegroundColor Yellow
    if ($TunnelProc -and -not $TunnelProc.HasExited) {
        Stop-Process -Id $TunnelProc.Id -Force -ErrorAction SilentlyContinue
    }
    if ($BackendProc -and -not $BackendProc.HasExited) {
        Stop-Process -Id $BackendProc.Id -Force -ErrorAction SilentlyContinue
    }
    Write-Host "Stopped." -ForegroundColor Gray
}
