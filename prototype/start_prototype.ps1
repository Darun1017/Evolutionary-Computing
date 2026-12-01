param(
    [switch]$Dev
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$BackendDir = Join-Path $Root "backend"
$FrontendDir = Join-Path $Root "frontend"

# Free ports 8000 / 3000 if a previous session left listeners behind
foreach ($port in @(8000, 3000)) {
    $conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    foreach ($c in $conns) {
        if ($c.OwningProcess -gt 0) {
            Write-Host "Stopping existing process PID $($c.OwningProcess) on port $port..." -ForegroundColor DarkYellow
            cmd /c "taskkill /PID $($c.OwningProcess) /T /F" | Out-Null
        }
    }
}

$BuildIdPath = Join-Path $FrontendDir ".next\BUILD_ID"
if (-not $Dev -and -not (Test-Path $BuildIdPath)) {
    Write-Host "Building Next.js production bundle (first run)..." -ForegroundColor Cyan
    npm --prefix $FrontendDir run build
}

Write-Host "Starting TD-CCEA FastAPI Backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$BackendProc = Start-Process -FilePath "python" `
    -ArgumentList "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $BackendDir `
    -NoNewWindow -PassThru

$NextScript = if ($Dev) { "dev" } else { "start" }
Write-Host "Starting Next.js Frontend ($NextScript mode) on http://localhost:3000 ..." -ForegroundColor Cyan
$FrontendProc = Start-Process -FilePath "npm.cmd" `
    -ArgumentList "run", $NextScript `
    -WorkingDirectory $FrontendDir `
    -NoNewWindow -PassThru

# Wait until both HTTP servers are genuinely ready before prompting user
$Deadline = (Get-Date).AddSeconds(45)
$BackendUp = $false
$FrontendUp = $false
while ((Get-Date) -lt $Deadline) {
    if (-not $BackendUp) {
        try {
            $r = Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/health" -UseBasicParsing -TimeoutSec 2
            if ($r.StatusCode -eq 200) { $BackendUp = $true }
        } catch {}
    }
    if (-not $FrontendUp) {
        try {
            $r = Invoke-WebRequest -Uri "http://localhost:3000" -UseBasicParsing -TimeoutSec 2
            if ($r.StatusCode -eq 200) { $FrontendUp = $true }
        } catch {}
    }
    if ($BackendUp -and $FrontendUp) { break }
    Start-Sleep -Milliseconds 400
}

Write-Host ""
if ($BackendUp -and $FrontendUp) {
    Write-Host "READY! Both servers are online and responsive:" -ForegroundColor Green
} else {
    Write-Host "WARNING: Timed out waiting for servers (Backend=$BackendUp, Frontend=$FrontendUp)." -ForegroundColor Yellow
}
Write-Host "  Frontend: http://localhost:3000"
Write-Host "  Backend:  http://127.0.0.1:8000/docs"
Write-Host ""

try {
    Read-Host "Press Enter (or Ctrl+C) to stop both servers cleanly"
} finally {
    if ($FrontendProc -and -not $FrontendProc.HasExited) {
        cmd /c "taskkill /PID $($FrontendProc.Id) /T /F" | Out-Null
    }
    if ($BackendProc -and -not $BackendProc.HasExited) {
        cmd /c "taskkill /PID $($BackendProc.Id) /T /F" | Out-Null
    }
    foreach ($port in @(8000, 3000)) {
        $conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
        foreach ($c in $conns) {
            if ($c.OwningProcess -gt 0) {
                cmd /c "taskkill /PID $($c.OwningProcess) /T /F" | Out-Null
            }
        }
    }
    Write-Host "Servers stopped cleanly." -ForegroundColor Yellow
}
