$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

Write-Host "Starting KnowledgeMesh Studio (FastAPI + Vite)..." -ForegroundColor Cyan

# Start FastAPI backend on port 8000
$BackendArgs = "-m uvicorn app.main:app --host 127.0.0.1 --port 8000 --app-dir backend"
$BackendProc = Start-Process -FilePath "$Root\.venv\Scripts\python.exe" -ArgumentList $BackendArgs -PassThru -NoNewWindow

Write-Host "Backend started on http://127.0.0.1:8000 (PID $($BackendProc.Id))" -ForegroundColor Green
Write-Host "Frontend production UI is also served at http://127.0.0.1:8000" -ForegroundColor Cyan
Write-Host "To run Vite dev server separately: cd frontend; npm run dev" -ForegroundColor Gray

Wait-Process -Id $BackendProc.Id
