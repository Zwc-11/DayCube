@echo off
setlocal
cd /d "%~dp0"
set "DAYCUBE_PREVIEW_SCRIPT=%~dp0services\recon\live_preview.py"
if /i "%~1"=="--stop" (
  powershell -NoProfile -Command "$listener = Get-NetTCPConnection -LocalAddress 127.0.0.1 -LocalPort 7786 -State Listen -ErrorAction SilentlyContinue; if ($listener) { $process = Get-CimInstance Win32_Process -Filter ('ProcessId = ' + $listener.OwningProcess); if ($process.CommandLine -like ('*' + $env:DAYCUBE_PREVIEW_SCRIPT + '*')) { Stop-Process -Id $process.ProcessId } else { Write-Error 'The listener belongs to another program.'; exit 1 } }"
  exit /b
)
if not exist "services\recon\.venv\Scripts\python.exe" (
  uv sync --project services\recon
  if errorlevel 1 exit /b 1
)
if not exist "node_modules\three\build\three.module.js" (
  echo Run npm ci in the DAYCUBE directory to install the viewer libraries.
  exit /b 1
)
echo Open http://127.0.0.1:7786 when the server is ready. Press Ctrl+C to stop it.
if "%~1"=="" if exist "exports\street-view\front-camera.mp4" (
  services\recon\.venv\Scripts\python.exe "%DAYCUBE_PREVIEW_SCRIPT%" --sample "exports\street-view\front-camera.mp4"
  exit /b
)
services\recon\.venv\Scripts\python.exe "%DAYCUBE_PREVIEW_SCRIPT%" %*
