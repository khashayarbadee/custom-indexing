@echo off
REM ============================================================
REM  Custom Indexing - start the dashboard and open it
REM  Double-click to start. Safe to run again:
REM  if the dashboard is already running, it just opens the page.
REM ============================================================
setlocal
set REPO=%~dp0
set PORT=8501

REM --- already running? skip the boot ---
powershell -NoProfile -Command "try { $c = New-Object Net.Sockets.TcpClient('127.0.0.1', %PORT%); $c.Close(); exit 0 } catch { exit 1 }"
if %errorlevel%==0 goto open

echo Starting dashboard (first boot takes ~10 seconds)...
start "Custom Indexing Dashboard" /MIN cmd /c "cd /d "%REPO%" && ".venv\Scripts\python.exe" -m streamlit run src\dashboard\Index_Builder.py --server.address 127.0.0.1 --server.port %PORT% --server.headless true"

set /a tries=0
:waitloop
timeout /t 2 /nobreak >nul
powershell -NoProfile -Command "try { $c = New-Object Net.Sockets.TcpClient('127.0.0.1', %PORT%); $c.Close(); exit 0 } catch { exit 1 }"
if %errorlevel%==0 goto open
set /a tries+=1
if %tries% lss 10 goto waitloop
echo Dashboard did not come up in 20s - check the minimized window for errors.
pause
exit /b 1

:open
start "" "http://127.0.0.1:%PORT%"
exit /b 0
