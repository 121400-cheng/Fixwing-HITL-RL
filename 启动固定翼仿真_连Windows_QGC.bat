@echo off
setlocal
title PX4 SITL + Gazebo Harmonic (gz_rc_cessna)
echo ============================================================
echo   PX4 SITL + Gazebo Harmonic (gz_rc_cessna) Launcher
echo ============================================================
echo.
echo [1/3] Cleaning up any old PX4 / Gazebo / Agent processes in WSL2...
wsl -d Ubuntu -u zhu -- bash -c "pkill -9 -x px4 2>/dev/null; pkill -9 -f '[g]z sim' 2>/dev/null; pkill -9 -x MicroXRCEAgent 2>/dev/null; true"
timeout /t 1 /nobreak >nul

echo [2/3] Getting WSL2 IP for QGroundControl...
for /f "tokens=1" %%i in ('wsl -d Ubuntu -u zhu -- hostname -I') do set WSL_IP=%%i
echo       WSL2 IP: %WSL_IP%
echo.
echo   In Windows QGroundControl:
echo   If not auto-connected, go to:
echo     Application Settings -^> Comm Links -^> Add
echo     Type: UDP   ^|   Server Addresses: %WSL_IP%:18570
echo.
echo [3/3] Starting verified MicroXRCEAgent on UDP 8888, then PX4 SITL + Gazebo Harmonic...
wsl.exe -d Ubuntu -u zhu --cd /mnt/d/Fixwing -- bash tools/fixwing_sitl.sh sitl
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" echo SITL launcher exited with code %RESULT%. 1>&2
pause
exit /b %RESULT%
