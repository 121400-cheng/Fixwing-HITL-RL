@echo off
title PX4 SITL + Gazebo Harmonic (gz_rc_cessna)
echo ============================================================
echo   PX4 SITL + Gazebo Harmonic (gz_rc_cessna) Launcher
echo ============================================================
echo.
echo [1/3] Cleaning up any old PX4 / Gazebo processes in WSL2...
wsl -d Ubuntu -u zhu -- bash -c "pkill -9 -x px4 2>/dev/null; pkill -9 -f '[g]z sim' 2>/dev/null; true"
timeout /t 1 /nobreak >nul

echo [2/3] Getting WSL2 IP address...
for /f "tokens=1" %%i in ('wsl -d Ubuntu -u zhu -- hostname -I') do set WSL_IP=%%i
echo       WSL2 IP: %WSL_IP%
echo.
echo   In Windows QGroundControl:
echo   If not auto-connected, go to:
echo     Application Settings -^> Comm Links -^> Add
echo     Type: UDP   ^|   Server Addresses: %WSL_IP%:18570
echo.
echo [3/3] Starting PX4 SITL + Gazebo Harmonic (HEADLESS=1)...
wsl -d Ubuntu -u zhu -- bash -c "cd ~/PX4-Autopilot && HEADLESS=1 make px4_sitl gz_rc_cessna"
pause
