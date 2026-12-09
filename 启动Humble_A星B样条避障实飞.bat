@echo off
setlocal
title ROS 2 Humble (Ubuntu 22.04) - A* + B-Spline + Delay-MPC Live PX4 Flight
echo ============================================================
echo   Launching A* + Cubic B-Spline + Delay-MPC under Ubuntu-22.04
echo   (ROS 2 Humble, Jetson-aligned environment)
echo   Make sure PX4 SITL is airborne and loitering in QGC first!
echo ============================================================
wsl.exe -d Ubuntu -u zhu --cd /mnt/d/Fixwing --exec bash tools/fixwing_sitl.sh launch astar-humble "%~1"
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" echo Humble A* launcher exited with code %RESULT%. 1>&2
pause
exit /b %RESULT%
