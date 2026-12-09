@echo off
setlocal
title ROS 2 3D Obstacle Avoidance Flight (PX4 Offboard)
set "RUN_ID="
for /f %%I in ('powershell.exe -NoProfile -Command "[guid]::NewGuid().Guid"') do set "RUN_ID=%%I"
if not defined RUN_ID (
    echo Cannot create a run identifier. 1>&2
    exit /b 1
)

echo Confirm gz_rc_cessna is airborne in QGroundControl before launching.
wsl.exe -d Ubuntu -u zhu --cd /mnt/d/Fixwing -- bash tools/fixwing_sitl.sh launch obstacle "%RUN_ID%"
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" goto finished

python "%~dp0traj_planning_3d\plot_obstacle_flight.py" --out-dir "%~dp0.fixwing-runs\%RUN_ID%"
set "RESULT=%ERRORLEVEL%"

:finished
if not "%RESULT%"=="0" echo 3D obstacle run failed with exit code %RESULT%. 1>&2
pause
exit /b %RESULT%
