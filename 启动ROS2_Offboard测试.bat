@echo off
setlocal
title ROS 2 Fixed-Wing Offboard Test (uXRCE-DDS)
echo Confirm gz_rc_cessna is airborne in QGroundControl before launching.
wsl.exe -d Ubuntu -u zhu --cd /mnt/d/Fixwing -- bash tools/fixwing_sitl.sh launch offboard
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" echo Offboard launcher failed with exit code %RESULT%. 1>&2
pause
exit /b %RESULT%
