@echo off
setlocal
title Fixwing ROS 2 SITL Read-Only Communication Check
wsl.exe -d Ubuntu -u zhu --cd /mnt/d/Fixwing -- bash tools/fixwing_sitl.sh check
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" echo Communication check failed with exit code %RESULT%. 1>&2
pause
exit /b %RESULT%
