@echo off
setlocal
title Sim-to-PX4: JSBSim ONNX RL Policy Live Flight
echo Confirm gz_rc_cessna is airborne in QGroundControl before launching.
wsl.exe -d Ubuntu -u zhu --cd /mnt/d/Fixwing -- bash tools/fixwing_sitl.sh launch onnx
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" echo ONNX launcher failed with exit code %RESULT%. 1>&2
pause
exit /b %RESULT%
