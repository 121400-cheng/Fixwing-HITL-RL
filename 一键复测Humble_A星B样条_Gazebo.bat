@echo off
setlocal
title Fixwing Gazebo SITL - A* B-spline regression
echo Start the gz_rc_cessna simulation and put it in airborne Hold in QGroundControl.
echo The regression runs each case in sequence and writes matrix.csv.
echo.
wsl.exe -d Ubuntu -u zhu --cd "%~dp0." --exec bash tools/fixwing_sitl.sh astar-regression %*
set "RESULT=%ERRORLEVEL%"
echo.
if "%RESULT%"=="0" (
    echo PASS - All selected Gazebo cases passed.
) else (
    echo FAIL - At least one case failed or the regression could not start. Exit code %RESULT%.
)
if not defined FIXWING_NO_PAUSE pause
exit /b %RESULT%
