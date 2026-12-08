@echo off
title ROS 2 Fixed-Wing Offboard Test (uXRCE-DDS)
echo ============================================================
echo   ROS 2 Offboard Fixed-Wing Control Launcher (uXRCE-DDS)
echo ============================================================
echo.
echo [1/2] Ensuring MicroXRCEAgent is running on UDP 8888...
wsl -d Ubuntu -u zhu -- bash -c "pgrep -x MicroXRCEAgent >/dev/null || nohup MicroXRCEAgent udp4 -p 8888 >/tmp/uxrce_agent.log 2>&1 &"
timeout /t 2 /nobreak >nul

echo [2/2] Running ROS 2 Fixed-Wing Offboard S-Turn Demo (30s)...
echo       (Make sure the plane is already airborne in QGroundControl!)
wsl -d Ubuntu -u zhu -- bash -c "source /opt/ros/jazzy/setup.bash; source ~/fixwing_ws/install/setup.bash; python3 /mnt/d/Fixwing/fixwing_offboard_node.py --mode attitude --duration 30"
pause
