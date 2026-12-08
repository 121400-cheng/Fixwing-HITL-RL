@echo off
title Sim-to-PX4: JSBSim ONNX RL Policy Live Flight
echo ============================================================
echo   JSBSim-Trained ONNX RL Policy -^> PX4 Live Flight (45s)
echo ============================================================
echo.
echo [1/2] Ensuring MicroXRCEAgent is running on UDP 8888...
wsl -d Ubuntu -u zhu -- bash -c "pgrep -x MicroXRCEAgent >/dev/null || nohup MicroXRCEAgent udp4 -p 8888 >/tmp/uxrce_agent.log 2>&1 &"
timeout /t 1 /nobreak >nul

echo [2/2] Running ONNX RL policy node (make sure plane is airborne in QGC)...
wsl -d Ubuntu -u zhu -- bash -c "source /opt/ros/jazzy/setup.bash; source ~/fixwing_ws/install/setup.bash; python3 /mnt/d/Fixwing/rl_jsbsim/ros2_onnx_policy_node.py --onnx /mnt/d/Fixwing/rl_jsbsim/policy_jsbsim_fixwing.onnx --duration 45"
pause
