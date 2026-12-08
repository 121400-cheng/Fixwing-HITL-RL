@echo off
title ROS 2 3D Obstacle Avoidance Flight (PX4 Offboard)
echo ============================================================
echo   ROS 2 3D Cluttered Obstacle Avoidance Flight (PX4)
echo ============================================================
wsl -d Ubuntu -u zhu -- bash -c "pgrep -x MicroXRCEAgent >/dev/null || nohup MicroXRCEAgent udp4 -p 8888 >/tmp/uxrce_agent.log 2>&1 &"
timeout /t 1 /nobreak >nul
wsl -d Ubuntu -u zhu -- bash -c "source /opt/ros/jazzy/setup.bash; source ~/fixwing_ws/install/setup.bash; python3 /mnt/d/Fixwing/traj_planning_3d/ros2_3d_obstacle_planner_node.py --duration 60"
python d:\Fixwing\traj_planning_3d\plot_obstacle_flight.py
pause
