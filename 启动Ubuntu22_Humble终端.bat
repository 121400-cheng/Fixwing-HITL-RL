@echo off
title Ubuntu 22.04 + ROS 2 Humble (Jetson-Aligned WSL2)
echo ============================================================
echo   Entering Ubuntu-22.04 WSL2 (ROS 2 Humble + px4_msgs + ORT)
echo   Shared workspace: /mnt/d/Fixwing
echo ============================================================
wsl.exe -d Ubuntu-22.04 -u zhu --cd /mnt/d/Fixwing --exec bash tools/fixwing_humble.sh terminal
