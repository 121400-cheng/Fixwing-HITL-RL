#!/usr/bin/env bash
# Humble side of the WSL2 Fixwing SITL connection.

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
workspace="$HOME/.local/share/fixwing-sitl/ros-humble"
overlay="$workspace/install"

load_humble() {
    source /opt/ros/humble/setup.bash || return 1
    if [[ ! -r "$overlay/setup.bash" ]]; then
        printf 'Missing the compatible Humble px4_msgs overlay. Run prepare-humble-overlay from Ubuntu first.\n' >&2
        return 1
    fi
    source "$overlay/setup.bash" || return 1
    export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
    # The Ubuntu distributions share a network namespace but have separate /dev/shm mounts.
    export FASTDDS_BUILTIN_TRANSPORTS=UDPv4
    export ROS_DOMAIN_ID="${1:-${ROS_DOMAIN_ID:-0}}"
}

if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    [[ ! -r "$HOME/.bashrc" ]] || source "$HOME/.bashrc"
    load_humble
    return $?
fi

set -e
case "${1:-}" in
    prepare)
        source /opt/ros/humble/setup.bash
        mkdir -p -- "$workspace/src"
        exec 8>"$workspace/build.lock"
        flock 8
        tar -xf - -C "$workspace/src"
        CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-6}" \
            colcon --log-base "$workspace/log" build --base-paths "$workspace/src" \
            --build-base "$workspace/build" --install-base "$overlay" \
            --packages-select px4_msgs --cmake-args -DBUILD_TESTING=OFF
        ;;
    check)
        load_humble "${2:-}"
        exec timeout 12 python3 -B -u "$repo/tools/check_sitl_dds.py" \
            --overlay "$overlay" --domain "$ROS_DOMAIN_ID"
        ;;
    launch)
        load_humble "$2"
        timeout 12 python3 -B -u "$repo/tools/check_sitl_dds.py" \
            --overlay "$overlay" --domain "$ROS_DOMAIN_ID" --require-idle
        controller="$repo/traj_planning_3d/ros2_astar_bspline_px4_node.py"
        if [[ "${4:-}" == replan ]]; then
            controller="$repo/tools/exercise_astar_replan.py"
        fi
        if [[ -n "${4:-}" ]]; then
            exec timeout --signal=INT --kill-after=5s 85s python3 -B "$controller" --out-dir "$3" --gazebo-scene
        fi
        exec python3 -B "$controller" --out-dir "$3" --gazebo-scene
        ;;
    terminal)
        exec bash --rcfile "$repo/tools/fixwing_humble.sh" -i
        ;;
    *) printf 'Usage: %s {prepare|check [domain]|launch domain output-directory|terminal}\n' "$0" >&2; exit 2 ;;
esac
