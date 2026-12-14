#!/usr/bin/env bash
# Shared entry point for the pinned WSL2 gz_rc_cessna setup.
set -e
export LC_ALL=C

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
state="$HOME/.local/share/fixwing-sitl"
overlay="$state/ros/install"
agent="${FIXWING_AGENT:-$state/agent-2.4.3/bin/MicroXRCEAgent}"
px4_bin="$HOME/PX4-Autopilot/build/px4_sitl_default/bin"

fail() {
    printf 'Fixwing: %s\n' "$*" >&2
    exit 1
}

jazzy() {
    [[ -r /opt/ros/jazzy/setup.bash ]] || fail "Missing /opt/ros/jazzy/setup.bash"
    source /opt/ros/jazzy/setup.bash || fail "Jazzy setup failed"
    [[ "${ROS_DISTRO:-}" == jazzy ]] || fail "Expected ROS_DISTRO=jazzy"
}

load_overlay() {
    jazzy
    [[ -r "$overlay/setup.bash" ]] || fail "Missing $overlay/setup.bash. Run prepare-overlay first"
    source "$overlay/setup.bash" || fail "Fixwing overlay setup failed"
    python3 "$repo/tools/px4_msgs_overlay.py" verify || fail "Fixwing overlay failed schema verification"
}

lock_controller() {
    mkdir -p -- "$state"
    # Regression owns the lock across the entire matrix and passes it to its launch children.
    if ! [[ "/proc/$$/fd/9" -ef "$state/controller.lock" ]]; then
        exec 9>>"$state/controller.lock"
    fi
    flock -n 9 || fail "Another Fixwing launcher or controller holds the lock"
}

verify_agent() {
    [[ "$agent" == /* && -x "$agent" ]] || {
        printf 'Agent executable missing: %s\n' "$agent" >&2
        return 1
    }
    local executable prefix links linked_library
    executable="$(realpath -e -- "$agent")" || return 1
    prefix="$(dirname -- "$(dirname -- "$executable")")"
    agent_libraries="$prefix/lib:$prefix/lib64:/opt/ros/jazzy/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    links="$(LD_LIBRARY_PATH="$agent_libraries" ldd "$agent")" || return 1
    linked_library="$(awk '/libmicroxrcedds_agent\.so\./ && $2 == "=>" {print $3}' <<< "$links")"
    [[ -n "$linked_library" ]] || return 1
    agent_library="$(realpath -e -- "$linked_library")" || return 1
    if [[ "$links" == *"not found"* || "${agent_library##*/}" != libmicroxrcedds_agent.so.2.4.3 ]]; then
        printf 'Agent dependency does not resolve to 2.4.3: %s\n' "$agent_library" >&2
        return 1
    fi
    printf 'Agent 2.4.3: %s (%s)\n' "$agent" "$agent_library"
}

inspect_port() {
    local listener
    listener="$(ss -H -lunp 'sport = :8888')" || return 2
    [[ -n "$listener" ]] || { printf 'UDP 8888: unbound\n'; return 1; }
    printf 'UDP 8888: bound: %s\n' "$listener"
    if [[ "$listener" != *$'\n'* && "$listener" =~ pid=([0-9]+), ]]; then
        local owner="${BASH_REMATCH[1]}"
        if [[ -n "${agent_library:-}" && "$listener" != *"pid="*"pid="* && "/proc/$owner/exe" -ef "$agent" ]] &&
            grep -Fq -- "$agent_library" "/proc/$owner/maps"; then
            return 0
        fi
    fi
    printf 'UDP 8888 owner is not a verified compatible Agent\n' >&2
    return 2
}

inspect_px4() {
    local -a pids
    mapfile -t pids < <(pgrep -x -u "$UID" px4)
    if [[ "${#pids[@]}" != 1 || ! "/proc/${pids[0]}/exe" -ef "$px4_bin/px4" ]] ||
        ! grep -zFxq 'PX4_SIM_MODEL=gz_rc_cessna' "/proc/${pids[0]}/environ"; then
        printf 'PX4 XRCE session: unavailable (expected one running gz_rc_cessna SITL)\n' >&2
        return 2
    fi
    # These PX4 symlinks are daemon clients; status and param show cannot start a server.
    local status
    status="$(timeout 4 "$px4_bin/px4-uxrce_dds_client" --instance 0 status 2>&1)" || {
        printf '%s\nPX4 XRCE session: unavailable\n' "$status" >&2
        return 2
    }
    status="$(sed -E 's/\x1b\[[0-9;]*m//g' <<< "$status")"
    printf '%s\n' "$status"
    if ! grep -Eq 'Agent IP:[[:space:]]*127\.0\.0\.1([[:space:]]|$)' <<< "$status" ||
        ! grep -Eq 'Agent port:[[:space:]]*8888([[:space:]]|$)' <<< "$status"; then
        printf 'PX4 XRCE session: unexpected Agent endpoint\n' >&2
        return 2
    fi
    local params
    params="$(timeout 4 "$px4_bin/px4-param" --instance 0 show UXRCE_DDS_DOM_ID)" || return 2
    px4_domain="$(sed -nE 's/\x1b\[[0-9;]*m//g; s/^.*UXRCE_DDS_DOM_ID[^:]*:[[:space:]]*([0-9]+)[[:space:]]*$/\1/p' <<< "$params")"
    if ! [[ "$px4_domain" =~ ^[0-9]+$ ]]; then
        printf 'PX4 DDS Domain: unavailable\n' >&2
        return 2
    fi
    printf 'PX4 DDS Domain: %s\n' "$px4_domain"
    if grep -Eq 'Running, connected([[:space:]]|$)' <<< "$status"; then
        printf 'PX4 XRCE session: established\n'
        return 0
    fi
    printf 'PX4 XRCE session: not established\n'
    return 1
}

start_agent_if_needed() {
    local port_status=0
    inspect_port || port_status=$?
    case "$port_status" in
        0) return 0 ;;
        1)
            agent_log="$(mktemp "$state/agent-XXXXXX.log")"
            printf 'Starting Agent. Log: %s\n' "$agent_log"
            LD_LIBRARY_PATH="$agent_libraries" nohup "$agent" udp4 -p 8888 \
                </dev/null >"$agent_log" 2>&1 9>&- &
            agent_pid=$!
            ;;
        *) fail "UDP 8888 inspection failed. Resolve the listener before retrying" ;;
    esac
}

wait_for_bridge() {
    local agent_only="${1:-}"
    local status=1 port_status=1
    local deadline=$((SECONDS + 20))
    while (( SECONDS < deadline )); do
        if [[ -n "${agent_pid:-}" ]] && ! kill -0 "$agent_pid" 2>/dev/null; then
            fail "Agent exited before readiness. See $agent_log"
        fi
        status=0
        port_status=0
        inspect_port || port_status=$?
        (( port_status != 2 )) || fail "UDP 8888 is occupied by an unexpected process or could not be inspected"
        if (( port_status == 0 )); then
            [[ "$agent_only" != agent-only ]] || return 0
            inspect_px4 || status=$?
            (( status != 2 )) || fail "PX4 XRCE status is unavailable"
            (( status != 0 )) || return 0
        fi
        sleep 1
    done
    if [[ "$agent_only" == agent-only ]]; then
        fail "Timed out waiting for Agent to listen on UDP 8888. Log: ${agent_log:-unavailable}"
    fi
    fail "Timed out waiting for Agent listening and an established PX4 XRCE session"
}

start_verified_agent() {
    verify_agent || fail "Install or select an isolated Agent 2.4.3 (see prepare-agent)"
    mkdir -p -- "$state"
    start_agent_if_needed
    wait_for_bridge agent-only
}

probe_dds() {
    local -a domain=()
    if [[ -n "${px4_domain:-}" ]]; then
        domain=(--domain "$px4_domain")
    fi
    timeout 12 python3 -B -u "$repo/tools/check_sitl_dds.py" \
        --overlay "$overlay" "${domain[@]}" "$@"
}

humble_wsl() {
    /mnt/c/Windows/System32/wsl.exe -d Ubuntu-22.04 -u zhu --cd "$repo" \
        --exec bash tools/fixwing_humble.sh "$@"
}

start_astar_visuals() {
    if ! pgrep -u "$UID" -fx 'gz sim -g' >/dev/null; then
        nohup gz sim -g </dev/null >"$state/gazebo-gui.log" 2>&1 9>&- &
    fi
    ROS_DOMAIN_ID="$px4_domain" FASTDDS_BUILTIN_TRANSPORTS=UDPv4 \
        python3 -B -u "$repo/tools/gazebo_astar_visuals.py" --out-dir "$1" 9>&- &
    visualizer_pid=$!
    trap 'kill "$visualizer_pid" 2>/dev/null || true; wait "$visualizer_pid" 2>/dev/null || true' EXIT
}

case "${1:-}" in
    sitl)
        cd -- "$HOME/PX4-Autopilot" || fail "Missing PX4-Autopilot checkout"
        trap 'if [[ -n "${agent_pid:-}" ]]; then kill "$agent_pid" 2>/dev/null || true; fi' EXIT
        start_verified_agent
        HEADLESS=1 make px4_sitl gz_rc_cessna
        ;;
    start-agent)
        start_verified_agent
        ;;
    prepare-agent)
        jazzy
        if [[ -e "$agent" ]]; then
            verify_agent || fail "Existing selected Agent is incompatible. Select a separate prefix"
            exit 0
        fi
        [[ "$agent" == "$state/agent-2.4.3/bin/MicroXRCEAgent" ]] ||
            fail "Only the default private prefix can be provisioned"
        source_dir="$state/agent-src-2.4.3"
        mkdir -p -- "$state"
        if [[ ! -e "$source_dir" ]]; then
            git clone --depth 1 --branch v2.4.3 https://github.com/eProsima/Micro-XRCE-DDS-Agent.git "$source_dir"
        fi
        commit="$(git --no-optional-locks -C "$source_dir" rev-parse HEAD)"
        [[ "$commit" == 73622810d984349b80bbac0ef55fc0b694d62222 &&
            -z "$(git --no-optional-locks -C "$source_dir" status --porcelain)" ]] ||
            fail "Agent source is not the clean eProsima v2.4.3 release"
        spdlog_src="$state/spdlog-src-1.9.2"
        spdlog_prefix="$state/agent-deps-2.4.3"
        if [[ ! -e "$spdlog_src" ]]; then
            git clone --depth 1 --branch v1.9.2 https://github.com/gabime/spdlog.git "$spdlog_src"
        fi
        [[ "$(git --no-optional-locks -C "$spdlog_src" describe --tags --exact-match HEAD)" == v1.9.2 &&
            -z "$(git --no-optional-locks -C "$spdlog_src" status --porcelain)" ]] ||
            fail "spdlog source is not the clean upstream v1.9.2 release"
        cmake -S "$spdlog_src" -B "$state/spdlog-build-1.9.2" \
            -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$spdlog_prefix" \
            -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_SHARED_LIBS=OFF \
            -DSPDLOG_FMT_EXTERNAL=OFF -DSPDLOG_BUILD_EXAMPLE=OFF \
            -DSPDLOG_BUILD_TESTS=OFF -DSPDLOG_INSTALL=ON
        cmake --build "$state/spdlog-build-1.9.2" --parallel 4
        cmake --install "$state/spdlog-build-1.9.2"
        cmake -S "$source_dir" -B "$state/agent-build-2.4.3" \
            -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$state/agent-2.4.3" \
            -DCMAKE_PREFIX_PATH=/opt/ros/jazzy -DCMAKE_IGNORE_PREFIX_PATH=/usr/local \
            -DCMAKE_NO_SYSTEM_FROM_IMPORTED=ON -Dspdlog_DIR="$spdlog_prefix/lib/cmake/spdlog" \
            -DUAGENT_SUPERBUILD=OFF -DUAGENT_USE_SYSTEM_FASTDDS=ON \
            -DUAGENT_USE_SYSTEM_FASTCDR=ON -DUAGENT_USE_SYSTEM_LOGGER=ON \
            -DUAGENT_CED_PROFILE=OFF -DUAGENT_P2P_PROFILE=OFF \
            -DUAGENT_DISCOVERY_PROFILE=OFF -DUAGENT_SOCKETCAN_PROFILE=OFF
        cmake --build "$state/agent-build-2.4.3" --parallel 4
        cmake --install "$state/agent-build-2.4.3"
        verify_agent || fail "Built Agent failed dependency verification"
        ;;
    prepare-overlay)
        jazzy
        python3 "$repo/tools/px4_msgs_overlay.py" stage
        colcon --log-base "$state/ros/log" build --base-paths "$state/ros/src" \
            --build-base "$state/ros/build" --install-base "$overlay" \
            --packages-select px4_msgs --cmake-args -DBUILD_TESTING=OFF
        python3 "$repo/tools/px4_msgs_overlay.py" verify
        ;;
    prepare-humble-overlay)
        python3 "$repo/tools/px4_msgs_overlay.py" stage
        set -o pipefail
        tar -C "$state/ros/src" -cf - px4_msgs | humble_wsl prepare
        ;;
    check-humble)
        inspect_px4 || fail "Start the configured SITL and Agent before checking Humble"
        humble_wsl check "$px4_domain"
        ;;
    check)
        result=0
        agent_library=
        verify_agent || result=1
        inspect_port || result=1
        inspect_px4 || result=1
        load_overlay
        if (( result == 0 )); then
            probe_dds || result=1
        else
            printf 'ROS DDS status: pending live Agent and XRCE session (ROS_DOMAIN_ID=%s, RMW_IMPLEMENTATION=%s)\n' \
                "${ROS_DOMAIN_ID:-unset}" "${RMW_IMPLEMENTATION:-unset}"
        fi
        exit "$result"
        ;;
    astar-regression)
        shift
        if [[ "${1:-}" == --help ]]; then
            printf 'Usage: %s astar-regression [calm-1|east|west|north|south|calm-2|replan ...]\n' "$0"
            exit 0
        fi
        lock_controller
        load_overlay
        verify_agent || fail "Install or select an isolated Agent 2.4.3"
        status=0
        inspect_px4 || status=$?
        (( status != 2 )) || fail "Start the gz_rc_cessna SITL and put it in airborne Hold before testing"
        start_agent_if_needed
        wait_for_bridge
        probe_dds --require-idle || fail "ROS graph or feedback check failed"
        export ROS_DOMAIN_ID="$px4_domain" RMW_IMPLEMENTATION=rmw_fastrtps_cpp FASTDDS_BUILTIN_TRANSPORTS=UDPv4
        exec python3 -B -u "$repo/tools/astar_sitl_regression.py" "$@"
        ;;
    launch)
        shift
        case "${1:-}" in
            offboard)
                control=("$repo/fixwing_offboard_node.py" --mode attitude --duration 30)
                ;;
            onnx)
                model="$repo/rl_jsbsim/policy_jsbsim_fixwing.onnx"
                [[ -r "$model" ]] || fail "Missing model: $model"
                [[ -r "${model%.onnx}.json" ]] ||
                    fail "Missing ${model%.onnx}.json. Retrain with rl_jsbsim/train_ppo_and_export.py (obs v2)"
                control=("$repo/rl_jsbsim/ros2_onnx_policy_node.py" --onnx "$model" --duration 45)
                ;;
            obstacle)
                [[ "${2:-}" =~ ^[0-9a-fA-F-]{36}$ ]] || fail "Expected a per-run UUID"
                run="$repo/.fixwing-runs/$2"
                control=("$repo/traj_planning_3d/ros2_3d_obstacle_planner_node.py" --duration 60 --out-dir "$run")
                ;;
            astar-humble)
                [[ "${3:-}" == "" || "${3:-}" == regression || "${3:-}" == replan ]] ||
                    fail "Unknown Humble A* launch mode"
                if [[ -n "${3:-}" ]]; then
                    [[ "${2:-}" =~ ^[0-9a-fA-F-]{36}$ ]] ||
                        fail "A regression case requires a run UUID"
                    [[ "/proc/$$/fd/9" -ef "$state/controller.lock" ]] ||
                        fail "Start regression cases through astar-regression"
                fi
                if [[ -n "${2:-}" ]]; then
                    [[ "$2" =~ ^[0-9a-fA-F-]{36}$ ]] || fail "Expected a per-run UUID"
                    run="$repo/.fixwing-runs/$2"
                fi
                ;;
            *) fail "Usage: $0 launch {offboard|onnx|obstacle UUID|astar-humble [UUID]}" ;;
        esac
        lock_controller
        load_overlay
        verify_agent || fail "Install or select an isolated Agent 2.4.3"
        status=0
        inspect_px4 || status=$?
        (( status != 2 )) || fail "Start the configured SITL and verify its XRCE settings before launching control"
        start_agent_if_needed
        wait_for_bridge
        probe_dds --require-idle || fail "ROS graph or feedback check failed"
        if [[ -n "${run:-}" ]]; then
            mkdir -p -- "$repo/.fixwing-runs"
            mkdir -- "$run" || fail "Run directory is not new: $run"
        fi
        if [[ "$1" == astar-humble ]]; then
            out_dir="${run:-$repo/traj_planning_3d}"
            start_astar_visuals "$out_dir"
            humble_wsl launch "$px4_domain" "$out_dir" "${3:-}"
            exit $?
        fi
        exec python3 "${control[@]}"
        ;;
    *) fail "Usage: $0 {sitl|start-agent|prepare-agent|prepare-overlay|prepare-humble-overlay|check|check-humble|astar-regression|launch ...}" ;;
esac
