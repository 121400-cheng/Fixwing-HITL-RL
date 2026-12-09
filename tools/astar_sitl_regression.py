#!/usr/bin/env python3
"""Check the Gazebo Cessna A* flight and first Hold orbit using PX4 telemetry."""
import argparse
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid

from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.empty_pb2 import Empty
from gz.msgs10.entity_pb2 import Entity
from gz.msgs10.entity_plugin_v_pb2 import EntityPlugin_V
from gz.msgs10.wind_pb2 import Wind
from gz.transport13 import Node as GazeboNode
import numpy as np
from px4_msgs.msg import PositionSetpoint, PositionSetpointTriplet, TimesyncStatus, VehicleLocalPosition, VehicleStatus
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / ".fixwing-runs"
WORLD = "/world/default"
GOAL_RADIUS_M = 5.0
MAX_POSITION_GAP_US = 500_000
ARMED = VehicleStatus.ARMING_STATE_ARMED
HOLD = VehicleStatus.NAVIGATION_STATE_AUTO_LOITER
OFFBOARD = VehicleStatus.NAVIGATION_STATE_OFFBOARD
CASES = {
    "calm-1": (0.0, 0.0), "east": (2.5, 0.0), "west": (-2.5, 0.0), "north": (0.0, 2.5),
    "south": (0.0, -2.5), "calm-2": (0.0, 0.0), "replan": (2.5, 0.0),
}
FIELDS = (
    "case", "result", "failure", "run_id", "wind_east_mps", "wind_north_mps", "entry_course_deg",
    "crosswind_right_mps", "offboard_min_clearance_m", "hold_min_clearance_m", "min_clearance_m",
    "hold_entry_distance_m", "hold_center_error_m", "hold_alt_error_m", "hold_radius_m",
    "max_position_gap_ms", "orbit_complete", "replans", "controller_exit",
)


class Observer(Node):
    def __init__(self):
        super().__init__("fixwing_astar_sitl_regression")
        telemetry = QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(VehicleStatus, "/fmu/out/vehicle_status_v1", self.on_status, telemetry)
        self.create_subscription(VehicleLocalPosition, "/fmu/out/vehicle_local_position_v1", self.on_position, telemetry)
        self.create_subscription(PositionSetpointTriplet, "/fmu/out/position_setpoint_triplet", self.on_setpoint, telemetry)
        self.create_subscription(TimesyncStatus, "/fmu/out/timesync_status", self.on_timesync, telemetry)
        self.create_subscription(String, "/fixwing/astar/scene", self.on_scene,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.status = None
        self.status_received_at = 0.0
        self.reset()

    def reset(self):
        self.states = []
        self.positions = []
        self.setpoints = []
        self.timesync = []
        self.scene = None

    def on_status(self, msg):
        if self.status is not None and msg.timestamp <= self.status.timestamp:
            return
        self.status = msg
        self.status_received_at = time.monotonic()
        state = (msg.nav_state, msg.arming_state == ARMED and not msg.failsafe)
        if not self.states or state != self.states[-1][2:]:
            self.states.append((msg.nav_state_timestamp, msg.timestamp, *state))

    def on_position(self, msg):
        if (msg.xy_valid and msg.z_valid and msg.timestamp_sample
                and all(math.isfinite(value) for value in (msg.y, msg.x, msg.z))
                and (not self.positions or msg.timestamp_sample > self.positions[-1].timestamp_sample)):
            self.positions.append(msg)

    def on_setpoint(self, msg):
        if not self.setpoints or msg.timestamp > self.setpoints[-1].timestamp:
            self.setpoints.append(msg)

    def on_timesync(self, msg):
        if (msg.source_protocol == TimesyncStatus.SOURCE_PROTOCOL_DDS
                and (not self.timesync or msg.timestamp > self.timesync[-1][0])):
            self.timesync.append((msg.timestamp, msg.estimated_offset))

    def on_scene(self, msg):
        if self.scene is None:
            self.scene = json.loads(msg.data)

    def airborne_hold(self):
        return (self.status is not None and time.monotonic() - self.status_received_at < 2.0
                and self.status.arming_state == ARMED and self.status.takeoff_time > 0
                and self.status.nav_state == HOLD and not self.status.failsafe)


def spin(observer, seconds, ready=lambda: False):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and not ready():
        rclpy.spin_once(observer, timeout_sec=0.1)
    return ready()


def wind_info(gazebo):
    ok, reply = gazebo.request(f"{WORLD}/wind_info", Empty(), Empty, Wind, 600)
    return reply if ok else None


def ensure_wind(gazebo):
    initial = wind_info(gazebo)
    if initial is not None:
        return initial
    # The stock PX4 Cessna default world is entity 1. Load the system after a fresh SITL start.
    request = EntityPlugin_V(entity=Entity(id=1, name="default", type=Entity.WORLD))
    request.plugins.add(filename="gz-sim-wind-effects-system", name="gz::sim::systems::WindEffects")
    ok, result = gazebo.request(f"{WORLD}/entity/system/add", request, EntityPlugin_V, Boolean, 2000)
    if ok and result.data:
        for _ in range(4):
            initial = wind_info(gazebo)
            if initial is not None:
                return initial
    raise RuntimeError("Gazebo default world did not provide WindEffects. Check that gz_rc_cessna SITL is running.")


def set_wind(gazebo, publisher, command):
    for _ in range(8):
        publisher.publish(command)
        time.sleep(0.25)
        measured = wind_info(gazebo)
        if (measured is not None and measured.enable_wind == command.enable_wind
                and all(math.isclose(getattr(measured.linear_velocity, axis), getattr(command.linear_velocity, axis),
                                     abs_tol=1e-6) for axis in ("x", "y", "z"))):
            return
    raise RuntimeError("Gazebo did not confirm the requested wind setting.")


def launch_case(observer, batch, run_id, case):
    mode = "replan" if case == "replan" else "regression"
    with (batch / f"{case}.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            ["bash", "tools/fixwing_sitl.sh", "launch", "astar-humble", run_id, mode],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            pass_fds=(9,), start_new_session=True,
        )
        try:
            if not spin(observer, 120.0, lambda: process.poll() is not None):
                raise RuntimeError("Humble launch did not finish within 120 seconds")
            return process.returncode
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def minimum_clearance(points, obstacles):
    if len(points) < 2 or not obstacles:
        raise RuntimeError("Not enough trajectory or obstacle data to measure clearance")
    starts, edges = points[:-1], np.diff(points, axis=0)
    distances = []
    for east, north, radius, _ in obstacles:
        offset = np.array([east, north]) - starts
        length_sq = np.maximum(np.sum(edges ** 2, axis=1), 1e-12)
        fraction = np.clip(np.sum(offset * edges, axis=1) / length_sq, 0.0, 1.0)
        distances.append(np.min(np.linalg.norm(offset - edges * fraction[:, None], axis=1) - radius))
    return float(min(distances))


def en_path(samples, origin):
    return np.array([(msg.y, msg.x) for msg in samples], dtype=float).reshape(-1, 2) - origin


def azimuthal_en(latitude, longitude, ref_latitude, ref_longitude):
    lat, ref_lat, delta_lon = map(math.radians, (latitude, ref_latitude, longitude - ref_longitude))
    east = math.cos(lat) * math.sin(delta_lon)
    north = math.cos(ref_lat) * math.sin(lat) - math.sin(ref_lat) * math.cos(lat) * math.cos(delta_lon)
    dot = math.sin(ref_lat) * math.sin(lat) + math.cos(ref_lat) * math.cos(lat) * math.cos(delta_lon)
    norm = math.hypot(east, north)
    if norm == 0.0:
        return np.zeros(2)
    return np.array([east, north]) * (6_371_000.0 * math.atan2(norm, dot) / norm)


def position_at(samples, timestamp, origin):
    stamps = np.array([msg.timestamp_sample for msg in samples])
    index = int(np.searchsorted(stamps, timestamp))
    if index < len(stamps) and stamps[index] == timestamp:
        return en_path(samples[index:index + 1], origin)[0]
    if index == 0 or index == len(stamps) or stamps[index] - stamps[index - 1] > MAX_POSITION_GAP_US:
        raise RuntimeError("No fresh position samples bracket the PX4 mode change")
    before, after = en_path(samples[index - 1:index + 1], origin)
    return before + (after - before) * ((timestamp - stamps[index - 1]) / (stamps[index] - stamps[index - 1]))


def mode_time(event, timesync):
    # PX4 shifts timestamp and timestamp_sample on publication. nav_state_timestamp stays on the PX4 clock.
    px4_activation, published, _, _ = event
    nearby = [(stamp, offset) for stamp, offset in timesync if abs(stamp - published) <= 2_000_000]
    if not nearby:
        raise RuntimeError("No fresh DDS time synchronization for the PX4 mode change")
    _, offset = min(nearby, key=lambda reading: abs(reading[0] - published))
    adjusted = px4_activation - offset
    if not px4_activation or not -MAX_POSITION_GAP_US <= published - adjusted <= 2_000_000:
        raise RuntimeError("PX4 mode activation and DDS publication times did not agree")
    return adjusted


def max_position_gap(samples, activated_px4, timesync):
    if len(samples) < 2 or not timesync:
        raise RuntimeError("Insufficient synchronized position samples for clearance checks")
    stamps = np.array([msg.timestamp_sample for msg in samples])
    sync_stamps, offsets = np.array(timesync, dtype=np.int64).T
    references = np.clip(np.searchsorted(sync_stamps, stamps, side="right") - 1, 0, len(offsets) - 1)
    # A DDS offset adjustment can jump wall-clock stamps while PX4 samples keep arriving.
    px4_stamps = stamps + offsets[references]
    return int(np.diff(np.r_[activated_px4, px4_stamps]).max())


def orbit_complete(points, goal, radius):
    if len(points) < 2:
        return False
    offset = points - goal
    established = np.flatnonzero(np.linalg.norm(offset, axis=1) >= 0.65 * radius)
    if not len(established):
        return False
    east, north = offset[established[0]:].T
    angles = np.unwrap(np.arctan2(east, north))
    return bool(abs(angles[-1] - angles[0]) >= 2 * math.pi)


def loiter_radius(setpoint):
    radius = abs(setpoint.loiter_radius)
    if math.isfinite(radius) and radius > 0.0:
        return radius
    # PX4's reposition command can leave the setpoint radius unspecified.
    param = Path.home() / "PX4-Autopilot/build/px4_sitl_default/bin/px4-param"
    query = subprocess.run([str(param), "--instance", "0", "show", "NAV_LOITER_RAD"],
                           capture_output=True, text=True, timeout=4, check=False)
    match = re.search(r"NAV_LOITER_RAD\s+\[[^\]]+\]\s*:\s*([-\d.]+)", query.stdout)
    if query.returncode or not match or not abs(float(match[1])) > 0.0:
        raise RuntimeError("Cannot read the default PX4 SITL loiter radius")
    return abs(float(match[1]))


def assess_case(observer, result, run_dir):
    if not observer.scene:
        raise RuntimeError("No A* scene received; check the controller log")
    scene = observer.scene
    origin = np.asarray(scene["origin"])
    goal = np.asarray(scene["goal"])
    east, north = result["wind_east_mps"], result["wind_north_mps"]
    course = math.atan2(*goal[:2])
    result["entry_course_deg"] = round(math.degrees(course) % 360.0, 2)
    result["crosswind_right_mps"] = round(east * math.cos(course) - north * math.sin(course), 2)
    start = next((i for i, event in enumerate(observer.states) if event[2:] == (OFFBOARD, True)), None)
    if start is None:
        raise RuntimeError("PX4 never reported Offboard")
    activated = mode_time(observer.states[start], observer.timesync)
    transitions = observer.states[start + 1:]
    if not transitions or transitions[0][2:] != (HOLD, True):
        raise RuntimeError("PX4 did not transition directly from Offboard into healthy Hold")
    hold_at = mode_time(transitions[0], observer.timesync)
    if not 0 < activated < hold_at:
        raise RuntimeError("PX4 did not provide ordered mode activation timestamps")

    entry = position_at(observer.positions, hold_at, origin)
    distance = float(np.linalg.norm(entry - goal[:2]))
    result["hold_entry_distance_m"] = round(distance, 4)
    flown = [msg for msg in observer.positions if activated < msg.timestamp_sample < hold_at]
    takeoff = position_at(observer.positions, activated, origin)
    offboard = np.vstack((takeoff, en_path(flown, origin), entry))
    flight_clearance = minimum_clearance(offboard, scene["obstacles"])
    result["offboard_min_clearance_m"] = round(flight_clearance, 4)

    position = observer.positions[-1]
    if not position.xy_global or not position.z_global or not position.ref_timestamp:
        raise RuntimeError("PX4 local-to-global reference unavailable")
    # PX4 can publish the reposition setpoint just before activating Hold.
    def latest_loiter():
        return next((msg.current for msg in reversed(observer.setpoints)
                     if msg.timestamp >= max(activated, hold_at - 2_000_000) and msg.current.valid
                     and msg.current.type == PositionSetpoint.SETPOINT_TYPE_LOITER), None)

    spin(observer, 2.0, lambda: latest_loiter() is not None)
    setpoint = latest_loiter()
    if setpoint is None:
        raise RuntimeError("No PX4 loiter setpoint received for the Hold transition")
    center = azimuthal_en(setpoint.lat, setpoint.lon, position.ref_lat, position.ref_lon)
    center_error = float(np.linalg.norm(center - origin - goal[:2]))
    alt_error = abs(setpoint.alt - position.ref_alt - goal[2])
    result["hold_center_error_m"] = round(center_error, 4)
    result["hold_alt_error_m"] = round(alt_error, 4)
    if not (center_error <= 1.0 and alt_error <= 1.0):
        raise RuntimeError("PX4's reported loiter center or altitude did not match the goal Hold")
    radius = loiter_radius(setpoint)
    result["hold_radius_m"] = radius

    def hold_path():
        hold = [msg for msg in observer.positions if msg.timestamp_sample > hold_at]
        return np.vstack((entry, en_path(hold, origin)))

    result["orbit_complete"] = spin(observer, 85.0, lambda: len(observer.states) > start + 2
                                    or orbit_complete(hold_path(), goal[:2], radius))
    if len(observer.states) > start + 2:
        result["orbit_complete"] = False
    hold_clearance = minimum_clearance(hold_path(), scene["obstacles"])
    result["hold_min_clearance_m"] = round(hold_clearance, 4)
    result["min_clearance_m"] = round(min(flight_clearance, hold_clearance), 4)
    replan = run_dir / "replan-accepted.txt"
    result["replans"] = int(replan.read_text(encoding="utf-8")) if replan.exists() else 0

    samples = [msg for msg in observer.positions if msg.timestamp_sample >= activated]
    gap = max_position_gap(samples, observer.states[start][0], observer.timesync)
    result["max_position_gap_ms"] = gap / 1000.0
    if gap > MAX_POSITION_GAP_US:
        raise RuntimeError(f"PX4 position gap was {gap / 1000.0:.1f} ms (limit 500 ms)")
    if any(msg.ref_timestamp != position.ref_timestamp for msg in samples):
        raise RuntimeError("PX4 local reference reset during the measured flight")
    if result["controller_exit"] != 0:
        raise RuntimeError(f"Humble controller exited with code {result['controller_exit']}")
    if not result["orbit_complete"] or not observer.airborne_hold():
        raise RuntimeError("A complete healthy Hold orbit was not observed")
    if not distance <= GOAL_RADIUS_M:
        raise RuntimeError(f"Actual Hold activation was {distance:.3f} m from the goal (limit 5 m)")
    if min(flight_clearance, hold_clearance) <= 0.0:
        raise RuntimeError("Flown path had non-positive obstacle clearance")
    if result["case"] == "replan" and not result["replans"]:
        raise RuntimeError("The in-flight replan exercise did not accept a replacement spline")


def save_telemetry(observer, batch, case):
    with (batch / f"{case}-telemetry.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("sample_dds_time_us", "east_m", "north_m", "alt_m", "ref_timestamp"))
        writer.writerows((msg.timestamp_sample, msg.y, msg.x, -msg.z, msg.ref_timestamp) for msg in observer.positions)
    with (batch / f"{case}-modes.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("mode_activated_px4_us", "status_dds_time_us", "nav_state", "healthy"))
        writer.writerows(observer.states)
    with (batch / f"{case}-timesync.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("dds_time_us", "estimated_offset_us"))
        writer.writerows(observer.timesync)
    if observer.scene:
        (batch / f"{case}-scene.json").write_text(json.dumps(observer.scene), encoding="utf-8")


def run_case(observer, gazebo, publisher, batch, case):
    east, north = CASES[case]
    run_id = str(uuid.uuid4())
    result = {"case": case, "result": "FAIL", "run_id": run_id, "wind_east_mps": east, "wind_north_mps": north}
    observer.reset()
    try:
        if not spin(observer, 3.0, observer.airborne_hold):
            raise RuntimeError("Put the simulated Cessna in airborne Hold in QGroundControl before running")
        command = Wind(enable_wind=True)
        command.linear_velocity.x, command.linear_velocity.y = east, north
        set_wind(gazebo, publisher, command)
        spin(observer, 5.0)
        if not observer.airborne_hold():
            raise RuntimeError("The Cessna left healthy Hold before the case started")
        print(f"START {case}: wind EN=({east:+g}, {north:+g}) m/s   {run_id}", flush=True)
        result["controller_exit"] = launch_case(observer, batch, run_id, case)
        spin(observer, 0.4)
        assess_case(observer, result, RUNS / run_id)
        result["result"] = "PASS"
    except (RuntimeError, OSError, subprocess.SubprocessError, KeyboardInterrupt) as exc:
        result["failure"] = str(exc) or "Interrupted"
        if isinstance(exc, KeyboardInterrupt):
            raise
    finally:
        save_telemetry(observer, batch, case)
        with (batch / "matrix.csv").open("a", encoding="utf-8", newline="") as file:
            csv.DictWriter(file, fieldnames=FIELDS).writerow(result)
        print(f"{case}: {result['result']} | clearance={result.get('min_clearance_m', '?')} m | "
              f"Hold at {result.get('hold_entry_distance_m', '?')} m | {result.get('failure', '')}", flush=True)
    return result["result"] == "PASS"


def interrupt(_signum, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", metavar="CASE", help=f"Default: all cases. Available: {', '.join(CASES)}")
    args = parser.parse_args()
    names = args.cases or list(CASES)
    if any(name not in CASES for name in names) or len(set(names)) != len(names):
        parser.error("Select distinct case names from " + ", ".join(CASES))
    batch = RUNS / f"astar-regression-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    batch.mkdir(parents=True)
    with (batch / "matrix.csv").open("w", encoding="utf-8", newline="") as file:
        csv.DictWriter(file, fieldnames=FIELDS).writeheader()
    print("Report: " + subprocess.check_output(["wslpath", "-w", str(batch / "matrix.csv")], text=True).strip())
    signal.signal(signal.SIGTERM, interrupt)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    observer = Observer()
    gazebo = GazeboNode()
    initial = None
    passed = 0
    try:
        if not spin(observer, 5.0, observer.airborne_hold):
            raise RuntimeError("Start Gazebo SITL and put the simulated Cessna in airborne Hold in QGroundControl.")
        publisher = gazebo.advertise(f"{WORLD}/wind", Wind)
        initial = ensure_wind(gazebo)
        for case in names:
            passed += run_case(observer, gazebo, publisher, batch, case)
    except (RuntimeError, KeyboardInterrupt) as exc:
        message = str(exc) or "Regression interrupted"
        print(message, file=sys.stderr)
        (batch / "batch-error.txt").write_text(message + "\n", encoding="utf-8")
    finally:
        try:
            if initial is not None:
                set_wind(gazebo, publisher, initial)
        except RuntimeError as exc:
            print(f"Wind restoration failed: {exc}", file=sys.stderr)
            (batch / "batch-error.txt").write_text(f"Wind restoration failed: {exc}\n", encoding="utf-8")
        observer.destroy_node()
        rclpy.shutdown()
    print(f"{passed}/{len(names)} passed. Report: {batch.name}/matrix.csv")
    return int(passed != len(names) or (batch / "batch-error.txt").exists())


if __name__ == "__main__":
    raise SystemExit(main())
