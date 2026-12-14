#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fixed-wing A*, cubic B-spline replanning, and delay-predictive path following.
Running LIVE on PX4 + Gazebo Harmonic (gz_rc_cessna) via ROS 2 uXRCE-DDS.

Planning and guidance math lives in astar_bspline_core.py (NumPy only), which the
50-scene benchmark imports as well. This file only contains the ROS 2 / PX4 I/O,
the safety state machine, and the Hold hand-over.
"""
import argparse
import csv
import json
import math
import os
import sys
import time
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from std_msgs.msg import String
from px4_msgs.msg import (
    OffboardControlMode,
    PositionSetpoint,
    PositionSetpointTriplet,
    VehicleAttitudeSetpoint,
    VehicleCommand,
    VehicleLocalPosition,
    VehicleAttitude,
    VehicleStatus,
)

# Also works when loaded via runpy / importlib from another directory.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from astar_bspline_core import (  # noqa: E402,F401  (re-exported for tools/ and tests)
    REPLAN_DEVIATION_M as _CORE_REPLAN_DEVIATION_M,
    G,
    EARTH_RADIUS_M,
    GOAL_ACCEPTANCE_RADIUS_M,
    BANK_LIMIT,
    PLAN_CLEARANCE_M,
    MIN_TRACK_SPEED,
    wrap_pi,
    local_to_global,
    euler_to_quat_frd,
    quat_to_euler_frd,
    astar_2d,
    eval_uniform_cubic_bspline,
    optimize_bspline,
    segment_clearance,
    path_length,
    plan_from_course,
    update_path_progress,
    guidance_command,
)

DEFAULT_DURATION_S = 65.0
FEEDBACK_TIMEOUT_S = 0.5
# VehicleStatus is slower than position/attitude, especially below real time in Gazebo.
STATUS_TIMEOUT_S = 2.0
OFFBOARD_START_TIMEOUT_S = 5.0
# Module-level copy on purpose: tools/exercise_astar_replan.py patches it at runtime.
# The value comes from the core so the benchmark and the flight node cannot drift apart.
REPLAN_DEVIATION_M = _CORE_REPLAN_DEVIATION_M


class Px4AStarBSplineNode(Node):
    def __init__(self, out_dir: str, duration: float = DEFAULT_DURATION_S, gazebo_scene: bool = False):
        super().__init__("px4_astar_bspline_node")
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.duration = duration

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.offboard_pub = self.create_publisher(OffboardControlMode, "/fmu/in/offboard_control_mode", qos)
        self.att_pub = self.create_publisher(VehicleAttitudeSetpoint, "/fmu/in/vehicle_attitude_setpoint_v1", qos)
        self.cmd_pub = self.create_publisher(VehicleCommand, "/fmu/in/vehicle_command", qos)
        self.scene_pub = None
        if gazebo_scene:
            self.scene_pub = self.create_publisher(
                String, "/fixwing/astar/scene",
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
            )

        self.local_pos = None
        self.attitude = None
        self.vehicle_status = None
        self.position_setpoint = None
        self.position_sample_time = 0
        self.attitude_sample_time = 0
        self.position_received_at = None
        self.attitude_received_at = None
        self.status_received_at = None
        self.create_subscription(VehicleLocalPosition, "/fmu/out/vehicle_local_position_v1", self._pos_cb, qos)
        self.create_subscription(VehicleAttitude, "/fmu/out/vehicle_attitude", self._att_cb, qos)
        self.create_subscription(VehicleStatus, "/fmu/out/vehicle_status_v1", self._status_cb, qos)
        self.create_subscription(PositionSetpointTriplet, "/fmu/out/position_setpoint_triplet", self._setpoint_cb, qos)

        self.initialized = False
        self.origin_en = np.zeros(2)
        self.goal_enu = np.zeros(3)
        self.obstacles = []
        self.spline_pts = None
        self.spline_arc = None
        self.path_progress = 0.0
        self.previous_en = None
        self.replan_count = 0
        self.start_time = time.monotonic()
        self.ticks = 0
        self.log_rows = []
        self.last_setpoint = None
        self.last_cmd_roll = 0.0
        self.offboard_requested_at = None
        self.offboard_seen = False
        self.abnormal_exit = False
        self.finish_reason = None
        self.hold_requested_at = None
        self.hold_status_timestamp = 0
        self.hold_setpoint_timestamp = 0
        self.hold_target = None
        self.next_hold_request = 0.0
        self.exit_code = 0
        self.finished = False
        self.min_clear_all = 999.0

        self.timer = self.create_timer(0.04, self.step_cb)  # 25 Hz

    def _pos_cb(self, msg):
        if self.local_pos is not None and msg.timestamp <= self.local_pos.timestamp:
            return
        self.local_pos = msg
        if msg.timestamp_sample > self.position_sample_time:
            self.position_sample_time = msg.timestamp_sample
            self.position_received_at = time.monotonic()

    def _att_cb(self, msg):
        if self.attitude is not None and msg.timestamp <= self.attitude.timestamp:
            return
        self.attitude = msg
        if msg.timestamp_sample > self.attitude_sample_time:
            self.attitude_sample_time = msg.timestamp_sample
            self.attitude_received_at = time.monotonic()

    def _status_cb(self, msg):
        if self.vehicle_status is None or msg.timestamp > self.vehicle_status.timestamp:
            self.vehicle_status = msg
            self.status_received_at = time.monotonic()

    def _setpoint_cb(self, msg):
        self.position_setpoint = msg

    def _now_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def send_cmd(self, cmd, p1=0.0, p2=0.0, p3=0.0, p4=0.0, p5=0.0, p6=0.0, p7=0.0):
        m = VehicleCommand()
        m.timestamp = self._now_us()
        m.command = cmd
        m.param1, m.param2, m.param3 = float(p1), float(p2), float(p3)
        m.param4, m.param5, m.param6, m.param7 = float(p4), float(p5), float(p6), float(p7)
        m.target_system = m.target_component = m.source_system = m.source_component = 1
        m.from_external = True
        self.cmd_pub.publish(m)

    def _init_scene_and_plan(self, e0, n0, alt0, course0, speed):
        self.origin_en = np.array([e0, n0], dtype=np.float64)
        fwd = np.array([math.sin(course0), math.cos(course0)])
        right = np.array([math.cos(course0), -math.sin(course0)])

        tgt_alt = max(60.0, min(95.0, alt0))
        g2 = 440.0 * fwd
        self.goal_enu = np.array([g2[0], g2[1], tgt_alt + 8.0])

        specs = [
            (110.0,   5.0, 22.0, 130.0),
            (145.0, -58.0, 20.0, 120.0),
            (165.0,  62.0, 22.0, 130.0),
            (225.0, -18.0, 24.0, 130.0),
            (245.0,  55.0, 19.0, 120.0),
            (270.0, -75.0, 20.0, 125.0),
            (325.0,  15.0, 22.0, 130.0),
            (345.0, -52.0, 20.0, 120.0),
            (360.0,  72.0, 18.0, 115.0),
        ]
        self.obstacles = []
        for sf, sr, rad, h in specs:
            p2 = sf * fwd + sr * right
            self.obstacles.append((float(p2[0]), float(p2[1]), float(rad), float(h)))

        t0 = time.perf_counter()
        plan = plan_from_course(np.array([0.0, 0.0, alt0]), self.goal_enu, course0, speed, self.obstacles)
        if plan is None:
            return False
        self.spline_pts, self.spline_arc = plan
        plan_ms = (time.perf_counter() - t0) * 1000.0

        # Save scene + planned B-spline for plotting
        with open(os.path.join(self.out_dir, "px4_astar_scene.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["type", "east", "north", "radius", "alt"])
            w.writerow(["goal", f"{self.goal_enu[0]:.2f}", f"{self.goal_enu[1]:.2f}",
                        f"{GOAL_ACCEPTANCE_RADIUS_M:.1f}", f"{self.goal_enu[2]:.2f}"])
            for oe, on, rad, h in self.obstacles:
                w.writerow(["obs", f"{oe:.2f}", f"{on:.2f}", f"{rad:.2f}", f"{h:.2f}"])
        with open(os.path.join(self.out_dir, "px4_astar_spline.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["east", "north", "alt"])
            for pt in self.spline_pts:
                w.writerow([f"{pt[0]:.2f}", f"{pt[1]:.2f}", f"{pt[2]:.2f}"])

        self.initialized = True
        self._publish_gazebo_scene()
        self.get_logger().info(
            f"A* + Cubic B-Spline planned in {plan_ms:.1f} ms ({len(self.spline_pts)} pts) | "
            f"Goal=({self.goal_enu[0]:.1f}, {self.goal_enu[1]:.1f}, {self.goal_enu[2]:.1f}m) | "
            f"Entry course={math.degrees(course0) % 360.0:.1f} deg"
        )
        return True

    def _publish_gazebo_scene(self):
        if self.scene_pub is not None:
            self.scene_pub.publish(String(data=json.dumps({
                "origin": self.origin_en.tolist(),
                "goal": self.goal_enu.tolist(),
                "obstacles": self.obstacles,
                "path": self.spline_pts.round(2).tolist(),
            })))

    def save_log(self):
        log_csv = os.path.join(self.out_dir, "px4_astar_flight_log.csv")
        with open(log_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["t", "east", "north", "alt", "speed", "roll_deg", "cmd_roll_deg", "dist_goal", "min_clear"])
            w.writerows(self.log_rows)
        self.get_logger().info(
            f"Saved {len(self.log_rows)} frames | MinClear={self.min_clear_all:.2f}m | Replans={self.replan_count}"
        )

    def _record_flight_sample(self, elapsed, pos_rel, speed, roll, dist_goal, clearance):
        self.log_rows.append([
            f"{elapsed:.3f}", f"{pos_rel[0]:.2f}", f"{pos_rel[1]:.2f}", f"{pos_rel[2]:.2f}", f"{speed:.2f}",
            f"{math.degrees(roll):.2f}", f"{math.degrees(self.last_cmd_roll):.2f}",
            f"{dist_goal:.2f}", f"{clearance:.2f}"
        ])

    def _measure_clearance(self, en):
        start = en if self.previous_en is None else self.previous_en
        clearance = segment_clearance(start, en, self.obstacles)
        self.previous_en = en.copy()
        self.min_clear_all = min(self.min_clear_all, clearance)
        return clearance

    def _set_goal_hold_target(self):
        position = self.local_pos
        if (not position.xy_global or not position.z_global or not position.ref_timestamp
                or not all(math.isfinite(v) for v in (position.ref_lat, position.ref_lon, position.ref_alt))):
            self.exit_code = 1
            self.get_logger().error("Global position reference unavailable. Falling back to normal PX4 Hold.")
            return

        east, north = self.origin_en + self.goal_enu[:2]
        lat, lon = local_to_global(north, east, position.ref_lat, position.ref_lon)
        alt = position.ref_alt + self.goal_enu[2]
        self.hold_target = (lat, lon, alt)
        self.get_logger().info(f"Requested goal loiter center: lat={lat:.8f}, lon={lon:.8f}, alt={alt:.2f} m AMSL.")

    def _goal_hold_confirmed(self):
        triplet = self.position_setpoint
        if triplet is None or triplet.timestamp <= self.hold_setpoint_timestamp:
            return False
        actual = triplet.current
        if (not actual.valid or actual.type != PositionSetpoint.SETPOINT_TYPE_LOITER
                or not all(math.isfinite(v) for v in (actual.lat, actual.lon, actual.alt))):
            return False
        lat, lon, alt = self.hold_target
        north = math.radians(actual.lat - lat) * EARTH_RADIUS_M
        east = math.radians(math.remainder(actual.lon - lon, 360.0)) * EARTH_RADIUS_M * math.cos(math.radians(lat))
        return math.hypot(north, east) <= 1.0 and abs(actual.alt - alt) <= 1.0

    def _fresh_status(self, now):
        if self.status_received_at is not None and now - self.status_received_at < STATUS_TIMEOUT_S:
            return self.vehicle_status
        return None

    def _feedback_problem(self, now, status):
        if self.position_received_at is None or now - self.position_received_at >= FEEDBACK_TIMEOUT_S:
            return "Position feedback stale"
        pos = self.local_pos
        if (not (pos.xy_valid and pos.z_valid and pos.v_xy_valid and pos.v_z_valid)
                or not all(math.isfinite(v) for v in (pos.x, pos.y, pos.z, pos.vx, pos.vy, pos.vz))):
            return "Position or velocity feedback invalid"
        if self.attitude_received_at is None or now - self.attitude_received_at >= FEEDBACK_TIMEOUT_S:
            return "Attitude feedback stale"
        if not all(math.isfinite(v) for v in self.attitude.q) or math.hypot(*self.attitude.q) < 0.5:
            return "Attitude feedback invalid"
        if status is None:
            return "Flight mode feedback stale"
        return None

    def _abort(self, reason):
        # Latch the fault so telemetry recovery cannot re-enter Offboard in this run.
        self.exit_code = 1
        self.abnormal_exit = True
        self.finish_reason = reason
        self.hold_requested_at = None
        self.hold_target = None
        self.next_hold_request = 0.0
        self.get_logger().error(f"{reason}. Offboard heartbeat and attitude setpoints stopped.")

    def _finish(self, reason: str, elapsed: float):
        if self.offboard_requested_at is None:
            self.exit_code = 1
            self.get_logger().error(f"{reason}. Demo finished before requesting Offboard.")
            if self.log_rows:
                self.save_log()
            self.finished = True
            return

        status = self._fresh_status(self.start_time + elapsed)
        if self.abnormal_exit and status is not None and (
                status.failsafe or status.arming_state != VehicleStatus.ARMING_STATE_ARMED
                or status.nav_state not in (VehicleStatus.NAVIGATION_STATE_OFFBOARD,
                                            VehicleStatus.NAVIGATION_STATE_AUTO_LOITER)):
            self.get_logger().info(f"PX4 is already outside Offboard control (nav_state={status.nav_state}).")
            self.save_log()
            self.finished = True
            return
        if self.hold_requested_at is None:
            self.finish_reason = reason
            self.hold_requested_at = elapsed
            if status is not None:
                self.hold_status_timestamp = status.timestamp
            if self.position_setpoint is not None:
                self.hold_setpoint_timestamp = self.position_setpoint.timestamp
            self.get_logger().info(f"{reason}. Requesting PX4 Hold (Loiter).")

        if (status is not None and status.timestamp > self.hold_status_timestamp
                and status.nav_state == VehicleStatus.NAVIGATION_STATE_AUTO_LOITER
                and not status.failsafe and (self.hold_target is None or self._goal_hold_confirmed())):
            if self.hold_target is not None:
                actual = self.position_setpoint.current
                self.get_logger().info(
                    f"PX4 confirmed goal loiter center: lat={actual.lat:.8f}, lon={actual.lon:.8f}, "
                    f"alt={actual.alt:.2f} m AMSL."
                )
            self.get_logger().info("PX4 confirmed Hold (Loiter). Stopping Offboard stream.")
            self.save_log()
            self.finished = True
            return

        if elapsed - self.hold_requested_at >= 3.0:
            self.exit_code = 1
            if self.hold_target is None:
                self.get_logger().error("PX4 did not confirm Hold within 3 seconds. Check the flight mode in QGroundControl.")
                self.save_log()
                self.finished = True
                return
            self.get_logger().error("PX4 did not confirm the goal loiter center. Falling back to normal Hold.")
            self.hold_target = None
            self.hold_requested_at = elapsed
            self.hold_status_timestamp = status.timestamp if status is not None else 0
            self.next_hold_request = elapsed

        if elapsed >= self.next_hold_request and (not self.abnormal_exit or status is not None):
            if self.hold_target is None:
                # PX4 custom mode: enabled (1), AUTO (4), LOITER (3).
                self.send_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 4.0, 3.0)
            else:
                lat, lon, alt = self.hold_target
                # Reposition flag 1 requests a switch to Hold at the given location.
                self.send_cmd(VehicleCommand.VEHICLE_CMD_DO_REPOSITION, -1.0, 1.0,
                              p4=math.nan, p5=lat, p6=lon, p7=alt)
            self.next_hold_request = elapsed + 0.5
        if not self.abnormal_exit:
            self._publish_heartbeat()
            self.last_setpoint.timestamp = self._now_us()
            self.att_pub.publish(self.last_setpoint)

    def _publish_heartbeat(self):
        hb = OffboardControlMode()
        hb.timestamp = self._now_us()
        hb.attitude = True
        self.offboard_pub.publish(hb)

    def step_cb(self):
        now = time.monotonic()
        elapsed = now - self.start_time
        status = self._fresh_status(now)
        if not self.abnormal_exit:
            if self.finish_reason is None and status is not None:
                if status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD and not status.failsafe:
                    self.offboard_seen = True
                elif self.offboard_seen or status.failsafe or status.arming_state != VehicleStatus.ARMING_STATE_ARMED:
                    self._abort("PX4 left the expected control state")
            if not self.abnormal_exit:
                problem = self._feedback_problem(now, status)
                if problem is not None:
                    if self.offboard_requested_at is None and elapsed < OFFBOARD_START_TIMEOUT_S:
                        self.ticks = 0
                        return
                    self._abort(problem)
                elif (self.offboard_requested_at is not None and not self.offboard_seen
                      and self.finish_reason is None and now - self.offboard_requested_at >= 2.0):
                    self._abort("PX4 did not confirm entry into Offboard")

        if self.finish_reason is None and elapsed >= self.duration:
            self._abort("Max duration reached before entering the goal radius")
        if self.finish_reason is not None:
            if self.hold_target is not None and self._feedback_problem(now, status) is None:
                pos = self.local_pos
                relative = np.array([pos.y - self.origin_en[0], pos.x - self.origin_en[1], -pos.z])
                distance = np.linalg.norm(relative[:2] - self.goal_enu[:2])
                clearance = self._measure_clearance(relative[:2])
                self._record_flight_sample(elapsed, relative, math.hypot(pos.vx, pos.vy),
                                           quat_to_euler_frd(self.attitude.q)[0], distance, clearance)
                if clearance <= 0.0:
                    self._abort("Obstacle clearance became non-positive during Hold handover")
            self._finish(self.finish_reason, elapsed)
            return

        self._publish_heartbeat()

        n_abs, e_abs, alt = float(self.local_pos.x), float(self.local_pos.y), float(-self.local_pos.z)
        vn, ve, vz = float(self.local_pos.vx), float(self.local_pos.vy), float(-self.local_pos.vz)
        spd = max(MIN_TRACK_SPEED, math.hypot(vn, ve))
        roll, pitch, yaw = quat_to_euler_frd(self.attitude.q)
        course = math.atan2(ve, vn) if math.hypot(vn, ve) > 3.0 else yaw

        self.ticks += 1
        if not self.offboard_seen:
            # Warm up the stream without tracking a path anchored to a moving Hold orbit.
            self._publish_attitude(0.0, pitch, yaw)
            if self.ticks == 30:
                self.offboard_requested_at = now
                self.get_logger().info("Requesting PX4 Offboard for A* + B-spline.")
                self.send_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
            return
        if not self.initialized and not self._init_scene_and_plan(e_abs, n_abs, alt, course, spd):
            self._abort("No initial spline meeting the turn and clearance limits")
            return

        pos_rel = np.array([e_abs - self.origin_en[0], n_abs - self.origin_en[1], alt])
        en = pos_rel[:2]
        dist_goal = float(np.linalg.norm(en - self.goal_enu[:2]))
        min_clear = self._measure_clearance(en)

        if min_clear <= 0.0:
            self._record_flight_sample(elapsed, pos_rel, spd, roll, dist_goal, min_clear)
            self._abort("Obstacle clearance became non-positive")
            return
        if dist_goal <= GOAL_ACCEPTANCE_RADIUS_M:
            self._record_flight_sample(elapsed, pos_rel, spd, roll, dist_goal, min_clear)
            self._set_goal_hold_target()
            self._finish(f"Goal reached (dist={dist_goal:.2f}m, min_clear={self.min_clear_all:.2f}m)", elapsed)
            return

        # Search near previous progress to avoid jumping to a nearby leg of the spline.
        self.path_progress, lateral_offset = update_path_progress(
            self.spline_pts, self.spline_arc, self.path_progress, en)
        if (self.ticks % 25 == 0 and dist_goal > 45.0
                and lateral_offset > REPLAN_DEVIATION_M):
            plan = plan_from_course(pos_rel, self.goal_enu, course, spd, self.obstacles)
            if plan is not None:
                self.spline_pts, self.spline_arc = plan
                self.path_progress = 0.0
                self.replan_count += 1
                self._publish_gazebo_scene()
                self.get_logger().info(f"Accepted course-aligned replan #{self.replan_count}.")
            else:
                self.get_logger().warn("Replan rejected by clearance or turn limits. Keeping the current spline.")

        # Metric lookahead + prediction through the fixed attitude-response delay
        # (shared with the 50-scene benchmark via astar_bspline_core.guidance_command).
        cmd_roll, cmd_pitch = guidance_command(
            en, alt, ve, vn, vz, roll, course, spd, self.spline_pts, self.spline_arc,
            self.path_progress, self.goal_enu, dist_goal)
        self._publish_attitude(cmd_roll, cmd_pitch, yaw)
        self._record_flight_sample(elapsed, pos_rel, spd, roll, dist_goal, min_clear)
        if self.ticks % 60 == 0:
            self.get_logger().info(
                f"t={elapsed:4.1f}s | DistGoal={dist_goal:5.1f}m | MinClear={min_clear:5.1f}m | "
                f"Roll={math.degrees(roll):+5.1f}° (cmd {math.degrees(cmd_roll):+5.1f}°)"
            )

    def _publish_attitude(self, roll, pitch, yaw):
        sp = VehicleAttitudeSetpoint()
        sp.timestamp = self._now_us()
        sp.q_d = euler_to_quat_frd(roll, pitch, yaw)
        sp.thrust_body = [0.65, 0.0, 0.0]
        self.att_pub.publish(sp)
        self.last_setpoint = sp
        self.last_cmd_roll = roll


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION_S)
    parser.add_argument("--gazebo-scene", action="store_true")
    args, _ = parser.parse_known_args()

    rclpy.init()
    node = Px4AStarBSplineNode(args.out_dir, args.duration, gazebo_scene=args.gazebo_scene)
    try:
        # Leave the timer callback before shutting down Humble's DDS context.
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node)
    except KeyboardInterrupt:
        if node.log_rows:
            node.save_log()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return node.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
