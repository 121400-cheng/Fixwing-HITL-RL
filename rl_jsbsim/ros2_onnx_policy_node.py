#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ROS 2 + ONNX Runtime fixed-wing policy deployment node (Sim-to-PX4 / Jetson HITL).

Loads the JSBSim-trained policy and flies PX4 gz_rc_cessna through
/fmu/in/vehicle_attitude_setpoint_v1.

Observation and action mapping come from ``fixwing_common.fixedwing_obs`` - the same
module used by the training environment. The only airframe-specific values are those in
the selected ``AircraftProfile`` (cruise speed, altitude band, throttle calibration).
The node refuses to run a model whose metadata ``obs_version`` does not match, so an
old policy trained with the previous hand-scaled observation cannot be flown by mistake.

Timing: setpoints and the Offboard heartbeat are streamed at 20 Hz, the policy is
evaluated at ``POLICY_HZ`` (5 Hz, same as training) and its action is held in between.

Safety (mirrors traj_planning_3d/ros2_astar_bspline_px4_node.py):
  - position/attitude feedback must keep advancing (timestamp_sample) and be valid;
  - PX4 must confirm Offboard within 2 s of the request;
  - leaving Offboard, failsafe, or disarm latches an abort: heartbeat and setpoints stop
    and the node requests Hold if flight-mode feedback is still available;
  - at the end of the demo the node requests Hold and waits for PX4 to confirm it.
  - a low-altitude guard (below the profile floor) overrides pitch/throttle; every
    guarded tick is logged so evaluations can report how often the policy was overridden.
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from px4_msgs.msg import (
    OffboardControlMode,
    VehicleAttitudeSetpoint,
    VehicleCommand,
    VehicleLocalPosition,
    VehicleAttitude,
    VehicleStatus,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from fixwing_common import fixedwing_obs as fo  # noqa: E402
from fixwing_common.geometry import euler_to_quat_frd, quat_to_euler_frd, wrap_pi  # noqa: E402

SETPOINT_HZ = 20
TICKS_PER_DECISION = SETPOINT_HZ // fo.POLICY_HZ
FEEDBACK_TIMEOUT_S = 0.5
STATUS_TIMEOUT_S = 2.0
OFFBOARD_START_TIMEOUT_S = 5.0
OFFBOARD_CONFIRM_S = 2.0
HOLD_CONFIRM_S = 3.0
# Pursuit circuit in R_ref units relative to the entry point (consecutive legs ~2.1-2.5 R_ref,
# inside the 1.0-2.5 R_ref range that training spawned targets in).
CIRCUIT_RREF = [(1.5, 1.0, 0.10), (-0.5, 2.0, 0.20), (-1.6, 0.2, 0.05), (0.4, -1.2, 0.15)]


def load_policy_metadata(onnx_path: str) -> dict:
    meta_path = Path(onnx_path).with_suffix(".json")
    if not meta_path.is_file():
        raise RuntimeError(
            f"Missing {meta_path}. Retrain with rl_jsbsim/train_ppo_and_export.py so the model "
            f"is built with observation version {fo.OBS_VERSION}.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("obs_version") != fo.OBS_VERSION or meta.get("policy_hz") != fo.POLICY_HZ:
        raise RuntimeError(
            f"Policy metadata {meta} does not match obs_version={fo.OBS_VERSION}, "
            f"policy_hz={fo.POLICY_HZ}. Retrain and re-export the policy.")
    return meta


class Ros2OnnxPolicyNode(Node):
    def __init__(self, onnx_path: str, duration: float, log_path: str, profile: fo.AircraftProfile):
        super().__init__("ros2_onnx_policy_node")
        self.duration = duration
        self.log_path = log_path
        self.profile = profile
        meta = load_policy_metadata(onnx_path)
        self.sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.get_logger().info(
            f"Loaded ONNX policy {onnx_path} (trained on {meta.get('train_profile')}, "
            f"obs v{meta['obs_version']}) -> flying profile {profile.name}, "
            f"R_ref={profile.r_ref:.1f} m, capture radius={profile.capture_radius:.1f} m")

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.offboard_pub = self.create_publisher(OffboardControlMode, "/fmu/in/offboard_control_mode", qos)
        self.att_pub = self.create_publisher(VehicleAttitudeSetpoint, "/fmu/in/vehicle_attitude_setpoint_v1", qos)
        self.cmd_pub = self.create_publisher(VehicleCommand, "/fmu/in/vehicle_command", qos)

        self.local_pos = None
        self.attitude = None
        self.vehicle_status = None
        self.position_sample_time = 0
        self.attitude_sample_time = 0
        self.position_received_at = None
        self.attitude_received_at = None
        self.status_received_at = None
        self.create_subscription(VehicleLocalPosition, "/fmu/out/vehicle_local_position_v1", self._pos_cb, qos)
        self.create_subscription(VehicleAttitude, "/fmu/out/vehicle_attitude", self._att_cb, qos)
        self.create_subscription(VehicleStatus, "/fmu/out/vehicle_status_v1", self._status_cb, qos)

        self.targets = None
        self.t_idx = 0
        self.captured_count = 0
        self.start_time = time.monotonic()
        self.ticks = 0
        self.control_ticks = 0
        self.last_decision_yaw = None
        self.last_decision_time = None
        self.held_action = np.zeros(fo.ACT_DIM, dtype=np.float32)
        self.guard_ticks = 0
        self.log_rows = []
        self.last_setpoint = None

        self.offboard_requested_at = None
        self.offboard_seen = False
        self.abnormal_exit = False
        self.finish_reason = None
        self.hold_requested_at = None
        self.hold_status_timestamp = 0
        self.next_hold_request = 0.0
        self.exit_code = 0
        self.finished = False
        self.infer_times_ms = []

        self.timer = self.create_timer(1.0 / SETPOINT_HZ, self.step_cb)

    # ---------------------------------------------------------------- callbacks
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

    # ---------------------------------------------------------------- helpers
    def _now_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def send_cmd(self, cmd, p1=0.0, p2=0.0, p3=0.0):
        m = VehicleCommand()
        m.timestamp = self._now_us()
        m.command = cmd
        m.param1, m.param2, m.param3 = float(p1), float(p2), float(p3)
        m.target_system = m.target_component = m.source_system = m.source_component = 1
        m.from_external = True
        self.cmd_pub.publish(m)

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

    def _publish_heartbeat(self):
        hb = OffboardControlMode()
        hb.timestamp = self._now_us()
        hb.attitude = True
        self.offboard_pub.publish(hb)

    def _publish_attitude(self, roll, pitch, yaw, thrust):
        sp = VehicleAttitudeSetpoint()
        sp.timestamp = self._now_us()
        sp.q_d = euler_to_quat_frd(roll, pitch, yaw)
        sp.thrust_body = [float(thrust), 0.0, 0.0]
        self.att_pub.publish(sp)
        self.last_setpoint = sp

    def _init_targets(self, e0, n0, alt0):
        p = self.profile
        band = p.alt_ceiling - p.alt_floor
        base_alt = float(np.clip(alt0, p.alt_floor + 0.17 * band, p.alt_floor + 0.43 * band))
        r = p.r_ref
        self.targets = [np.array([e0 + fe * r, n0 + fn * r, base_alt + fz * r]) for fe, fn, fz in CIRCUIT_RREF]
        self.get_logger().info(
            f"Initialized {len(self.targets)} pursuit targets around ({e0:.1f}, {n0:.1f}, {base_alt:.1f} m)")

    def save_log(self):
        if not self.log_path:
            return
        with open(self.log_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                "t", "east", "north", "alt", "speed",
                "roll_deg", "pitch_deg", "cmd_roll_deg", "cmd_pitch_deg", "cmd_thr",
                "tgt_e", "tgt_n", "tgt_a", "dist_3d", "captured_count", "decision", "alt_guard",
            ])
            w.writerows(self.log_rows)
        avg_ms = float(np.mean(self.infer_times_ms)) if self.infer_times_ms else 0.0
        guarded = 100.0 * self.guard_ticks / max(1, self.control_ticks)
        self.get_logger().info(
            f"Saved {len(self.log_rows)} frames to {self.log_path} | Targets captured={self.captured_count} | "
            f"Avg ONNX infer={avg_ms:.3f} ms | Low-alt guard active {guarded:.1f}% of control ticks"
        )

    # ---------------------------------------------------------------- termination
    def _abort(self, reason):
        # Latch the fault: telemetry recovery must not re-enter Offboard in this run.
        self.exit_code = 1
        self.abnormal_exit = True
        self.finish_reason = reason
        self.get_logger().error(f"{reason}. Offboard heartbeat and attitude setpoints stopped.")

    def _handoff(self, elapsed, status):
        if self.offboard_requested_at is None:
            self.exit_code = 1
            self.get_logger().error(f"{self.finish_reason}. Finished before requesting Offboard.")
            self.save_log()
            self.finished = True
            return

        if self.abnormal_exit and status is not None and (
                status.failsafe or status.arming_state != VehicleStatus.ARMING_STATE_ARMED
                or status.nav_state not in (VehicleStatus.NAVIGATION_STATE_OFFBOARD,
                                            VehicleStatus.NAVIGATION_STATE_AUTO_LOITER)):
            self.get_logger().info(f"PX4 is already outside Offboard control (nav_state={status.nav_state}).")
            self.save_log()
            self.finished = True
            return

        if self.hold_requested_at is None:
            self.hold_requested_at = elapsed
            if status is not None:
                self.hold_status_timestamp = status.timestamp
            self.get_logger().info(f"{self.finish_reason}. Requesting PX4 Hold (Loiter).")

        if (status is not None and status.timestamp > self.hold_status_timestamp
                and status.nav_state == VehicleStatus.NAVIGATION_STATE_AUTO_LOITER and not status.failsafe):
            self.get_logger().info("PX4 confirmed Hold (Loiter). Stopping Offboard stream.")
            self.save_log()
            self.finished = True
            return

        if elapsed - self.hold_requested_at >= HOLD_CONFIRM_S:
            self.exit_code = 1
            self.get_logger().error("PX4 did not confirm Hold within 3 seconds. Check the flight mode in QGroundControl.")
            self.save_log()
            self.finished = True
            return

        if elapsed >= self.next_hold_request and (not self.abnormal_exit or status is not None):
            # PX4 custom mode: enabled (1), AUTO (4), LOITER (3).
            self.send_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 4.0, 3.0)
            self.next_hold_request = elapsed + 0.5
        if not self.abnormal_exit and self.last_setpoint is not None:
            self._publish_heartbeat()
            self.last_setpoint.timestamp = self._now_us()
            self.att_pub.publish(self.last_setpoint)

    # ---------------------------------------------------------------- main loop
    def step_cb(self):
        if self.finished:
            return
        now = time.monotonic()
        elapsed = now - self.start_time
        status = self._fresh_status(now)

        if self.finish_reason is None and status is not None:
            if status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD and not status.failsafe:
                self.offboard_seen = True
            elif self.offboard_seen or status.failsafe or status.arming_state != VehicleStatus.ARMING_STATE_ARMED:
                self._abort("PX4 left the expected control state")
        if self.finish_reason is None:
            problem = self._feedback_problem(now, status)
            if problem is not None:
                if self.offboard_requested_at is None and elapsed < OFFBOARD_START_TIMEOUT_S:
                    self.ticks = 0
                    return
                self._abort(problem)
            elif (self.offboard_requested_at is not None and not self.offboard_seen
                  and now - self.offboard_requested_at >= OFFBOARD_CONFIRM_S):
                self._abort("PX4 did not confirm entry into Offboard")
        if self.finish_reason is None and elapsed >= self.duration:
            self.finish_reason = "ONNX demo finished"
        if self.finish_reason is not None:
            self._handoff(elapsed, status)
            return

        self._publish_heartbeat()
        n, e, alt = float(self.local_pos.x), float(self.local_pos.y), float(-self.local_pos.z)
        vn, ve, vz = float(self.local_pos.vx), float(self.local_pos.vy), float(-self.local_pos.vz)
        spd = math.hypot(vn, ve)
        roll, pitch, yaw = quat_to_euler_frd(self.attitude.q)

        self.ticks += 1
        if not self.offboard_seen:
            # Warm up the setpoint stream (level wings, current pitch) before requesting Offboard.
            self._publish_attitude(0.0, pitch, yaw, self.profile.thr_trim)
            if self.ticks == 30 and self.offboard_requested_at is None:
                self.offboard_requested_at = now
                self.get_logger().info("Requesting PX4 Offboard for the ONNX policy.")
                self.send_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
            return

        if self.targets is None:
            self._init_targets(e, n, alt)

        tgt = self.targets[self.t_idx]
        de, dn, da = tgt[0] - e, tgt[1] - n, tgt[2] - alt
        dist_3d = math.sqrt(de * de + dn * dn + da * da)
        if dist_3d < self.profile.capture_radius:
            self.captured_count += 1
            self.t_idx = (self.t_idx + 1) % len(self.targets)
            tgt = self.targets[self.t_idx]
            de, dn, da = tgt[0] - e, tgt[1] - n, tgt[2] - alt
            dist_3d = math.sqrt(de * de + dn * dn + da * da)
            self.get_logger().info(
                f"[TARGET CAPTURED #{self.captured_count}] Switching to Target {self.t_idx}: "
                f"({tgt[0]:.0f}, {tgt[1]:.0f}, {tgt[2]:.0f}m)")

        decision = self.control_ticks % TICKS_PER_DECISION == 0
        if decision:
            if self.last_decision_time is None:
                yaw_rate = 0.0
            else:
                yaw_rate = wrap_pi(yaw - self.last_decision_yaw) / max(1e-3, now - self.last_decision_time)
            self.last_decision_yaw, self.last_decision_time = yaw, now
            obs = fo.build_obs(self.profile, de, dn, da, yaw=yaw, roll=roll, pitch=pitch,
                               yaw_rate=yaw_rate, ground_speed=spd, climb_rate=vz, alt=alt)
            t0 = time.perf_counter()
            self.held_action = self.sess.run(["action"], {"obs": obs[None, :]})[0][0]
            self.infer_times_ms.append((time.perf_counter() - t0) * 1000.0)
        self.control_ticks += 1

        cmd_roll, cmd_pitch, cmd_thr = fo.map_action(self.profile, self.held_action)
        guard = alt < self.profile.alt_floor
        if guard:
            # Safety override outside the trained envelope (training terminates here).
            cmd_pitch = max(cmd_pitch, math.radians(8.0))
            cmd_thr = max(cmd_thr, 0.75)
            self.guard_ticks += 1

        self._publish_attitude(cmd_roll, cmd_pitch, yaw, cmd_thr)
        self.log_rows.append([
            f"{elapsed:.3f}", f"{e:.2f}", f"{n:.2f}", f"{alt:.2f}", f"{spd:.2f}",
            f"{math.degrees(roll):.2f}", f"{math.degrees(pitch):.2f}",
            f"{math.degrees(cmd_roll):.2f}", f"{math.degrees(cmd_pitch):.2f}", f"{cmd_thr:.2f}",
            f"{tgt[0]:.1f}", f"{tgt[1]:.1f}", f"{tgt[2]:.1f}", f"{dist_3d:.1f}", f"{self.captured_count}",
            int(decision), int(guard),
        ])

        if self.control_ticks % 60 == 0:
            self.get_logger().info(
                f"t={elapsed:4.1f}s | E={e:6.1f}m N={n:6.1f}m Alt={alt:5.1f}m | "
                f"Dist={dist_3d:5.1f}m | Roll={math.degrees(roll):+5.1f}° (cmd {math.degrees(cmd_roll):+5.1f}°) | "
                f"Captured={self.captured_count}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=str, default=str(REPO_ROOT / "rl_jsbsim" / "policy_jsbsim_fixwing.onnx"))
    parser.add_argument("--profile", type=str, default=fo.RC_CESSNA.name, choices=sorted(fo.PROFILES))
    parser.add_argument("--duration", type=float, default=45.0)
    parser.add_argument("--log", type=str, default=str(REPO_ROOT / "sim2px4_onnx_log.csv"))
    args, _ = parser.parse_known_args()

    rclpy.init()
    try:
        node = Ros2OnnxPolicyNode(args.onnx, args.duration, args.log, fo.PROFILES[args.profile])
    except RuntimeError as exc:
        print(f"[ros2_onnx_policy_node] {exc}", file=sys.stderr)
        rclpy.try_shutdown()
        return 2
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node)
    except KeyboardInterrupt:
        node.save_log()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return node.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
