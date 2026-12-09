#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ROS 2 + ONNX Runtime Fixed-Wing RL Cross-Domain Deployment Node (Sim-to-PX4 / Jetson HITL)
Loads policy_jsbsim_fixwing.onnx (trained in JSBSim 6-DOF) and flies PX4 Gazebo gz_rc_cessna
via /fmu/in/vehicle_attitude_setpoint_v1 ([cmd_roll, cmd_pitch, cmd_throttle]).
"""
import argparse
import csv
import math
import time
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


def wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def euler_to_quat_frd(roll: float, pitch: float, yaw: float):
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return [
        float(cr * cp * cy + sr * sp * sy),
        float(sr * cp * cy - cr * sp * sy),
        float(cr * sp * cy + sr * cp * sy),
        float(cr * cp * sy - sr * sp * cy),
    ]


def quat_to_euler_frd(q):
    w, x, y, z = q[0], q[1], q[2], q[3]
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


class Ros2OnnxPolicyNode(Node):
    def __init__(self, onnx_path: str, duration: float, log_path: str):
        super().__init__("ros2_onnx_policy_node")
        self.duration = duration
        self.log_path = log_path
        self.sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.get_logger().info(f"Loaded JSBSim-trained ONNX policy: {onnx_path}")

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
        self.create_subscription(VehicleLocalPosition, "/fmu/out/vehicle_local_position_v1", self._pos_cb, qos)
        self.create_subscription(VehicleAttitude, "/fmu/out/vehicle_attitude", self._att_cb, qos)
        self.create_subscription(VehicleStatus, "/fmu/out/vehicle_status_v1", self._status_cb, qos)

        self.targets = None
        self.t_idx = 0
        self.captured_count = 0
        self.start_time = time.monotonic()
        self.ticks = 0
        self.prev_yaw = 0.0
        self.log_rows = []
        self.hold_requested_at = None
        self.hold_status_timestamp = 0
        self.next_hold_request = 0.0
        self.exit_code = 0
        self.infer_times_ms = []

        self.timer = self.create_timer(0.05, self.step_cb)  # 20 Hz

    def _pos_cb(self, msg):
        self.local_pos = msg

    def _att_cb(self, msg):
        self.attitude = msg

    def _status_cb(self, msg):
        self.vehicle_status = msg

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

    def _init_targets(self, e0, n0, alt0):
        base_alt = max(55.0, min(85.0, alt0))
        # Build a 4-point 3D pursuit circuit centered around current aircraft position
        self.targets = [
            np.array([e0 + 180.0, n0 + 140.0, base_alt + 10.0]),
            np.array([e0 - 120.0, n0 + 240.0, base_alt + 18.0]),
            np.array([e0 - 200.0, n0 -  60.0, base_alt +  5.0]),
            np.array([e0 + 120.0, n0 - 120.0, base_alt + 12.0]),
        ]
        self.get_logger().info(f"Initialized 4 3D pursuit targets around ({e0:.1f}, {n0:.1f}, {base_alt:.1f}m)")

    def save_log(self):
        if not self.log_path:
            return
        with open(self.log_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                "t", "east", "north", "alt", "speed",
                "roll_deg", "pitch_deg", "cmd_roll_deg", "cmd_pitch_deg", "cmd_thr",
                "tgt_e", "tgt_n", "tgt_a", "dist_3d", "captured_count"
            ])
            w.writerows(self.log_rows)
        avg_ms = float(np.mean(self.infer_times_ms)) if self.infer_times_ms else 0.0
        self.get_logger().info(
            f"Saved {len(self.log_rows)} frames to {self.log_path} | "
            f"Targets captured={self.captured_count} | Avg ONNX infer={avg_ms:.3f} ms"
        )

    def _hold_handoff_complete(self, elapsed):
        status = self.vehicle_status
        if self.hold_requested_at is None:
            self.hold_requested_at = elapsed
            if status is not None:
                self.hold_status_timestamp = status.timestamp
            self.get_logger().info("ONNX demo finished. Requesting PX4 Hold (Loiter).")

        if (status is not None and status.timestamp > self.hold_status_timestamp
                and status.nav_state == VehicleStatus.NAVIGATION_STATE_AUTO_LOITER
                and not status.failsafe):
            self.get_logger().info("PX4 confirmed Hold (Loiter). Stopping Offboard stream.")
            return True

        if elapsed - self.hold_requested_at >= 3.0:
            self.exit_code = 1
            self.get_logger().error("PX4 did not confirm Hold within 3 seconds. Check the flight mode in QGroundControl.")
            return True

        if elapsed >= self.next_hold_request:
            # PX4 custom mode: enabled (1), AUTO (4), LOITER (3).
            self.send_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 4.0, 3.0)
            self.next_hold_request = elapsed + 0.5
        return False

    def step_cb(self):
        elapsed = time.monotonic() - self.start_time
        demo_finished = elapsed >= self.duration
        if demo_finished and self._hold_handoff_complete(elapsed):
            self.save_log()
            rclpy.shutdown()
            return

        hb = OffboardControlMode()
        hb.timestamp = self._now_us()
        hb.attitude = True
        self.offboard_pub.publish(hb)

        if self.local_pos is None or self.attitude is None:
            return

        n, e, alt = float(self.local_pos.x), float(self.local_pos.y), float(-self.local_pos.z)
        vn, ve, vz = float(self.local_pos.vx), float(self.local_pos.vy), float(-self.local_pos.vz)
        spd = math.hypot(vn, ve)
        roll, pitch, yaw = quat_to_euler_frd(self.attitude.q)
        yaw_rate = wrap_pi(yaw - self.prev_yaw) / 0.05
        self.prev_yaw = yaw

        if self.targets is None:
            self._init_targets(e, n, alt)

        tgt = self.targets[self.t_idx]
        de, dn, da = tgt[0] - e, tgt[1] - n, tgt[2] - alt
        dist_3d = math.sqrt(de * de + dn * dn + da * da)
        if dist_3d < 45.0:
            self.captured_count += 1
            self.t_idx = (self.t_idx + 1) % len(self.targets)
            tgt = self.targets[self.t_idx]
            de, dn, da = tgt[0] - e, tgt[1] - n, tgt[2] - alt
            dist_3d = math.sqrt(de * de + dn * dn + da * da)
            self.get_logger().info(
                f"[TARGET CAPTURED #{self.captured_count}] Switching to Target {self.t_idx}: "
                f"({tgt[0]:.0f}, {tgt[1]:.0f}, {tgt[2]:.0f}m)"
            )

        # Build exact same 12-dim normalized obs as JSBSimFixedWingEnv (scaled to RC Cessna cruise speed ~18m/s)
        sy, cy = math.sin(yaw), math.cos(yaw)
        dx_fwd = dn * cy + de * sy
        dy_right = -dn * sy + de * cy
        d_psi = wrap_pi(math.atan2(de, dn) - yaw)
        elev_err = math.atan2(da, math.hypot(de, dn) + 1e-6)

        obs = np.array([[
            np.clip(dx_fwd / 300.0, -3.0, 3.0),
            np.clip(dy_right / 300.0, -3.0, 3.0),
            np.clip(da / 80.0, -3.0, 3.0),
            math.sin(d_psi),
            math.cos(d_psi),
            np.clip(elev_err / (math.pi / 4.0), -2.0, 2.0),
            np.clip((spd - 18.0) / 10.0, -3.0, 3.0),
            np.clip((alt - 65.0) / 100.0, -3.0, 3.0),
            np.clip(vz / 10.0, -3.0, 3.0),
            np.clip(roll / (math.pi / 2.0), -2.0, 2.0),
            np.clip(pitch / (math.pi / 4.0), -2.0, 2.0),
            np.clip(yaw_rate / 1.0, -3.0, 3.0),
        ]], dtype=np.float32)

        t0 = time.perf_counter()
        action = self.sess.run(["action"], {"obs": obs})[0][0]
        if not demo_finished:
            self.infer_times_ms.append((time.perf_counter() - t0) * 1000.0)

        cmd_roll = float(action[0]) * math.radians(32.0)
        cmd_pitch = float(action[1]) * math.radians(14.0)
        cmd_thr = float(np.clip(0.62 + 0.25 * action[2], 0.45, 0.85))

        # Safety envelope guard for Sim-to-PX4 cross-domain transfer
        if alt < 35.0:
            cmd_pitch = max(cmd_pitch, math.radians(8.0))
            cmd_thr = max(cmd_thr, 0.75)

        sp = VehicleAttitudeSetpoint()
        sp.timestamp = self._now_us()
        sp.q_d = euler_to_quat_frd(cmd_roll, cmd_pitch, yaw)
        sp.thrust_body = [cmd_thr, 0.0, 0.0]
        self.att_pub.publish(sp)

        if demo_finished:
            return

        self.ticks += 1
        if self.ticks == 30:
            self.get_logger().info("Engaging PX4 OFFBOARD mode under JSBSim-trained ONNX RL policy!")
            self.send_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)

        self.log_rows.append([
            f"{elapsed:.3f}", f"{e:.2f}", f"{n:.2f}", f"{alt:.2f}", f"{spd:.2f}",
            f"{math.degrees(roll):.2f}", f"{math.degrees(pitch):.2f}",
            f"{math.degrees(cmd_roll):.2f}", f"{math.degrees(cmd_pitch):.2f}", f"{cmd_thr:.2f}",
            f"{tgt[0]:.1f}", f"{tgt[1]:.1f}", f"{tgt[2]:.1f}", f"{dist_3d:.1f}", f"{self.captured_count}"
        ])

        if self.ticks % 60 == 0:
            self.get_logger().info(
                f"t={elapsed:4.1f}s | E={e:6.1f}m N={n:6.1f}m Alt={alt:5.1f}m | "
                f"Dist={dist_3d:5.1f}m | Roll={math.degrees(roll):+5.1f}° (cmd {math.degrees(cmd_roll):+5.1f}°) | "
                f"Captured={self.captured_count}"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=str, default="/mnt/d/Fixwing/rl_jsbsim/policy_jsbsim_fixwing.onnx")
    parser.add_argument("--duration", type=float, default=45.0)
    parser.add_argument("--log", type=str, default="/mnt/d/Fixwing/sim2px4_onnx_log.csv")
    args, _ = parser.parse_known_args()

    rclpy.init()
    node = Ros2OnnxPolicyNode(args.onnx, args.duration, args.log)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.save_log()
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()
    return node.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
