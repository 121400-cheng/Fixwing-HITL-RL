#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
3D Cluttered Obstacle Field Trajectory Planner & Coordinated-Turn Flatness Tracker for PX4 (ROS 2).
Inspired by Liu et al. (CJA 2026) virtual obstacle field + Wang et al. (IEEE TASE 2023) vector field guidance.

Runs live against PX4 + Gazebo Harmonic (gz_rc_cessna) via /fmu/in/vehicle_attitude_setpoint_v1.
Logs flight trajectory and obstacle clearance margin to /mnt/d/Fixwing/traj_planning_3d/.
"""
import argparse
import csv
import math
import os
import time
import numpy as np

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

G = 9.81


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


class ObstaclePlannerNode(Node):
    def __init__(self, out_dir: str, max_duration: float = 40.0):
        super().__init__("ros2_3d_obstacle_planner")
        self.out_dir = out_dir
        os.makedirs(self.out_dir, exist_ok=True)
        self.max_duration = max_duration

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

        self.initialized = False
        self.origin_en = np.zeros(2)
        self.goal_enu = np.zeros(3)
        self.obstacles = []  # list of (e, n, radius, height) in relative ENU frame
        self.start_time = time.monotonic()
        self.ticks = 0
        self.log_rows = []
        self.last_setpoint = None
        self.finish_reason = None
        self.hold_requested_at = None
        self.hold_status_timestamp = 0
        self.next_hold_request = 0.0
        self.exit_code = 0
        self.min_clearance_overall = 999.0

        self.timer = self.create_timer(0.04, self.step_cb)  # 25 Hz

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

    def _build_obstacle_corridor(self, e0, n0, alt0, yaw0):
        """Place a cluttered 3D cylinder obstacle corridor directly along the aircraft's initial heading."""
        self.origin_en = np.array([e0, n0], dtype=np.float64)
        fwd = np.array([math.sin(yaw0), math.cos(yaw0)])
        right = np.array([math.cos(yaw0), -math.sin(yaw0)])

        target_alt = max(55.0, min(90.0, alt0))
        goal_2d = 430.0 * fwd
        self.goal_enu = np.array([goal_2d[0], goal_2d[1], target_alt + 8.0])

        # Staggered obstacle towers in corridor frame (along_fwd, lateral_right, radius, height)
        corridor_specs = [
            (110.0,   5.0, 22.0, 125.0),  # directly blocking straight line!
            (145.0, -58.0, 20.0, 115.0),
            (165.0,  62.0, 22.0, 130.0),
            (225.0, -18.0, 24.0, 130.0),  # second center blocker
            (245.0,  55.0, 19.0, 110.0),
            (270.0, -75.0, 20.0, 120.0),
            (325.0,  15.0, 22.0, 125.0),  # third blocker before goal
            (345.0, -52.0, 20.0, 115.0),
            (360.0,  72.0, 18.0, 110.0),
        ]
        self.obstacles = []
        for s_f, s_r, rad, h in corridor_specs:
            p2 = s_f * fwd + s_r * right
            self.obstacles.append((float(p2[0]), float(p2[1]), float(rad), float(h)))

        # Save obstacles & goal for 3D plotting
        obs_csv = os.path.join(self.out_dir, "obstacles_scene.csv")
        with open(obs_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["type", "east", "north", "radius", "height_or_alt"])
            w.writerow(["goal", f"{self.goal_enu[0]:.2f}", f"{self.goal_enu[1]:.2f}", "25.0", f"{self.goal_enu[2]:.2f}"])
            for oe, on, rad, h in self.obstacles:
                w.writerow(["obs", f"{oe:.2f}", f"{on:.2f}", f"{rad:.2f}", f"{h:.2f}"])

        self.initialized = True
        self.get_logger().info(
            f"Built 3D obstacle corridor: {len(self.obstacles)} towers | "
            f"Goal=({self.goal_enu[0]:.1f}, {self.goal_enu[1]:.1f}, {self.goal_enu[2]:.1f}m)"
        )

    def plan_velocity_vector(self, pos_enu, cur_yaw):
        """Tangential Vector-Field 3D Obstacle Avoidance respecting fixed-wing turn radius."""
        to_goal = self.goal_enu[:2] - pos_enu[:2]
        dist_goal = float(np.linalg.norm(to_goal)) + 1e-6
        v_att = to_goal / dist_goal

        v_avoid = np.zeros(2, dtype=np.float64)
        min_clear = 999.0

        for oe, on, rad, h in self.obstacles:
            if pos_enu[2] > h + 8.0:
                continue
            diff = pos_enu[:2] - np.array([oe, on])
            d_center = float(np.linalg.norm(diff)) + 1e-6
            clearance = d_center - rad
            min_clear = min(min_clear, clearance)

            sense_margin = 75.0
            if clearance < sense_margin:
                u_rep = diff / d_center
                # Tangential direction chosen to preserve forward momentum toward goal
                t_ccw = np.array([-u_rep[1], u_rep[0]])
                t_cw = np.array([u_rep[1], -u_rep[0]])
                u_tan = t_ccw if np.dot(t_ccw, v_att) >= np.dot(t_cw, v_att) else t_cw

                weight = ((sense_margin - max(clearance, 1.0)) / sense_margin) ** 1.5
                v_avoid += weight * (2.2 * u_rep + 2.4 * u_tan)

        v_des = v_att + v_avoid
        norm_v = float(np.linalg.norm(v_des)) + 1e-6
        v_des /= norm_v
        desired_course = math.atan2(v_des[0], v_des[1])  # East-North -> 0=North, CW positive
        return desired_course, dist_goal, min_clear

    def save_log(self):
        log_csv = os.path.join(self.out_dir, "obstacle_flight_log.csv")
        with open(log_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                "t", "east", "north", "alt", "speed",
                "roll_deg", "pitch_deg", "cmd_roll_deg", "cmd_pitch_deg",
                "dist_goal", "min_clearance"
            ])
            w.writerows(self.log_rows)
        self.get_logger().info(
            f"Saved {len(self.log_rows)} frames to {log_csv} | "
            f"Overall Min Obstacle Clearance = {self.min_clearance_overall:.2f} m"
        )

    def _publish_heartbeat(self):
        hb = OffboardControlMode()
        hb.timestamp = self._now_us()
        hb.attitude = True
        self.offboard_pub.publish(hb)

    def step_cb(self):
        elapsed = time.monotonic() - self.start_time
        if self.finish_reason is not None or elapsed >= self.max_duration:
            self._finish(self.finish_reason or "Max duration reached", elapsed)
            return

        self._publish_heartbeat()

        if self.local_pos is None or self.attitude is None:
            return

        n_abs, e_abs, alt = float(self.local_pos.x), float(self.local_pos.y), float(-self.local_pos.z)
        vn, ve, vz = float(self.local_pos.vx), float(self.local_pos.vy), float(-self.local_pos.vz)
        spd = max(12.0, math.hypot(vn, ve))
        roll, pitch, yaw = quat_to_euler_frd(self.attitude.q)
        course = math.atan2(ve, vn) if math.hypot(vn, ve) > 3.0 else yaw

        if not self.initialized:
            self._build_obstacle_corridor(e_abs, n_abs, alt, course)

        pos_rel = np.array([e_abs - self.origin_en[0], n_abs - self.origin_en[1], alt])
        des_course, dist_goal, min_clear = self.plan_velocity_vector(pos_rel, course)
        self.min_clearance_overall = min(self.min_clearance_overall, min_clear)

        if dist_goal < 10.0 and elapsed > 5.0:
            self._finish(f"Goal reached! (dist={dist_goal:.1f}m, min_clearance={self.min_clearance_overall:.1f}m)", elapsed)
            return

        # Differential-flatness coordinated-turn roll law: tan(phi) = V * psi_dot / g
        course_err = wrap_pi(des_course - course)
        psi_dot_cmd = np.clip(0.85 * course_err, -0.45, 0.45)
        cmd_roll = float(np.clip(math.atan2(spd * psi_dot_cmd, G), math.radians(-32.0), math.radians(32.0)))

        # Smooth altitude tracking toward goal altitude
        alt_err = self.goal_enu[2] - alt
        cmd_pitch = float(np.clip(0.015 * alt_err - 0.025 * vz, math.radians(-10.0), math.radians(14.0)))
        cmd_thr = 0.65

        sp = VehicleAttitudeSetpoint()
        sp.timestamp = self._now_us()
        sp.q_d = euler_to_quat_frd(cmd_roll, cmd_pitch, yaw)
        sp.thrust_body = [cmd_thr, 0.0, 0.0]
        self.att_pub.publish(sp)
        self.last_setpoint = sp

        self.ticks += 1
        if self.ticks == 30:
            self.get_logger().info("Engaging PX4 OFFBOARD mode for 3D Obstacle Avoidance!")
            self.send_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)

        self.log_rows.append([
            f"{elapsed:.3f}", f"{pos_rel[0]:.2f}", f"{pos_rel[1]:.2f}", f"{alt:.2f}", f"{spd:.2f}",
            f"{math.degrees(roll):.2f}", f"{math.degrees(pitch):.2f}",
            f"{math.degrees(cmd_roll):.2f}", f"{math.degrees(cmd_pitch):.2f}",
            f"{dist_goal:.2f}", f"{min_clear:.2f}"
        ])

        if self.ticks % 50 == 0:
            self.get_logger().info(
                f"t={elapsed:4.1f}s | DistGoal={dist_goal:5.1f}m | MinClear={min_clear:5.1f}m | "
                f"Alt={alt:5.1f}m | Roll={math.degrees(roll):+5.1f}° (cmd {math.degrees(cmd_roll):+5.1f}°)"
            )

    def _finish(self, reason: str, elapsed: float):
        status = self.vehicle_status
        if self.hold_requested_at is None:
            self.finish_reason = reason
            self.hold_requested_at = elapsed
            if status is not None:
                self.hold_status_timestamp = status.timestamp
            self.get_logger().info(f"{reason}. Requesting PX4 Hold (Loiter).")

        if (status is not None and status.timestamp > self.hold_status_timestamp
                and status.nav_state == VehicleStatus.NAVIGATION_STATE_AUTO_LOITER
                and not status.failsafe):
            self.get_logger().info("PX4 confirmed Hold (Loiter). Stopping Offboard stream.")
            self.save_log()
            rclpy.shutdown()
            return

        if elapsed - self.hold_requested_at >= 3.0:
            self.exit_code = 1
            self.get_logger().error("PX4 did not confirm Hold within 3 seconds. Check the flight mode in QGroundControl.")
            self.save_log()
            rclpy.shutdown()
            return

        if elapsed >= self.next_hold_request:
            # PX4 custom mode: enabled (1), AUTO (4), LOITER (3).
            self.send_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 4.0, 3.0)
            self.next_hold_request = elapsed + 0.5
        self._publish_heartbeat()
        if self.last_setpoint is not None:
            self.last_setpoint.timestamp = self._now_us()
            self.att_pub.publish(self.last_setpoint)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--duration", type=float, default=60.0)
    args, _ = parser.parse_known_args()

    rclpy.init()
    node = ObstaclePlannerNode(args.out_dir, args.duration)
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
