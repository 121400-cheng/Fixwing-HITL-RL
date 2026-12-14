#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fixed-Wing ROS 2 Offboard Control Node for PX4 (uXRCE-DDS)
Supports two modes matching the HITL/SITL architecture:
  1) --mode attitude : Low-level [roll, pitch, throttle] control (for trajectory tracking / RL agile maneuvers)
                       Default demo executes a smooth S-turn / Figure-8 with altitude hold.
  2) --mode position : High-level [N, E, D] waypoint/trajectory control (for mission planning / guidance)
                       Default demo flies a 4-waypoint patrol loop.

Usage (after fixed-wing is airborne and loitering in QGC):
  python3 fixwing_offboard_node.py --mode attitude --duration 35
  python3 fixwing_offboard_node.py --mode position --duration 45
"""
import argparse
import csv
import math
import os
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from px4_msgs.msg import (
    OffboardControlMode,
    VehicleAttitudeSetpoint,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleLocalPosition,
    VehicleAttitude,
    VehicleStatus,
)


def euler_to_quat_frd(roll: float, pitch: float, yaw: float):
    """Convert ZYX Euler angles (rad) to quaternion [w, x, y, z] for PX4 VehicleAttitudeSetpoint."""
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return [float(w), float(x), float(y), float(z)]


def quat_to_euler_frd(q):
    """Convert PX4 quaternion [w, x, y, z] to (roll, pitch, yaw) in rad."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.asin(max(-1.0, min(1.0, sinp)))

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


class FixedWingOffboardNode(Node):
    def __init__(self, mode: str, duration: float, log_path: str):
        super().__init__("fixwing_offboard_node")
        self.mode = mode
        self.duration = duration
        self.log_path = log_path

        # PX4 uXRCE-DDS requires BEST_EFFORT + TRANSIENT_LOCAL
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # Publishers
        self.offboard_mode_pub = self.create_publisher(
            OffboardControlMode, "/fmu/in/offboard_control_mode", qos_profile
        )
        self.att_sp_pub = self.create_publisher(
            VehicleAttitudeSetpoint, "/fmu/in/vehicle_attitude_setpoint_v1", qos_profile
        )
        self.traj_sp_pub = self.create_publisher(
            TrajectorySetpoint, "/fmu/in/trajectory_setpoint", qos_profile
        )
        self.cmd_pub = self.create_publisher(
            VehicleCommand, "/fmu/in/vehicle_command", qos_profile
        )

        # Subscribers (subscribe to both standard and _v1 versioned topic names for PX4 v1.15-v1.17 compat)
        self.local_pos = None
        self.attitude = None
        self.vehicle_status = None
        self.create_subscription(
            VehicleLocalPosition, "/fmu/out/vehicle_local_position", self._pos_cb, qos_profile
        )
        self.create_subscription(
            VehicleLocalPosition, "/fmu/out/vehicle_local_position_v1", self._pos_cb, qos_profile
        )
        self.create_subscription(
            VehicleAttitude, "/fmu/out/vehicle_attitude", self._att_cb, qos_profile
        )
        self.create_subscription(
            VehicleStatus, "/fmu/out/vehicle_status", self._status_cb, qos_profile
        )
        self.create_subscription(
            VehicleStatus, "/fmu/out/vehicle_status_v1", self._status_cb, qos_profile
        )

        # State tracking
        self.start_time = time.monotonic()
        self.offboard_engaged = False
        self.setpoint_counter = 0
        self.target_alt = 50.0  # meters AGL
        self.log_rows = []
        self.hold_requested_at = None
        self.hold_status_timestamp = 0
        self.next_hold_request = 0.0
        self.exit_code = 0

        # Waypoints for position mode (N, E, D in NED frame)
        self.waypoints = [
            (180.0,  120.0, -55.0),
            (180.0, -120.0, -55.0),
            (-80.0, -120.0, -55.0),
            (-80.0,  120.0, -55.0),
        ]
        self.wp_idx = 0

        # 25 Hz control loop
        self.timer = self.create_timer(0.04, self.control_loop)
        self.get_logger().info(
            f"FixedWingOffboardNode started | mode={self.mode} | duration={self.duration}s"
        )

    def _pos_cb(self, msg: VehicleLocalPosition):
        self.local_pos = msg

    def _att_cb(self, msg: VehicleAttitude):
        self.attitude = msg

    def _status_cb(self, msg: VehicleStatus):
        self.vehicle_status = msg

    def _now_us(self) -> int:
        return int(self.get_clock().now().nanoseconds / 1000)

    def send_vehicle_command(self, command: int, param1=0.0, param2=0.0, param3=0.0):
        msg = VehicleCommand()
        msg.timestamp = self._now_us()
        msg.command = command
        msg.param1 = float(param1)
        msg.param2 = float(param2)
        msg.param3 = float(param3)
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        self.cmd_pub.publish(msg)

    def publish_offboard_heartbeat(self):
        msg = OffboardControlMode()
        msg.timestamp = self._now_us()
        msg.position = (self.mode == "position")
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = (self.mode == "attitude")
        msg.body_rate = False
        self.offboard_mode_pub.publish(msg)

    def hold_handoff_complete(self, elapsed: float) -> bool:
        status = self.vehicle_status
        if self.hold_requested_at is None:
            self.hold_requested_at = elapsed
            if status is not None:
                self.hold_status_timestamp = status.timestamp
            self.get_logger().info("Demo finished. Requesting PX4 Hold (Loiter).")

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
            self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 4.0, 3.0)
            self.next_hold_request = elapsed + 0.5
        return False

    def control_loop(self):
        elapsed = time.monotonic() - self.start_time
        demo_finished = elapsed >= self.duration
        if demo_finished and self.hold_handoff_complete(elapsed):
            self.save_log()
            rclpy.shutdown()
            return

        # 1) Always publish OffboardControlMode heartbeat
        self.publish_offboard_heartbeat()

        # Read current state
        n, e, alt = 0.0, 0.0, 50.0
        vn, ve, vd = 0.0, 0.0, 0.0
        roll, pitch, yaw = 0.0, 0.0, 0.0

        if self.local_pos is not None:
            n = float(self.local_pos.x)
            e = float(self.local_pos.y)
            alt = float(-self.local_pos.z)
            vn = float(self.local_pos.vx)
            ve = float(self.local_pos.vy)
            vd = float(self.local_pos.vz)

        if self.attitude is not None:
            roll, pitch, yaw = quat_to_euler_frd(self.attitude.q)

        # 2) Compute & publish control setpoint
        cmd_roll_deg, cmd_pitch_deg, cmd_thr = 0.0, 0.0, 0.65
        if self.mode == "attitude":
            # S-turn / Figure-8 maneuver: bank right +22 deg for 12s, then bank left -22 deg for 12s
            cycle = elapsed % 24.0
            cmd_roll = math.radians(22.0 if cycle < 12.0 else -22.0)

            # Simple altitude-hold pitch controller (keep altitude near target_alt = 50m)
            alt_err = self.target_alt - alt
            cmd_pitch = max(math.radians(-12.0), min(math.radians(15.0), 0.015 * alt_err + 0.015 * vd))
            cmd_thr = 0.65

            sp = VehicleAttitudeSetpoint()
            sp.timestamp = self._now_us()
            sp.q_d = euler_to_quat_frd(cmd_roll, cmd_pitch, yaw)
            # Fixed-wing forward thrust is along +X body axis!
            sp.thrust_body = [float(cmd_thr), 0.0, 0.0]
            self.att_sp_pub.publish(sp)

            cmd_roll_deg = math.degrees(cmd_roll)
            cmd_pitch_deg = math.degrees(cmd_pitch)
        else:
            # Position / Waypoint mode
            wp_n, wp_e, wp_d = self.waypoints[self.wp_idx]
            dist = math.hypot(wp_n - n, wp_e - e)
            if dist < 45.0:
                self.wp_idx = (self.wp_idx + 1) % len(self.waypoints)
                wp_n, wp_e, wp_d = self.waypoints[self.wp_idx]
                self.get_logger().info(f"Reached WP -> switching to WP {self.wp_idx}: ({wp_n}, {wp_e}, {-wp_d}m)")

            sp = TrajectorySetpoint()
            sp.timestamp = self._now_us()
            sp.position = [float(wp_n), float(wp_e), float(wp_d)]
            sp.yaw = float("nan")
            self.traj_sp_pub.publish(sp)

        if demo_finished:
            return

        # 3) After 1.5s of setpoints (38 ticks at 25 Hz), switch PX4 into Offboard mode
        self.setpoint_counter += 1
        if self.setpoint_counter == 38 and not self.offboard_engaged:
            self.offboard_engaged = True
            self.get_logger().info("Switching PX4 to OFFBOARD mode!")
            self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)

        # 4) Log telemetry
        gspd = math.hypot(vn, ve)
        self.log_rows.append([
            f"{elapsed:.3f}", f"{e:.2f}", f"{n:.2f}", f"{alt:.2f}",
            f"{gspd:.2f}", f"{math.degrees(roll):.2f}", f"{math.degrees(pitch):.2f}",
            f"{math.degrees(yaw):.2f}", f"{cmd_roll_deg:.2f}", f"{cmd_pitch_deg:.2f}", f"{cmd_thr:.2f}"
        ])

        if self.setpoint_counter % 50 == 0:
            self.get_logger().info(
                f"t={elapsed:4.1f}s | E={e:6.1f}m N={n:6.1f}m Alt={alt:5.1f}m | "
                f"V={gspd:4.1f}m/s | Roll={math.degrees(roll):+5.1f}° (cmd {cmd_roll_deg:+5.1f}°)"
            )

    def save_log(self):
        if not self.log_path:
            return
        with open(self.log_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                "t", "east", "north", "alt", "groundspeed",
                "roll_deg", "pitch_deg", "yaw_deg", "cmd_roll_deg", "cmd_pitch_deg", "cmd_thr"
            ])
            w.writerows(self.log_rows)
        self.get_logger().info(f"Saved {len(self.log_rows)} ROS 2 Offboard frames to {self.log_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["attitude", "position"], default="attitude")
    parser.add_argument("--duration", type=float, default=35.0)
    parser.add_argument("--log", type=str, default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "ros2_offboard_log.csv"))
    args, _ = parser.parse_known_args()

    rclpy.init()
    node = FixedWingOffboardNode(mode=args.mode, duration=args.duration, log_path=args.log)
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
