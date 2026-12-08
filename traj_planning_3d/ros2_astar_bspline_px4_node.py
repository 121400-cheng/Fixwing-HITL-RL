#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Optimization #2: Full A* + Uniform Cubic B-Spline + 1 Hz Receding Replanning + Delay-MPC
Running LIVE on PX4 + Gazebo Harmonic (gz_rc_cessna) via ROS 2 uXRCE-DDS!
Pure-NumPy cubic B-spline implementation (zero scipy dependency -> instant Jetson Orin compatibility).
"""
import argparse
import csv
import heapq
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


def astar_2d(start_xy, goal_xy, obstacles, grid_res=10.0, inflation=22.0):
    all_x = [start_xy[0], goal_xy[0]] + [o[0] for o in obstacles]
    all_y = [start_xy[1], goal_xy[1]] + [o[1] for o in obstacles]
    x_min, x_max = min(all_x) - 100.0, max(all_x) + 100.0
    y_min, y_max = min(all_y) - 100.0, max(all_y) + 100.0
    nx = int((x_max - x_min) / grid_res) + 1
    ny = int((y_max - y_min) / grid_res) + 1

    def to_i(x, y):
        return (int(round((x - x_min) / grid_res)), int(round((y - y_min) / grid_res)))

    def to_xy(ix, iy):
        return (x_min + ix * grid_res, y_min + iy * grid_res)

    occ = np.zeros((nx, ny), dtype=bool)
    xs = x_min + np.arange(nx) * grid_res
    ys = y_min + np.arange(ny) * grid_res
    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    for ox, oy, rad, _ in obstacles:
        occ |= ((XX - ox) ** 2 + (YY - oy) ** 2) < ((rad + inflation) ** 2)

    si = to_i(start_xy[0], start_xy[1])
    gi = to_i(goal_xy[0], goal_xy[1])
    occ[si] = False
    occ[gi] = False

    nbrs = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
    pq = [(0.0, si)]
    g_sc = {si: 0.0}
    par = {}
    closed = set()
    while pq:
        _, cur = heapq.heappop(pq)
        if cur in closed:
            continue
        if cur == gi:
            path = []
            while cur in par:
                path.append(to_xy(*cur))
                cur = par[cur]
            path.append(to_xy(*si))
            path.reverse()
            return np.array(path, dtype=np.float64)
        closed.add(cur)
        cx, cy = cur
        for dx, dy, c in nbrs:
            nx_i, ny_i = cx + dx, cy + dy
            if 0 <= nx_i < nx and 0 <= ny_i < ny and not occ[nx_i, ny_i]:
                nxt = (nx_i, ny_i)
                ng = g_sc[cur] + c
                if ng < g_sc.get(nxt, 1e18):
                    g_sc[nxt] = ng
                    par[nxt] = cur
                    heapq.heappush(pq, (ng + math.hypot(gi[0] - nx_i, gi[1] - ny_i), nxt))
    return None


def eval_uniform_cubic_bspline(ctrl_pts: np.ndarray, samples_per_seg: int = 12):
    """Pure-NumPy clamped uniform cubic B-spline evaluator (C2 continuous, zero scipy needed)."""
    # Pad endpoints 3x for clamped start/end
    P = np.vstack([ctrl_pts[0], ctrl_pts[0], ctrl_pts, ctrl_pts[-1], ctrl_pts[-1]])
    M = (1.0 / 6.0) * np.array([
        [-1,  3, -3, 1],
        [ 3, -6,  3, 0],
        [-3,  0,  3, 0],
        [ 1,  4,  1, 0],
    ], dtype=np.float64)
    us = np.linspace(0.0, 1.0, samples_per_seg, endpoint=False)
    U = np.vstack([us ** 3, us ** 2, us, np.ones_like(us)]).T  # (S, 4)
    B = U @ M  # (S, 4)

    segs = []
    for i in range(len(P) - 3):
        segs.append(B @ P[i:i + 4])
    segs.append(ctrl_pts[-1:].copy())
    return np.vstack(segs)


def optimize_bspline(raw_path: np.ndarray, z_start: float, z_goal: float, obstacles):
    pts = raw_path[::3].copy()
    if np.linalg.norm(pts[-1] - raw_path[-1]) > 1e-3:
        pts = np.vstack([pts, raw_path[-1]])
    if len(pts) < 4:
        pts = np.linspace(raw_path[0], raw_path[-1], 6)

    # Iterative smoothness + obstacle safety clearance push
    for _ in range(25):
        for i in range(1, len(pts) - 1):
            pts[i] = 0.72 * pts[i] + 0.14 * (pts[i - 1] + pts[i + 1])
            for ox, oy, rad, _ in obstacles:
                diff = pts[i] - np.array([ox, oy])
                d = float(np.linalg.norm(diff)) + 1e-6
                if d < rad + 26.0:
                    pts[i] += (diff / d) * (rad + 26.0 - d) * 0.6

    zs = np.linspace(z_start, z_goal, len(pts))
    ctrl_3d = np.column_stack([pts[:, 0], pts[:, 1], zs])
    return eval_uniform_cubic_bspline(ctrl_3d, samples_per_seg=14)


class Px4AStarBSplineNode(Node):
    def __init__(self, out_dir: str, duration: float = 55.0):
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

        self.local_pos = None
        self.attitude = None
        self.create_subscription(VehicleLocalPosition, "/fmu/out/vehicle_local_position_v1", self._pos_cb, qos)
        self.create_subscription(VehicleAttitude, "/fmu/out/vehicle_attitude", self._att_cb, qos)

        self.initialized = False
        self.origin_en = np.zeros(2)
        self.goal_enu = np.zeros(3)
        self.obstacles = []
        self.spline_pts = None
        self.replan_count = 0
        self.start_wall = time.time()
        self.ticks = 0
        self.log_rows = []
        self.done = False
        self.min_clear_all = 999.0

        self.timer = self.create_timer(0.04, self.step_cb)  # 25 Hz

    def _pos_cb(self, msg):
        self.local_pos = msg

    def _att_cb(self, msg):
        self.attitude = msg

    def _now_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def send_cmd(self, cmd, p1=0.0, p2=0.0):
        m = VehicleCommand()
        m.timestamp = self._now_us()
        m.command = cmd
        m.param1, m.param2 = float(p1), float(p2)
        m.target_system = m.target_component = m.source_system = m.source_component = 1
        m.from_external = True
        self.cmd_pub.publish(m)

    def _init_scene_and_plan(self, e0, n0, alt0, course0):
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
        raw = astar_2d((0.0, 0.0), (self.goal_enu[0], self.goal_enu[1]), self.obstacles, grid_res=10.0, inflation=22.0)
        self.spline_pts = optimize_bspline(raw, alt0, self.goal_enu[2], self.obstacles)
        plan_ms = (time.perf_counter() - t0) * 1000.0

        # Save scene + planned B-spline for plotting
        with open(os.path.join(self.out_dir, "px4_astar_scene.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["type", "east", "north", "radius", "alt"])
            w.writerow(["goal", f"{self.goal_enu[0]:.2f}", f"{self.goal_enu[1]:.2f}", "12.0", f"{self.goal_enu[2]:.2f}"])
            for oe, on, rad, h in self.obstacles:
                w.writerow(["obs", f"{oe:.2f}", f"{on:.2f}", f"{rad:.2f}", f"{h:.2f}"])
        with open(os.path.join(self.out_dir, "px4_astar_spline.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["east", "north", "alt"])
            for pt in self.spline_pts:
                w.writerow([f"{pt[0]:.2f}", f"{pt[1]:.2f}", f"{pt[2]:.2f}"])

        self.initialized = True
        self.get_logger().info(
            f"A* + Cubic B-Spline planned in {plan_ms:.1f} ms ({len(self.spline_pts)} pts) | "
            f"Goal=({self.goal_enu[0]:.1f}, {self.goal_enu[1]:.1f}, {self.goal_enu[2]:.1f}m)"
        )

    def _finish(self, reason: str):
        if not self.done:
            self.done = True
            self.get_logger().info(f"{reason} -> switching back to HOLD (Loiter).")
            self.send_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 4.0)
            log_csv = os.path.join(self.out_dir, "px4_astar_flight_log.csv")
            with open(log_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["t", "east", "north", "alt", "speed", "roll_deg", "cmd_roll_deg", "dist_goal", "min_clear"])
                w.writerows(self.log_rows)
            self.get_logger().info(
                f"Saved {len(self.log_rows)} frames | MinClear={self.min_clear_all:.2f}m | Replans={self.replan_count}"
            )
            rclpy.shutdown()

    def step_cb(self):
        elapsed = time.time() - self.start_wall
        if elapsed > self.duration:
            self._finish("Max duration reached")
            return

        hb = OffboardControlMode()
        hb.timestamp = self._now_us()
        hb.attitude = True
        self.offboard_pub.publish(hb)

        if self.local_pos is None or self.attitude is None:
            return

        n_abs, e_abs, alt = float(self.local_pos.x), float(self.local_pos.y), float(-self.local_pos.z)
        vn, ve, vz = float(self.local_pos.vx), float(self.local_pos.vy), float(-self.local_pos.vz)
        spd = max(12.0, math.hypot(vn, ve))
        roll, pitch, yaw = quat_to_euler_frd(self.attitude.q)
        course = math.atan2(ve, vn) if math.hypot(vn, ve) > 3.0 else yaw

        if not self.initialized:
            self._init_scene_and_plan(e_abs, n_abs, alt, course)

        pos_rel = np.array([e_abs - self.origin_en[0], n_abs - self.origin_en[1], alt])
        dist_goal = float(np.linalg.norm(pos_rel[:2] - self.goal_enu[:2]))
        min_clear = min(math.hypot(pos_rel[0] - oe, pos_rel[1] - on) - rad for oe, on, rad, _ in self.obstacles)
        self.min_clear_all = min(self.min_clear_all, min_clear)

        if dist_goal < 12.0 and elapsed > 5.0:
            self._finish(f"Goal reached! (dist={dist_goal:.1f}m, min_clear={self.min_clear_all:.2f}m)")
            return

        # 1 Hz Receding-Horizon Local Replanning if cross-track error > 28 m
        if self.ticks > 35 and self.ticks % 25 == 0:
            d_sp = np.linalg.norm(self.spline_pts[:, :2] - pos_rel[:2], axis=1)
            if float(d_sp.min()) > 28.0:
                raw_re = astar_2d((pos_rel[0], pos_rel[1]), (self.goal_enu[0], self.goal_enu[1]),
                                  self.obstacles, grid_res=10.0, inflation=20.0)
                if raw_re is not None:
                    self.spline_pts = optimize_bspline(raw_re, alt, self.goal_enu[2], self.obstacles)
                    self.replan_count += 1
                    self.get_logger().info(f"[1Hz Replan #{self.replan_count}] Replanned smooth B-spline!")

        # Delay-Aware Predictive Tracker (tau_eff = 0.45 s for PX4 inner-loop + DDS lag)
        tau_eff = 0.45
        p_pred = pos_rel[:2] + np.array([ve, vn]) * tau_eff
        d_sp = np.linalg.norm(self.spline_pts[:, :2] - p_pred, axis=1)
        idx_c = int(np.argmin(d_sp))
        look_idx = min(len(self.spline_pts) - 1, idx_c + 12)
        tgt_pt = self.spline_pts[look_idx]

        des_course = math.atan2(tgt_pt[0] - p_pred[0], tgt_pt[1] - p_pred[1])  # East, North -> 0=North CW
        c_err = wrap_pi(des_course - course)
        psi_dot_c = float(np.clip(1.25 * c_err, -0.52, 0.52))
        cmd_roll = float(np.clip(math.atan2(spd * psi_dot_c, G), math.radians(-34.0), math.radians(34.0)))
        cmd_pitch = float(np.clip(0.018 * (tgt_pt[2] - alt) - 0.025 * vz, math.radians(-10.0), math.radians(14.0)))
        cmd_thr = 0.65

        sp = VehicleAttitudeSetpoint()
        sp.timestamp = self._now_us()
        sp.q_d = euler_to_quat_frd(cmd_roll, cmd_pitch, yaw)
        sp.thrust_body = [cmd_thr, 0.0, 0.0]
        self.att_pub.publish(sp)

        self.ticks += 1
        if self.ticks == 30:
            self.get_logger().info("Engaging PX4 OFFBOARD mode under A* + B-Spline + Delay-MPC!")
            self.send_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)

        self.log_rows.append([
            f"{elapsed:.3f}", f"{pos_rel[0]:.2f}", f"{pos_rel[1]:.2f}", f"{alt:.2f}", f"{spd:.2f}",
            f"{math.degrees(roll):.2f}", f"{math.degrees(cmd_roll):.2f}", f"{dist_goal:.2f}", f"{min_clear:.2f}"
        ])
        if self.ticks % 60 == 0:
            self.get_logger().info(
                f"t={elapsed:4.1f}s | DistGoal={dist_goal:5.1f}m | MinClear={min_clear:5.1f}m | "
                f"Roll={math.degrees(roll):+5.1f}° (cmd {math.degrees(cmd_roll):+5.1f}°)"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="/mnt/d/Fixwing/traj_planning_3d")
    parser.add_argument("--duration", type=float, default=55.0)
    args, _ = parser.parse_known_args()

    rclpy.init()
    node = Px4AStarBSplineNode(args.out_dir, args.duration)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node._finish("Interrupted")
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
