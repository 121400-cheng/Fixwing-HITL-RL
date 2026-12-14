# -*- coding: utf-8 -*-
"""
ROS-free core of the fixed-wing A* + cubic B-spline planner and its delay-predictive
path-following law.

This module is imported by BOTH
  - ros2_astar_bspline_px4_node.py   (live PX4 SITL / Jetson flight), and
  - astar_bspline_mpc_benchmark.py   (50-scene Monte Carlo benchmark),
so benchmark numbers describe the code that actually flies. Keep it dependency-free
(NumPy only) and Python 3.10 compatible (Ubuntu 22.04 / Humble / Jetson).

Naming note: the tracker is NOT a model-predictive controller. It predicts the aircraft
state through a fixed transport/attitude delay (constant ground velocity plus coordinated
turn heading rate) and then applies an L1-style lateral guidance law
(curvature = 2 sin(eta) / L). It is referred to as "delay-predictive guidance".
"""
import heapq
import math

import numpy as np

G = 9.81
EARTH_RADIUS_M = 6_371_000.0
GOAL_ACCEPTANCE_RADIUS_M = 5.0
BANK_LIMIT = math.radians(34.0)
PLAN_CLEARANCE_M = 12.0
REPLAN_DEVIATION_M = 20.0
TRACK_DELAY_S = 0.30          # delay assumed by the predictor (fixed, not measured)
MIN_TRACK_SPEED = 12.0


def wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def local_to_global(north, east, ref_lat, ref_lon):
    """Invert PX4's local azimuthal equidistant projection."""
    x = north / EARTH_RADIUS_M
    y = east / EARTH_RADIUS_M
    angle = math.hypot(x, y)
    if angle == 0.0:
        return ref_lat, ref_lon
    ref_lat_rad = math.radians(ref_lat)
    sin_lat, cos_lat = math.sin(ref_lat_rad), math.cos(ref_lat_rad)
    sin_angle, cos_angle = math.sin(angle), math.cos(angle)
    latitude = math.asin(np.clip(cos_angle * sin_lat + x * sin_angle * cos_lat / angle, -1.0, 1.0))
    longitude_offset = math.atan2(y * sin_angle, angle * cos_lat * cos_angle - x * sin_lat * sin_angle)
    return math.degrees(latitude), math.remainder(ref_lon + math.degrees(longitude_offset), 360.0)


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
            if len(path) == 1:
                return np.array([start_xy, goal_xy], dtype=np.float64)
            # The grid selects the route. The spline must end at the requested goal.
            path[0] = start_xy
            path[-1] = goal_xy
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
    """Pure-NumPy clamped uniform cubic B-spline (C2). End points are repeated three
    times in total (original + 2 copies) so the curve interpolates them."""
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


def optimize_bspline(raw_path: np.ndarray, z_start: float, z_goal: float, obstacles, departure=None,
                     stride: int = 3, iterations: int = 25, push_margin: float = 26.0):
    """Control points = every ``stride``-th A* cell, relaxed by ``iterations`` passes of
    Laplacian smoothing with an obstacle push-out to ``rad + push_margin``.
    Defaults reproduce the original planner exactly."""
    pts = raw_path[::stride].copy()
    if np.linalg.norm(pts[-1] - raw_path[-1]) > 1e-3:
        pts = np.vstack([pts, raw_path[-1]])
    if len(pts) < 4:
        pts = np.linspace(raw_path[0], raw_path[-1], 6)
    first_free = 1
    if departure is not None:
        pts = np.vstack([departure, pts])
        first_free = 2  # Preserve the departure tangent during smoothing.

    # Iterative smoothness + obstacle safety clearance push
    for _ in range(iterations):
        for i in range(first_free, len(pts) - 1):
            pts[i] = 0.72 * pts[i] + 0.14 * (pts[i - 1] + pts[i + 1])
            for ox, oy, rad, _ in obstacles:
                diff = pts[i] - np.array([ox, oy])
                d = float(np.linalg.norm(diff)) + 1e-6
                if d < rad + push_margin:
                    pts[i] += (diff / d) * (rad + push_margin - d) * 0.6

    zs = np.linspace(z_start, z_goal, len(pts))
    ctrl_3d = np.column_stack([pts[:, 0], pts[:, 1], zs])
    return eval_uniform_cubic_bspline(ctrl_3d, samples_per_seg=14)


def segment_clearance(starts, ends, obstacles):
    """Minimum horizontal clearance along line segments, including between samples."""
    starts = np.atleast_2d(starts)
    edges = np.atleast_2d(ends) - starts
    offsets = np.asarray(obstacles)[None, :, :2] - starts[:, None, :]
    squared_lengths = np.maximum(np.sum(edges ** 2, axis=1), 1e-12)
    fraction = np.clip(np.sum(offsets * edges[:, None, :], axis=2) / squared_lengths[:, None], 0.0, 1.0)
    distances = np.linalg.norm(offsets - fraction[:, :, None] * edges[:, None, :], axis=2)
    return float(np.min(distances - np.asarray(obstacles)[None, :, 2]))


def path_length(spline):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(spline[:, :2], axis=0), axis=1))]


def max_turn_per_4m(spline):
    """Largest heading change between consecutive 4 m chords (rad)."""
    arc = path_length(spline)
    stations = np.arange(0.0, arc[-1], 4.0)
    chords = np.diff(np.column_stack([np.interp(stations, arc, spline[:, i]) for i in (0, 1)]), axis=0)
    angles = np.arctan2(chords[:, 0], chords[:, 1])
    turns = (np.diff(angles) + math.pi) % (2.0 * math.pi) - math.pi
    return float(np.max(np.abs(turns))) if len(turns) else 0.0


# Candidates: (lead_time_s, astar_inflation_m, ctrl_stride, smooth_iters, push_margin_m).
# These are the original planner's three candidates, unchanged.
# Known limit (rerun 2026-12-11, tools/diag_planner.py): on the node's 9-obstacle corridor
# the best candidate turns 5.10 deg per 4 m. The limit at 34 deg bank is 4.68 deg/4 m at
# 18 m/s ground speed, so planning fails at about 17+ m/s (e.g. cruise + tailwind).
# Changing stride/iterations/push margin made it worse (5.3-9.1 deg), so this needs a
# curvature-aware smoother, not parameter tuning.
PLAN_CANDIDATES = (
    (1.55, 22.0, 3, 25, 26.0),
    (2.2, 22.0, 3, 25, 26.0),
    (1.55, 30.0, 3, 25, 26.0),
)


def plan_candidates(position, goal, course, speed, obstacles):
    """Yield one dict per candidate with its metrics (used by plan_from_course and by
    tools/diag_planner.py). Splines are in the course-aligned local frame."""
    forward = np.array([math.sin(course), math.cos(course)])
    basis = np.column_stack(([forward[1], -forward[0]], forward))
    centers = (np.asarray(obstacles)[:, :2] - position[:2]) @ basis
    rotated = np.column_stack((centers, np.asarray(obstacles)[:, 2:]))
    target = (goal[:2] - position[:2]) @ basis
    min_clearance = min(PLAN_CLEARANCE_M, segment_clearance(position[:2], position[:2], obstacles))
    turn_limit = 4.0 * G * math.tan(BANK_LIMIT) / speed ** 2
    raw_cache = {}
    for lead_time, inflation, stride, iters, margin in PLAN_CANDIDATES:
        out = dict(lead_time=lead_time, inflation=inflation, stride=stride, iters=iters,
                   margin=margin, basis=basis, min_clearance=min_clearance,
                   turn_limit=turn_limit, spline=None, ok=False)
        if min_clearance <= 0.0:
            yield out
            return
        lead = max(18.0, lead_time * speed)
        key = (lead, inflation)
        if key not in raw_cache:
            raw_cache[key] = astar_2d((0.0, lead), target, rotated, inflation=inflation)
        raw = raw_cache[key]
        if raw is None:
            yield out
            continue
        spline = optimize_bspline(raw, position[2], goal[2], rotated, departure=(0.0, 0.0),
                                  stride=stride, iterations=iters, push_margin=margin)
        out["spline"] = spline
        out["clearance"] = segment_clearance(spline[:-1, :2], spline[1:, :2], rotated)
        # Measure curvature on evenly spaced chords, independent of knot density.
        out["max_turn"] = max_turn_per_4m(spline)
        out["ok"] = out["clearance"] >= min_clearance - 1e-6 and out["max_turn"] <= turn_limit
        yield out


def plan_from_course(position, goal, course, speed, obstacles):
    """Plan from ``position`` (ENU, z up) with the current ground course
    (rad, 0 = North, clockwise). Returns (spline_pts, arc_lengths) or None when no
    candidate satisfies the clearance and curvature limits."""
    # Search in a course-aligned grid. The fixed first control edge gives the
    # clamped spline the aircraft's current ground-track direction at entry.
    for cand in plan_candidates(position, goal, course, speed, obstacles):
        if not cand["ok"]:
            continue
        spline = cand["spline"]
        arc = path_length(spline)
        spline[:, :2] = spline[:, :2] @ cand["basis"].T + position[:2]
        return spline, arc
    return None


def update_path_progress(spline_pts, spline_arc, path_progress, en):
    """Nearest spline sample near previous progress (avoids jumping to another leg).
    Returns (new_progress, lateral_offset_m)."""
    indices = np.flatnonzero((spline_arc >= path_progress - 4.0) & (spline_arc <= path_progress + 35.0))
    offsets = spline_pts[indices, :2] - en
    nearest = int(np.argmin(np.linalg.norm(offsets, axis=1)))
    progress = max(path_progress, float(spline_arc[indices[nearest]]))
    return progress, float(np.linalg.norm(offsets[nearest]))


def guidance_command(en, alt, ve, vn, vz, roll, course, spd, spline_pts, spline_arc,
                     path_progress, goal_enu, dist_goal, delay=TRACK_DELAY_S):
    """Delay-predictive L1-style guidance. Returns (cmd_roll, cmd_pitch) in rad.

    en: horizontal position (E, N); ve/vn: ground velocity; vz: up velocity;
    course: ground course (0 = North, CW); spd: horizontal speed (>= MIN_TRACK_SPEED).
    """
    lookahead = lookahead_distance(spd)
    at = min(spline_arc[-1], path_progress + lookahead)
    target = np.array([np.interp(at, spline_arc, values) for values in spline_pts.T])
    at_goal = at == spline_arc[-1] or dist_goal < lookahead
    if at_goal:
        target = goal_enu
        return l1_attitude(en, course, target, alt, vz, spd)
    start, track = predict_through_delay(en, ve, vn, course, roll, spd, delay)
    return l1_attitude(start, track, target, alt, vz, spd)


def lookahead_distance(spd):
    return float(np.clip(1.7 * spd, 20.0, 34.0))


def predict_through_delay(en, ve, vn, course, roll, spd, delay=TRACK_DELAY_S):
    """Constant ground velocity + coordinated-turn heading rate over ``delay`` seconds."""
    start = en + delay * np.array([ve, vn])
    track = course + delay * G * math.tan(roll) / spd
    return start, track


def l1_attitude(start, track, target, alt, vz, spd):
    """L1-style lateral law toward ``target`` plus the altitude-hold pitch law."""
    delta = np.asarray(target[:2]) - start
    error = wrap_pi(math.atan2(*delta) - track)
    curvature = 2.0 * math.sin(float(np.clip(error, -math.pi / 2.0, math.pi / 2.0))) / max(10.0, np.linalg.norm(delta))
    cmd_roll = float(np.clip(math.atan2(spd ** 2 * curvature, G), -BANK_LIMIT, BANK_LIMIT))
    cmd_pitch = float(np.clip(0.018 * (target[2] - alt) - 0.025 * vz, math.radians(-10.0), math.radians(14.0)))
    return cmd_roll, cmd_pitch
