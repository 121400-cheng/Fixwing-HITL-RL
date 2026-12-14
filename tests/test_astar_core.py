"""Planner / guidance core shared by the live PX4 node and the 50-scene benchmark."""
import math

import numpy as np
import pytest

import astar_bspline_core as core

# Obstacle layout of ros2_astar_bspline_px4_node._init_scene_and_plan, course 0 (North).
SPECS = [
    (110.0, 5.0, 22.0, 130.0), (145.0, -58.0, 20.0, 120.0), (165.0, 62.0, 22.0, 130.0),
    (225.0, -18.0, 24.0, 130.0), (245.0, 55.0, 19.0, 120.0), (270.0, -75.0, 20.0, 125.0),
    (325.0, 15.0, 22.0, 130.0), (345.0, -52.0, 20.0, 120.0), (360.0, 72.0, 18.0, 115.0),
]


def corridor(course=0.0):
    fwd = np.array([math.sin(course), math.cos(course)])
    right = np.array([math.cos(course), -math.sin(course)])
    obs = []
    for sf, sr, rad, h in SPECS:
        p = sf * fwd + sr * right
        obs.append((float(p[0]), float(p[1]), rad, h))
    goal = np.array([*(440.0 * fwd), 78.0])
    return obs, goal


def test_segment_clearance_geometry():
    obs = [(0.0, 10.0, 3.0, 100.0)]
    # Segment passes 10 m from the centre -> clearance 7 m, even though both ends are farther.
    assert core.segment_clearance(np.array([-50.0, 0.0]), np.array([50.0, 0.0]), obs) == pytest.approx(7.0)


def test_bspline_interpolates_endpoints():
    ctrl = np.array([[0.0, 0.0, 50.0], [10.0, 20.0, 55.0], [30.0, 25.0, 60.0], [50.0, 10.0, 70.0]])
    pts = core.eval_uniform_cubic_bspline(ctrl)
    np.testing.assert_allclose(pts[0], ctrl[0], atol=1e-9)
    np.testing.assert_allclose(pts[-1], ctrl[-1], atol=1e-9)


# Measured RC-Cessna cruise in Gazebo SITL is 13.5-15.4 m/s ground speed.
# 18 m/s (cruise + tailwind) is a known planner limit on this corridor; see
# PLAN_CANDIDATES in astar_bspline_core.py.
CRUISE_SPEED = 15.0


@pytest.mark.parametrize("course_deg", [0.0, 90.0, 225.0])
def test_plan_respects_clearance_and_curvature(course_deg):
    course = math.radians(course_deg)
    obs, goal = corridor(course)
    speed = CRUISE_SPEED
    plan = core.plan_from_course(np.array([0.0, 0.0, 70.0]), goal, course, speed, obs)
    assert plan is not None
    spline, arc = plan
    assert core.segment_clearance(spline[:-1, :2], spline[1:, :2], obs) >= core.PLAN_CLEARANCE_M - 1e-6
    kappa_max = core.G * math.tan(core.BANK_LIMIT) / speed ** 2
    # max_turn_per_4m is measured in the course-aligned frame; rotation does not change it.
    assert core.max_turn_per_4m(spline) <= 4.0 * kappa_max + 1e-9
    np.testing.assert_allclose(spline[-1, :2], goal[:2], atol=1e-6)
    np.testing.assert_allclose(spline[0, :2], [0.0, 0.0], atol=1e-6)
    assert np.all(np.diff(arc) >= 0.0)


def test_guidance_respects_bank_limit():
    obs, goal = corridor()
    spline, arc = core.plan_from_course(np.array([0.0, 0.0, 70.0]), goal, 0.0, CRUISE_SPEED, obs)
    for en, course in [((0.0, 0.0), 0.0), ((30.0, 40.0), 1.5), ((-20.0, 100.0), -1.2)]:
        en = np.array(en)
        progress, _ = core.update_path_progress(spline, arc, 0.0, en)
        # Guidance is still exercised at 18 m/s: the bank clamp must hold at the faster speed.
        roll, pitch = core.guidance_command(en, 70.0, 0.0, 18.0, 0.0, 0.1, course, 18.0, spline, arc,
                                            progress, goal, float(np.linalg.norm(en - goal[:2])))
        assert abs(roll) <= core.BANK_LIMIT + 1e-12
        assert math.radians(-10.0) - 1e-12 <= pitch <= math.radians(14.0) + 1e-12


def test_local_to_global_origin_and_north():
    lat, lon = core.local_to_global(0.0, 0.0, 47.397971, 8.546164)
    assert (lat, lon) == (47.397971, 8.546164)
    lat, lon = core.local_to_global(1000.0, 0.0, 47.397971, 8.546164)
    assert lon == pytest.approx(8.546164, abs=1e-9)
    assert (lat - 47.397971) * math.pi / 180.0 * core.EARTH_RADIUS_M == pytest.approx(1000.0, rel=1e-6)


def test_node_and_benchmark_share_core():
    """The benchmark must not carry its own planner copy any more."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "traj_planning_3d"
    bench = (root / "astar_bspline_mpc_benchmark.py").read_text(encoding="utf-8")
    node = (root / "ros2_astar_bspline_px4_node.py").read_text(encoding="utf-8")
    assert "def astar" not in bench and "splprep" not in bench
    assert "core.plan_from_course" in bench and "core.guidance_command" in bench
    assert "def astar_2d" not in node and "from astar_bspline_core import" in node


def test_benchmark_smoke():
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    import astar_bspline_mpc_benchmark as bench
    start, goal, obs = bench.generate_random_scene(500)
    for method in bench.METHODS:
        r = bench.simulate_fixedwing_flight(method, start, goal, obs, delay_s=0.3, wind_mps=4.0, seed=0)
        assert {"success", "collided", "plan_failed", "timeout", "min_clear", "traj"} <= set(r)
        assert r["success"] + r["collided"] + r["plan_failed"] + r["timeout"] >= 1
