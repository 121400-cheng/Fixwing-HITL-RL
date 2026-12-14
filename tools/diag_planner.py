"""Print clearance / curvature of every plan_from_course candidate for the unit-test scenes.

    python tools\\diag_planner.py

Read-only: changes no code or data. One line per candidate; the first OK line is the
spline that plan_from_course returns.
"""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "traj_planning_3d"), str(ROOT / "tests")]

import numpy as np  # noqa: E402

import astar_bspline_core as core  # noqa: E402
from test_astar_core import corridor  # noqa: E402

SPEEDS = [float(a) for a in sys.argv[1:]] or [15.0, 18.0]  # m/s; pass others as args

for SPEED, course_deg in [(s, c) for s in SPEEDS for c in (0.0, 90.0, 225.0)]:
    course = math.radians(course_deg)
    obs, goal = corridor(course)
    print(f"=== course {course_deg:5.1f} deg, speed {SPEED} m/s ===")
    first_ok = None
    for k, c in enumerate(core.plan_candidates(np.array([0.0, 0.0, 70.0]), goal, course, SPEED, obs)):
        head = (f"#{k:02d} lead={c['lead_time']:.2f}s infl={c['inflation']:.0f} stride={c['stride']} "
                f"iters={c['iters']:3d} margin={c['margin']:.0f}")
        if c["spline"] is None:
            print(f"{head} | A* failed or start inside obstacle")
            continue
        print(f"{head} | clearance={c['clearance']:6.2f} m (need {c['min_clearance']:.1f}) "
              f"max_turn={math.degrees(c['max_turn']):5.2f} deg/4m (limit "
              f"{math.degrees(c['turn_limit']):.2f}) {'OK' if c['ok'] else 'reject'}")
        if c["ok"] and first_ok is None:
            first_ok = k
    print(f"-> plan_from_course picks candidate {first_ok}\n")
