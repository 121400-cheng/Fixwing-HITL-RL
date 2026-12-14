# -*- coding: utf-8 -*-
"""
50-Scene Monte Carlo benchmark: Reactive APF vs. A* + cubic B-spline (+ replanning),
both flown by the SAME delay-predictive L1 guidance law.

What is compared (only the reference generation differs):
  - Reactive_APF            : tangential/repulsive vector field -> lookahead point
  - AStar+BSpline+DelayPred : astar_bspline_core.plan_from_course (identical code to the
                              live PX4 node), deviation-triggered replanning checked at 1 Hz
Shared by both methods: bank limit (34 deg), lookahead, delay predictor (fixed 0.30 s),
pitch law, airframe model, wind, goal acceptance radius (5 m), time limit.

Conditions (true delays are whole 40 ms steps; the predictor always assumes 0.30 s):
  - "nominal"    : true transport delay 0.32 s (8 steps; closest step to the predictor's 0.30 s.
                   The previous version passed 0.3 s, which also rounded to 8 steps)
  - "mismatched" : true transport delay 0.48 s (12 steps)
  - wind 4 m/s, random direction per scene

Simulation model: kinematic coordinated-turn point mass with first-order roll/pitch
lag (tau 0.25 s / 0.35 s), RC-Cessna airspeed 17 m/s. This is NOT JSBSim; state this in
any write-up.

Conventions: x = East, y = North, z = Up; course 0 = North, clockwise (PX4/node frame).

Outputs (paper_experiments/):
  exp3_50scenes_planning_table.csv, exp3_50scenes_planning_comparison.png
"""
import csv
import math
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import astar_bspline_core as core  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = str(Path(__file__).resolve().parents[1] / "paper_experiments")
os.makedirs(OUT_DIR, exist_ok=True)
CSV_OUT = os.path.join(OUT_DIR, "exp3_50scenes_planning_table.csv")
PNG_OUT = os.path.join(OUT_DIR, "exp3_50scenes_planning_comparison.png")

G = core.G
DT = 0.04            # 25 Hz, same as the live node
V_AIR = 17.0         # RC Cessna cruise airspeed (m/s)
MAX_TIME_S = 60.0
APF_METHOD = "Reactive_APF"
PLAN_METHOD = "AStar+BSpline+DelayPred"
METHODS = [APF_METHOD, PLAN_METHOD]
CONDITIONS = [("nominal", 0.32), ("mismatched", 0.48)]


def delay_steps_for(delay_s: float) -> int:
    # Small epsilon so values like 0.32 / 0.04 = 7.999... map to 8, not 7.
    return max(0, int(math.floor(delay_s / DT + 0.5 + 1e-9)))


def generate_random_scene(seed: int):
    """Random cluttered field between Start (0,0,70) and Goal (480,0,80); flight starts heading East."""
    rng = np.random.default_rng(seed)
    n_obs = int(rng.integers(10, 15))
    obstacles = []
    # Guarantee at least 1 obstacle blocks the straight line near x=150..320
    bx = float(rng.uniform(150.0, 310.0))
    by = float(rng.uniform(-12.0, 12.0))
    br = float(rng.uniform(22.0, 30.0))
    obstacles.append((bx, by, br, 130.0))

    attempts = 0
    while len(obstacles) < n_obs and attempts < 400:
        attempts += 1
        ox = float(rng.uniform(75.0, 415.0))
        oy = float(rng.uniform(-160.0, 160.0))
        rad = float(rng.uniform(18.0, 32.0))
        if math.hypot(ox, oy) < rad + 55.0 or math.hypot(ox - 480.0, oy) < rad + 55.0:
            continue
        if any(math.hypot(ox - ex, oy - ey) < (rad + er + 14.0) for ex, ey, er, _ in obstacles):
            continue
        obstacles.append((ox, oy, rad, float(rng.uniform(100.0, 140.0))))
    return np.array([0.0, 0.0, 70.0]), np.array([480.0, 0.0, 80.0]), obstacles


def apf_target(pos, goal, obstacles, lookahead):
    """Reactive vector field -> lookahead point at the goal altitude."""
    to_g = goal[:2] - pos[:2]
    v_att = to_g / (float(np.linalg.norm(to_g)) + 1e-6)
    v_av = np.zeros(2)
    for ox, oy, rad, _ in obstacles:
        diff = pos[:2] - np.array([ox, oy])
        dc = float(np.linalg.norm(diff)) + 1e-6
        clr = dc - rad
        if clr < 65.0:
            u_rep = diff / dc
            t_ccw = np.array([-u_rep[1], u_rep[0]])
            t_cw = np.array([u_rep[1], -u_rep[0]])
            u_tan = t_ccw if np.dot(t_ccw, v_att) >= np.dot(t_cw, v_att) else t_cw
            w = ((65.0 - max(clr, 1.0)) / 65.0) ** 1.5
            v_av += w * (2.0 * u_rep + 2.2 * u_tan)
    v_des = v_att + v_av
    v_des = v_des / (float(np.linalg.norm(v_des)) + 1e-6)
    tgt = pos[:2] + lookahead * v_des
    return np.array([tgt[0], tgt[1], goal[2]])


def simulate_fixedwing_flight(method: str, start, goal, obstacles, delay_s=0.3, wind_mps=4.0, seed=0):
    """Fly one scene. ``delay_s`` is the TRUE command delay; the predictor always assumes
    core.TRACK_DELAY_S."""
    rng = np.random.default_rng(seed)
    w_ang = float(rng.uniform(0, 2 * math.pi))
    wind_en = np.array([wind_mps * math.sin(w_ang), wind_mps * math.cos(w_ang)])

    pos = start.copy()
    heading = math.pi / 2.0  # East
    roll = 0.0
    pitch = 0.0
    delay_steps = delay_steps_for(delay_s)
    cmd_q = deque([(0.0, 0.0)] * delay_steps)
    obs_arr = [o for o in obstacles]

    def ground_velocity():
        vh = V_AIR * math.cos(pitch)
        ve = vh * math.sin(heading) + wind_en[0]
        vn = vh * math.cos(heading) + wind_en[1]
        return ve, vn, V_AIR * math.sin(pitch)

    spline_pts = spline_arc = None
    progress = 0.0
    replans = 0
    plan_failed = False
    if method == PLAN_METHOD:
        ve, vn, _ = ground_velocity()
        course = math.atan2(ve, vn)
        spd = max(core.MIN_TRACK_SPEED, math.hypot(ve, vn))
        plan = core.plan_from_course(pos, goal, course, spd, obs_arr)
        if plan is None:
            plan_failed = True
        else:
            spline_pts, spline_arc = plan

    traj = [pos.copy()]
    min_clear = 999.0
    collided = reached = False
    path_len = 0.0
    t_arr = MAX_TIME_S
    prev_en = pos[:2].copy()

    for k in range(int(MAX_TIME_S / DT)):
        t_now = k * DT
        ve, vn, vz = ground_velocity()
        gs = math.hypot(ve, vn)
        spd = max(core.MIN_TRACK_SPEED, gs)
        course = math.atan2(ve, vn) if gs > 3.0 else heading

        tall = [o for o in obs_arr if pos[2] <= o[3]]
        if tall:
            clr = core.segment_clearance(prev_en, pos[:2], tall)
            min_clear = min(min_clear, clr)
            if clr < 0.0:
                collided = True
        prev_en = pos[:2].copy()

        en = pos[:2]
        dist_goal = float(np.linalg.norm(en - goal[:2]))
        if collided:
            t_arr = t_now
            break
        if dist_goal <= core.GOAL_ACCEPTANCE_RADIUS_M:
            reached = True
            t_arr = t_now
            break
        if plan_failed:
            break

        if method == PLAN_METHOD:
            progress, lateral = core.update_path_progress(spline_pts, spline_arc, progress, en)
            if k > 0 and k % 25 == 0 and dist_goal > 45.0 and lateral > core.REPLAN_DEVIATION_M:
                plan = core.plan_from_course(pos, goal, course, spd, obs_arr)
                if plan is not None:
                    spline_pts, spline_arc = plan
                    progress = 0.0
                    replans += 1
            cmd_roll, cmd_pitch = core.guidance_command(
                en, pos[2], ve, vn, vz, roll, course, spd, spline_pts, spline_arc, progress, goal, dist_goal)
        else:
            look = core.lookahead_distance(spd)
            if dist_goal < look:
                cmd_roll, cmd_pitch = core.l1_attitude(en, course, goal, pos[2], vz, spd)
            else:
                start_p, track = core.predict_through_delay(en, ve, vn, course, roll, spd)
                target = apf_target(np.array([start_p[0], start_p[1], pos[2]]), goal, obs_arr, look)
                cmd_roll, cmd_pitch = core.l1_attitude(start_p, track, target, pos[2], vz, spd)

        cmd_q.append((cmd_roll, cmd_pitch))
        ex_r, ex_p = cmd_q.popleft()
        roll += (ex_r - roll) * (DT / 0.25)
        pitch += (ex_p - pitch) * (DT / 0.35)
        heading = core.wrap_pi(heading + (G * math.tan(roll) / V_AIR) * DT)

        step_vec = np.array([ve, vn, vz]) * DT
        pos = pos + step_vec
        path_len += float(np.linalg.norm(step_vec[:2]))
        traj.append(pos.copy())

    return {
        "success": reached and not collided,
        "collided": collided,
        "plan_failed": plan_failed,
        "timeout": not reached and not collided and not plan_failed,
        "min_clear": min_clear,
        "path_len": path_len,
        "t_arr": t_arr,
        "replans": replans,
        "effective_delay_s": delay_steps * DT,
        "traj": np.array(traj),
        "spline": spline_pts,
    }


def summarize(rs):
    succ = np.array([r["success"] for r in rs], dtype=float)
    clrs = np.array([r["min_clear"] for r in rs if not r["plan_failed"]])
    lens = np.array([r["path_len"] for r in rs if r["success"]])
    ts = np.array([r["t_arr"] for r in rs if r["success"]])
    return {
        "n_success": int(succ.sum()),
        "sr": succ.mean() * 100.0,
        "cr": np.mean([r["collided"] for r in rs]) * 100.0,
        "pf": int(sum(r["plan_failed"] for r in rs)),
        "to": int(sum(r["timeout"] for r in rs)),
        "clrs": clrs,
        "lens": lens,
        "ts": ts,
    }


def _ms(a):
    return f"{a.mean():.2f} ± {a.std(ddof=1):.2f}" if len(a) > 1 else ("-" if len(a) == 0 else f"{a[0]:.2f}")


def main():
    n_scenes = 50
    results = {(c, m): [] for c, _ in CONDITIONS for m in METHODS}
    showcase = None

    print(f"[Exp 3] {n_scenes} random scenes x {len(METHODS)} methods x {len(CONDITIONS)} delay conditions "
          f"(predictor delay fixed at {core.TRACK_DELAY_S:.2f} s, wind 4 m/s)...")
    t0 = time.time()
    for s in range(n_scenes):
        start, goal, obs = generate_random_scene(seed=500 + s)
        for cname, true_delay in CONDITIONS:
            for m in METHODS:
                r = simulate_fixedwing_flight(m, start, goal, obs, delay_s=true_delay, wind_mps=4.0, seed=s)
                results[(cname, m)].append(r)
        if (showcase is None and results[("nominal", PLAN_METHOD)][-1]["success"]
                and results[("nominal", APF_METHOD)][-1]["collided"]):
            showcase = (start, goal, obs, results[("nominal", APF_METHOD)][-1], results[("nominal", PLAN_METHOD)][-1])
    print(f"[Exp 3] Completed {n_scenes * len(METHODS) * len(CONDITIONS)} flights in {time.time() - t0:.1f}s")

    rows = []
    summ = {}
    for cname, true_delay in CONDITIONS:
        sa = summarize(results[(cname, APF_METHOD)])
        sp = summarize(results[(cname, PLAN_METHOD)])
        summ[cname] = (sa, sp)
        # Success rate: Fisher exact test on the 2x2 table; clearance: Welch t-test.
        _, p_sr = stats.fisher_exact([[sp["n_success"], n_scenes - sp["n_success"]],
                                      [sa["n_success"], n_scenes - sa["n_success"]]])
        p_clr = stats.ttest_ind(sp["clrs"], sa["clrs"], equal_var=False).pvalue
        for m, sm in ((APF_METHOD, sa), (PLAN_METHOD, sp)):
            print(f"  [{cname:10s} τ={true_delay:.2f}s] {m:24s} | Success={sm['sr']:5.1f}% | "
                  f"Collision={sm['cr']:4.1f}% | PlanFail={sm['pf']} | Timeout={sm['to']} | "
                  f"MinClear={_ms(sm['clrs'])} m | PathLen={_ms(sm['lens'])} m | Time={_ms(sm['ts'])} s")
            rows.append([cname, f"{true_delay:.2f}", f"{core.TRACK_DELAY_S:.2f}", m, n_scenes,
                         f"{sm['sr']:.1f}%", f"{sm['cr']:.1f}%", sm["pf"], sm["to"],
                         _ms(sm["clrs"]), _ms(sm["lens"]), _ms(sm["ts"]),
                         "-" if m == APF_METHOD else f"{p_sr:.3e}",
                         "-" if m == APF_METHOD else f"{p_clr:.3e}"])
        print(f"  [{cname}] Fisher exact p (success) = {p_sr:.3e} | Welch t p (min clearance) = {p_clr:.3e}")

    with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Condition", "True_Delay_s", "Predictor_Delay_s", "Method", "Scenes", "Success_Rate",
                    "Collision_Rate", "Plan_Failures", "Timeouts", "Min_Clearance_m", "Path_Length_m",
                    "Arrival_Time_s", "p_Success_Fisher", "p_MinClear_Welch"])
        w.writerows(rows)

    fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.5), dpi=220)
    cols = ["#F87171", "#0284C7"]
    if showcase is None:
        st, gl, obs_s = generate_random_scene(seed=500)
        showcase = (st, gl, obs_s, results[("nominal", APF_METHOD)][0], results[("nominal", PLAN_METHOD)][0])
    st, gl, obs_s, r_a, r_p = showcase
    th = np.linspace(0, 2 * np.pi, 36)
    for i_o, (ox, oy, rad, _) in enumerate(obs_s):
        axs[0].fill(ox + rad * np.cos(th), oy + rad * np.sin(th), color="#EF4444", alpha=0.30,
                    label="障碍柱" if i_o == 0 else None)
    if r_p["spline"] is not None:
        axs[0].plot(r_p["spline"][:, 0], r_p["spline"][:, 1], color="#16A34A", ls=":", lw=1.6, label="A*+B样条规划路径")
    axs[0].plot(r_a["traj"][:, 0], r_a["traj"][:, 1], color="#EF4444", ls="--", lw=1.8, label="Reactive APF")
    axs[0].plot(r_p["traj"][:, 0], r_p["traj"][:, 1], color="#0284C7", lw=2.3, label="A*+B样条")
    axs[0].scatter([st[0]], [st[1]], color="#16A34A", s=45, zorder=6)
    axs[0].scatter([gl[0]], [gl[1]], color="#F59E0B", marker="*", s=140, zorder=6)
    axs[0].set_title("(a) 典型场景（τ=0.32 s，同一跟踪律）")
    axs[0].set_xlabel("East (m)"); axs[0].set_ylabel("North (m)")
    axs[0].axis("equal"); axs[0].grid(True, ls="--", alpha=0.45); axs[0].legend(fontsize=7.2, loc="upper left")

    x = np.arange(len(CONDITIONS))
    for i, m in enumerate(METHODS):
        vals = [summ[c][i]["sr"] for c, _ in CONDITIONS]
        bars = axs[1].bar(x + (i - 0.5) * 0.36, vals, 0.36, color=cols[i], edgecolor="#1E293B", label=m)
        for b, v in zip(bars, vals):
            axs[1].text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", fontsize=9)
    axs[1].set_xticks(x)
    axs[1].set_xticklabels([f"真实延迟 {d:.2f}s\n(预测 {core.TRACK_DELAY_S:.2f}s)" for _, d in CONDITIONS])
    axs[1].set_ylim(0, 115); axs[1].set_ylabel("Success Rate (%)")
    axs[1].set_title(f"(b) {n_scenes} 场景成功率"); axs[1].legend(fontsize=7.5)
    axs[1].grid(True, axis="y", ls="--", alpha=0.45)

    data, labels = [], []
    for c, _ in CONDITIONS:
        for i, m in enumerate(METHODS):
            data.append(summ[c][i]["clrs"])
            labels.append(f"{'APF' if i == 0 else 'A*+BS'}\n{c}")
    bp = axs[2].boxplot(data, tick_labels=labels, patch_artist=True, showfliers=False,
                        medianprops=dict(color="#111827", lw=1.8))
    for j, p in enumerate(bp["boxes"]):
        p.set_facecolor(cols[j % 2]); p.set_alpha(0.75)
    axs[2].axhline(0.0, color="#DC2626", ls="--", lw=1.4, label="碰撞线 (0 m)")
    axs[2].set_ylabel("Minimum Obstacle Clearance (m)")
    axs[2].set_title("(c) 最小安全裕度分布"); axs[2].legend(fontsize=8)
    axs[2].grid(True, axis="y", ls="--", alpha=0.45)

    plt.tight_layout()
    plt.savefig(PNG_OUT, dpi=220)
    plt.close(fig)
    print(f"[Exp 3] Saved {CSV_OUT} & {PNG_OUT}")


if __name__ == "__main__":
    main()
