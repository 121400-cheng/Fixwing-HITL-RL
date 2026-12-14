# -*- coding: utf-8 -*-
"""
Paper Experiment 1: Delay & Wind Robustness Ablation Study for Fixed-Wing 3D Trajectory Tracking
Directly benchmarked against Liu et al. (CJA 2026) and Wang et al. (IEEE TASE 2023) methodologies.

Plant: JSBSim 6-DOF c172p with configurable time-varying system delay (0.0 ~ 0.6s) and crosswind (0 ~ 6 m/s).
Compared Methods:
  1) NND (Baseline DF)          : Pure physics-based differential flatness, no delay/wind compensation.
  2) NSD (Fixed-Preview DF)     : Flatness + fixed preview lookahead (0.4 s).
  3) GD-DF (Proposed)           : Gaussian-distributed temporal preview filter (multi-step lookahead)
                                  + wind-triangle course compensation.

Outputs:
  - d:\Fixwing\paper_experiments\exp1_metrics_table.csv
  - d:\Fixwing\paper_experiments\exp1_delay_wind_comparison.png
"""
import os
import csv
import math
import time
from collections import deque
import numpy as np
import jsbsim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT_DIR, exist_ok=True)
CSV_OUT = os.path.join(OUT_DIR, "exp1_metrics_table.csv")
PNG_OUT = os.path.join(OUT_DIR, "exp1_delay_wind_comparison.png")

FT_TO_M = 0.3048
M_TO_FT = 1.0 / FT_TO_M
G = 9.81


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def ref_trajectory(t: float):
    """Smooth 3D Figure-8 / Lemniscate reference trajectory for fixed-wing (cruise ~48 m/s)."""
    w = 0.085  # angular frequency (rad/s) -> period ~74s, smooth turn radius ~450m
    R_x = 520.0
    R_y = 260.0
    A_z = 35.0
    z0 = 520.0

    # Position (East, North, Alt)
    e = R_x * math.sin(w * t)
    n = R_y * math.sin(2.0 * w * t)
    z = z0 + A_z * math.sin(w * t)

    # Velocity
    ve = R_x * w * math.cos(w * t)
    vn = R_y * 2.0 * w * math.cos(2.0 * w * t)
    vz = A_z * w * math.cos(w * t)

    # Acceleration
    ae = -R_x * (w ** 2) * math.sin(w * t)
    an = -R_y * ((2.0 * w) ** 2) * math.sin(2.0 * w * t)
    az = -A_z * (w ** 2) * math.sin(w * t)

    return np.array([e, n, z]), np.array([ve, vn, vz]), np.array([ae, an, az])


def flatness_attitude_cmd(v_des, a_des):
    """Coordinated-turn differential flatness mapping: (v, a) -> (roll_c, pitch_c)."""
    vh = math.hypot(v_des[0], v_des[1]) + 1e-6
    # Lateral acceleration perpendicular to horizontal velocity (right-positive)
    # unit forward = (ve/vh, vn/vh), unit right = (vn/vh, -ve/vh)
    a_lat = (a_des[0] * v_des[1] - a_des[1] * v_des[0]) / vh
    roll_c = math.atan2(a_lat, G)
    pitch_c = math.atan2(v_des[2], vh) + 0.04 * a_des[2]
    return float(np.clip(roll_c, math.radians(-42), math.radians(42))), float(np.clip(pitch_c, math.radians(-16), math.radians(18)))


def run_single_trial(method: str, delay_mean: float, wind_mps: float, seed: int = 0, duration: float = 75.0):
    rng = np.random.default_rng(seed)
    dt_sim = 0.02   # 50 Hz physics
    dt_ctrl = 0.04  # 25 Hz tracker
    substeps = 2

    fdm = jsbsim.FGFDMExec(jsbsim.get_default_root_dir())
    fdm.set_debug_level(0)
    fdm.load_model("c172p")
    fdm.set_dt(dt_sim)

    lat0, lon0 = 47.397971, 8.546164
    p0, v0, _ = ref_trajectory(0.0)
    init_hdg = math.degrees(math.atan2(v0[0], v0[1])) % 360.0

    fdm["ic/lat-geod-deg"] = lat0 + p0[1] / 111111.0
    fdm["ic/long-gc-deg"] = lon0 + p0[0] / (111111.0 * math.cos(math.radians(lat0)))
    fdm["ic/h-sl-ft"] = p0[2] * M_TO_FT
    fdm["ic/vc-kts"] = 95.0
    fdm["ic/psi-true-deg"] = init_hdg
    fdm["ic/phi-deg"] = 0.0
    fdm["ic/theta-deg"] = 1.5
    fdm["propulsion/set-running"] = -1
    fdm["fcs/throttle-cmd-norm"] = 0.78
    fdm["fcs/mixture-cmd-norm"] = 1.0
    fdm.run_ic()

    # Crosswind + slight gust
    w_ang = math.radians(45.0 + rng.uniform(-15.0, 15.0))
    fdm["atmosphere/wind-north-fps"] = wind_mps * math.cos(w_ang) * M_TO_FT
    fdm["atmosphere/wind-east-fps"] = wind_mps * math.sin(w_ang) * M_TO_FT

    # Gaussian-distributed temporal filter weights (inspired by CJA 2026 GD module)
    tau_grid = np.linspace(0.0, 1.0, 11)  # D = 11 lookahead steps (0.0 .. 1.0 s)
    mu_w = max(0.15, delay_mean + 0.12)
    sigma_w = 0.18
    w_raw = np.exp(-0.5 * ((tau_grid - mu_w) / sigma_w) ** 2)
    w_gd = w_raw / np.sum(w_raw)

    delay_steps = max(0, int(round(delay_mean / dt_ctrl)))
    cmd_queue = deque([(0.0, 0.02, 0.78)] * max(1, delay_steps + 1), maxlen=30)

    n_steps = int(duration / dt_ctrl)
    pos_errs, vel_errs, comp_times_ms = [], [], []
    traj_act, traj_ref = [], []

    for k in range(n_steps):
        t = k * dt_ctrl
        lat = fdm["position/lat-geod-deg"]
        lon = fdm["position/long-gc-deg"]
        alt = fdm["position/h-sl-ft"] * FT_TO_M
        north = (lat - lat0) * 111111.0
        east = (lon - lon0) * 111111.0 * math.cos(math.radians(lat0))
        pos = np.array([east, north, alt])

        ve = fdm["velocities/v-east-fps"] * FT_TO_M
        vn = fdm["velocities/v-north-fps"] * FT_TO_M
        vu = -fdm["velocities/v-down-fps"] * FT_TO_M
        vel = np.array([ve, vn, vu])

        p_ref, v_ref, a_ref = ref_trajectory(t)
        pos_errs.append(float(np.linalg.norm(pos - p_ref)))
        vel_errs.append(float(np.linalg.norm(vel - v_ref)))
        traj_act.append(pos)
        traj_ref.append(p_ref)

        # Compute control command & time it
        t_c0 = time.perf_counter()
        e_p = p_ref - pos
        e_v = v_ref - vel

        if method == "NND":
            # Pure physics-based DF, no delay or wind compensation
            a_fb = np.clip(0.06 * e_p + 0.35 * e_v, -6.0, 6.0)
            roll_c, pitch_c = flatness_attitude_cmd(v_ref, a_ref + a_fb)
        elif method == "NSD":
            # Fixed preview time 0.4 s
            _, v_pre, a_pre = ref_trajectory(t + 0.40)
            a_fb = np.clip(0.075 * e_p + 0.42 * e_v, -7.0, 7.0)
            roll_c, pitch_c = flatness_attitude_cmd(v_pre, a_pre + a_fb)
        else:
            # GD-DF (Proposed): Gaussian-distributed multi-step preview + wind-course compensation
            roll_list, pitch_list = [], []
            # Project position error into ground-velocity path-heading frame for wind rejection
            v_norm = np.linalg.norm(vel[:2]) + 1e-6
            course_err_vec = (v_ref[:2] / (np.linalg.norm(v_ref[:2]) + 1e-6)) - (vel[:2] / v_norm)
            a_fb = np.clip(0.11 * e_p + 0.55 * e_v + np.array([4.5 * course_err_vec[0], 4.5 * course_err_vec[1], 0.0]),
                           -8.5, 8.5)
            for tau in tau_grid:
                _, v_tau, a_tau = ref_trajectory(t + float(tau))
                rc, pc = flatness_attitude_cmd(v_tau, a_tau + a_fb)
                roll_list.append(rc)
                pitch_list.append(pc)
            roll_c = float(np.dot(w_gd, roll_list))
            pitch_c = float(np.dot(w_gd, pitch_list))

        spd_err = np.linalg.norm(v_ref) - np.linalg.norm(vel)
        thr_c = float(np.clip(0.76 + 0.04 * spd_err, 0.45, 1.0))
        comp_times_ms.append((time.perf_counter() - t_c0) * 1000.0)

        # Stochastic time-varying delay (delay_mean +/- 0.08s)
        cmd_queue.append((roll_c, pitch_c, thr_c))
        jitter = int(rng.integers(-1, 2)) if delay_mean > 0 else 0
        eff_delay = max(0, min(len(cmd_queue) - 1, delay_steps + jitter))
        exec_r, exec_p, exec_t = cmd_queue[-(eff_delay + 1)]

        for _ in range(substeps):
            r_now = fdm["attitude/phi-rad"]
            p_now = fdm["attitude/theta-rad"]
            p_rate = fdm["velocities/p-rad_sec"]
            q_rate = fdm["velocities/q-rad_sec"]
            r_rate = fdm["velocities/r-rad_sec"]

            fdm["fcs/aileron-cmd-norm"] = float(np.clip(1.6 * (exec_r - r_now) - 0.35 * p_rate, -1.0, 1.0))
            fdm["fcs/elevator-cmd-norm"] = float(np.clip(-(2.2 * (exec_p - p_now) - 0.55 * q_rate), -1.0, 1.0))
            fdm["fcs/rudder-cmd-norm"] = float(np.clip(-0.25 * r_rate, -1.0, 1.0))
            fdm["fcs/throttle-cmd-norm"] = exec_t
            fdm.run()

    # Ignore first 5s transient
    s0 = int(5.0 / dt_ctrl)
    pe = np.array(pos_errs[s0:])
    ve_arr = np.array(vel_errs[s0:])
    return {
        "pos_rmse": float(np.sqrt(np.mean(pe ** 2))),
        "pos_mean": float(np.mean(pe)),
        "pos_max": float(np.max(pe)),
        "vel_rmse": float(np.sqrt(np.mean(ve_arr ** 2))),
        "comp_ms": float(np.mean(comp_times_ms)),
        "pe_series": pe,
        "traj_act": np.array(traj_act),
        "traj_ref": np.array(traj_ref),
    }


def main():
    methods = ["NND", "NSD", "GD-DF"]
    delays = [0.0, 0.2, 0.4, 0.6]
    wind = 5.0  # 5 m/s crosswind (similar to IEEE TASE 2023)
    seeds = [1, 2, 3]

    summary_rows = []
    rmse_by_method = {m: [] for m in methods}
    std_by_method = {m: [] for m in methods}
    showcase_06 = {}

    print("[Exp 1] Running Delay & Wind Ablation Study in JSBSim 6-DOF...")
    for d in delays:
        for m in methods:
            res_list = [run_single_trial(m, delay_mean=d, wind_mps=wind, seed=s) for s in seeds]
            pr = [r["pos_rmse"] for r in res_list]
            vr = [r["vel_rmse"] for r in res_list]
            cm = [r["comp_ms"] for r in res_list]
            rmse_by_method[m].append(float(np.mean(pr)))
            std_by_method[m].append(float(np.std(pr)))
            summary_rows.append([
                m, f"{d:.1f}", f"{wind:.1f}",
                f"{np.mean(pr):.2f} ± {np.std(pr):.2f}",
                f"{np.mean(vr):.2f} ± {np.std(vr):.2f}",
                f"{np.mean(cm):.4f}"
            ])
            if d == 0.6:
                showcase_06[m] = res_list[0]
        print(f"  Delay={d:.1f}s | NND={rmse_by_method['NND'][-1]:.2f}m | "
              f"NSD={rmse_by_method['NSD'][-1]:.2f}m | GD-DF={rmse_by_method['GD-DF'][-1]:.2f}m")

    # Compute improvement at 0.6s delay
    imp_pos = (1.0 - rmse_by_method["GD-DF"][-1] / rmse_by_method["NND"][-1]) * 100.0
    print(f"[Exp 1] At 0.6s delay + 5m/s wind: GD-DF reduces Position RMSE by {imp_pos:.1f}% vs. Baseline NND!")

    with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Method", "Delay_s", "Wind_mps", "Pos_RMSE_m", "Vel_RMSE_mps", "Comp_Time_ms"])
        w.writerows(summary_rows)
    print(f"[Exp 1] Saved table to {CSV_OUT}")

    # Publication-grade 3-panel plot
    fig = plt.figure(figsize=(14.5, 4.5), dpi=220)
    colors = {"NND": "#EF4444", "NSD": "#F59E0B", "GD-DF": "#0284C7"}
    labels = {"NND": "Baseline DF (NND)", "NSD": "Fixed-Preview DF (NSD)", "GD-DF": "GD-DF (Proposed)"}

    # (a) 2D Trajectory Overlay at 0.6s delay + 5m/s wind
    ax1 = fig.add_subplot(1, 3, 1)
    ref_p = showcase_06["GD-DF"]["traj_ref"]
    ax1.plot(ref_p[:, 0], ref_p[:, 1], color="#111827", ls="--", lw=2.0, label="参考轨迹 (3D Figure-8)")
    for m in methods:
        ap = showcase_06[m]["traj_act"]
        ax1.plot(ap[:, 0], ap[:, 1], color=colors[m], lw=1.8 if m != "GD-DF" else 2.2, alpha=0.88, label=labels[m])
    ax1.set_title("(a) 0.6s 延迟 + 5m/s 侧风下轨迹跟踪对比")
    ax1.set_xlabel("East (m)"); ax1.set_ylabel("North (m)")
    ax1.axis("equal"); ax1.grid(True, ls="--", alpha=0.45); ax1.legend(fontsize=7.5, loc="upper right")

    # (b) Position RMSE vs. System Delay
    ax2 = fig.add_subplot(1, 3, 2)
    x = np.array(delays)
    for m in methods:
        ax2.errorbar(x, rmse_by_method[m], yerr=std_by_method[m], marker="o", lw=2.2,
                     capsize=4, color=colors[m], label=labels[m])
    ax2.set_title(f"(b) 不同系统延迟下的位置跟踪 RMSE (降幅 {imp_pos:.1f}%)")
    ax2.set_xlabel("系统随机延迟均值 τ (s)"); ax2.set_ylabel("3D Position RMSE (m)")
    ax2.set_xticks(delays); ax2.grid(True, ls="--", alpha=0.45); ax2.legend(fontsize=8)

    # (c) Error Distribution Boxplot at 0.6s delay
    ax3 = fig.add_subplot(1, 3, 3)
    bp = ax3.boxplot(
        [showcase_06[m]["pe_series"] for m in methods],
        tick_labels=["NND\n(Baseline)", "NSD\n(Fixed 0.4s)", "GD-DF\n(Proposed)"],
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#111827", lw=1.8),
    )
    for patch, m in zip(bp["boxes"], methods):
        patch.set_facecolor(colors[m])
        patch.set_alpha(0.65)
    ax3.set_title("(c) 0.6s 延迟下位置跟踪误差分布 (箱线图)")
    ax3.set_ylabel("Position Tracking Error (m)")
    ax3.grid(True, axis="y", ls="--", alpha=0.45)

    plt.tight_layout()
    plt.savefig(PNG_OUT, dpi=220)
    plt.close(fig)
    print(f"[Exp 1] Saved figure to {PNG_OUT}")


if __name__ == "__main__":
    main()
