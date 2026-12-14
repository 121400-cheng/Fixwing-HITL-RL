# -*- coding: utf-8 -*-
"""
Online estimation of an unknown time-varying delay + adaptive delay-predictive tracking.

  - Unknown time-varying HITL delay profile:
      0..20 s : tau = 0.16 s  (nominal HITL link)
      20..55 s: tau = 0.72 s  (severe network/telemetry congestion spike)
      55..75 s: tau = 0.28 s  (link recovery)
  - Online delay estimator: passes the commanded roll through a nominal first-order
    inner-loop model and picks the lag minimising the sliding-window MSE against the
    measured roll. It starts from tau_hat = 0 (TAU_INIT), i.e. NO prior knowledge of the
    initial delay. (Earlier versions started at 0.16 s, which equals the true initial delay.)
  - Identical gains for all 4 methods: KP=0.45, KV=0.95 (see run_trial).
      1) DF-Baseline                       no delay compensation
      2) Fixed-Delay Pred (0.24s)          Smith-style predictor with a fixed nominal delay
      3) Adaptive Delay-Pred (Proposed)    same predictor with the online estimate tau_hat(t)
      4) Oracle Delay-Pred                 same predictor with the true tau(t) (upper bound)

Naming: the controllers roll the state forward through the in-flight commands (Smith
predictor) and then apply PD + differential flatness. There is no receding-horizon
optimisation, so they are not called MPC.

Limitation: the 5 seeds only change the wind direction (45 +- 15 deg); the reference
trajectory and the delay profile are the same in every run.

Outputs (paper_experiments/): exp4_adaptive_delay_mpc.csv, exp4_adaptive_delay_mpc.png
"""
import os
import sys
import csv
import math
import time
from collections import deque
from pathlib import Path
import numpy as np
import jsbsim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp1_fair_ablation import ref_orbit_3d, flatness_map, FT_TO_M, M_TO_FT, G  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

TAU_INIT = 0.0
M_BASE = "DF-Baseline"
M_FIXED = "Fixed-Delay Pred (0.24s)"
M_ADAPT = "Adaptive Delay-Pred (Proposed)"
M_ORACLE = "Oracle Delay-Pred"
METHODS = [M_BASE, M_FIXED, M_ADAPT, M_ORACLE]

OUT_DIR = str(Path(__file__).resolve().parent)
os.makedirs(OUT_DIR, exist_ok=True)
CSV_OUT = os.path.join(OUT_DIR, "exp4_adaptive_delay_mpc.csv")
PNG_OUT = os.path.join(OUT_DIR, "exp4_adaptive_delay_mpc.png")


def true_time_varying_delay(t: float) -> float:
    """Unknown time-varying HITL delay profile (0.16s -> 0.72s -> 0.28s)."""
    if t < 20.0:
        return 0.16
    if t < 55.0:
        return 0.72
    return 0.28


class OnlineDelayEstimator:
    """
    Model-matched sliding-window MSE delay estimator (< 0.05 ms/step).
    Filters phi_cmd through nominal inner-loop roll dynamics (T_inner) so
    the lag minimizing ||phi_nom(t - lag) - phi_act(t)||^2 directly isolates
    pure transport/communication delay tau_hat(t).
    """
    def __init__(self, dt: float = 0.04, win_sec: float = 4.0, max_lag_sec: float = 1.20, t_inner: float = 0.66,
                 tau_init: float = TAU_INIT):
        self.dt = dt
        self.win_len = int(round(win_sec / dt))
        self.max_lag = int(round(max_lag_sec / dt))
        self.alpha_in = dt / (t_inner + dt)
        self.phi_nom = 0.0
        self.nom_buf = deque(maxlen=self.win_len + self.max_lag + 2)
        self.act_buf = deque(maxlen=self.win_len + self.max_lag + 2)
        self.tau_hat = float(tau_init)

    def update(self, phi_cmd: float, phi_act: float) -> float:
        self.phi_nom += self.alpha_in * (phi_cmd - self.phi_nom)
        self.nom_buf.append(self.phi_nom)
        self.act_buf.append(phi_act)
        if len(self.act_buf) < self.max_lag + 35:
            return self.tau_hat

        n_arr = np.array(self.nom_buf, dtype=np.float64)
        a_arr = np.array(self.act_buf, dtype=np.float64)
        L = min(self.win_len, len(a_arr) - self.max_lag)
        a_seg = a_arr[-L:]
        # Require active roll excitation (std of roll and roll-rate) to avoid flat-peak ambiguity
        if float(np.std(a_seg)) < 0.045 or float(np.std(np.diff(a_seg)) / self.dt) < 0.03:
            return self.tau_hat

        best_lag = 0
        best_mse = 1e9
        for lag in range(0, self.max_lag + 1):
            end = len(n_arr) - lag
            n_seg = n_arr[end - L : end]
            mse = float(np.mean((n_seg - a_seg) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_lag = lag

        raw_tau = float(np.clip(best_lag * self.dt, 0.0, 0.90))
        # Rate-limit step jumps to prevent transient single-window spikes
        delta = float(np.clip(raw_tau - self.tau_hat, -0.06, 0.06))
        self.tau_hat = float(np.clip(self.tau_hat + 0.35 * delta, 0.0, 0.90))
        return self.tau_hat


def predict_state_smith(pos, vel, a_pipe, tau_u: float, dt: float):
    """
    True Smith-Predictor / Receding-Horizon state roll-forward over [t, t + tau_u]
    using the buffered in-flight acceleration commands already in the delay pipe.
    """
    steps = int(round(max(0.0, tau_u) / dt))
    if steps <= 0:
        return pos.copy(), vel.copy()
    p = pos.copy()
    v = vel.copy()
    n_avail = len(a_pipe)
    # Use the most recent `steps` commands that are currently in transit
    start_idx = max(0, n_avail - steps)
    for idx in range(start_idx, n_avail):
        a_j = a_pipe[idx]
        p = p + v * dt + 0.5 * a_j * (dt ** 2)
        v = v + a_j * dt
    return p, v


def run_trial(method: str, seed: int = 0, duration: float = 75.0, wind_mps: float = 5.0):
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; expected one of {METHODS}")
    rng = np.random.default_rng(seed)
    dt_sim, dt_ctrl, substeps = 0.02, 0.04, 2

    fdm = jsbsim.FGFDMExec(jsbsim.get_default_root_dir())
    fdm.set_debug_level(0)
    fdm.load_model("c172p")
    fdm.set_dt(dt_sim)

    lat0, lon0 = 47.397971, 8.546164
    p0, v0, _ = ref_orbit_3d(0.0)
    fdm["ic/lat-geod-deg"] = lat0 + p0[1] / 111111.0
    fdm["ic/long-gc-deg"] = lon0 + p0[0] / (111111.0 * math.cos(math.radians(lat0)))
    fdm["ic/h-sl-ft"] = p0[2] * M_TO_FT
    fdm["ic/vc-kts"] = 90.0
    fdm["ic/psi-true-deg"] = math.degrees(math.atan2(v0[0], v0[1])) % 360.0
    fdm["ic/phi-deg"] = 0.0
    fdm["ic/theta-deg"] = 1.5
    fdm["propulsion/set-running"] = -1
    fdm["fcs/throttle-cmd-norm"] = 0.72
    fdm["fcs/mixture-cmd-norm"] = 1.0
    fdm.run_ic()

    w_ang = math.radians(45.0 + rng.uniform(-15.0, 15.0))
    fdm["atmosphere/wind-north-fps"] = wind_mps * math.cos(w_ang) * M_TO_FT
    fdm["atmosphere/wind-east-fps"] = wind_mps * math.sin(w_ang) * M_TO_FT

    # IDENTICAL gains across ALL 4 methods!
    KP, KV = 0.45, 0.95
    est = OnlineDelayEstimator(dt=dt_ctrl)
    cmd_q = deque([(0.0, 0.02, 0.72)] * 35, maxlen=40)
    a_pipe = deque([np.zeros(3)] * 35, maxlen=40)

    n_steps = int(duration / dt_ctrl)
    ts, pos_errs, tau_true_s, tau_hat_s, comp_ms = [], [], [], [], []
    traj_act, traj_ref = [], []
    last_rc = 0.0

    for k in range(n_steps):
        t = k * dt_ctrl
        tau_true = true_time_varying_delay(t)
        lat = fdm["position/lat-geod-deg"]
        lon = fdm["position/long-gc-deg"]
        alt = fdm["position/h-sl-ft"] * FT_TO_M
        pos = np.array([
            (lon - lon0) * 111111.0 * math.cos(math.radians(lat0)),
            (lat - lat0) * 111111.0,
            alt
        ])
        vel = np.array([
            fdm["velocities/v-east-fps"] * FT_TO_M,
            fdm["velocities/v-north-fps"] * FT_TO_M,
            -fdm["velocities/v-down-fps"] * FT_TO_M,
        ])
        phi_now = float(fdm["attitude/phi-rad"])

        p_ref, v_ref, a_ref = ref_orbit_3d(t)
        pos_errs.append(float(np.linalg.norm(pos - p_ref)))
        traj_act.append(pos)
        traj_ref.append(p_ref)
        ts.append(t)
        tau_true_s.append(tau_true)

        t0 = time.perf_counter()
        tau_hat = est.update(last_rc, phi_now)
        tau_hat_s.append(tau_hat)

        if method == M_BASE:
            a_cmd = a_ref + np.clip(KP * (p_ref - pos) + KV * (v_ref - vel), -9.0, 9.0)
            roll_c, pitch_c = flatness_map(v_ref, a_cmd)
        elif method == M_FIXED:
            tau_u = 0.24
            p_pred, v_pred = predict_state_smith(pos, vel, a_pipe, tau_u, dt_ctrl)
            pr_h, vr_h, ar_h = ref_orbit_3d(t + tau_u)
            a_cmd = ar_h + np.clip(KP * (pr_h - p_pred) + KV * (vr_h - v_pred), -9.0, 9.0)
            roll_c, pitch_c = flatness_map(vr_h, a_cmd)
        elif method == M_ADAPT:
            tau_u = tau_hat
            p_pred, v_pred = predict_state_smith(pos, vel, a_pipe, tau_u, dt_ctrl)
            pr_h, vr_h, ar_h = ref_orbit_3d(t + tau_u)
            a_cmd = ar_h + np.clip(KP * (pr_h - p_pred) + KV * (vr_h - v_pred), -9.0, 9.0)
            roll_c, pitch_c = flatness_map(vr_h, a_cmd)
        else:
            tau_u = tau_true
            p_pred, v_pred = predict_state_smith(pos, vel, a_pipe, tau_u, dt_ctrl)
            pr_h, vr_h, ar_h = ref_orbit_3d(t + tau_u)
            a_cmd = ar_h + np.clip(KP * (pr_h - p_pred) + KV * (vr_h - v_pred), -9.0, 9.0)
            roll_c, pitch_c = flatness_map(vr_h, a_cmd)

        thr_c = float(np.clip(0.72 + 0.045 * (float(np.linalg.norm(v_ref)) - float(np.linalg.norm(vel))), 0.35, 1.0))
        comp_ms.append((time.perf_counter() - t0) * 1000.0)
        last_rc = roll_c

        # Record realized lateral/vertical accel implied by (roll_c, a_cmd[2]) into delay pipe
        vh = math.hypot(vel[0], vel[1]) + 1e-6
        a_lat_cmd = G * math.tan(roll_c)
        a_pipe_vec = np.array([
            a_lat_cmd * (vel[1] / vh),
            -a_lat_cmd * (vel[0] / vh),
            float(np.clip(a_cmd[2], -4.0, 4.0)),
        ])
        a_pipe.append(a_pipe_vec)

        cmd_q.append((roll_c, pitch_c, thr_c))
        d_idx = max(0, min(len(cmd_q) - 1, int(round(tau_true / dt_ctrl))))
        ex_r, ex_p, ex_t = cmd_q[-(d_idx + 1)]

        for _ in range(substeps):
            r_now = fdm["attitude/phi-rad"]
            p_now = fdm["attitude/theta-rad"]
            fdm["fcs/aileron-cmd-norm"] = float(np.clip(1.6 * (ex_r - r_now) - 0.35 * fdm["velocities/p-rad_sec"], -1, 1))
            fdm["fcs/elevator-cmd-norm"] = float(np.clip(-(2.2 * (ex_p - p_now) - 0.55 * fdm["velocities/q-rad_sec"]), -1, 1))
            fdm["fcs/rudder-cmd-norm"] = float(np.clip(-0.25 * fdm["velocities/r-rad_sec"], -1, 1))
            fdm["fcs/throttle-cmd-norm"] = ex_t
            fdm.run()

    s0 = int(6.0 / dt_ctrl)
    pe = np.array(pos_errs[s0:])
    tau_err_mae = float(np.mean(np.abs(np.array(tau_hat_s[s0:]) - np.array(tau_true_s[s0:]))))
    return {
        "t": np.array(ts),
        "pe_all": np.array(pos_errs),
        "rmse": float(np.sqrt(np.mean(pe ** 2))),
        "high_delay_rmse": float(np.sqrt(np.mean(np.array(pos_errs[int(23/dt_ctrl):int(55/dt_ctrl)]) ** 2))),
        "tau_true": np.array(tau_true_s),
        "tau_hat": np.array(tau_hat_s),
        "tau_mae": tau_err_mae,
        "comp_ms": float(np.mean(comp_ms)),
        "traj_act": np.array(traj_act),
        "traj_ref": np.array(traj_ref),
    }


def main():
    methods = METHODS
    seeds = [1, 2, 3, 4, 5]
    summary = {}
    showcase = {}
    rows = []

    print(f"[Opt 3] Unknown time-varying delay (0.16s -> 0.72s -> 0.28s), estimator starts at "
          f"tau_hat={TAU_INIT:.2f}s ...")
    for m in methods:
        rmses, h_rmses, c_ms, t_maes = [], [], [], []
        for s in seeds:
            res = run_trial(m, seed=s)
            rmses.append(res["rmse"])
            h_rmses.append(res["high_delay_rmse"])
            c_ms.append(res["comp_ms"])
            t_maes.append(res["tau_mae"])
            if s == 1:
                showcase[m] = res
        summary[m] = (
            float(np.mean(rmses)), float(np.std(rmses)),
            float(np.mean(h_rmses)), float(np.std(h_rmses)),
            float(np.mean(c_ms)), float(np.mean(t_maes)),
        )
        rows.append([
            m,
            f"{summary[m][0]:.2f} ± {summary[m][1]:.2f}",
            f"{summary[m][2]:.2f} ± {summary[m][3]:.2f}",
            f"{summary[m][5]:.3f}",
            f"{summary[m][4]:.4f}",
        ])
        print(f"  {m:30s} | Overall RMSE={summary[m][0]:6.2f}±{summary[m][1]:.2f}m | "
              f"0.72s-Phase RMSE={summary[m][2]:6.2f}±{summary[m][3]:.2f}m | "
              f"TauMAE={summary[m][5]:.3f}s | Time={summary[m][4]:.4f}ms")

    with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Method", "Overall_RMSE_m", "HighDelay_0.72s_RMSE_m", "Delay_Est_MAE_s", "Comp_Time_ms"])
        w.writerows(rows)

    # 3-Panel Publication Figure
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    ad = showcase[M_ADAPT]

    # (a) Online Delay Estimation Tracking
    axes[0].plot(ad["t"], ad["tau_true"], "k--", lw=2.2, label="真实未知时变延迟 τ(t)")
    axes[0].plot(ad["t"], ad["tau_hat"], "#0072B2", lw=2.3, label=f"在线模型匹配估计 τ_hat(t) (MAE={ad['tau_mae']:.3f}s)")
    axes[0].axvspan(20.0, 55.0, color="#FFCCCC", alpha=0.25, label="0.72s 高延迟跳变区")
    axes[0].set_title("(a) 未知时变延迟在线辨识曲线 (无先验延迟)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("System Delay (s)")
    axes[0].set_ylim(0.0, 0.92)
    axes[0].grid(True, ls="--", alpha=0.4)
    axes[0].legend(fontsize=8.5, loc="upper right")

    # (b) 3D Tracking Error Time-Series
    colors = {
        M_BASE: ("#E63946", "-"),
        M_FIXED: ("#F4A261", "-"),
        M_ADAPT: ("#0072B2", "-"),
        M_ORACLE: ("#2A9D8F", "--"),
    }
    for m in methods:
        c, ls = colors[m]
        axes[1].plot(showcase[m]["t"], showcase[m]["pe_all"], color=c, ls=ls, lw=2.0, label=m)
    axes[1].axvspan(20.0, 55.0, color="#FFCCCC", alpha=0.25, label="0.72s 高延迟跳变区")
    axes[1].set_title("(b) 时变延迟跳变下的三维跟踪误差 (同增益)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("3D Position Error (m)")
    axes[1].grid(True, ls="--", alpha=0.4)
    axes[1].legend(fontsize=8.0, loc="upper left")

    # (c) Bar Chart of 0.72s High-Delay Phase RMSE
    x_pos = np.arange(len(methods))
    means = [summary[m][2] for m in methods]
    stds = [summary[m][3] for m in methods]
    bar_cols = ["#E63946", "#F4A261", "#0072B2", "#2A9D8F"]
    bars = axes[2].bar(x_pos, means, yerr=stds, capsize=5, color=bar_cols, edgecolor="black", width=0.58)
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(["DF\nBase", "Fixed\n0.24s", "Adaptive\nPred", "Oracle\nPred"], fontsize=9.5)
    axes[2].set_ylabel("3D Position RMSE (m)")
    axes[2].set_title("(c) 0.72s 未知延迟跳变期 RMSE 对比 (5 Seeds)", fontsize=11, fontweight="bold")
    axes[2].set_ylim(0, max(m + s for m, s in zip(means, stds)) * 1.22)
    axes[2].grid(axis="y", ls="--", alpha=0.4)
    for b, m_val, s_val in zip(bars, means, stds):
        axes[2].text(b.get_x() + b.get_width() / 2, m_val + s_val + 2.0, f"{m_val:.1f}m",
                     ha="center", va="bottom", fontweight="bold", fontsize=9.5)

    plt.tight_layout()
    plt.savefig(PNG_OUT, dpi=180)
    plt.close(fig)
    print(f"[Opt 3] Saved {CSV_OUT} & {PNG_OUT}")


if __name__ == "__main__":
    main()
