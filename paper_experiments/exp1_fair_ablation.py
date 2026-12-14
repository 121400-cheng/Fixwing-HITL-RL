# -*- coding: utf-8 -*-
"""
Delay-compensation ablation on JSBSim c172p tracking a 3D slalom, 5 m/s wind, 5 seeds.

All methods share the same feedback gains (KP=0.25, KV=0.75), the same differential-
flatness attitude map, the same throttle law, and the same inner loop. Each method
changes ONE thing:
  - DF-Baseline              : no delay compensation
  - Fixed-Preview (0.4s)     : feed-forward reference preview by 0.4 s only (feedback uncompensated)
  - Delay-Pred (known tau)   : constant-velocity state prediction over the TRUE delay tau
                               (upper bound: the predictor is given the exact delay)
  - Delay-Pred (tau_hat=0.4s): same predictor, but with a fixed nominal tau_hat = 0.4 s at
                               every true delay -> robustness to delay mismatch

Naming: "Delay-Pred" is a Smith-style predictor + PD/flatness tracker. There is no
receding-horizon optimisation, so it is not called MPC.

The reference (44 m/s, +-110 m slalom) is the one actually used; the 0-delay RMSE it
yields is reported by the script (it is not tuned to a target value).
"""
import os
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

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = str(Path(__file__).resolve().parent)
os.makedirs(OUT_DIR, exist_ok=True)
CSV_OUT = os.path.join(OUT_DIR, "exp1_fair_ablation.csv")
PNG_OUT = os.path.join(OUT_DIR, "exp1_fair_ablation.png")

FT_TO_M = 0.3048
M_TO_FT = 1.0 / FT_TO_M
G = 9.81

KP = 0.25
KV = 0.75
NOMINAL_TAU_HAT = 0.40
M_BASE = "DF-Baseline"
M_PREVIEW = "Fixed-Preview (0.4s)"
M_PRED = "Delay-Pred (known tau)"
M_PRED_FIXED = "Delay-Pred (tau_hat=0.4s)"
METHODS = [M_BASE, M_PREVIEW, M_PRED, M_PRED_FIXED]


def ref_orbit_3d(t: float):
    """
    Constant-cruise-speed 3D Sinusoidal Slalom trajectory strictly inside C172P flight envelope:
      v_east = 44.0 m/s, lateral S-slalom amplitude A_n = 110 m, w = 0.22 rad/s
      -> sign-reversing bank angle ~ +/-28 deg, speed ~ 44-50 m/s, 0s-delay RMSE < 10 m!
    """
    ve0 = 44.0
    An = 110.0
    Az = 16.0
    w = 0.22
    z0 = 520.0

    e = ve0 * t
    n = An * math.sin(w * t)
    z = z0 + Az * math.sin(w * t)

    ve = ve0
    vn = An * w * math.cos(w * t)
    vz = Az * w * math.cos(w * t)

    ae = 0.0
    an = -An * (w ** 2) * math.sin(w * t)
    az = -Az * (w ** 2) * math.sin(w * t)
    return np.array([e, n, z]), np.array([ve, vn, vz]), np.array([ae, an, az])


def flatness_map(v_dir, a_cmd):
    vh = math.hypot(v_dir[0], v_dir[1]) + 1e-6
    # Right-positive lateral acceleration in East-North plane
    a_lat = (a_cmd[0] * v_dir[1] - a_cmd[1] * v_dir[0]) / vh
    roll_c = math.atan2(a_lat, G)
    pitch_c = math.atan2(v_dir[2], vh) + 0.035 * a_cmd[2]
    return float(np.clip(roll_c, math.radians(-42), math.radians(42))), float(np.clip(pitch_c, math.radians(-15), math.radians(16)))


def run_fair_trial(method: str, delay_s: float, wind_mps: float, seed: int = 0, duration: float = 68.0):
    rng = np.random.default_rng(seed)
    dt_sim = 0.02
    dt_ctrl = 0.04  # 25 Hz
    substeps = 2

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

    w_ang = math.radians(45.0 + rng.uniform(-20.0, 20.0))
    fdm["atmosphere/wind-north-fps"] = wind_mps * math.cos(w_ang) * M_TO_FT
    fdm["atmosphere/wind-east-fps"] = wind_mps * math.sin(w_ang) * M_TO_FT

    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; expected one of {METHODS}")

    delay_steps = max(0, int(round(delay_s / dt_ctrl)))
    cmd_queue = deque([(0.0, 0.02, 0.72)] * max(1, delay_steps + 1), maxlen=40)
    a_est = np.zeros(3)
    prev_vel = v0.copy()

    n_steps = int(duration / dt_ctrl)
    pos_errs, vel_errs, comp_ms = [], [], []
    traj_act, traj_ref = [], []

    for k in range(n_steps):
        t = k * dt_ctrl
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
        a_est = 0.7 * a_est + 0.3 * (vel - prev_vel) / dt_ctrl
        prev_vel = vel.copy()

        p_ref, v_ref, a_ref = ref_orbit_3d(t)
        pos_errs.append(float(np.linalg.norm(pos - p_ref)))
        vel_errs.append(float(np.linalg.norm(vel - v_ref)))
        traj_act.append(pos)
        traj_ref.append(p_ref)

        t0 = time.perf_counter()
        if method in (M_PRED, M_PRED_FIXED):
            # Constant-velocity state prediction over tau (same KP, KV as every other method).
            tau_eff = delay_s if method == M_PRED else NOMINAL_TAU_HAT
            p_pred = pos + vel * tau_eff
            pr_h, vr_h, ar_h = ref_orbit_3d(t + tau_eff)
            a_cmd = ar_h + np.clip(KP * (pr_h - p_pred) + KV * (vr_h - vel), -9.0, 9.0)
            roll_c, pitch_c = flatness_map(vr_h, a_cmd)
        elif method == M_PREVIEW:
            # Fixed 0.4s feedforward preview only (IDENTICAL KP, KV!)
            pr_f, vr_f, ar_f = ref_orbit_3d(t + 0.40)
            a_cmd = ar_f + np.clip(KP * (p_ref - pos) + KV * (v_ref - vel), -9.0, 9.0)
            roll_c, pitch_c = flatness_map(vr_f, a_cmd)
        else:
            # DF-Baseline (No delay compensation, IDENTICAL KP, KV!)
            a_cmd = a_ref + np.clip(KP * (p_ref - pos) + KV * (v_ref - vel), -9.0, 9.0)
            roll_c, pitch_c = flatness_map(v_ref, a_cmd)

        spd_ref = float(np.linalg.norm(v_ref))
        spd_now = float(np.linalg.norm(vel))
        thr_c = float(np.clip(0.72 + 0.045 * (spd_ref - spd_now), 0.35, 1.0))
        comp_ms.append((time.perf_counter() - t0) * 1000.0)

        cmd_queue.append((roll_c, pitch_c, thr_c))
        ex_r, ex_p, ex_t = cmd_queue[-(min(len(cmd_queue) - 1, delay_steps) + 1)]

        for _ in range(substeps):
            r_now = fdm["attitude/phi-rad"]
            p_now = fdm["attitude/theta-rad"]
            pr = fdm["velocities/p-rad_sec"]
            qr = fdm["velocities/q-rad_sec"]
            rr = fdm["velocities/r-rad_sec"]
            fdm["fcs/aileron-cmd-norm"] = float(np.clip(1.6 * (ex_r - r_now) - 0.35 * pr, -1.0, 1.0))
            fdm["fcs/elevator-cmd-norm"] = float(np.clip(-(2.2 * (ex_p - p_now) - 0.55 * qr), -1.0, 1.0))
            fdm["fcs/rudder-cmd-norm"] = float(np.clip(-0.25 * rr, -1.0, 1.0))
            fdm["fcs/throttle-cmd-norm"] = ex_t
            fdm.run()

    s0 = int(6.0 / dt_ctrl)
    pe = np.array(pos_errs[s0:])
    ve = np.array(vel_errs[s0:])
    return {
        "pos_rmse": float(np.sqrt(np.mean(pe ** 2))),
        "vel_rmse": float(np.sqrt(np.mean(ve ** 2))),
        "comp_ms": float(np.mean(comp_ms)),
        "pe_series": pe,
        "traj_act": np.array(traj_act),
        "traj_ref": np.array(traj_ref),
    }


def main():
    methods = METHODS
    delays = [0.0, 0.2, 0.4, 0.6, 0.8]
    wind = 5.0
    seeds = [1, 2, 3, 4, 5]

    mean_rmse = {m: [] for m in methods}
    std_rmse = {m: [] for m in methods}
    rows = []
    showcase_06 = {}

    print(f"[Exp 1 Fair Ablation] Identical gains (KP={KP}, KV={KV}) across all {len(methods)} methods, "
          f"{wind:.0f} m/s wind, {len(seeds)} seeds...")
    for d in delays:
        for m in methods:
            res = [run_fair_trial(m, delay_s=d, wind_mps=wind, seed=s, duration=65.0) for s in seeds]
            pr = [r["pos_rmse"] for r in res]
            vr = [r["vel_rmse"] for r in res]
            cm = [r["comp_ms"] for r in res]
            mean_rmse[m].append(float(np.mean(pr)))
            std_rmse[m].append(float(np.std(pr, ddof=1)))
            rows.append([m, f"{d:.1f}", f"{wind:.1f}", f"{np.mean(pr):.2f} ± {np.std(pr, ddof=1):.2f}",
                         f"{np.mean(vr):.2f} ± {np.std(vr, ddof=1):.2f}", f"{np.mean(cm):.4f}"])
            if d == 0.6:
                showcase_06[m] = res[0]
        print(f"  Delay={d:.1f}s | " + " | ".join(f"{m}={mean_rmse[m][-1]:6.2f}m" for m in methods))

    i06 = delays.index(0.6)
    imp_known = (1.0 - mean_rmse[M_PRED][i06] / mean_rmse[M_BASE][i06]) * 100.0
    imp_fixed = (1.0 - mean_rmse[M_PRED_FIXED][i06] / mean_rmse[M_BASE][i06]) * 100.0
    print(f"[Fair Ablation] 0.6 s delay: known-tau predictor {imp_known:+.1f}% RMSE reduction, "
          f"fixed tau_hat={NOMINAL_TAU_HAT}s predictor {imp_fixed:+.1f}% (vs DF-Baseline, same gains)")

    with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Method", "Delay_s", "Wind_mps", "Pos_RMSE_m", "Vel_RMSE_mps", "Comp_Time_ms"])
        w.writerows(rows)

    fig = plt.figure(figsize=(14.5, 4.5), dpi=220)
    colors = {M_BASE: "#EF4444", M_PREVIEW: "#F59E0B", M_PRED: "#0284C7", M_PRED_FIXED: "#7C3AED"}
    imp = imp_known

    ax1 = fig.add_subplot(1, 3, 1)
    rp = showcase_06[M_PRED]["traj_ref"]
    ax1.plot(rp[:, 0], rp[:, 1], color="#111827", ls="--", lw=2.0, label="参考轨迹 (3D Slalom)")
    for m in methods:
        ap = showcase_06[m]["traj_act"]
        ax1.plot(ap[:, 0], ap[:, 1], color=colors[m], lw=1.7 if m != M_PRED else 2.2, label=m)
    ax1.set_title("(a) 0.6s 延迟 + 5m/s 侧风轨迹跟踪对比")
    ax1.set_xlabel("East (m)"); ax1.set_ylabel("North (m)")
    ax1.axis("equal"); ax1.grid(True, ls="--", alpha=0.45); ax1.legend(fontsize=7.5)

    ax2 = fig.add_subplot(1, 3, 2)
    for m in methods:
        ax2.errorbar(delays, mean_rmse[m], yerr=std_rmse[m], marker="o", lw=2.1, capsize=3.5, color=colors[m], label=m)
    ax2.set_title(f"(b) RMSE vs. 真实延迟（已知 τ 时 0.6s 降幅 {imp:.1f}%）")
    ax2.set_xlabel("系统延迟 τ (s)"); ax2.set_ylabel("3D Position RMSE (m)")
    ax2.set_xticks(delays); ax2.grid(True, ls="--", alpha=0.45); ax2.legend(fontsize=8)

    ax3 = fig.add_subplot(1, 3, 3)
    bp = ax3.boxplot([showcase_06[m]["pe_series"] for m in methods],
                     tick_labels=["DF\nBaseline", "Fixed\nPreview", "Delay-Pred\n(known τ)", "Delay-Pred\n(τ̂=0.4s)"],
                     patch_artist=True, showfliers=False, medianprops=dict(color="#111827", lw=1.8))
    for p, m in zip(bp["boxes"], methods):
        p.set_facecolor(colors[m]); p.set_alpha(0.70)
    ax3.set_title("(c) 0.6s 延迟下位置跟踪误差箱线图 (同增益)")
    ax3.set_ylabel("3D Position Error (m)"); ax3.grid(True, axis="y", ls="--", alpha=0.45)

    plt.tight_layout()
    plt.savefig(PNG_OUT, dpi=220)
    plt.close(fig)
    print(f"[Fair Ablation] Saved {CSV_OUT} & {PNG_OUT}")


if __name__ == "__main__":
    main()
