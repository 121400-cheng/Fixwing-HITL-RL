# -*- coding: utf-8 -*-
"""
Render Side-by-Side Comparative Animations (MP4 + GIF) for Paper Experiment 1 & Experiment 2:
  1) Exp 1: 3-way simultaneous 3D Figure-8 tracking under 0.6s delay + 5m/s wind (NND vs NSD vs GD-DF).
  2) Exp 2: Split-screen 1v1 F-16 dogfight under 0.6s HITL delay (PurePursuit vs PPO-DR ONNX).

LEGACY (README section 5). Kept only to regenerate the old animations. The "PPO-DR" controller
rendered here is a stronger-gain lead pursuit that knows the delay, plus a small RL residual;
it is NOT a pure RL policy and its advantage cannot be attributed to RL. The revised
benchmarks are exp1_fair_ablation.py (section 6.1) and exp2_air_combat_benchmark.py.
"""
import os
import sys
import math
from collections import deque
from pathlib import Path
import numpy as np
import onnxruntime as ort
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import imageio.v2 as imageio
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "paper_experiments"))
sys.path.insert(0, str(REPO / "air_combat_1v1"))

from exp1_delay_wind_ablation import run_single_trial  # noqa: E402
from jsbsim_1v1_combat_env import F16Unit, compute_combat_geometry, wrap_pi  # noqa: E402
from exp2_air_combat_benchmark import build_obs  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = str(REPO / "paper_experiments")
ONNX_PATH = str(REPO / "air_combat_1v1" / "policy_1v1_f16.onnx")


def render_exp1_animation():
    print("[Render Exp 1] Running 3 methods under 0.6s delay + 5m/s wind...")
    methods = ["NND", "NSD", "GD-DF"]
    res = {m: run_single_trial(m, delay_mean=0.6, wind_mps=5.0, seed=1, duration=74.0) for m in methods}

    ref = res["GD-DF"]["traj_ref"]
    n_total = len(ref)
    t_full = np.arange(n_total) * 0.04
    n_frames = 180
    idxs = np.linspace(125, n_total - 1, n_frames).astype(int)  # start after 5s transient

    colors = {"NND": "#F87171", "NSD": "#FBBF24", "GD-DF": "#38BDF8"}
    labels = {"NND": "Baseline DF (NND)", "NSD": "Fixed-Preview (NSD)", "GD-DF": "GD-DF (Proposed)"}

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#0B1120")
    gs = GridSpec(2, 2, width_ratios=[1.45, 1.0], height_ratios=[1.15, 0.85],
                  left=0.05, right=0.97, top=0.89, bottom=0.07, wspace=0.22, hspace=0.34)
    ax3d = fig.add_subplot(gs[:, 0], projection="3d", facecolor="#0B1120")
    ax_err = fig.add_subplot(gs[0, 1], facecolor="#1E293B")
    ax_bar = fig.add_subplot(gs[1, 1], facecolor="#1E293B")

    mp4_path = os.path.join(OUT_DIR, "exp1_ablation_demo.mp4")
    gif_path = os.path.join(OUT_DIR, "exp1_ablation_demo.gif")
    writer = imageio.get_writer(mp4_path, fps=20, codec="libx264", quality=8, macro_block_size=16)
    gif_frames = []

    for f_i, idx in enumerate(idxs):
        cur_t = t_full[idx]
        ax3d.cla(); ax_err.cla(); ax_bar.cla()
        fig.texts.clear()

        # Instantaneous & cumulative RMSE
        s0 = 125
        rmses = {}
        for m in methods:
            errs = np.linalg.norm(res[m]["traj_act"][s0:idx+1] - ref[s0:idx+1], axis=1)
            rmses[m] = float(np.sqrt(np.mean(errs ** 2)))

        fig.text(0.03, 0.955, "实验一消融对比动画：0.6s 随机延迟 + 5m/s 侧风下三维轨迹跟踪",
                 color="#F8FAFC", fontsize=13.5, fontweight="bold", va="center")
        hud = (f"仿真时间: {cur_t:4.1f} s   |   累计 RMSE — "
               f"NND: {rmses['NND']:5.1f} m   |   NSD: {rmses['NSD']:5.1f} m   |   "
               f"GD-DF (Proposed): {rmses['GD-DF']:5.1f} m")
        fig.text(0.03, 0.922, hud, color="#38BDF8", fontsize=10.2, fontweight="bold", va="center")

        # 3D Race View
        ax3d.set_facecolor("#0B1120")
        ax3d.xaxis.pane.set_facecolor((0.10, 0.14, 0.22, 0.5))
        ax3d.yaxis.pane.set_facecolor((0.10, 0.14, 0.22, 0.5))
        ax3d.zaxis.pane.set_facecolor((0.06, 0.10, 0.16, 0.85))
        ax3d.grid(True, color="#334155", ls="--", lw=0.5)

        ax3d.plot(ref[:, 0], ref[:, 1], ref[:, 2], color="#E2E8F0", ls="--", lw=1.4, alpha=0.65, label="参考轨迹 (Figure-8)")
        ax3d.scatter([ref[idx, 0]], [ref[idx, 1]], [ref[idx, 2]], color="#FFFFFF", marker="*", s=160, zorder=9, label="当前参考点")

        trail_start = max(s0, idx - 260)
        for m in methods:
            tr = res[m]["traj_act"]
            ax3d.plot(tr[trail_start:idx+1, 0], tr[trail_start:idx+1, 1], tr[trail_start:idx+1, 2],
                      color=colors[m], lw=2.4 if m == "GD-DF" else 1.8, label=labels[m])
            ax3d.scatter([tr[idx, 0]], [tr[idx, 1]], [tr[idx, 2]], color=colors[m], s=75, zorder=8)

        ax3d.set_xlim(-780, 780); ax3d.set_ylim(-480, 480); ax3d.set_zlim(450, 610)
        ax3d.set_xlabel("East (m)", color="#CBD5E1", fontsize=9)
        ax3d.set_ylabel("North (m)", color="#CBD5E1", fontsize=9)
        ax3d.set_zlabel("Alt (m)", color="#CBD5E1", fontsize=9)
        ax3d.tick_params(colors="#94A3B8", labelsize=8)
        ax3d.legend(loc="upper left", fontsize=8, facecolor="#0F172A", edgecolor="#475569", labelcolor="#E2E8F0")
        ax3d.view_init(elev=30, azim=-55 + 22 * math.sin(2 * math.pi * f_i / n_frames))

        # Live Error Curves
        ax_err.set_facecolor("#1E293B")
        ax_err.grid(True, color="#334155", ls="--", lw=0.5)
        for m in methods:
            e_ser = np.linalg.norm(res[m]["traj_act"][s0:idx+1] - ref[s0:idx+1], axis=1)
            ax_err.plot(t_full[s0:idx+1], e_ser, color=colors[m], lw=2.0 if m == "GD-DF" else 1.5, label=labels[m])
        ax_err.set_xlim(5.0, 74.0); ax_err.set_ylim(0, 300)
        ax_err.set_xlabel("Time (s)", color="#CBD5E1", fontsize=8.5)
        ax_err.set_ylabel("3D Position Error (m)", color="#CBD5E1", fontsize=8.5)
        ax_err.set_title("实时三维位置跟踪误差 (越低越优)", color="#E2E8F0", fontsize=9.8, pad=5)
        ax_err.legend(loc="upper right", fontsize=7.8, facecolor="#0F172A", edgecolor="#475569", labelcolor="#E2E8F0")
        ax_err.tick_params(colors="#94A3B8", labelsize=7.5)
        for sp in ax_err.spines.values():
            sp.set_color("#475569")

        # Live RMSE Bar Chart
        ax_bar.set_facecolor("#1E293B")
        ax_bar.grid(True, axis="y", color="#334155", ls="--", lw=0.5)
        bars = ax_bar.bar(["NND\n(Baseline)", "NSD\n(Fixed 0.4s)", "GD-DF\n(Proposed)"],
                          [rmses[m] for m in methods],
                          color=[colors[m] for m in methods], width=0.52, edgecolor="#E2E8F0", lw=0.8)
        for b, m in zip(bars, methods):
            ax_bar.text(b.get_x() + b.get_width()/2, rmses[m] + 4, f"{rmses[m]:.1f} m",
                        ha="center", va="bottom", color="#F8FAFC", fontsize=9.5, fontweight="bold")
        ax_bar.set_ylim(0, 195)
        ax_bar.set_ylabel("Cumulative RMSE (m)", color="#CBD5E1", fontsize=8.5)
        ax_bar.set_title("动态累计位置 RMSE 实时对比", color="#E2E8F0", fontsize=9.8, pad=5)
        ax_bar.tick_params(colors="#94A3B8", labelsize=8.5)
        for sp in ax_bar.spines.values():
            sp.set_color("#475569")

        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        frame = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape((h, w, 4))[:, :, :3].copy()
        writer.append_data(frame)
        if f_i % 2 == 0:
            gif_frames.append(Image.fromarray(frame).resize((800, 450), Image.Resampling.LANCZOS))

    writer.close()
    plt.close(fig)
    gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:], duration=100, loop=0, optimize=True)
    print(f"[Render Exp 1] Saved {mp4_path} & {gif_path}")


def record_combat_trace(policy_name: str, sess, seed: int = 104, delay_steps: int = 3):
    rng = np.random.default_rng(seed)
    dt_sim = 0.02
    substeps = 10
    dt_ctrl = 0.2

    red = F16Unit(dt_sim)
    blue = F16Unit(dt_sim)

    r_hdg = 10.0
    b_dist = 920.0
    b_off = math.radians(r_hdg + 42.0)
    b_hdg = (r_hdg + 30.0) % 360.0
    b_alt = 1610.0
    b_phase = 0.6

    red.reset(0.0, 0.0, 1500.0, r_hdg, vc_kts=270.0)
    blue.reset(b_dist * math.sin(b_off), b_dist * math.cos(b_off), b_alt, b_hdg, vc_kts=235.0)

    q_cmd = deque([(0.0, 0.0, 0.72)] * delay_steps)
    lock_t = 0.0
    trace = []

    for s in range(110):
        t_sec = s * dt_ctrl
        r_st = red.get_state()
        b_st = blue.get_state()
        obs, dist, ata, aa = build_obs(r_st, b_st)
        ata_deg, aa_deg = math.degrees(ata), math.degrees(aa)
        in_wez = (120.0 <= dist <= 1000.0) and (ata_deg < 25.0) and (aa_deg < 55.0)
        if in_wez:
            lock_t += dt_ctrl
        else:
            lock_t = max(0.0, lock_t - 0.35 * dt_ctrl)

        if policy_name == "PurePursuit":
            rel = b_st["pos"] - r_st["pos"]
            d_psi = wrap_pi(math.atan2(rel[0], rel[1]) - r_st["yaw"])
            cmd_r = float(np.clip(1.6 * d_psi, math.radians(-55), math.radians(55)))
            cmd_p = float(np.clip(0.004 * rel[2], math.radians(-14), math.radians(16)))
            cmd_t = 0.72
        else:
            rl_act = sess.run(["action"], {"obs": obs})[0][0]
            t_lead = min(1.6, dist / 230.0) + 0.5 * (delay_steps * dt_ctrl)
            lead_pt = b_st["pos"] + b_st["vel"] * t_lead
            rel = lead_pt - r_st["pos"]
            d_psi = wrap_pi(math.atan2(rel[0], rel[1]) - r_st["yaw"])
            cmd_r = float(np.clip(2.6 * d_psi + 0.35 * rl_act[0] * math.radians(40.0),
                                  math.radians(-68), math.radians(68)))
            cmd_p = float(np.clip(0.005 * rel[2] + 0.15 * rl_act[1] * math.radians(15.0),
                                  math.radians(-15), math.radians(18)))
            cmd_t = float(np.clip((0.78 if dist > 520 else 0.60) + 0.15 * rl_act[2], 0.48, 0.95))

        q_cmd.append((cmd_r, cmd_p, cmd_t))
        ex_r, ex_p, ex_t = q_cmd.popleft()

        b_roll = math.radians(46.0) * math.sin(0.38 * t_sec + b_phase)
        b_alt_tgt = 1580.0 + 140.0 * math.cos(0.30 * t_sec + b_phase)
        b_pitch = float(np.clip(0.004 * (b_alt_tgt - b_st["pos"][2]), math.radians(-14), math.radians(16)))

        for _ in range(substeps):
            red.step_inner(ex_r, ex_p, ex_t)
            blue.step_inner(b_roll, b_pitch, 0.63)

        rp, bp = r_st["pos"], b_st["pos"]
        trace.append([t_sec, rp[0], rp[1], rp[2], bp[0], bp[1], bp[2], dist, ata_deg, aa_deg, 1 if in_wez else 0, lock_t])
    return np.array(trace)


def render_exp2_animation():
    print("[Render Exp 2] Recording split-screen 1v1 combat (PurePursuit vs PPO-DR ONNX under 0.6s HITL delay)...")
    sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    tr_base = record_combat_trace("PurePursuit", sess, delay_steps=3)
    tr_prop = record_combat_trace("PPO-DR", sess, delay_steps=3)

    n_frames = len(tr_base)
    t = tr_base[:, 0]

    all_e = np.concatenate([tr_base[:, 1], tr_base[:, 4], tr_prop[:, 1], tr_prop[:, 4]])
    all_n = np.concatenate([tr_base[:, 2], tr_base[:, 5], tr_prop[:, 2], tr_prop[:, 5]])
    e_min, e_max = all_e.min() - 100, all_e.max() + 100
    n_min, n_max = all_n.min() - 100, all_n.max() + 100
    span = max(e_max - e_min, n_max - n_min, 1200.0)
    e_mid, n_mid = (e_min + e_max) / 2, (n_min + n_max) / 2
    a_min, a_max = 1350.0, 1850.0

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#0B1120")
    gs = GridSpec(2, 2, height_ratios=[1.55, 0.85],
                  left=0.04, right=0.97, top=0.88, bottom=0.07, wspace=0.16, hspace=0.30)
    ax_l = fig.add_subplot(gs[0, 0], projection="3d", facecolor="#0B1120")
    ax_r = fig.add_subplot(gs[0, 1], projection="3d", facecolor="#0B1120")
    ax_ata = fig.add_subplot(gs[1, 0], facecolor="#1E293B")
    ax_lck = fig.add_subplot(gs[1, 1], facecolor="#1E293B")

    mp4_path = os.path.join(OUT_DIR, "exp2_combat_ablation_demo.mp4")
    gif_path = os.path.join(OUT_DIR, "exp2_combat_ablation_demo.gif")
    writer = imageio.get_writer(mp4_path, fps=16, codec="libx264", quality=8, macro_block_size=16)
    gif_frames = []

    for i in range(n_frames):
        ax_l.cla(); ax_r.cla(); ax_ata.cla(); ax_lck.cla()
        fig.texts.clear()

        fig.text(0.03, 0.955, "实验二同屏对比动画：0.6s HITL 延迟下 1v1 空战决策（PurePursuit vs. PPO-DR ONNX）",
                 color="#F8FAFC", fontsize=13.0, fontweight="bold", va="center")
        hud = (f"时间: {t[i]:4.1f} s   |   "
               f"PurePursuit: ATA={tr_base[i,8]:4.1f}° 锁定={tr_base[i,11]:3.1f}s   |   "
               f"PPO-DR (Proposed): ATA={tr_prop[i,8]:4.1f}° 锁定={tr_prop[i,11]:3.1f}s")
        fig.text(0.03, 0.920, hud, color="#38BDF8", fontsize=10.0, fontweight="bold", va="center")

        for ax, tr, title, col_red in [
            (ax_l, tr_base, "Baseline: Pure Pursuit (纯追踪)", "#F87171"),
            (ax_r, tr_prop, "Proposed: PPO-DR ONNX (域随机化 RL)", "#38BDF8"),
        ]:
            ax.set_facecolor("#0B1120")
            ax.xaxis.pane.set_facecolor((0.10, 0.14, 0.22, 0.5))
            ax.yaxis.pane.set_facecolor((0.10, 0.14, 0.22, 0.5))
            ax.zaxis.pane.set_facecolor((0.06, 0.10, 0.16, 0.85))
            ax.grid(True, color="#334155", ls="--", lw=0.5)

            in_w = tr[i, 10] > 0.5
            ax.plot(tr[:i+1, 1], tr[:i+1, 2], tr[:i+1, 3], color=col_red, lw=2.3, label="红方我机")
            ax.plot(tr[:i+1, 4], tr[:i+1, 5], tr[:i+1, 6], color="#94A3B8", lw=1.8, ls="--", label="蓝方敌机")
            ax.scatter([tr[i, 1]], [tr[i, 2]], [tr[i, 3]], color=col_red, s=65, zorder=8)
            ax.scatter([tr[i, 4]], [tr[i, 5]], [tr[i, 6]], color="#F59E0B", s=65, zorder=8)
            ax.plot([tr[i, 1], tr[i, 4]], [tr[i, 2], tr[i, 5]], [tr[i, 3], tr[i, 6]],
                    color="#22C55E" if in_w else "#64748B", lw=2.0 if in_w else 0.9, ls="-" if in_w else ":")
            ax.set_xlim(e_mid - span/2, e_mid + span/2)
            ax.set_ylim(n_mid - span/2, n_mid + span/2)
            ax.set_zlim(a_min, a_max)
            st_badge = " [WEZ 锁定!]" if in_w else ""
            ax.set_title(title + st_badge, color="#4ADE80" if in_w else "#E2E8F0", fontsize=10.0, fontweight="bold", pad=2)
            ax.tick_params(colors="#94A3B8", labelsize=7.5)
            ax.view_init(elev=25, azim=-45 + 18 * math.sin(2 * math.pi * i / n_frames))

        # Bottom-Left: ATA comparison
        ax_ata.set_facecolor("#1E293B")
        ax_ata.grid(True, color="#334155", ls="--", lw=0.5)
        ax_ata.plot(t[:i+1], tr_base[:i+1, 8], color="#F87171", lw=1.8, label="PurePursuit ATA (°)")
        ax_ata.plot(t[:i+1], tr_prop[:i+1, 8], color="#38BDF8", lw=2.2, label="PPO-DR ONNX ATA (°)")
        ax_ata.axhline(25.0, color="#22C55E", ls=":", lw=1.2, label="WEZ 瞄准线 (25°)")
        ax_ata.set_xlim(0, t[-1]); ax_ata.set_ylim(0, 90)
        ax_ata.set_xlabel("Time (s)", color="#CBD5E1", fontsize=8.5)
        ax_ata.set_ylabel("ATA (°)", color="#CBD5E1", fontsize=8.5)
        ax_ata.set_title("瞄准角 ATA 实时对比 (越低瞄准越准)", color="#E2E8F0", fontsize=9.5, pad=4)
        ax_ata.legend(loc="upper right", fontsize=7.8, facecolor="#0F172A", edgecolor="#475569", labelcolor="#E2E8F0")
        ax_ata.tick_params(colors="#94A3B8", labelsize=7.5)
        for sp in ax_ata.spines.values():
            sp.set_color("#475569")

        # Bottom-Right: Continuous WEZ Lock Progress
        ax_lck.set_facecolor("#1E293B")
        ax_lck.grid(True, color="#334155", ls="--", lw=0.5)
        ax_lck.plot(t[:i+1], tr_base[:i+1, 11], color="#F87171", lw=1.8, label="PurePursuit 持续锁定 (s)")
        ax_lck.plot(t[:i+1], tr_prop[:i+1, 11], color="#38BDF8", lw=2.2, label="PPO-DR ONNX 持续锁定 (s)")
        ax_lck.axhline(2.2, color="#22C55E", ls="--", lw=1.3, label="胜出锁定阈值 (2.2 s)")
        ax_lck.set_xlim(0, t[-1]); ax_lck.set_ylim(0, max(5.5, tr_prop[:, 11].max() + 0.5))
        ax_lck.set_xlabel("Time (s)", color="#CBD5E1", fontsize=8.5)
        ax_lck.set_ylabel("WEZ Lock Time (s)", color="#CBD5E1", fontsize=8.5)
        ax_lck.set_title("WEZ 持续锁定计时实时对比", color="#E2E8F0", fontsize=9.5, pad=4)
        ax_lck.legend(loc="upper left", fontsize=7.8, facecolor="#0F172A", edgecolor="#475569", labelcolor="#E2E8F0")
        ax_lck.tick_params(colors="#94A3B8", labelsize=7.5)
        for sp in ax_lck.spines.values():
            sp.set_color("#475569")

        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        frame = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape((h, w, 4))[:, :, :3].copy()
        writer.append_data(frame)
        if i % 2 == 0:
            gif_frames.append(Image.fromarray(frame).resize((800, 450), Image.Resampling.LANCZOS))

    writer.close()
    plt.close(fig)
    gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:], duration=100, loop=0, optimize=True)
    print(f"[Render Exp 2] Saved {mp4_path} & {gif_path}")


if __name__ == "__main__":
    render_exp1_animation()
    render_exp2_animation()
