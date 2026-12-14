# -*- coding: utf-8 -*-
"""
Render 3 Complete, HD (1280x720) MP4 + GIF Demonstration Videos for Section 7 / Section 9:
  7.1) paper_experiments/opt1_residual_rl_demo.{mp4,gif}
       Full-episode split-screen 1v1 F-16 combat under 0.4s HITL delay vs Reactive Blue:
       LeadPursuit Baseline vs Lead+Residual RL (ONNX of the first training seed).
  7.2) traj_planning_3d/px4_astar_bspline_demo.{mp4,gif}
       Replay of the live PX4 SITL (gz_rc_cessna) flight log through the 9-tower corridor
       under ROS 2 A* + cubic B-spline + delay-predictive guidance.
  7.3) paper_experiments/exp4_adaptive_delay_mpc_demo.{mp4,gif}
       Full 0 -> 75.0s flight under unknown time-varying delay (0.16s -> 0.72s -> 0.28s):
       DF-Baseline vs Fixed-Delay Pred (0.24s) vs Adaptive Delay-Pred (Proposed).
"""
import os
import sys
import csv
import math
from pathlib import Path
import numpy as np
import onnxruntime as ort
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle
import imageio.v2 as imageio
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
for _d in ("paper_experiments", "traj_planning_3d", "air_combat_1v1"):
    sys.path.insert(0, str(REPO / _d))

from jsbsim_1v1_v2_env import JSBSim1v1CombatV2Env  # noqa: E402
from jsbsim_1v1_combat_env import LOCK_WIN_S  # noqa: E402
from train_residual_rl_3seeds import lead_pursuit_base_action, ResidualCombatEnv, ONNX_RES  # noqa: E402
RES_TAG = ""  # e.g. "_v3": output opt1_residual_rl_v3_demo.* (set ONNX_RES to the matching model)
from exp4_adaptive_delay_mpc import run_trial, M_BASE, M_FIXED, M_ADAPT  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

EXP_DIR = str(REPO / "paper_experiments")
TRAJ_DIR = str(REPO / "traj_planning_3d")
BG = "#0B1120"
PANEL_BG = "#111827"
GRID_COL = "#334155"
TEXT_COL = "#E2E8F0"


def fig_to_rgb(fig):
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    return buf[:, :, :3].copy()


def save_mp4_and_gif(frames, mp4_path, gif_path, fps=16, gif_fps=12, gif_width=900):
    os.makedirs(os.path.dirname(mp4_path), exist_ok=True)
    with imageio.get_writer(mp4_path, fps=fps, codec="libx264", quality=8, macro_block_size=16) as w:
        for fr in frames:
            w.append_data(fr)

    # Subsample slightly for compact GitHub-friendly GIF while keeping full timeline
    stride = max(1, int(round(fps / gif_fps)))
    gif_frames = []
    for fr in frames[::stride]:
        im = Image.fromarray(fr)
        h_new = int(round(im.height * (gif_width / im.width)))
        im = im.resize((gif_width, h_new), Image.Resampling.LANCZOS)
        gif_frames.append(im)
    if gif_frames:
        gif_frames[0].save(
            gif_path,
            save_all=True,
            append_images=gif_frames[1:],
            duration=int(round(1000 / gif_fps)),
            loop=0,
            optimize=True,
        )
    print(f"  -> Saved {os.path.basename(mp4_path)} ({len(frames)} frames) & {os.path.basename(gif_path)}")


def style_ax_dark(ax, is_3d=False):
    ax.set_facecolor(PANEL_BG)
    if is_3d:
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor(GRID_COL)
        ax.yaxis.pane.set_edgecolor(GRID_COL)
        ax.zaxis.pane.set_edgecolor(GRID_COL)
        ax.tick_params(colors=TEXT_COL, labelsize=8)
        ax.xaxis.label.set_color(TEXT_COL)
        ax.yaxis.label.set_color(TEXT_COL)
        ax.zaxis.label.set_color(TEXT_COL)
    else:
        ax.tick_params(colors=TEXT_COL, labelsize=8.5)
        ax.xaxis.label.set_color(TEXT_COL)
        ax.yaxis.label.set_color(TEXT_COL)
        for sp in ax.spines.values():
            sp.set_color(GRID_COL)
        ax.grid(True, color=GRID_COL, ls="--", alpha=0.45)


def draw_cylinder(ax, cx, cy, r, h, color="#EF4444", alpha=0.32):
    z = np.linspace(0, h, 3)
    theta = np.linspace(0, 2 * np.pi, 20)
    tg, zg = np.meshgrid(theta, z)
    ax.plot_surface(cx + r * np.cos(tg), cy + r * np.sin(tg), zg, color=color, alpha=alpha, lw=0, shade=True)


# ==============================================================================
# 7.1 Video 1: Complete 1v1 Split-Screen (LeadPursuit vs Lead+Residual RL)
# ==============================================================================
def rollout_combat(mode: str, seed: int, sess=None):
    if mode == "residual":
        env = ResidualCombatEnv(max_steps=180, delay_steps_range=(2, 2))
    else:
        env = JSBSim1v1CombatV2Env(max_steps=180, delay_steps_range=(2, 2))
    obs, _ = env.reset(seed=seed)
    r_pos, b_pos, atas, dists, locks, ts = [], [], [], [], [], []
    win, lose = False, False
    t = 0.0
    for _ in range(180):
        r_st = env.red.get_state()
        b_st = env.blue.get_state()
        r_pos.append(r_st["pos"].copy())
        b_pos.append(b_st["pos"].copy())
        if mode == "residual":
            act = sess.run(["action"], {"obs": obs.reshape(1, -1).astype(np.float32)})[0][0]
            obs, _, term, trunc, info = env.step(act)
        else:
            act = lead_pursuit_base_action(env)
            obs, _, term, trunc, info = env.step(act)
        t += 0.2
        ts.append(t)
        atas.append(float(info.get("ata_deg", 0.0)))
        dists.append(float(np.linalg.norm(b_st["pos"] - r_st["pos"])))
        locks.append(float(info.get("red_lock", 0.0)))
        if info.get("outcome") == "win":
            win = True
        if info.get("outcome") == "loss":
            lose = True
        if term or trunc:
            break
    return {
        "r_pos": np.array(r_pos),
        "b_pos": np.array(b_pos),
        "t": np.array(ts),
        "ata": np.array(atas),
        "dist": np.array(dists),
        "lock": np.array(locks),
        "win": win,
        "lose": lose,
    }


def render_7_1_residual_rl():
    print("[7.1] Searching clean full-engagement seed where Lead+ResidualRL beats LeadPursuit under 0.4s delay...")
    sess = ort.InferenceSession(ONNX_RES, providers=["CPUExecutionProvider"])
    chosen = None
    for s in range(100, 160):
        res_rl = rollout_combat("residual", s, sess)
        res_lp = rollout_combat("lead", s, None)
        # Prefer a seed where Residual RL wins cleanly (10-30s) and LeadPursuit fails or takes much longer
        if res_rl["win"] and len(res_rl["t"]) >= 35 and (not res_lp["win"] or len(res_lp["t"]) > len(res_rl["t"]) + 20):
            chosen = (s, res_lp, res_rl)
            print(f"  Selected seed={s}: LeadPursuit win={res_lp['win']} ({res_lp['t'][-1]:.1f}s) | "
                  f"Lead+ResidualRL win={res_rl['win']} ({res_rl['t'][-1]:.1f}s)")
            break
    if chosen is None:
        s = 101
        chosen = (s, rollout_combat("lead", s, None), rollout_combat("residual", s, sess))
    seed, lp, rl = chosen

    n_max = max(len(lp["t"]), len(rl["t"]))
    n_frames = 180
    step_idxs = np.linspace(0, n_max - 1, n_frames).astype(int)
    # Add 24 hold frames at the end so viewers can clearly read the final outcome
    step_idxs = np.concatenate([step_idxs, np.full(24, n_max - 1, dtype=int)])

    all_pts = np.vstack([lp["r_pos"], lp["b_pos"], rl["r_pos"], rl["b_pos"]])
    xmin, xmax = all_pts[:, 0].min() - 120, all_pts[:, 0].max() + 120
    ymin, ymax = all_pts[:, 1].min() - 120, all_pts[:, 1].max() + 120
    zmin, zmax = max(0, all_pts[:, 2].min() - 150), all_pts[:, 2].max() + 150

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG)
    gs = GridSpec(2, 2, height_ratios=[1.55, 0.85], hspace=0.28, wspace=0.14,
                  left=0.05, right=0.97, top=0.89, bottom=0.08)
    ax_l = fig.add_subplot(gs[0, 0], projection="3d")
    ax_r = fig.add_subplot(gs[0, 1], projection="3d")
    ax_b1 = fig.add_subplot(gs[1, 0])
    ax_b2 = fig.add_subplot(gs[1, 1])

    frames = []
    for f_i, k in enumerate(step_idxs):
        kl = min(k, len(lp["t"]) - 1)
        kr = min(k, len(rl["t"]) - 1)
        azim = -55 + 0.18 * f_i

        for ax, data, idx, title, col_red in [
            (ax_l, lp, kl, "基线: Pure LeadPursuit (0.4 s 延迟)", "#F59E0B"),
            (ax_r, rl, kr, f"本文提出: Lead + 4帧残差 RL{RES_TAG.replace('_', ' ')} (ONNX, 0.4 s 延迟)", "#38BDF8"),
        ]:
            ax.cla()
            style_ax_dark(ax, is_3d=True)
            rp, bp = data["r_pos"][: idx + 1], data["b_pos"][: idx + 1]
            ax.plot(rp[:, 0], rp[:, 1], rp[:, 2], color=col_red, lw=2.3, label="Red (F-16)")
            ax.plot(bp[:, 0], bp[:, 1], bp[:, 2], color="#F87171", lw=2.0, ls="--", label="Reactive Blue")
            ax.scatter([rp[-1, 0]], [rp[-1, 1]], [rp[-1, 2]], color=col_red, s=65, edgecolors="white")
            ax.scatter([bp[-1, 0]], [bp[-1, 1]], [bp[-1, 2]], color="#EF4444", s=65, marker="^", edgecolors="white")
            # Line of sight when inside WEZ
            if data["ata"][idx] < 25.0 and data["dist"][idx] < 1000.0:
                ax.plot([rp[-1, 0], bp[-1, 0]], [rp[-1, 1], bp[-1, 1]], [rp[-1, 2], bp[-1, 2]],
                        color="#22C55E", lw=2.2, alpha=0.85)
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)
            ax.set_zlim(zmin, zmax)
            ax.set_xlabel("East (m)", fontsize=8)
            ax.set_ylabel("North (m)", fontsize=8)
            ax.set_zlabel("Alt (m)", fontsize=8)
            ax.view_init(elev=24, azim=azim)
            status = "WIN (WEZ LOCK!)" if (data["win"] and idx == len(data["t"]) - 1) else (
                "TIMEOUT / NO LOCK" if (not data["win"] and idx == len(data["t"]) - 1) else f"t={data['t'][idx]:.1f}s"
            )
            st_col = "#22C55E" if "WIN" in status else ("#F87171" if "TIMEOUT" in status else TEXT_COL)
            ax.set_title(
                f"{title}\nATA={data['ata'][idx]:.1f}° | Dist={data['dist'][idx]:.0f}m | Lock={data['lock'][idx]:.2f}s | {status}",
                color=st_col, fontsize=10, fontweight="bold", pad=6,
            )
            ax.legend(loc="upper left", fontsize=7.5, facecolor=PANEL_BG, edgecolor=GRID_COL, labelcolor=TEXT_COL)

        # Bottom-Left: ATA comparison
        ax_b1.cla()
        style_ax_dark(ax_b1)
        ax_b1.plot(lp["t"][: kl + 1], lp["ata"][: kl + 1], color="#F59E0B", lw=2.0, label="LeadPursuit ATA")
        ax_b1.plot(rl["t"][: kr + 1], rl["ata"][: kr + 1], color="#38BDF8", lw=2.3, label="Lead + Residual RL ATA")
        ax_b1.axhline(25.0, color="#22C55E", ls=":", lw=1.3, label="WEZ 锁定阈值 (25°)")
        ax_b1.set_xlim(0, max(lp["t"][-1], rl["t"][-1]) + 1.0)
        ax_b1.set_ylim(0, 75)
        ax_b1.set_xlabel("Time (s)", fontsize=8.5)
        ax_b1.set_ylabel("ATA (°)", fontsize=8.5)
        ax_b1.set_title("实时瞄准角 ATA 对比（越低越优）", color=TEXT_COL, fontsize=9.5, fontweight="bold")
        ax_b1.legend(loc="upper right", fontsize=8, facecolor=PANEL_BG, edgecolor=GRID_COL, labelcolor=TEXT_COL)

        # Bottom-Right: WEZ Lock Progress
        ax_b2.cla()
        style_ax_dark(ax_b2)
        ax_b2.plot(lp["t"][: kl + 1], lp["lock"][: kl + 1], color="#F59E0B", lw=2.0, label="LeadPursuit 持续锁定")
        ax_b2.plot(rl["t"][: kr + 1], rl["lock"][: kr + 1], color="#38BDF8", lw=2.3, label="Lead + Residual RL 持续锁定")
        ax_b2.axhline(LOCK_WIN_S, color="#22C55E", ls="--", lw=1.4, label=f"击落胜出线 ({LOCK_WIN_S:.1f} s)")
        ax_b2.set_xlim(0, max(lp["t"][-1], rl["t"][-1]) + 1.0)
        ax_b2.set_ylim(0, 2.35)
        ax_b2.set_xlabel("Time (s)", fontsize=8.5)
        ax_b2.set_ylabel("WEZ Lock Time (s)", fontsize=8.5)
        ax_b2.set_title("武器包线 (WEZ) 持续锁定进度对比", color=TEXT_COL, fontsize=9.5, fontweight="bold")
        ax_b2.legend(loc="upper left", fontsize=8, facecolor=PANEL_BG, edgecolor=GRID_COL, labelcolor=TEXT_COL)

        fig.suptitle(
            f"优化 1 示例局（挑选的单局，非统计结果）: 0.4 s HITL 延迟 + 反应式蓝机 1v1 空战 (Seed {seed})",
            color="white", fontsize=12.5, fontweight="bold", y=0.96,
        )
        frames.append(fig_to_rgb(fig))

    plt.close(fig)
    save_mp4_and_gif(
        frames,
        os.path.join(EXP_DIR, f"opt1_residual_rl{RES_TAG}_demo.mp4"),
        os.path.join(EXP_DIR, f"opt1_residual_rl{RES_TAG}_demo.gif"),
        fps=16, gif_fps=11,
    )


# ==============================================================================
# 7.2 Video 2: Live PX4 SITL A* + Cubic B-Spline + delay-predictive guidance (log replay)
# ==============================================================================
def render_7_2_px4_astar_bspline():
    print("[7.2] Rendering live PX4 SITL (gz_rc_cessna) A* + cubic B-spline flight log...")
    with open(os.path.join(TRAJ_DIR, "px4_astar_scene.csv"), "r") as f:
        scene_rows = list(csv.DictReader(f))
    with open(os.path.join(TRAJ_DIR, "px4_astar_spline.csv"), "r") as f:
        sp_rows = list(csv.DictReader(f))
    with open(os.path.join(TRAJ_DIR, "px4_astar_flight_log.csv"), "r") as f:
        log_rows = list(csv.DictReader(f))

    cyls = [(float(r["east"]), float(r["north"]), float(r["radius"]), float(r["alt"]))
            for r in scene_rows if r["type"] == "obs"]
    goal = next((float(r["east"]), float(r["north"]), float(r["alt"]))
                for r in scene_rows if r["type"] == "goal")

    sp_e = np.array([float(r["east"]) for r in sp_rows])
    sp_n = np.array([float(r["north"]) for r in sp_rows])
    sp_z = np.array([float(r["alt"]) for r in sp_rows])
    sp_en = np.stack([sp_e, sp_n], axis=1)

    t = np.array([float(r["t"]) for r in log_rows])
    e = np.array([float(r["east"]) for r in log_rows])
    n = np.array([float(r["north"]) for r in log_rows])
    z = np.array([float(r["alt"]) for r in log_rows])
    roll = np.array([float(r["roll_deg"]) for r in log_rows])
    clear = np.array([float(r["min_clear"]) for r in log_rows])
    dist_g = np.array([float(r["dist_goal"]) for r in log_rows])
    ct_err = np.array([float(np.min(np.linalg.norm(sp_en - np.array([ei, ni]), axis=1))) for ei, ni in zip(e, n)])
    rmse_xy = float(np.sqrt(np.mean(ct_err ** 2)))
    min_clear_all = float(np.min(clear))

    n_frames = 210
    idxs = np.linspace(0, len(t) - 1, n_frames).astype(int)
    idxs = np.concatenate([idxs, np.full(24, len(t) - 1, dtype=int)])

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG)
    gs = GridSpec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.15, 0.85],
                  hspace=0.30, wspace=0.16, left=0.04, right=0.97, top=0.89, bottom=0.08)
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax2d = fig.add_subplot(gs[0, 1])
    ax_m = fig.add_subplot(gs[1, 1])

    frames = []
    for f_i, k in enumerate(idxs):
        # Left: 3D view
        ax3d.cla()
        style_ax_dark(ax3d, is_3d=True)
        for ce, cn, cr, ch in cyls:
            draw_cylinder(ax3d, ce, cn, cr, ch, color="#EF4444", alpha=0.30)
        ax3d.plot(sp_e, sp_n, sp_z, "--", color="#22C55E", lw=2.0, label="A* + 三次 B 样条")
        ax3d.plot(e[: k + 1], n[: k + 1], z[: k + 1], color="#38BDF8", lw=2.8, label="PX4 实机轨迹 (gz_rc_cessna)")
        ax3d.scatter([e[k]], [n[k]], [z[k]], color="#38BDF8", s=85, edgecolors="white", zorder=10)
        ax3d.scatter([e[0]], [n[0]], [z[0]], color="#F8FAFC", s=45, label="Start")
        ax3d.scatter([goal[0]], [goal[1]], [goal[2]], color="#FACC15", s=160, marker="*", edgecolors="black", label="Goal")
        ax3d.set_xlim(-65, 200)
        ax3d.set_ylim(-20, 460)
        ax3d.set_zlim(0, 140)
        ax3d.set_xlabel("East (m)", fontsize=8.5)
        ax3d.set_ylabel("North (m)", fontsize=8.5)
        ax3d.set_zlabel("Alt (m)", fontsize=8.5)
        ax3d.view_init(elev=27, azim=-58 + 0.16 * f_i)
        done_tag = " | GOAL REACHED -> HOLD!" if k == len(t) - 1 else ""
        ax3d.set_title(
            f"3D 实时飞行视角 | t={t[k]:4.1f}s | 距目标={dist_g[k]:5.1f}m | 滚转={roll[k]:+5.1f}°{done_tag}",
            color="#22C55E" if done_tag else TEXT_COL, fontsize=10, fontweight="bold",
        )
        ax3d.legend(loc="upper left", fontsize=8, facecolor=PANEL_BG, edgecolor=GRID_COL, labelcolor=TEXT_COL)

        # Top-Right: Top-down map
        ax2d.cla()
        style_ax_dark(ax2d)
        for ce, cn, cr, ch in cyls:
            ax2d.add_patch(Circle((ce, cn), cr, color="#EF4444", alpha=0.50, ec="#FCA5A5", lw=1.0))
            ax2d.add_patch(Circle((ce, cn), cr + 14.0, fill=False, ls=":", ec="#F87171", alpha=0.45, lw=0.9))
        ax2d.plot(sp_e, sp_n, "--", color="#22C55E", lw=1.8, label="B-Spline")
        ax2d.plot(e[: k + 1], n[: k + 1], color="#38BDF8", lw=2.4, label="PX4 实飞")
        ax2d.scatter([e[k]], [n[k]], color="white", s=45, zorder=6)
        ax2d.scatter([goal[0]], [goal[1]], color="#FACC15", s=120, marker="*", zorder=7)
        ax2d.set_xlim(-70, 210)
        ax2d.set_ylim(-15, 455)
        ax2d.set_xlabel("East (m)", fontsize=8)
        ax2d.set_ylabel("North (m)", fontsize=8)
        ax2d.set_title("俯视图（虚线为 +14 m 安全膨胀包络）", color=TEXT_COL, fontsize=9.5, fontweight="bold")
        ax2d.legend(loc="lower right", fontsize=7.5, facecolor=PANEL_BG, edgecolor=GRID_COL, labelcolor=TEXT_COL)

        # Bottom-Right: Clearance & Cross-track error
        ax_m.cla()
        style_ax_dark(ax_m)
        ax_m.plot(t[: k + 1], clear[: k + 1], color="#22C55E", lw=2.1, label=f"障碍净空 (Min={min_clear_all:.2f} m)")
        ax_m.axhline(0.0, color="#EF4444", ls="--", lw=1.2, label="碰撞红线 (0 m)")
        ax_m.plot(t[: k + 1], ct_err[: k + 1], color="#F59E0B", lw=1.8, label=f"B 样条跟踪误差 (RMSE={rmse_xy:.2f} m)")
        ax_m.set_xlim(0, t[-1] + 1.0)
        ax_m.set_ylim(-4, 95)
        ax_m.set_xlabel("Flight Time (s)", fontsize=8)
        ax_m.set_ylabel("Distance (m)", fontsize=8)
        ax_m.set_title("安全净空裕度与 B 样条跟踪误差实时曲线", color=TEXT_COL, fontsize=9.5, fontweight="bold")
        ax_m.legend(loc="upper right", fontsize=7.5, facecolor=PANEL_BG, edgecolor=GRID_COL, labelcolor=TEXT_COL)

        fig.suptitle(
            "优化 2 实飞回放: PX4 SITL (gz_rc_cessna) + ROS 2 A* + 三次 B 样条 + 延迟预测制导 穿越 9 塔障碍走廊",
            color="white", fontsize=12.2, fontweight="bold", y=0.96,
        )
        frames.append(fig_to_rgb(fig))

    plt.close(fig)
    save_mp4_and_gif(
        frames,
        os.path.join(TRAJ_DIR, "px4_astar_bspline_demo.mp4"),
        os.path.join(TRAJ_DIR, "px4_astar_bspline_demo.gif"),
        fps=16, gif_fps=11,
    )


# ==============================================================================
# 7.3 Video 3: Complete 0 -> 75s Adaptive Delay-Pred under Delay Jump
# ==============================================================================
def render_7_3_adaptive_delay_mpc():
    print("[7.3] Running full 75s simulation for the adaptive delay-predictive tracker video...")
    methods = [M_BASE, M_FIXED, M_ADAPT]
    res = {m: run_trial(m, seed=1, duration=75.0, wind_mps=5.0) for m in methods}
    ad = res[M_ADAPT]
    t = ad["t"]
    ref = ad["traj_ref"]
    n_tot = len(t)

    n_frames = 210
    idxs = np.linspace(15, n_tot - 1, n_frames).astype(int)
    idxs = np.concatenate([idxs, np.full(24, n_tot - 1, dtype=int)])

    cols = {M_BASE: "#F87171", M_FIXED: "#FBBF24", M_ADAPT: "#38BDF8"}
    rmse_txt = " / ".join(
        f"{m.split(' (')[0]} {float(np.sqrt(np.mean(res[m]['pe_all'][150:] ** 2))):.1f} m" for m in methods)

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG)
    gs = GridSpec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.05, 0.95],
                  hspace=0.30, wspace=0.16, left=0.04, right=0.97, top=0.89, bottom=0.08)
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax_tau = fig.add_subplot(gs[0, 1])
    ax_err = fig.add_subplot(gs[1, 1])

    frames = []
    for f_i, k in enumerate(idxs):
        # Left: 3D Slalom Tracking Race
        ax3d.cla()
        style_ax_dark(ax3d, is_3d=True)
        # Moving window or full trail
        w0 = max(0, k - 700)
        ax3d.plot(ref[w0 : k + 1, 0], ref[w0 : k + 1, 1], ref[w0 : k + 1, 2],
                  "--", color="#E2E8F0", lw=1.8, alpha=0.85, label="Reference 3D Slalom")
        for m in methods:
            tr = res[m]["traj_act"]
            ax3d.plot(tr[w0 : k + 1, 0], tr[w0 : k + 1, 1], tr[w0 : k + 1, 2],
                      color=cols[m], lw=2.3 if "Adaptive" in m else 1.8, label=m)
            ax3d.scatter([tr[k, 0]], [tr[k, 1]], [tr[k, 2]], color=cols[m], s=55, edgecolors="white")
        # Camera tracks reference aircraft along East axis
        cx = ref[k, 0]
        ax3d.set_xlim(cx - 750, cx + 180)
        ax3d.set_ylim(-260, 260)
        ax3d.set_zlim(460, 580)
        ax3d.set_xlabel("East (m)", fontsize=8.5)
        ax3d.set_ylabel("North (m)", fontsize=8.5)
        ax3d.set_zlabel("Alt (m)", fontsize=8.5)
        ax3d.view_init(elev=26, azim=-62)
        phase = "0.72 s 高延迟跳变区!" if 20.0 <= t[k] <= 55.0 else f"当前真实延迟 τ={ad['tau_true'][k]:.2f}s"
        ax3d.set_title(
            f"3D 轨迹实时同场对比 (同增益 KP=0.45, KV=0.95) | t={t[k]:4.1f}s | {phase}",
            color="#F87171" if 20.0 <= t[k] <= 55.0 else TEXT_COL, fontsize=9.8, fontweight="bold",
        )
        ax3d.legend(loc="upper left", fontsize=7.8, facecolor=PANEL_BG, edgecolor=GRID_COL, labelcolor=TEXT_COL)

        # Top-Right: Online Delay Estimator
        ax_tau.cla()
        style_ax_dark(ax_tau)
        ax_tau.axvspan(20.0, 55.0, color="#EF4444", alpha=0.15, label="0.72 s 未知跳变区")
        ax_tau.plot(t[: k + 1], ad["tau_true"][: k + 1], "--", color="#F8FAFC", lw=2.0, label="真实未知延迟 τ(t)")
        ax_tau.plot(t[: k + 1], ad["tau_hat"][: k + 1], color="#38BDF8", lw=2.3, label=f"在线辨识 τ_hat={ad['tau_hat'][k]:.2f}s")
        ax_tau.set_xlim(0, 76)
        ax_tau.set_ylim(0, 0.96)
        ax_tau.set_xlabel("Time (s)", fontsize=8)
        ax_tau.set_ylabel("Delay (s)", fontsize=8)
        ax_tau.set_title("未知时变延迟在线辨识曲线（无先验延迟知识）", color=TEXT_COL, fontsize=9.5, fontweight="bold")
        ax_tau.legend(loc="upper right", fontsize=7.5, facecolor=PANEL_BG, edgecolor=GRID_COL, labelcolor=TEXT_COL)

        # Bottom-Right: 3D Position Error
        ax_err.cla()
        style_ax_dark(ax_err)
        ax_err.axvspan(20.0, 55.0, color="#EF4444", alpha=0.15)
        for m in methods:
            pe = res[m]["pe_all"]
            short_lbl = m.replace(" (Proposed)", "").replace(" (0.24s)", "")
            ax_err.plot(t[: k + 1], pe[: k + 1], color=cols[m],
                        lw=2.3 if "Adaptive" in m else 1.8, label=f"{short_lbl}: {pe[k]:.1f}m")
        ax_err.set_xlim(0, 76)
        ax_err.set_ylim(0, 380)
        ax_err.set_xlabel("Time (s)", fontsize=8)
        ax_err.set_ylabel("3D Error (m)", fontsize=8)
        ax_err.set_title(f"三维跟踪误差（本次 seed=1 RMSE: {rmse_txt}）",
                         color=TEXT_COL, fontsize=9.2, fontweight="bold")
        ax_err.legend(loc="upper left", fontsize=7.8, facecolor=PANEL_BG, edgecolor=GRID_COL, labelcolor=TEXT_COL)

        fig.suptitle(
            "优化 3 对比演示: 未知时变延迟 (0.16 s → 0.72 s → 0.28 s) 在线辨识 + 自适应延迟预测跟踪",
            color="white", fontsize=12.2, fontweight="bold", y=0.96,
        )
        frames.append(fig_to_rgb(fig))

    plt.close(fig)
    save_mp4_and_gif(
        frames,
        os.path.join(EXP_DIR, "exp4_adaptive_delay_mpc_demo.mp4"),
        os.path.join(EXP_DIR, "exp4_adaptive_delay_mpc_demo.gif"),
        fps=16, gif_fps=11,
    )


if __name__ == "__main__":
    render_7_1_residual_rl()
    render_7_2_px4_astar_bspline()
    render_7_3_adaptive_delay_mpc()
    print("[ALL DONE] Rendered all 3 complete HD MP4 + GIF videos for Section 7!")
