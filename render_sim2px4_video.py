# -*- coding: utf-8 -*-
"""
Render HD MP4 video and GIF animation from real Sim-to-PX4 cross-domain flight log
(JSBSim-trained ONNX RL policy flying PX4 + Gazebo Harmonic gz_rc_cessna).
"""
import os
import math
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import imageio.v2 as imageio
from PIL import Image

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

_HERE = os.path.dirname(os.path.abspath(__file__))
LOG_CSV = os.path.join(_HERE, "sim2px4_onnx_log.csv")
OUT_MP4 = os.path.join(_HERE, "sim2px4_onnx_demo.mp4")
OUT_GIF = os.path.join(_HERE, "sim2px4_onnx_demo.gif")


def load_log(path):
    cols = [
        "t", "east", "north", "alt", "speed",
        "roll_deg", "pitch_deg", "cmd_roll_deg", "cmd_pitch_deg", "cmd_thr",
        "tgt_e", "tgt_n", "tgt_a", "dist_3d", "captured_count"
    ]
    d = {k: [] for k in cols}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for k in cols:
                d[k].append(float(row[k]))
    for k in cols:
        d[k] = np.array(d[k], dtype=float)
    # Shift to relative ENU meters from start
    e0, n0 = d["east"][0], d["north"][0]
    d["east"] -= e0
    d["north"] -= n0
    d["tgt_e"] -= e0
    d["tgt_n"] -= n0

    # Estimate smooth heading yaw (0=North, CW positive) from velocity gradient
    de = np.gradient(d["east"], d["t"])
    dn = np.gradient(d["north"], d["t"])
    d["yaw"] = np.arctan2(de, dn)
    return d


def rot_matrix_ned_to_enu(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    R_nb = np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr               ]
    ])
    T_en = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    return T_en @ R_nb


def build_cessna_polygons(pos, roll, pitch, yaw, scale=14.0):
    R = rot_matrix_ned_to_enu(roll, pitch, yaw)
    wing = np.array([[0.25, -1.45, -0.08], [0.25, 1.45, -0.08],
                     [-0.20, 1.35, -0.08], [-0.20, -1.35, -0.08]]) * scale
    fuse_top = np.array([[1.05, 0, 0], [0.35, 0.14, -0.05], [-1.15, 0.05, -0.03],
                         [-1.15, -0.05, -0.03], [0.35, -0.14, -0.05]]) * scale
    fuse_side = np.array([[1.05, 0, 0], [0.35, 0, -0.14], [-1.15, 0, -0.06],
                          [-1.15, 0, 0.08], [0.35, 0, 0.14]]) * scale
    htail = np.array([[-0.90, -0.52, -0.02], [-0.90, 0.52, -0.02],
                      [-1.18, 0.46, -0.02], [-1.18, -0.46, -0.02]]) * scale
    vtail = np.array([[-0.85, 0, -0.03], [-1.15, 0, -0.48],
                      [-1.22, 0, -0.45], [-1.18, 0, -0.03]]) * scale

    def xform(pts):
        return (pts @ R.T) + pos

    return [
        (xform(wing), "#38BDF8", "#0369A1"),
        (xform(fuse_top), "#FFFFFF", "#1E293B"),
        (xform(fuse_side), "#E2E8F0", "#1E293B"),
        (xform(htail), "#7DD3FC", "#0369A1"),
        (xform(vtail), "#F43F5E", "#9F1239"),
    ]


def render():
    d = load_log(LOG_CSV)
    t = d["t"]
    east, north, alt = d["east"], d["north"], d["alt"]
    te, tn, ta = d["tgt_e"], d["tgt_n"], d["tgt_a"]
    dist = d["dist_3d"]
    cap = d["captured_count"]
    r_deg, p_deg = d["roll_deg"], d["pitch_deg"]
    rc_deg = d["cmd_roll_deg"]
    total_t = t[-1]

    # Target 1 and Target 2 static positions for clean markers
    tgt1 = (te[0], tn[0], ta[0])
    tgt2 = (te[-1], tn[-1], ta[-1])

    n_frames = 220
    sample_times = np.linspace(t[0], total_t, n_frames)
    idxs = np.clip(np.searchsorted(t, sample_times), 0, len(t) - 1)

    all_e = np.concatenate([east, [tgt1[0], tgt2[0]]])
    all_n = np.concatenate([north, [tgt1[1], tgt2[1]]])
    e_min, e_max = all_e.min() - 40, all_e.max() + 40
    n_min, n_max = all_n.min() - 40, all_n.max() + 40
    span = max(e_max - e_min, n_max - n_min, 300.0)
    e_mid, n_mid = (e_min + e_max) / 2, (n_min + n_max) / 2
    alt_max = max(alt.max(), ta.max()) + 25.0
    ac_scale = max(span * 0.046, 13.0)

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#0F172A")
    gs = GridSpec(3, 2, width_ratios=[1.45, 1.0], height_ratios=[1.2, 0.9, 0.9],
                  left=0.04, right=0.97, top=0.90, bottom=0.06, wspace=0.22, hspace=0.36)

    ax3d = fig.add_subplot(gs[:, 0], projection="3d", facecolor="#0F172A")
    ax2d = fig.add_subplot(gs[0, 1], facecolor="#1E293B")
    ax_roll = fig.add_subplot(gs[1, 1], facecolor="#1E293B")
    ax_dist = fig.add_subplot(gs[2, 1], facecolor="#1E293B")

    writer = imageio.get_writer(OUT_MP4, fps=20, codec="libx264", quality=8, macro_block_size=16)
    gif_frames = []

    print(f"Rendering {n_frames} frames of Sim-to-PX4 ONNX flight ({total_t:.1f}s)...")

    for f_i, idx in enumerate(idxs):
        cur_t = t[idx]
        cur_e, cur_n, cur_a = east[idx], north[idx], alt[idx]
        cur_te, cur_tn, cur_ta = te[idx], tn[idx], ta[idx]
        cur_cap = int(cap[idx])
        cur_r = math.radians(r_deg[idx])
        cur_p = math.radians(p_deg[idx])
        cur_y = d["yaw"][idx]

        ax3d.cla()
        ax2d.cla()
        ax_roll.cla()
        ax_dist.cla()

        fig.texts.clear()
        fig.text(0.03, 0.955, "Sim-to-PX4 跨域实飞：JSBSim ONNX 强化学习策略 → PX4 Gazebo 固定翼",
                 color="#F8FAFC", fontsize=13.5, fontweight="bold", va="center")
        status_txt = "追击目标 #1" if cur_cap == 0 else "目标 #1 已命中! 转向追击目标 #2"
        hud_str = (f"状态: {status_txt}   |   时间: {cur_t:4.1f} s   |   "
                   f"距目标: {dist[idx]:5.1f} m   |   高度: {cur_a:4.1f} m   |   "
                   f"滚转: {r_deg[idx]:+5.1f}° (指令 {rc_deg[idx]:+5.1f}°)   |   推理: 0.095 ms")
        fig.text(0.03, 0.922, hud_str, color="#38BDF8" if cur_cap == 0 else "#4ADE80",
                 fontsize=10.0, fontweight="bold", va="center")

        # --- 3D View ---
        ax3d.set_facecolor("#0F172A")
        ax3d.xaxis.pane.set_facecolor((0.12, 0.16, 0.24, 0.5))
        ax3d.yaxis.pane.set_facecolor((0.12, 0.16, 0.24, 0.5))
        ax3d.zaxis.pane.set_facecolor((0.08, 0.14, 0.18, 0.85))
        ax3d.grid(True, color="#334155", linestyle="--", linewidth=0.5)

        # Ground shadow & 3D trajectory
        ax3d.plot(east[:idx + 1], north[:idx + 1], np.zeros(idx + 1),
                  color="#475569", linewidth=1.2, linestyle="--", alpha=0.65)
        ax3d.plot(east[:idx + 1], north[:idx + 1], alt[:idx + 1],
                  color="#38BDF8", linewidth=2.4)
        # Drop line
        ax3d.plot([cur_e, cur_e], [cur_n, cur_n], [0, cur_a],
                  color="#94A3B8", linewidth=0.9, linestyle=":")
        # LOS Lock-on line to active target
        ax3d.plot([cur_e, cur_te], [cur_n, cur_tn], [cur_a, cur_ta],
                  color="#F43F5E" if cur_cap == 0 else "#F59E0B", linewidth=1.3, linestyle="--", alpha=0.85)

        # Target #1 marker & drop line
        c1 = "#22C55E" if cur_cap >= 1 else "#EF4444"
        ax3d.scatter([tgt1[0]], [tgt1[1]], [tgt1[2]], color=c1, marker="*", s=220, zorder=8)
        ax3d.plot([tgt1[0], tgt1[0]], [tgt1[1], tgt1[1]], [0, tgt1[2]], color=c1, lw=0.9, ls=":", alpha=0.6)
        ax3d.text(tgt1[0], tgt1[1], tgt1[2] + 9, "目标 #1 (已命中)" if cur_cap >= 1 else "目标 #1",
                  color=c1, fontsize=8.5, fontweight="bold", ha="center")

        # Target #2 marker & drop line
        c2 = "#F59E0B" if cur_cap >= 1 else "#64748B"
        ax3d.scatter([tgt2[0]], [tgt2[1]], [tgt2[2]], color=c2, marker="^", s=130, zorder=8)
        ax3d.plot([tgt2[0], tgt2[0]], [tgt2[1], tgt2[1]], [0, tgt2[2]], color=c2, lw=0.9, ls=":", alpha=0.5)
        ax3d.text(tgt2[0], tgt2[1], tgt2[2] + 9, "目标 #2 (追击中)" if cur_cap >= 1 else "目标 #2",
                  color=c2, fontsize=8.5, fontweight="bold", ha="center")

        # 3D Cessna
        for verts, fc, ec in build_cessna_polygons(np.array([cur_e, cur_n, cur_a]), cur_r, cur_p, cur_y, scale=ac_scale):
            ax3d.add_collection3d(Poly3DCollection([verts], facecolor=fc, edgecolor=ec, linewidth=0.8, alpha=0.95))

        ax3d.set_xlim(e_mid - span / 2, e_mid + span / 2)
        ax3d.set_ylim(n_mid - span / 2, n_mid + span / 2)
        ax3d.set_zlim(0, alt_max)
        ax3d.set_xlabel("ΔEast (m)", color="#CBD5E1", fontsize=9)
        ax3d.set_ylabel("ΔNorth (m)", color="#CBD5E1", fontsize=9)
        ax3d.set_zlabel("高度 Alt (m)", color="#CBD5E1", fontsize=9)
        ax3d.tick_params(colors="#94A3B8", labelsize=8)
        ax3d.view_init(elev=25, azim=-50 + 20 * math.sin(2 * math.pi * f_i / n_frames))

        # --- 2D QGC Pursuit View ---
        ax2d.set_facecolor("#1E293B")
        ax2d.grid(True, color="#334155", linestyle="--", linewidth=0.5)
        ax2d.plot(east[:idx + 1], north[:idx + 1], color="#38BDF8", linewidth=2.2)
        ax2d.scatter([east[0]], [north[0]], color="#22C55E", s=35, zorder=5)
        ax2d.scatter([tgt1[0]], [tgt1[1]], color=c1, marker="*", s=130, zorder=6)
        ax2d.scatter([tgt2[0]], [tgt2[1]], color=c2, marker="^", s=75, zorder=6)
        # Capture circle around active target
        theta = np.linspace(0, 2 * np.pi, 40)
        ax2d.plot(cur_te + 45 * np.cos(theta), cur_tn + 45 * np.sin(theta),
                  color="#F43F5E" if cur_cap == 0 else "#F59E0B", lw=1.0, ls=":", alpha=0.8)
        # Heading arrow
        ax2d.arrow(cur_e, cur_n, math.sin(cur_y) * 28, math.cos(cur_y) * 28,
                   head_width=10, color="#F8FAFC", zorder=7)
        ax2d.set_xlim(e_mid - span / 2, e_mid + span / 2)
        ax2d.set_ylim(n_mid - span / 2, n_mid + span / 2)
        ax2d.set_aspect("equal", adjustable="box")
        ax2d.set_title("俯视追击态势 (45 m 捕获圈)", color="#E2E8F0", fontsize=9.5, pad=4)
        ax2d.tick_params(colors="#94A3B8", labelsize=7.5)
        for sp in ax2d.spines.values():
            sp.set_color("#475569")

        # --- Roll Command vs Actual ---
        ax_roll.set_facecolor("#1E293B")
        ax_roll.grid(True, color="#334155", linestyle="--", linewidth=0.5)
        ax_roll.plot(t[:idx + 1], rc_deg[:idx + 1], color="#F97316", ls="--", lw=1.4, label="ONNX 指令 (°)")
        ax_roll.plot(t[:idx + 1], r_deg[:idx + 1], color="#38BDF8", lw=1.8, label="PX4 实测 (°)")
        ax_roll.set_xlim(0, total_t)
        ax_roll.set_ylim(-40, 28)
        ax_roll.set_title("ONNX 滚转指令 vs. PX4 实测响应", color="#E2E8F0", fontsize=9.5, pad=4)
        ax_roll.legend(loc="upper right", fontsize=7.5, facecolor="#0F172A", edgecolor="#475569", labelcolor="#E2E8F0")
        ax_roll.tick_params(colors="#94A3B8", labelsize=7.5)
        for sp in ax_roll.spines.values():
            sp.set_color("#475569")

        # --- 3D Distance Convergence ---
        ax_dist.set_facecolor("#1E293B")
        ax_dist.grid(True, color="#334155", linestyle="--", linewidth=0.5)
        ax_dist.plot(t[:idx + 1], dist[:idx + 1], color="#A78BFA", lw=1.9, label="三维目标距离 (m)")
        ax_dist.axhline(45.0, color="#EF4444", ls=":", lw=1.2, label="捕获阈值 (45 m)")
        ax_dist.set_xlim(0, total_t)
        ax_dist.set_ylim(0, 330)
        ax_dist.set_xlabel("仿真时间 Time (s)", color="#CBD5E1", fontsize=8.5)
        ax_dist.set_title("三维目标距离收敛与自动切换", color="#E2E8F0", fontsize=9.5, pad=4)
        ax_dist.legend(loc="upper right", fontsize=7.5, facecolor="#0F172A", edgecolor="#475569", labelcolor="#E2E8F0")
        ax_dist.tick_params(colors="#94A3B8", labelsize=7.5)
        for sp in ax_dist.spines.values():
            sp.set_color("#475569")

        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape((h, w, 4))
        frame_rgb = buf[:, :, :3].copy()
        writer.append_data(frame_rgb)

        if f_i % 2 == 0:
            gif_frames.append(Image.fromarray(frame_rgb).resize((800, 450), Image.Resampling.LANCZOS))

    writer.close()
    plt.close(fig)

    gif_frames[0].save(OUT_GIF, save_all=True, append_images=gif_frames[1:], duration=100, loop=0, optimize=True)
    print(f"Saved MP4: {OUT_MP4}")
    print(f"Saved GIF: {OUT_GIF}")


if __name__ == "__main__":
    render()
