# -*- coding: utf-8 -*-
"""
Render HD MP4 video and GIF animation for PX4 + ROS 2 3D Cluttered Obstacle Avoidance Flight.
Uses real telemetry from d:\Fixwing\traj_planning_3d\obstacle_flight_log.csv & obstacles_scene.csv.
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

DIR = os.path.dirname(os.path.abspath(__file__))
OBS_CSV = os.path.join(DIR, "obstacles_scene.csv")
LOG_CSV = os.path.join(DIR, "obstacle_flight_log.csv")
OUT_MP4 = os.path.join(DIR, "obstacle_avoidance_demo.mp4")
OUT_GIF = os.path.join(DIR, "obstacle_avoidance_demo.gif")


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


def draw_cylinder(ax, cx, cy, r, h, color="#EF4444", alpha=0.32):
    z = np.linspace(0, h, 6)
    theta = np.linspace(0, 2 * np.pi, 20)
    tg, zg = np.meshgrid(theta, z)
    xg = cx + r * np.cos(tg)
    yg = cy + r * np.sin(tg)
    ax.plot_surface(xg, yg, zg, color=color, alpha=alpha, linewidth=0, shade=True)


def main():
    obs_list = []
    goal = (0.0, 0.0, 80.0)
    with open(OBS_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["type"] == "goal":
                goal = (float(row["east"]), float(row["north"]), float(row["height_or_alt"]))
            else:
                obs_list.append((float(row["east"]), float(row["north"]), float(row["radius"]), float(row["height_or_alt"])))

    rows = list(csv.DictReader(open(LOG_CSV, "r", encoding="utf-8")))
    t = np.array([float(r["t"]) for r in rows])
    east = np.array([float(r["east"]) for r in rows])
    north = np.array([float(r["north"]) for r in rows])
    alt = np.array([float(r["alt"]) for r in rows])
    r_deg = np.array([float(r["roll_deg"]) for r in rows])
    p_deg = np.array([float(r["pitch_deg"]) for r in rows])
    rc_deg = np.array([float(r["cmd_roll_deg"]) for r in rows])
    dist_g = np.array([float(r["dist_goal"]) for r in rows])
    clear = np.array([float(r["min_clearance"]) for r in rows])

    de = np.gradient(east, t)
    dn = np.gradient(north, t)
    yaw = np.arctan2(de, dn)
    total_t = t[-1]

    n_frames = 200
    idxs = np.clip(np.searchsorted(t, np.linspace(t[0], total_t, n_frames)), 0, len(t) - 1)

    all_e = np.concatenate([east, [o[0] for o in obs_list], [goal[0]]])
    all_n = np.concatenate([north, [o[1] for o in obs_list], [goal[1]]])
    e_min, e_max = all_e.min() - 45, all_e.max() + 45
    n_min, n_max = all_n.min() - 45, all_n.max() + 45
    span = max(e_max - e_min, n_max - n_min, 420.0)
    e_mid, n_mid = (e_min + e_max) / 2, (n_min + n_max) / 2
    alt_max = 140.0
    ac_scale = max(span * 0.042, 16.0)

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#0B1120")
    gs = GridSpec(3, 2, width_ratios=[1.48, 1.0], height_ratios=[1.2, 0.9, 0.9],
                  left=0.04, right=0.97, top=0.90, bottom=0.06, wspace=0.22, hspace=0.36)

    ax3d = fig.add_subplot(gs[:, 0], projection="3d", facecolor="#0B1120")
    ax2d = fig.add_subplot(gs[0, 1], facecolor="#1E293B")
    ax_roll = fig.add_subplot(gs[1, 1], facecolor="#1E293B")
    ax_clr = fig.add_subplot(gs[2, 1], facecolor="#1E293B")

    writer = imageio.get_writer(OUT_MP4, fps=20, codec="libx264", quality=8, macro_block_size=16)
    gif_frames = []
    th_circle = np.linspace(0, 2 * np.pi, 36)

    print(f"Rendering {n_frames} frames of 3D Obstacle Avoidance ({total_t:.1f}s)...")

    for f_i, idx in enumerate(idxs):
        cur_t = t[idx]
        cur_e, cur_n, cur_a = east[idx], north[idx], alt[idx]
        cur_r, cur_p, cur_y = math.radians(r_deg[idx]), math.radians(p_deg[idx]), yaw[idx]
        cur_clr = clear[idx]
        cur_dg = dist_g[idx]
        reached = cur_dg < 15.0

        ax3d.cla(); ax2d.cla(); ax_roll.cla(); ax_clr.cla()
        fig.texts.clear()

        fig.text(0.03, 0.955, "PX4 + ROS 2 固定翼三维密集障碍物走廊自主避障实飞",
                 color="#F8FAFC", fontsize=13.5, fontweight="bold", va="center")
        st_txt = "精准抵达目标点!" if reached else ("紧密绕障穿行中" if cur_clr < 25.0 else "走廊自主巡航")
        hud = (f"状态: {st_txt}   |   时间: {cur_t:4.1f} s   |   距目标: {cur_dg:5.1f} m   |   "
               f"最小障碍裕度: {cur_clr:4.1f} m   |   滚转: {r_deg[idx]:+5.1f}°")
        fig.text(0.03, 0.922, hud, color="#4ADE80" if reached else ("#FBBF24" if cur_clr < 18.0 else "#38BDF8"),
                 fontsize=10.0, fontweight="bold", va="center")

        # --- 3D View ---
        ax3d.set_facecolor("#0B1120")
        ax3d.xaxis.pane.set_facecolor((0.10, 0.14, 0.22, 0.5))
        ax3d.yaxis.pane.set_facecolor((0.10, 0.14, 0.22, 0.5))
        ax3d.zaxis.pane.set_facecolor((0.06, 0.10, 0.16, 0.85))
        ax3d.grid(True, color="#334155", linestyle="--", linewidth=0.5)

        for oe, on, rad, h in obs_list:
            d_obs = math.hypot(cur_e - oe, cur_n - on) - rad
            col = "#F97316" if d_obs < 30.0 else "#EF4444"
            alp = 0.48 if d_obs < 30.0 else 0.28
            draw_cylinder(ax3d, oe, on, rad, h, color=col, alpha=alp)

        # Ground shadow & 3D trajectory
        ax3d.plot(east[:idx+1], north[:idx+1], np.zeros(idx+1), color="#475569", lw=1.2, ls="--", alpha=0.65)
        ax3d.plot(east[:idx+1], north[:idx+1], alt[:idx+1], color="#38BDF8", lw=2.5)
        ax3d.plot([cur_e, cur_e], [cur_n, cur_n], [0, cur_a], color="#94A3B8", lw=0.9, ls=":")

        # Start & Goal markers
        ax3d.scatter([east[0]], [north[0]], [alt[0]], color="#22C55E", s=55, zorder=8)
        ax3d.scatter([goal[0]], [goal[1]], [goal[2]], color="#FACC15", marker="*", s=260, zorder=9)
        ax3d.plot([goal[0], goal[0]], [goal[1], goal[1]], [0, goal[2]], color="#FACC15", lw=1.0, ls=":", alpha=0.7)
        ax3d.text(goal[0], goal[1], goal[2] + 10, "目标终点", color="#FACC15", fontsize=9, fontweight="bold", ha="center")

        # 3D Cessna
        for verts, fc, ec in build_cessna_polygons(np.array([cur_e, cur_n, cur_a]), cur_r, cur_p, cur_y, scale=ac_scale):
            ax3d.add_collection3d(Poly3DCollection([verts], facecolor=fc, edgecolor=ec, lw=0.8, alpha=0.96))

        ax3d.set_xlim(e_mid - span/2, e_mid + span/2)
        ax3d.set_ylim(n_mid - span/2, n_mid + span/2)
        ax3d.set_zlim(0, alt_max)
        ax3d.set_xlabel("ΔEast (m)", color="#CBD5E1", fontsize=9)
        ax3d.set_ylabel("ΔNorth (m)", color="#CBD5E1", fontsize=9)
        ax3d.set_zlabel("高度 Alt (m)", color="#CBD5E1", fontsize=9)
        ax3d.tick_params(colors="#94A3B8", labelsize=8)
        ax3d.view_init(elev=28, azim=-48 + 26 * math.sin(2 * math.pi * f_i / n_frames))

        # --- 2D Top-Down Obstacle Map ---
        ax2d.set_facecolor("#1E293B")
        ax2d.grid(True, color="#334155", ls="--", lw=0.5)
        for oe, on, rad, h in obs_list:
            ax2d.fill(oe + rad * np.cos(th_circle), on + rad * np.sin(th_circle), color="#EF4444", alpha=0.40)
            ax2d.plot(oe + rad * np.cos(th_circle), on + rad * np.sin(th_circle), color="#FCA5A5", lw=0.9)
        ax2d.plot(east[:idx+1], north[:idx+1], color="#38BDF8", lw=2.2)
        # Sensing ring around aircraft
        ax2d.plot(cur_e + 75 * np.cos(th_circle), cur_n + 75 * np.sin(th_circle),
                  color="#FBBF24", lw=0.9, ls=":", alpha=0.7)
        ax2d.scatter([east[0]], [north[0]], color="#22C55E", s=35, zorder=6)
        ax2d.scatter([goal[0]], [goal[1]], color="#FACC15", marker="*", s=140, zorder=7)
        ax2d.arrow(cur_e, cur_n, math.sin(cur_y) * 28, math.cos(cur_y) * 28,
                   head_width=10, color="#F8FAFC", zorder=8)
        ax2d.set_xlim(e_mid - span/2, e_mid + span/2)
        ax2d.set_ylim(n_mid - span/2, n_mid + span/2)
        ax2d.set_aspect("equal", adjustable="box")
        ax2d.set_title("俯视绕障航迹与 75 m 感知圈", color="#E2E8F0", fontsize=9.5, pad=4)
        ax2d.tick_params(colors="#94A3B8", labelsize=7.5)
        for sp in ax2d.spines.values():
            sp.set_color("#475569")

        # --- Roll Tracking ---
        ax_roll.set_facecolor("#1E293B")
        ax_roll.grid(True, color="#334155", ls="--", lw=0.5)
        ax_roll.plot(t[:idx+1], rc_deg[:idx+1], color="#F97316", ls="--", lw=1.4, label="微分平坦指令 (°)")
        ax_roll.plot(t[:idx+1], r_deg[:idx+1], color="#38BDF8", lw=1.8, label="PX4 实测滚转 (°)")
        ax_roll.set_xlim(0, total_t); ax_roll.set_ylim(-38, 38)
        ax_roll.set_title("协调转弯滚转指令与 PX4 响应", color="#E2E8F0", fontsize=9.5, pad=4)
        ax_roll.legend(loc="upper right", fontsize=7.5, facecolor="#0F172A", edgecolor="#475569", labelcolor="#E2E8F0")
        ax_roll.tick_params(colors="#94A3B8", labelsize=7.5)
        for sp in ax_roll.spines.values():
            sp.set_color("#475569")

        # --- Minimum Obstacle Clearance ---
        ax_clr.set_facecolor("#1E293B")
        ax_clr.grid(True, color="#334155", ls="--", lw=0.5)
        ax_clr.plot(t[:idx+1], clear[:idx+1], color="#4ADE80", lw=2.0, label="距最近障碍物裕度 (m)")
        ax_clr.axhline(0.0, color="#EF4444", ls="--", lw=1.3, label="碰撞红线 (0 m)")
        ax_clr.set_xlim(0, total_t); ax_clr.set_ylim(-5, 90)
        ax_clr.set_xlabel("仿真时间 Time (s)", color="#CBD5E1", fontsize=8.5)
        ax_clr.set_title("实时避障安全裕度 (全程零碰撞)", color="#E2E8F0", fontsize=9.5, pad=4)
        ax_clr.legend(loc="upper right", fontsize=7.5, facecolor="#0F172A", edgecolor="#475569", labelcolor="#E2E8F0")
        ax_clr.tick_params(colors="#94A3B8", labelsize=7.5)
        for sp in ax_clr.spines.values():
            sp.set_color("#475569")

        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        frame_rgb = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape((h, w, 4))[:, :, :3].copy()
        writer.append_data(frame_rgb)
        if f_i % 2 == 0:
            gif_frames.append(Image.fromarray(frame_rgb).resize((800, 450), Image.Resampling.LANCZOS))

    writer.close()
    plt.close(fig)
    gif_frames[0].save(OUT_GIF, save_all=True, append_images=gif_frames[1:], duration=100, loop=0, optimize=True)
    print(f"Saved MP4: {OUT_MP4}")
    print(f"Saved GIF: {OUT_GIF}")


if __name__ == "__main__":
    main()
