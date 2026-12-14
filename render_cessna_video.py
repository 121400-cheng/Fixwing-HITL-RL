# -*- coding: utf-8 -*-
"""
Render HD MP4 video and GIF animation from real PX4 + Gazebo Harmonic (gz_rc_cessna) SITL flight log.
"""
import os
import sys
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
LOG_CSV = os.path.join(_HERE, "cessna_flight_log.csv")
OUT_MP4 = os.path.join(_HERE, "cessna_sitl_demo.mp4")
OUT_GIF = os.path.join(_HERE, "cessna_sitl_demo.gif")


def load_log(path):
    data = {k: [] for k in [
        "t", "east", "north", "alt", "ve", "vn", "vu",
        "airspeed", "groundspeed", "roll", "pitch", "yaw", "throttle", "phase"
    ]}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k in data:
                if k == "phase":
                    data[k].append(row[k])
                else:
                    data[k].append(float(row[k]))
    for k in data:
        if k != "phase":
            data[k] = np.array(data[k], dtype=float)
    return data


def rot_matrix_ned_to_enu(roll, pitch, yaw):
    """
    PX4 attitude (roll, pitch, yaw) is FRD body -> NED.
    Convert to ENU 3D plotting frame (X=East, Y=North, Z=Up):
      X_enu = Y_ned, Y_enu = X_ned, Z_enu = -Z_ned
    """
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    # R_ned_body (ZYX)
    R_nb = np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr               ]
    ])
    # Transform NED -> ENU
    T_en = np.array([
        [0, 1,  0],
        [1, 0,  0],
        [0, 0, -1]
    ])
    return T_en @ R_nb


def build_cessna_polygons(pos, roll, pitch, yaw, scale=12.0):
    """Build 3D aircraft polygons in FRD body frame, then rotate & translate to ENU."""
    R = rot_matrix_ned_to_enu(roll, pitch, yaw)

    # FRD body coordinates (x=nose, y=right wing, z=down)
    # Main wing
    wing = np.array([
        [ 0.25, -1.45, -0.08],
        [ 0.25,  1.45, -0.08],
        [-0.20,  1.35, -0.08],
        [-0.20, -1.35, -0.08],
    ]) * scale

    # Fuselage (top + side profile as simple crisp prism faces)
    fuse_top = np.array([
        [ 1.05,  0.00,  0.00],
        [ 0.35,  0.14, -0.05],
        [-1.15,  0.05, -0.03],
        [-1.15, -0.05, -0.03],
        [ 0.35, -0.14, -0.05],
    ]) * scale

    fuse_side = np.array([
        [ 1.05,  0.00,  0.00],
        [ 0.35,  0.00, -0.14],
        [-1.15,  0.00, -0.06],
        [-1.15,  0.00,  0.08],
        [ 0.35,  0.00,  0.14],
    ]) * scale

    # Horizontal tail
    htail = np.array([
        [-0.90, -0.52, -0.02],
        [-0.90,  0.52, -0.02],
        [-1.18,  0.46, -0.02],
        [-1.18, -0.46, -0.02],
    ]) * scale

    # Vertical tail
    vtail = np.array([
        [-0.85,  0.00, -0.03],
        [-1.15,  0.00, -0.48],
        [-1.22,  0.00, -0.45],
        [-1.18,  0.00, -0.03],
    ]) * scale

    def xform(pts):
        return (pts @ R.T) + pos

    return [
        (xform(wing), "#1E88E5", "#0D47A1"),
        (xform(fuse_top), "#FFFFFF", "#263238"),
        (xform(fuse_side), "#ECEFF1", "#263238"),
        (xform(htail), "#42A5F5", "#0D47A1"),
        (xform(vtail), "#E53935", "#B71C1C"),
    ]


def render_animations():
    if not os.path.exists(LOG_CSV):
        print(f"Error: {LOG_CSV} not found.")
        sys.exit(1)

    d = load_log(LOG_CSV)
    t = d["t"]
    east, north, alt = d["east"], d["north"], d["alt"]
    roll_deg = np.degrees(d["roll"])
    pitch_deg = np.degrees(d["pitch"])
    spd = np.where(d["airspeed"] > 0.5, d["airspeed"], d["groundspeed"])

    total_t = t[-1]
    # Target ~14-18 seconds video at 20 fps (fast, smooth, crisp)
    n_frames = 280
    sample_times = np.linspace(t[0], total_t, n_frames)
    idxs = np.searchsorted(t, sample_times)
    idxs = np.clip(idxs, 0, len(t) - 1)

    # Bounding box for 3D and 2D views
    e_min, e_max = east.min() - 40, east.max() + 40
    n_min, n_max = north.min() - 40, north.max() + 40
    span = max(e_max - e_min, n_max - n_min, 200.0)
    e_mid, n_mid = (e_min + e_max) / 2, (n_min + n_max) / 2
    alt_max = max(alt.max() * 1.25, 60.0)
    ac_scale = max(span * 0.045, 10.0)

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#0F172A")
    gs = GridSpec(3, 2, width_ratios=[1.45, 1.0], height_ratios=[1.2, 0.9, 0.9],
                  left=0.04, right=0.97, top=0.90, bottom=0.06, wspace=0.22, hspace=0.36)

    ax3d = fig.add_subplot(gs[:, 0], projection="3d", facecolor="#0F172A")
    ax2d = fig.add_subplot(gs[0, 1], facecolor="#1E293B")
    ax_att = fig.add_subplot(gs[1, 1], facecolor="#1E293B")
    ax_spd = fig.add_subplot(gs[2, 1], facecolor="#1E293B")

    writer = imageio.get_writer(OUT_MP4, fps=20, codec="libx264", quality=8, macro_block_size=16)
    gif_frames = []

    print(f"Rendering {n_frames} frames (flight duration {total_t:.1f}s)...")

    for f_i, idx in enumerate(idxs):
        cur_t = t[idx]
        cur_e, cur_n, cur_a = east[idx], north[idx], alt[idx]
        cur_r, cur_p, cur_y = d["roll"][idx], d["pitch"][idx], d["yaw"][idx]
        cur_spd = spd[idx]
        cur_phase = d["phase"][idx]

        # Clear axes
        ax3d.cla()
        ax2d.cla()
        ax_att.cla()
        ax_spd.cla()

        # --- Title / HUD ---
        fig.texts.clear()
        fig.text(0.03, 0.955, "PX4 SITL + Gazebo Harmonic 固定翼自主飞行仿真 (gz_rc_cessna)",
                 color="#F8FAFC", fontsize=14, fontweight="bold", va="center")
        hud_str = (f"阶段: {cur_phase}   |   时间: {cur_t:5.1f} s   |   "
                   f"高度: {cur_a:5.1f} m   |   空速: {cur_spd:4.1f} m/s   |   "
                   f"滚转: {roll_deg[idx]:+5.1f}°   |   俯仰: {pitch_deg[idx]:+5.1f}°")
        fig.text(0.03, 0.922, hud_str, color="#38BDF8", fontsize=10.5, fontweight="bold", va="center")

        # --- 3D View ---
        ax3d.set_facecolor("#0F172A")
        ax3d.xaxis.pane.fill = True
        ax3d.yaxis.pane.fill = True
        ax3d.zaxis.pane.fill = True
        ax3d.xaxis.pane.set_facecolor((0.12, 0.16, 0.24, 0.5))
        ax3d.yaxis.pane.set_facecolor((0.12, 0.16, 0.24, 0.5))
        ax3d.zaxis.pane.set_facecolor((0.08, 0.14, 0.18, 0.85))
        ax3d.grid(True, color="#334155", linestyle="--", linewidth=0.5)

        # Runway strip at origin (aligned along East takeoff direction, z=0)
        rw_pts = np.array([
            [-15, -12, 0], [110, -12, 0], [110, 12, 0], [-15, 12, 0]
        ])
        ax3d.add_collection3d(Poly3DCollection([rw_pts], facecolor="#334155", edgecolor="#64748B", alpha=0.6))

        # Ground shadow & 3D trajectory
        ax3d.plot(east[:idx + 1], north[:idx + 1], np.zeros(idx + 1),
                  color="#475569", linewidth=1.2, linestyle="--", alpha=0.7)
        ax3d.plot(east[:idx + 1], north[:idx + 1], alt[:idx + 1],
                  color="#38BDF8", linewidth=2.2, label="3D 飞行轨迹")
        # Drop line from aircraft to ground
        ax3d.plot([cur_e, cur_e], [cur_n, cur_n], [0, cur_a],
                  color="#F59E0B", linewidth=1.1, linestyle=":")

        # 3D Cessna model
        polys = build_cessna_polygons(np.array([cur_e, cur_n, cur_a]), cur_r, cur_p, cur_y, scale=ac_scale)
        for verts, fc, ec in polys:
            ax3d.add_collection3d(Poly3DCollection([verts], facecolor=fc, edgecolor=ec, linewidth=0.8, alpha=0.95))

        ax3d.set_xlim(e_mid - span / 2, e_mid + span / 2)
        ax3d.set_ylim(n_mid - span / 2, n_mid + span / 2)
        ax3d.set_zlim(0, alt_max)
        ax3d.set_xlabel("东向 East (m)", color="#CBD5E1", fontsize=9, labelpad=6)
        ax3d.set_ylabel("北向 North (m)", color="#CBD5E1", fontsize=9, labelpad=6)
        ax3d.set_zlabel("高度 Alt (m)", color="#CBD5E1", fontsize=9, labelpad=6)
        ax3d.tick_params(colors="#94A3B8", labelsize=8)
        # Slowly orbiting camera for cinematic 3D feel
        azim = -55 + 25 * math.sin(2 * math.pi * f_i / n_frames)
        ax3d.view_init(elev=24, azim=azim)

        # --- 2D QGC Map View ---
        ax2d.set_facecolor("#1E293B")
        ax2d.grid(True, color="#334155", linestyle="--", linewidth=0.5)
        ax2d.plot(east, north, color="#334155", linewidth=1.0, linestyle=":")
        ax2d.plot(east[:idx + 1], north[:idx + 1], color="#38BDF8", linewidth=2.0)
        ax2d.scatter([east[0]], [north[0]], color="#22C55E", s=35, zorder=5, label="起飞点")
        ax2d.scatter([cur_e], [cur_n], color="#F59E0B", s=55, zorder=6, label="当前位置")
        # Heading vector
        he = math.sin(cur_y) * span * 0.08
        hn = math.cos(cur_y) * span * 0.08
        ax2d.arrow(cur_e, cur_n, he, hn, head_width=span * 0.025, color="#F59E0B", zorder=7)
        ax2d.set_xlim(e_mid - span / 2, e_mid + span / 2)
        ax2d.set_ylim(n_mid - span / 2, n_mid + span / 2)
        ax2d.set_aspect("equal", adjustable="box")
        ax2d.set_title("QGC 风格俯视航迹 (East-North)", color="#E2E8F0", fontsize=9.5, pad=4)
        ax2d.tick_params(colors="#94A3B8", labelsize=7.5)
        for sp in ax2d.spines.values():
            sp.set_color("#475569")

        # --- Attitude Curves ---
        ax_att.set_facecolor("#1E293B")
        ax_att.grid(True, color="#334155", linestyle="--", linewidth=0.5)
        ax_att.plot(t[:idx + 1], roll_deg[:idx + 1], color="#38BDF8", linewidth=1.6, label="滚转 Roll (°)")
        ax_att.plot(t[:idx + 1], pitch_deg[:idx + 1], color="#F472B6", linewidth=1.6, label="俯仰 Pitch (°)")
        ax_att.set_xlim(0, max(total_t, 10))
        ax_att.set_ylim(-50, 50)
        ax_att.set_title("姿态角响应 (PX4 EKF2 实测)", color="#E2E8F0", fontsize=9.5, pad=4)
        ax_att.legend(loc="upper right", fontsize=7.5, facecolor="#0F172A", edgecolor="#475569", labelcolor="#E2E8F0")
        ax_att.tick_params(colors="#94A3B8", labelsize=7.5)
        for sp in ax_att.spines.values():
            sp.set_color("#475569")

        # --- Altitude & Speed Curves ---
        ax_spd.set_facecolor("#1E293B")
        ax_spd.grid(True, color="#334155", linestyle="--", linewidth=0.5)
        ax_spd.plot(t[:idx + 1], alt[:idx + 1], color="#22C55E", linewidth=1.6, label="高度 Alt (m)")
        ax_spd.plot(t[:idx + 1], spd[:idx + 1], color="#F59E0B", linewidth=1.6, label="空速 Airspeed (m/s)")
        ax_spd.set_xlim(0, max(total_t, 10))
        ax_spd.set_ylim(0, max(alt_max, 30))
        ax_spd.set_xlabel("仿真时间 Time (s)", color="#CBD5E1", fontsize=8.5)
        ax_spd.set_title("高度与空速变化曲线", color="#E2E8F0", fontsize=9.5, pad=4)
        ax_spd.legend(loc="upper left", fontsize=7.5, facecolor="#0F172A", edgecolor="#475569", labelcolor="#E2E8F0")
        ax_spd.tick_params(colors="#94A3B8", labelsize=7.5)
        for sp in ax_spd.spines.values():
            sp.set_color("#475569")

        # Capture canvas to RGB numpy array
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape((h, w, 4))
        frame_rgb = buf[:, :, :3].copy()
        writer.append_data(frame_rgb)

        # Subsample every 2nd frame for lightweight smooth GIF (10 fps)
        if f_i % 2 == 0:
            pil_img = Image.fromarray(frame_rgb).resize((800, 450), Image.Resampling.LANCZOS)
            gif_frames.append(pil_img)

    writer.close()
    plt.close(fig)

    # Save GIF
    gif_frames[0].save(
        OUT_GIF,
        save_all=True,
        append_images=gif_frames[1:],
        duration=100,
        loop=0,
        optimize=True
    )
    print(f"Saved MP4: {OUT_MP4}")
    print(f"Saved GIF: {OUT_GIF}")


if __name__ == "__main__":
    render_animations()
