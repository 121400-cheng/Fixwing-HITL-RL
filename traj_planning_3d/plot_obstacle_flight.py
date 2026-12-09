# -*- coding: utf-8 -*-
"""Plot 3D Cluttered Obstacle Avoidance Flight Results (PX4 + ROS 2)."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

def draw_cylinder(ax, cx, cy, r, h, color="#64748B", alpha=0.45):
    z = np.linspace(0, h, 8)
    theta = np.linspace(0, 2 * np.pi, 24)
    tg, zg = np.meshgrid(theta, z)
    xg = cx + r * np.cos(tg)
    yg = cy + r * np.sin(tg)
    ax.plot_surface(xg, yg, zg, color=color, alpha=alpha, linewidth=0, shade=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    directory = parser.parse_args().out_dir
    scene_path = directory / "obstacles_scene.csv"
    log_path = directory / "obstacle_flight_log.csv"
    figure_path = directory / "obstacle_avoidance_result.png"
    if not scene_path.is_file() or not log_path.is_file():
        parser.error(f"Missing flight or scene CSV in {directory}")

    obs_list = []
    goal = None
    with scene_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["type"] == "goal":
                goal = (float(row["east"]), float(row["north"]), float(row["height_or_alt"]))
            else:
                obs_list.append((float(row["east"]), float(row["north"]), float(row["radius"]), float(row["height_or_alt"])))

    with log_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        parser.error(f"No flight samples in {log_path}")
    t = np.array([float(r["t"]) for r in rows])
    e = np.array([float(r["east"]) for r in rows])
    n = np.array([float(r["north"]) for r in rows])
    a = np.array([float(r["alt"]) for r in rows])
    clear = np.array([float(r["min_clearance"]) for r in rows])
    r_act = np.array([float(r["roll_deg"]) for r in rows])
    r_cmd = np.array([float(r["cmd_roll_deg"]) for r in rows])
    min_c = float(clear.min())

    fig = plt.figure(figsize=(14.5, 4.6), dpi=200)

    # 1) 3D Obstacle Corridor & Trajectory
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    for oe, on, rad, h in obs_list:
        draw_cylinder(ax1, oe, on, rad, h, color="#EF4444", alpha=0.35)
    ax1.plot(e, n, a, color="#0284C7", lw=2.5, label="PX4 实飞避障轨迹")
    ax1.scatter([e[0]], [n[0]], [a[0]], color="#16A34A", s=55, label="起点")
    if goal:
        ax1.scatter([goal[0]], [goal[1]], [goal[2]], color="#F59E0B", marker="*", s=160, label="目标点")
    ax1.set_title("3D 密集障碍物走廊自主避障 (PX4 + ROS 2)")
    ax1.set_xlabel("ΔEast (m)"); ax1.set_ylabel("ΔNorth (m)"); ax1.set_zlabel("Alt (m)")
    ax1.legend(loc="upper left", fontsize=8)

    # 2) 2D Top-Down View with Safety Circles
    ax2 = fig.add_subplot(1, 3, 2)
    th = np.linspace(0, 2 * np.pi, 40)
    for idx_o, (oe, on, rad, h) in enumerate(obs_list):
        ax2.fill(oe + rad * np.cos(th), on + rad * np.sin(th), color="#EF4444", alpha=0.35,
                 label="3D 障碍物柱" if idx_o == 0 else None)
        ax2.plot(oe + rad * np.cos(th), on + rad * np.sin(th), color="#B91C1C", lw=1.0)
    ax2.plot(e, n, color="#0284C7", lw=2.3, label="固定翼实际航迹")
    ax2.scatter([e[0]], [n[0]], color="#16A34A", s=50, zorder=6, label="起点")
    if goal:
        ax2.scatter([goal[0]], [goal[1]], color="#F59E0B", marker="*", s=150, zorder=6, label="目标点")
    ax2.set_title(f"俯视绕障航迹 (最小安全裕度 {min_c:.1f} m)")
    ax2.set_xlabel("ΔEast (m)"); ax2.set_ylabel("ΔNorth (m)")
    ax2.axis("equal"); ax2.grid(True, ls="--", alpha=0.5); ax2.legend(fontsize=7.8)

    # 3) Min Obstacle Clearance & Roll Response
    ax3 = fig.add_subplot(1, 3, 3)
    ax3.plot(t, clear, color="#16A34A", lw=2.0, label="距最近障碍物表面距离 (m)")
    ax3.axhline(0.0, color="#DC2626", ls="--", lw=1.5, label="碰撞红线 (0 m)")
    ax3_r = ax3.twinx()
    ax3_r.plot(t, r_act, color="#0284C7", lw=1.3, alpha=0.75, label="实测滚转角 (°)")
    ax3.set_title("避障安全裕度与协调转弯滚转响应")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Clearance (m)", color="#16A34A")
    ax3_r.set_ylabel("Roll (deg)", color="#0284C7")
    ax3.grid(True, ls="--", alpha=0.5)
    ax3.legend(loc="upper left", fontsize=7.8)

    plt.tight_layout()
    plt.savefig(figure_path, dpi=200)
    plt.close(fig)
    print(f"[Obstacle Plot] Saved {figure_path} (min_clearance={min_c:.2f}m)")


if __name__ == "__main__":
    main()
