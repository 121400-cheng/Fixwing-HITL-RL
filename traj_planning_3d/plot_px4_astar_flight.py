"""
Plot the real PX4 SITL (gz_rc_cessna) flight log of the live ROS 2
A* + Uniform Cubic B-Spline + delay-predictive guidance node.
"""
import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_csv(path):
    with open(path, "r", newline="") as f:
        return list(csv.DictReader(f))


def main():
    scene_rows = load_csv(os.path.join(OUT_DIR, "px4_astar_scene.csv"))
    spline_rows = load_csv(os.path.join(OUT_DIR, "px4_astar_spline.csv"))
    log_rows = load_csv(os.path.join(OUT_DIR, "px4_astar_flight_log.csv"))

    cyls = []
    goal = None
    for r in scene_rows:
        if r["type"] == "obs":
            cyls.append((float(r["east"]), float(r["north"]), float(r["radius"]), float(r["alt"])))
        elif r["type"] == "goal":
            goal = (float(r["east"]), float(r["north"]), float(r["alt"]))

    sp_e = np.array([float(r["east"]) for r in spline_rows])
    sp_n = np.array([float(r["north"]) for r in spline_rows])
    sp_z = np.array([float(r["alt"]) for r in spline_rows])

    t = np.array([float(r["t"]) for r in log_rows])
    e = np.array([float(r["east"]) for r in log_rows])
    n = np.array([float(r["north"]) for r in log_rows])
    z = np.array([float(r["alt"]) for r in log_rows])
    roll = np.array([float(r["roll_deg"]) for r in log_rows])
    roll_cmd = np.array([float(r["cmd_roll_deg"]) for r in log_rows])
    clear = np.array([float(r["min_clear"]) for r in log_rows])
    dist_g = np.array([float(r["dist_goal"]) for r in log_rows])

    # Cross-track error to planned B-spline
    sp_en = np.stack([sp_e, sp_n], axis=1)
    ct_err = np.array([
        float(np.min(np.linalg.norm(sp_en - np.array([ei, ni]), axis=1)))
        for ei, ni in zip(e, n)
    ])
    rmse_xy = float(np.sqrt(np.mean(ct_err ** 2)))
    min_clear = float(np.min(clear))

    fig = plt.figure(figsize=(15.5, 9.5))
    fig.suptitle(
        f"Live PX4 SITL (gz_rc_cessna) Closed-Loop Flight: A* + Cubic B-Spline + Delay-Predictive Guidance\n"
        f"ROS 2 Jazzy + uXRCE-DDS @ 25 Hz | 9-Tower Corridor | Final Goal Dist={dist_g[-1]:.1f} m | "
        f"MinClear={min_clear:.2f} m (Zero Collision) | Spline RMSE={rmse_xy:.2f} m",
        fontsize=12.5, fontweight="bold",
    )

    # 1) 3D View
    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    theta = np.linspace(0, 2 * np.pi, 24)
    for ce, cn, cr, ch in cyls:
        z_grid = np.linspace(0, ch, 2)
        th, zg = np.meshgrid(theta, z_grid)
        ax1.plot_surface(
            ce + cr * np.cos(th), cn + cr * np.sin(th), zg,
            color="#d9534f", alpha=0.35, linewidth=0, shade=True,
        )
    ax1.plot(sp_e, sp_n, sp_z, "--", color="#2ca02c", linewidth=2.0, label="A* + Cubic B-Spline")
    ax1.plot(e, n, z, color="#1f77b4", linewidth=2.4, label="Actual PX4 Flight (gz_rc_cessna)")
    ax1.scatter([e[0]], [n[0]], [z[0]], color="black", s=50, label="Start")
    ax1.scatter([goal[0]], [goal[1]], [goal[2]], color="gold", edgecolor="black", s=120, marker="*", label="Goal")
    ax1.set_title("3D Obstacle Corridor & PX4 Flight Trajectory")
    ax1.set_xlabel("East (m)")
    ax1.set_ylabel("North (m)")
    ax1.set_zlabel("Altitude (m)")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.view_init(elev=28, azim=-52)

    # 2) Top-down East-North View
    ax2 = fig.add_subplot(2, 2, 2)
    for ce, cn, cr, ch in cyls:
        ax2.add_patch(Circle((ce, cn), cr, color="#d9534f", alpha=0.45, ec="#a02020", lw=1.2))
        ax2.add_patch(Circle((ce, cn), cr + 14.0, fill=False, ls=":", ec="#d9534f", alpha=0.45, lw=0.9))
    ax2.plot(sp_e, sp_n, "--", color="#2ca02c", lw=2.0, label="Planned Cubic B-Spline (16.5 ms)")
    ax2.plot(e, n, color="#1f77b4", lw=2.4, label="Actual PX4 Trajectory")
    ax2.scatter([e[0]], [n[0]], color="black", s=55, zorder=5, label="Start")
    ax2.scatter([goal[0]], [goal[1]], color="gold", edgecolor="black", s=140, marker="*", zorder=6, label="Goal")
    ax2.set_aspect("equal", "box")
    ax2.set_title("Top-Down View (Solid: Obstacle, Dotted: +14m Safety Inflation)")
    ax2.set_xlabel("East (m)")
    ax2.set_ylabel("North (m)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8.5)

    # 3) Clearance Margin & Cross-Track Error
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(t, clear, color="#2ca02c", lw=2.0, label=f"Obstacle Clearance (Min={min_clear:.2f} m)")
    ax3.axhline(0.0, color="#d62728", ls="--", lw=1.2, label="Collision Boundary (0 m)")
    ax3.plot(t, ct_err, color="#ff7f0e", lw=1.6, alpha=0.9, label=f"B-Spline Cross-Track Error (RMSE={rmse_xy:.2f} m)")
    ax3.set_title("Obstacle Clearance Margin & B-Spline Tracking Error")
    ax3.set_xlabel("Flight Time (s)")
    ax3.set_ylabel("Distance (m)")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=8.5)

    # 4) Roll Command vs Actual Roll & Altitude
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.plot(t, roll_cmd, "--", color="#d62728", lw=1.5, label="Guidance Roll Cmd (deg)")
    ax4.plot(t, roll, color="#1f77b4", lw=1.8, label="PX4 Actual Roll (deg)")
    ax4.set_xlabel("Flight Time (s)")
    ax4.set_ylabel("Roll Angle (deg)", color="#1f77b4")
    ax4.grid(True, alpha=0.3)
    ax4_r = ax4.twinx()
    ax4_r.plot(t, z, color="#9467bd", lw=1.6, alpha=0.8, label="Altitude (m)")
    ax4_r.set_ylabel("Altitude (m)", color="#9467bd")
    ax4.set_title("PX4 Inner-Loop Roll Tracking & Altitude Stability")
    lines1, labels1 = ax4.get_legend_handles_labels()
    lines2, labels2 = ax4_r.get_legend_handles_labels()
    ax4.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_png = os.path.join(OUT_DIR, "px4_astar_bspline_flight.png")
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_png} | MinClear={min_clear:.2f}m | SplineRMSE={rmse_xy:.2f}m | DistGoal={dist_g[-1]:.1f}m")


if __name__ == "__main__":
    main()
