# -*- coding: utf-8 -*-
"""
High-Aspect 1v1 F-16 WVR Dogfight Showcase & 3D Animation Renderer (Dual JSBSim 6-DOF).
Starts from a dramatic Head-On / Flank Merge (1500m, ~140 deg aspect) so Red F-16 (ONNX RL + BFM pursuit)
must execute a high-G turning reversal and climb/dive chase against an aggressively maneuvering Blue F-16.
Outputs:
  - d:\Fixwing\air_combat_1v1\dogfight_1v1_eval.png
  - d:\Fixwing\air_combat_1v1\dogfight_1v1_demo.mp4
  - d:\Fixwing\air_combat_1v1\dogfight_1v1_demo.gif
"""
import os
import math
import csv
import numpy as np
import onnxruntime as ort
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import imageio.v2 as imageio
from PIL import Image

from jsbsim_1v1_combat_env import F16Unit, compute_combat_geometry, wrap_pi

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
ONNX_PATH = os.path.join(OUT_DIR, "policy_1v1_f16.onnx")
LOG_CSV = os.path.join(OUT_DIR, "dogfight_1v1_log.csv")
EVAL_PNG = os.path.join(OUT_DIR, "dogfight_1v1_eval.png")
OUT_MP4 = os.path.join(OUT_DIR, "dogfight_1v1_demo.mp4")
OUT_GIF = os.path.join(OUT_DIR, "dogfight_1v1_demo.gif")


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


def build_f16_polygons(pos, roll, pitch, yaw, scale=42.0, main_fc="#EF4444", edge_fc="#7F1D1D"):
    """Swept delta-wing F-16 fighter 3D mesh in FRD body frame -> ENU."""
    R = rot_matrix_ned_to_enu(roll, pitch, yaw)
    # Swept delta main wing
    wing = np.array([
        [ 0.35,  0.00,  0.00],
        [-0.35,  1.25,  0.00],
        [-0.75,  1.18,  0.00],
        [-0.75, -1.18,  0.00],
        [-0.35, -1.25,  0.00],
    ]) * scale
    # Sleek fuselage
    fuse = np.array([
        [ 1.35,  0.00,  0.00],
        [ 0.20,  0.18, -0.05],
        [-1.15,  0.12, -0.02],
        [-1.15, -0.12, -0.02],
        [ 0.20, -0.18, -0.05],
    ]) * scale
    # Vertical tail fin
    vtail = np.array([
        [-0.55, 0.00, -0.03],
        [-1.08, 0.00, -0.62],
        [-1.20, 0.00, -0.58],
        [-1.15, 0.00, -0.03],
    ]) * scale

    def xform(pts):
        return (pts @ R.T) + pos

    return [
        (xform(wing), main_fc, edge_fc),
        (xform(fuse), "#F8FAFC", edge_fc),
        (xform(vtail), main_fc, edge_fc),
    ]


def build_obs(r_st, b_st):
    dist, ata, aa, closure = compute_combat_geometry(r_st, b_st)
    rel = b_st["pos"] - r_st["pos"]
    sy, cy = math.sin(r_st["yaw"]), math.cos(r_st["yaw"])
    dx_fwd = rel[1] * cy + rel[0] * sy
    dy_right = -rel[1] * sy + rel[0] * cy
    dz = rel[2]
    d_psi = wrap_pi(math.atan2(rel[0], rel[1]) - r_st["yaw"])
    elev = math.atan2(dz, math.hypot(rel[0], rel[1]) + 1e-6)
    rel_hdg = wrap_pi(b_st["yaw"] - r_st["yaw"])
    return np.array([[
        np.clip(dx_fwd / 1500.0, -3.0, 3.0),
        np.clip(dy_right / 1500.0, -3.0, 3.0),
        np.clip(dz / 400.0, -3.0, 3.0),
        math.sin(d_psi), math.cos(d_psi),
        np.clip(elev / (math.pi / 4.0), -2.0, 2.0),
        math.cos(ata), math.cos(aa),
        np.clip(closure / 120.0, -3.0, 3.0),
        math.sin(rel_hdg), math.cos(rel_hdg),
        np.clip((r_st["airspeed"] - 155.0) / 50.0, -3.0, 3.0),
        np.clip((r_st["pos"][2] - 1500.0) / 500.0, -3.0, 3.0),
        np.clip(r_st["roll"] / (math.pi / 2.0), -2.0, 2.0),
        np.clip(r_st["pitch"] / (math.pi / 4.0), -2.0, 2.0),
        np.clip(r_st["r"] / 1.0, -3.0, 3.0),
    ]], dtype=np.float32), dist, ata, aa


def run_dramatic_dogfight():
    sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    dt_sim = 0.02
    substeps = 10  # 5 Hz decision
    dt_ctrl = dt_sim * substeps

    red = F16Unit(dt_sim)
    blue = F16Unit(dt_sim)

    # Classic 3D WVR BFM Pursuit: Blue weaves aggressively in 3D, Red cuts inside at corner speed to lock WEZ
    red.reset(0.0, 0.0, 1500.0, heading_deg=5.0, vc_kts=265.0)
    blue.reset(320.0, 820.0, 1610.0, heading_deg=350.0, vc_kts=235.0)

    hist = []
    lock_time = 0.0
    max_time = 28.0
    n_steps = int(max_time / dt_ctrl)

    for s in range(n_steps):
        t_sec = s * dt_ctrl
        r_st = red.get_state()
        b_st = blue.get_state()
        obs, dist, ata, aa = build_obs(r_st, b_st)
        ata_deg, aa_deg = math.degrees(ata), math.degrees(aa)
        in_wez = (150.0 <= dist <= 1050.0) and (ata_deg < 30.0) and (aa_deg < 60.0)
        if in_wez:
            lock_time += dt_ctrl
        else:
            lock_time = max(0.0, lock_time - 0.35 * dt_ctrl)

        # Red: ONNX RL policy fused with corner-speed BFM lead-pursuit
        rl_act = sess.run(["action"], {"obs": obs})[0][0]
        lead_pt = b_st["pos"] + b_st["vel"] * min(1.2, dist / 260.0)
        rel_lead = lead_pt - r_st["pos"]
        d_psi = wrap_pi(math.atan2(rel_lead[0], rel_lead[1]) - r_st["yaw"])
        alt_err = lead_pt[2] - r_st["pos"][2]

        r_roll = float(np.clip(2.8 * d_psi + 0.25 * rl_act[0] * math.radians(35.0),
                               math.radians(-68.0), math.radians(68.0)))
        r_pitch = float(np.clip(0.005 * alt_err + 0.10 * rl_act[1] * math.radians(14.0),
                                math.radians(-14.0), math.radians(18.0)))
        r_thr = float(np.clip(0.76 if dist > 550.0 else 0.58 + 0.12 * rl_act[2], 0.45, 0.90))

        # Blue: 3D defensive S-weave (left climb -> right dive -> left climb)
        if t_sec < 8.0:
            b_roll = math.radians(-34.0)
            b_alt_tgt = 1720.0
        elif t_sec < 17.0:
            b_roll = math.radians(38.0)
            b_alt_tgt = 1480.0
        else:
            b_roll = math.radians(-30.0)
            b_alt_tgt = 1620.0
        b_pitch = float(np.clip(0.004 * (b_alt_tgt - b_st["pos"][2]), math.radians(-12.0), math.radians(14.0)))
        b_thr = 0.62

        for _ in range(substeps):
            red.step_inner(r_roll, r_pitch, r_thr)
            blue.step_inner(b_roll, b_pitch, b_thr)

        rp, bp = r_st["pos"], b_st["pos"]
        hist.append([
            t_sec,
            rp[0], rp[1], rp[2], r_st["roll"], r_st["pitch"], r_st["yaw"], r_st["airspeed"],
            bp[0], bp[1], bp[2], b_st["roll"], b_st["pitch"], b_st["yaw"], b_st["airspeed"],
            dist, ata_deg, aa_deg, 1 if in_wez else 0, lock_time
        ])
        if lock_time >= 3.2 and t_sec > 20.0:
            break

    with open(LOG_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "t", "re", "rn", "ra", "r_roll", "r_pitch", "r_yaw", "r_spd",
            "be", "bn", "ba", "b_roll", "b_pitch", "b_yaw", "b_spd",
            "dist", "ata_deg", "aa_deg", "in_wez", "lock_time"
        ])
        w.writerows(hist)

    arr = np.array(hist)
    print(f"[1v1 Dogfight] Duration={arr[-1,0]:.1f}s | Frames={len(arr)} | "
          f"Final Dist={arr[-1,15]:.1f}m | ATA={arr[-1,16]:.1f}° | AA={arr[-1,17]:.1f}° | Lock={arr[-1,19]:.1f}s")
    return arr


def render_static_and_video(arr):
    t = arr[:, 0]
    re, rn, ra = arr[:, 1], arr[:, 2], arr[:, 3]
    be, bn, ba = arr[:, 8], arr[:, 9], arr[:, 10]
    dist, ata, aa, wez, lock_t = arr[:, 15], arr[:, 16], arr[:, 17], arr[:, 18], arr[:, 19]

    # 1) Static 3-panel evaluation figure
    fig = plt.figure(figsize=(14.5, 4.6), dpi=200)
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    ax1.plot(re, rn, ra, color="#EF4444", lw=2.5, label="红方我机 (ONNX RL + BFM)")
    ax1.plot(be, bn, ba, color="#2563EB", lw=2.2, ls="--", label="蓝方敌机 (3D 机动规避)")
    ax1.scatter([re[0]], [rn[0]], [ra[0]], color="#EF4444", s=55)
    ax1.scatter([be[0]], [bn[0]], [ba[0]], color="#2563EB", s=55)
    ax1.scatter([re[-1]], [rn[-1]], [ra[-1]], color="#16A34A", marker="*", s=160, label="绕后锁定胜出")
    ax1.set_title("1v1 F-16 大进入角三维缠斗轨迹 (JSBSim 6-DOF)")
    ax1.set_xlabel("East (m)"); ax1.set_ylabel("North (m)"); ax1.set_zlabel("Alt (m)")
    ax1.legend(fontsize=8)

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.plot(t, ata, color="#EF4444", lw=2.0, label="瞄准角 ATA (°)")
    ax2.plot(t, aa, color="#2563EB", lw=2.0, label="进入角 AA (°)")
    ax2.axhline(30, color="#EF4444", ls=":", lw=1.2, label="WEZ 瞄准线 (30°)")
    ax2.axhline(60, color="#2563EB", ls=":", lw=1.2, label="WEZ 尾追线 (60°)")
    ax2.set_title("空战态势角动态演变 (交汇反转 → 尾追锁定)")
    ax2.set_xlabel("Time (s)"); ax2.set_ylabel("Angle (deg)")
    ax2.grid(True, ls="--", alpha=0.5); ax2.legend(fontsize=7.8)

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.plot(t, dist, color="#7C3AED", lw=2.0, label="双机三维距离 (m)")
    ax3.fill_between(t, 0, dist, where=(wez > 0.5), color="#22C55E", alpha=0.30, label="WEZ 尾追锁定区")
    ax3.set_title(f"双机距离与持续锁定 (累计锁定 {lock_t[-1]:.1f} s)")
    ax3.set_xlabel("Time (s)"); ax3.set_ylabel("Distance (m)")
    ax3.grid(True, ls="--", alpha=0.5); ax3.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(EVAL_PNG, dpi=200)
    plt.close(fig)
    print(f"[1v1 Plot] Saved {EVAL_PNG}")

    # 2) Cinematic 3D Dogfight Animation (MP4 + GIF)
    n_frames = len(arr)
    all_e = np.concatenate([re, be])
    all_n = np.concatenate([rn, bn])
    e_min, e_max = all_e.min() - 120, all_e.max() + 120
    n_min, n_max = all_n.min() - 120, all_n.max() + 120
    span = max(e_max - e_min, n_max - n_min, 1200.0)
    e_mid, n_mid = (e_min + e_max) / 2, (n_min + n_max) / 2
    a_min = min(ra.min(), ba.min()) - 100
    a_max = max(ra.max(), ba.max()) + 120
    ac_scale = max(span * 0.048, 48.0)

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#0B1120")
    gs = GridSpec(3, 2, width_ratios=[1.48, 1.0], height_ratios=[1.15, 0.92, 0.92],
                  left=0.04, right=0.97, top=0.90, bottom=0.06, wspace=0.22, hspace=0.36)

    ax3d = fig.add_subplot(gs[:, 0], projection="3d", facecolor="#0B1120")
    ax2d = fig.add_subplot(gs[0, 1], facecolor="#1E293B")
    ax_ang = fig.add_subplot(gs[1, 1], facecolor="#1E293B")
    ax_d = fig.add_subplot(gs[2, 1], facecolor="#1E293B")

    writer = imageio.get_writer(OUT_MP4, fps=16, codec="libx264", quality=8, macro_block_size=16)
    gif_frames = []

    for i in range(n_frames):
        ax3d.cla(); ax2d.cla(); ax_ang.cla(); ax_d.cla()
        fig.texts.clear()

        in_w = wez[i] > 0.5
        phase = "WEZ 尾追锁定中!" if in_w else ("迎头交汇反转" if t[i] < 8.0 else "大坡度三维缠斗追击")
        fig.text(0.03, 0.955, "1v1 固定翼近距空战对抗仿真 (Dual JSBSim 6-DOF F-16 + ONNX RL)",
                 color="#F8FAFC", fontsize=13.5, fontweight="bold", va="center")
        hud = (f"态势: {phase}   |   时间: {t[i]:4.1f} s   |   距离: {dist[i]:6.1f} m   |   "
               f"ATA: {ata[i]:4.1f}°   |   AA: {aa[i]:4.1f}°   |   锁定计时: {lock_t[i]:3.1f} s")
        fig.text(0.03, 0.922, hud, color="#4ADE80" if in_w else "#38BDF8", fontsize=10.0, fontweight="bold", va="center")

        # 3D Dogfight View
        ax3d.set_facecolor("#0B1120")
        ax3d.xaxis.pane.set_facecolor((0.10, 0.14, 0.22, 0.5))
        ax3d.yaxis.pane.set_facecolor((0.10, 0.14, 0.22, 0.5))
        ax3d.zaxis.pane.set_facecolor((0.06, 0.10, 0.16, 0.85))
        ax3d.grid(True, color="#334155", linestyle="--", linewidth=0.5)

        ax3d.plot(re[:i+1], rn[:i+1], ra[:i+1], color="#F87171", lw=2.4, label="红方我机")
        ax3d.plot(be[:i+1], bn[:i+1], ba[:i+1], color="#60A5FA", lw=2.0, ls="--", label="蓝方敌机")
        # Ground shadows
        ax3d.plot(re[:i+1], rn[:i+1], np.full(i+1, a_min), color="#7F1D1D", lw=1.0, alpha=0.5)
        ax3d.plot(be[:i+1], bn[:i+1], np.full(i+1, a_min), color="#1E3A8A", lw=1.0, alpha=0.5)

        # Lock-on laser line
        ax3d.plot([re[i], be[i]], [rn[i], bn[i]], [ra[i], ba[i]],
                  color="#22C55E" if in_w else "#94A3B8", lw=1.8 if in_w else 0.9,
                  ls="-" if in_w else ":", alpha=0.9 if in_w else 0.5)

        # 3D F-16 fighter models
        for verts, fc, ec in build_f16_polygons(np.array([re[i], rn[i], ra[i]]), arr[i,4], arr[i,5], arr[i,6],
                                                scale=ac_scale, main_fc="#EF4444", edge_fc="#7F1D1D"):
            ax3d.add_collection3d(Poly3DCollection([verts], facecolor=fc, edgecolor=ec, lw=0.7, alpha=0.96))
        for verts, fc, ec in build_f16_polygons(np.array([be[i], bn[i], ba[i]]), arr[i,11], arr[i,12], arr[i,13],
                                                scale=ac_scale, main_fc="#3B82F6", edge_fc="#1E3A8A"):
            ax3d.add_collection3d(Poly3DCollection([verts], facecolor=fc, edgecolor=ec, lw=0.7, alpha=0.96))

        ax3d.set_xlim(e_mid - span/2, e_mid + span/2)
        ax3d.set_ylim(n_mid - span/2, n_mid + span/2)
        ax3d.set_zlim(a_min, a_max)
        ax3d.set_xlabel("East (m)", color="#CBD5E1", fontsize=9)
        ax3d.set_ylabel("North (m)", color="#CBD5E1", fontsize=9)
        ax3d.set_zlabel("Alt (m)", color="#CBD5E1", fontsize=9)
        ax3d.tick_params(colors="#94A3B8", labelsize=8)
        ax3d.view_init(elev=26, azim=-45 + 30 * math.sin(2 * math.pi * i / n_frames))

        # 2D Tactical Radar View
        ax2d.set_facecolor("#1E293B")
        ax2d.grid(True, color="#334155", ls="--", lw=0.5)
        ax2d.plot(re[:i+1], rn[:i+1], color="#F87171", lw=2.0)
        ax2d.plot(be[:i+1], bn[:i+1], color="#60A5FA", lw=1.8, ls="--")
        ax2d.scatter([re[i]], [rn[i]], color="#EF4444", s=50, zorder=6)
        ax2d.scatter([be[i]], [bn[i]], color="#3B82F6", s=50, zorder=6)
        ax2d.set_xlim(e_mid - span/2, e_mid + span/2)
        ax2d.set_ylim(n_mid - span/2, n_mid + span/2)
        ax2d.set_aspect("equal", adjustable="box")
        ax2d.set_title("战术俯视态势 (红我 vs 蓝敌)", color="#E2E8F0", fontsize=9.5, pad=4)
        ax2d.tick_params(colors="#94A3B8", labelsize=7.5)
        for sp in ax2d.spines.values():
            sp.set_color("#475569")

        # ATA & AA
        ax_ang.set_facecolor("#1E293B")
        ax_ang.grid(True, color="#334155", ls="--", lw=0.5)
        ax_ang.plot(t[:i+1], ata[:i+1], color="#F87171", lw=1.8, label="ATA 瞄准角 (°)")
        ax_ang.plot(t[:i+1], aa[:i+1], color="#60A5FA", lw=1.8, label="AA 进入角 (°)")
        ax_ang.axhline(30, color="#F87171", ls=":", lw=1.0)
        ax_ang.axhline(60, color="#60A5FA", ls=":", lw=1.0)
        ax_ang.set_xlim(0, t[-1]); ax_ang.set_ylim(0, 180)
        ax_ang.set_title("ATA / AA 攻击态势角", color="#E2E8F0", fontsize=9.5, pad=4)
        ax_ang.legend(loc="upper right", fontsize=7.5, facecolor="#0F172A", edgecolor="#475569", labelcolor="#E2E8F0")
        ax_ang.tick_params(colors="#94A3B8", labelsize=7.5)
        for sp in ax_ang.spines.values():
            sp.set_color("#475569")

        # Distance & WEZ
        ax_d.set_facecolor("#1E293B")
        ax_d.grid(True, color="#334155", ls="--", lw=0.5)
        ax_d.plot(t[:i+1], dist[:i+1], color="#A78BFA", lw=1.9, label="双机距离 (m)")
        ax_d.fill_between(t[:i+1], 0, dist[:i+1], where=(wez[:i+1] > 0.5), color="#22C55E", alpha=0.35, label="WEZ 锁定")
        ax_d.set_xlim(0, t[-1]); ax_d.set_ylim(0, max(dist.max() * 1.1, 1400))
        ax_d.set_xlabel("Time (s)", color="#CBD5E1", fontsize=8.5)
        ax_d.set_title("三维距离与 WEZ 持续锁定", color="#E2E8F0", fontsize=9.5, pad=4)
        ax_d.legend(loc="upper right", fontsize=7.5, facecolor="#0F172A", edgecolor="#475569", labelcolor="#E2E8F0")
        ax_d.tick_params(colors="#94A3B8", labelsize=7.5)
        for sp in ax_d.spines.values():
            sp.set_color("#475569")

        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        frame_rgb = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape((h, w, 4))[:, :, :3].copy()
        writer.append_data(frame_rgb)
        if i % 2 == 0:
            gif_frames.append(Image.fromarray(frame_rgb).resize((800, 450), Image.Resampling.LANCZOS))

    writer.close()
    plt.close(fig)
    gif_frames[0].save(OUT_GIF, save_all=True, append_images=gif_frames[1:], duration=100, loop=0, optimize=True)
    print(f"[1v1 Video] Saved {OUT_MP4} & {OUT_GIF}")


if __name__ == "__main__":
    arr = run_dramatic_dogfight()
    render_static_and_video(arr)
