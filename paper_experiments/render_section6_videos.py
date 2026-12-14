# -*- coding: utf-8 -*-
"""
Render 3 HD MP4 + GIF Comparative Animations for Section 6 (Rigorous Paper Benchmarks):
  6.1) exp1_fair_ablation_demo.{mp4,gif}   : Identical-gain 3-way race on 3D Slalom (0.6s delay + 5m/s wind)
  6.2) exp3_astar_vs_apf_demo.{mp4,gif}    : Same random 3D obstacle scene (Reactive APF vs A*+B-Spline, same tracker)
  6.3) rl_v2_pure_combat_demo.{mp4,gif}    : 100% Pure RL v2 (NO heuristic!) vs Reactive Blue F-16 (0.4s delay)
"""
import os
import sys
import math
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
for _d in ("paper_experiments", "traj_planning_3d", "air_combat_1v1"):
    sys.path.insert(0, str(REPO / _d))

from exp1_fair_ablation import run_fair_trial, M_BASE, M_PREVIEW, M_PRED  # noqa: E402
from astar_bspline_mpc_benchmark import (  # noqa: E402
    generate_random_scene, simulate_fixedwing_flight, APF_METHOD, PLAN_METHOD)
from jsbsim_1v1_v2_env import JSBSim1v1CombatV2Env  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = str(REPO / "paper_experiments")
ONNX_V2 = str(REPO / "air_combat_1v1" / "policy_1v1_v2_pure_rl.onnx")
PURE_RL_TAG = "v2"  # set to "v3" (and ONNX_V2 to the v3 model) to render the reward-v3 policy


def draw_cylinder(ax, cx, cy, r, h, color="#EF4444", alpha=0.30):
    z = np.linspace(0, h, 5)
    theta = np.linspace(0, 2 * np.pi, 18)
    tg, zg = np.meshgrid(theta, z)
    ax.plot_surface(cx + r * np.cos(tg), cy + r * np.sin(tg), zg, color=color, alpha=alpha, lw=0, shade=True)


def render_6_1_fair_ablation():
    print("[6.1] Running strict identical-gain fair ablation (0.6s delay + 5m/s wind)...")
    methods = [M_BASE, M_PREVIEW, M_PRED]
    res = {m: run_fair_trial(m, delay_s=0.6, wind_mps=5.0, seed=1, duration=62.0) for m in methods}
    ref = res[M_PRED]["traj_ref"]
    n_tot = len(ref)
    t_full = np.arange(n_tot) * 0.04
    s0 = 150  # 6s
    n_frames = 140
    idxs = np.linspace(s0, n_tot - 1, n_frames).astype(int)

    colors = {M_BASE: "#F87171", M_PREVIEW: "#FBBF24", M_PRED: "#38BDF8"}
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#0B1120")
    gs = GridSpec(2, 2, width_ratios=[1.45, 1.0], height_ratios=[1.15, 0.85],
                  left=0.05, right=0.97, top=0.89, bottom=0.07, wspace=0.22, hspace=0.34)
    ax2d = fig.add_subplot(gs[:, 0], facecolor="#1E293B")
    ax_err = fig.add_subplot(gs[0, 1], facecolor="#1E293B")
    ax_bar = fig.add_subplot(gs[1, 1], facecolor="#1E293B")

    mp4 = os.path.join(OUT_DIR, "exp1_fair_ablation_demo.mp4")
    gif = os.path.join(OUT_DIR, "exp1_fair_ablation_demo.gif")
    writer = imageio.get_writer(mp4, fps=20, codec="libx264", quality=8, macro_block_size=16)
    g_frames = []

    for f_i, idx in enumerate(idxs):
        cur_t = t_full[idx]
        ax2d.cla(); ax_err.cla(); ax_bar.cla(); fig.texts.clear()

        rmses = {m: float(np.sqrt(np.mean(np.sum((res[m]["traj_act"][s0:idx+1] - ref[s0:idx+1])**2, axis=1)))) for m in methods}
        fig.text(0.03, 0.955, "6.1 严格控变量公平消融动画：同增益 (KP=0.25, KV=0.75) | 0.6s 延迟 + 5m/s 侧风",
                 color="#F8FAFC", fontsize=12.8, fontweight="bold", va="center")
        hud = (f"时间: {cur_t:4.1f} s   |   DF-Baseline: {rmses[M_BASE]:5.1f} m   |   "
               f"Fixed-Preview: {rmses[M_PREVIEW]:5.1f} m   |   Delay-Pred: {rmses[M_PRED]:5.1f} m")
        fig.text(0.03, 0.922, hud, color="#38BDF8", fontsize=10.0, fontweight="bold", va="center")

        # Left: Zoomed moving window along 3D Slalom (East-North)
        ax2d.set_facecolor("#1E293B"); ax2d.grid(True, color="#334155", ls="--", lw=0.5)
        ax2d.plot(ref[:, 0], ref[:, 1], color="#E2E8F0", ls="--", lw=1.8, alpha=0.8, label="参考 3D Slalom 轨迹")
        ax2d.scatter([ref[idx, 0]], [ref[idx, 1]], color="#FFFFFF", marker="*", s=200, zorder=9, label="当前参考点")
        for m in methods:
            tr = res[m]["traj_act"]
            ax2d.plot(tr[s0:idx+1, 0], tr[s0:idx+1, 1], color=colors[m], lw=2.5 if m == M_PRED else 1.8, label=m)
            ax2d.scatter([tr[idx, 0]], [tr[idx, 1]], color=colors[m], s=85, zorder=8)
        cx = ref[idx, 0]
        ax2d.set_xlim(max(0, cx - 550), cx + 280); ax2d.set_ylim(-230, 230)
        ax2d.set_xlabel("East (m)", color="#CBD5E1", fontsize=9); ax2d.set_ylabel("North (m)", color="#CBD5E1", fontsize=9)
        ax2d.set_title("跟随视角：三机同屏跟踪 3D 蛇形机动 (注意红线延迟过冲)", color="#E2E8F0", fontsize=10, pad=5)
        ax2d.legend(loc="upper left", fontsize=8.2, facecolor="#0F172A", edgecolor="#475569", labelcolor="#E2E8F0")
        ax2d.tick_params(colors="#94A3B8", labelsize=8)
        for sp in ax2d.spines.values():
            sp.set_color("#475569")

        # Top-Right: Live Error Curve
        ax_err.set_facecolor("#1E293B"); ax_err.grid(True, color="#334155", ls="--", lw=0.5)
        for m in methods:
            es = np.linalg.norm(res[m]["traj_act"][s0:idx+1] - ref[s0:idx+1], axis=1)
            ax_err.plot(t_full[s0:idx+1], es, color=colors[m], lw=2.1 if m == M_PRED else 1.5, label=m)
        ax_err.set_xlim(6.0, 62.0); ax_err.set_ylim(0, 125)
        ax_err.set_xlabel("Time (s)", color="#CBD5E1", fontsize=8.5); ax_err.set_ylabel("3D Error (m)", color="#CBD5E1", fontsize=8.5)
        ax_err.set_title("实时三维位置误差 (完全相同反馈增益)", color="#E2E8F0", fontsize=9.5, pad=4)
        ax_err.legend(loc="upper left", fontsize=7.5, facecolor="#0F172A", edgecolor="#475569", labelcolor="#E2E8F0")
        ax_err.tick_params(colors="#94A3B8", labelsize=7.5)
        for sp in ax_err.spines.values():
            sp.set_color("#475569")

        # Bottom-Right: Live RMSE Bars
        ax_bar.set_facecolor("#1E293B"); ax_bar.grid(True, axis="y", color="#334155", ls="--", lw=0.5)
        bars = ax_bar.bar(["DF-Base", "Fixed 0.4s", "Delay-Pred"], [rmses[m] for m in methods],
                          color=[colors[m] for m in methods], width=0.50, edgecolor="#E2E8F0", lw=0.8)
        for b, m in zip(bars, methods):
            ax_bar.text(b.get_x() + b.get_width()/2, rmses[m] + 2.5, f"{rmses[m]:.1f}m",
                        ha="center", va="bottom", color="#F8FAFC", fontsize=9.5, fontweight="bold")
        ax_bar.set_ylim(0, 95); ax_bar.set_ylabel("Cumulative RMSE (m)", color="#CBD5E1", fontsize=8.5)
        ax_bar.set_title("动态累计 RMSE 对比（预测器已知真实延迟）", color="#E2E8F0", fontsize=9.5, pad=4)
        ax_bar.tick_params(colors="#94A3B8", labelsize=8.5)
        for sp in ax_bar.spines.values():
            sp.set_color("#475569")

        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        fr = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape((h, w, 4))[:, :, :3].copy()
        writer.append_data(fr)
        if f_i % 2 == 0:
            g_frames.append(Image.fromarray(fr).resize((800, 450), Image.Resampling.LANCZOS))

    writer.close(); plt.close(fig)
    g_frames[0].save(gif, save_all=True, append_images=g_frames[1:], duration=100, loop=0, optimize=True)
    print(f"[6.1] Saved {mp4} & {gif}")


def render_6_2_astar_vs_apf():
    print("[6.2] Finding a scene where the two reference generators differ (same tracker)...")
    chosen = fallback = None
    for s in range(50):
        st, gl, obs = generate_random_scene(500 + s)
        ra = simulate_fixedwing_flight(APF_METHOD, st, gl, obs, delay_s=0.3, wind_mps=4.0, seed=s)
        rp = simulate_fixedwing_flight(PLAN_METHOD, st, gl, obs, delay_s=0.3, wind_mps=4.0, seed=s)
        if fallback is None:
            fallback = (st, gl, obs, ra, rp)
        if rp["success"] and ra["collided"] and len(ra["traj"]) > 180:
            chosen = (st, gl, obs, ra, rp)
            break
    if chosen is None:
        print("  No scene with APF collision and planner success; rendering scene 0 as-is.")
        chosen = fallback
    st, gl, obs, ra, rp = chosen
    print(f"  Scene outcome: APF success={ra['success']} collided={ra['collided']} | "
          f"A*+BS success={rp['success']} collided={rp['collided']} plan_failed={rp['plan_failed']}")
    ta, tp = ra["traj"], rp["traj"]
    sp_pts = rp["spline"]
    n_max = max(len(ta), len(tp))
    n_frames = 140
    idxs = np.linspace(0, n_max - 1, n_frames).astype(int)

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#0B1120")
    gs = GridSpec(2, 2, width_ratios=[1.45, 1.0], height_ratios=[1.2, 0.8],
                  left=0.04, right=0.97, top=0.89, bottom=0.07, wspace=0.20, hspace=0.32)
    ax3d = fig.add_subplot(gs[:, 0], projection="3d", facecolor="#0B1120")
    ax2d = fig.add_subplot(gs[0, 1], facecolor="#1E293B")
    ax_clr = fig.add_subplot(gs[1, 1], facecolor="#1E293B")

    mp4 = os.path.join(OUT_DIR, "exp3_astar_vs_apf_demo.mp4")
    gif = os.path.join(OUT_DIR, "exp3_astar_vs_apf_demo.gif")
    writer = imageio.get_writer(mp4, fps=20, codec="libx264", quality=8, macro_block_size=16)
    g_frames = []
    th = np.linspace(0, 2 * np.pi, 32)

    # Precompute clearance series
    def clr_series(tr):
        out = []
        for p in tr:
            out.append(min(math.hypot(p[0]-ox, p[1]-oy)-rad for ox, oy, rad, _ in obs))
        return np.array(out)
    ca, cp = clr_series(ta), clr_series(tp)

    for f_i, idx in enumerate(idxs):
        ia = min(idx, len(ta) - 1)
        ip = min(idx, len(tp) - 1)
        apf_crashed = (ia == len(ta) - 1) and ra["collided"]
        pro_done = (ip == len(tp) - 1) and rp["success"]

        ax3d.cla(); ax2d.cla(); ax_clr.cla(); fig.texts.clear()
        fig.text(0.03, 0.955, "6.2 随机障碍场同屏对比：Reactive APF vs. A* + B样条（同一延迟预测跟踪律）",
                 color="#F8FAFC", fontsize=13.0, fontweight="bold", va="center")
        s_a = "已碰撞" if apf_crashed else f"裕度 {ca[ia]:4.1f}m"
        s_p = "抵达终点" if pro_done else f"裕度 {cp[ip]:4.1f}m"
        hud = f"时间: {idx*0.04:4.1f} s   |   Reactive APF: {s_a}   |   A*+B-Spline: {s_p}"
        fig.text(0.03, 0.922, hud, color="#4ADE80" if pro_done else "#38BDF8", fontsize=10.0, fontweight="bold", va="center")

        # 3D View
        ax3d.set_facecolor("#0B1120")
        ax3d.xaxis.pane.set_facecolor((0.10, 0.14, 0.22, 0.5))
        ax3d.yaxis.pane.set_facecolor((0.10, 0.14, 0.22, 0.5))
        ax3d.zaxis.pane.set_facecolor((0.06, 0.10, 0.16, 0.85))
        ax3d.grid(True, color="#334155", ls="--", lw=0.5)
        for ox, oy, rad, h in obs:
            draw_cylinder(ax3d, ox, oy, rad, h, color="#EF4444", alpha=0.28)
        if sp_pts is not None:
            ax3d.plot(sp_pts[:, 0], sp_pts[:, 1], sp_pts[:, 2], color="#4ADE80", ls=":", lw=1.6, label="A*+B样条全局规划")
        ax3d.plot(ta[:ia+1, 0], ta[:ia+1, 1], ta[:ia+1, 2], color="#F87171", ls="--", lw=2.0, label="Reactive APF")
        ax3d.plot(tp[:ip+1, 0], tp[:ip+1, 1], tp[:ip+1, 2], color="#38BDF8", lw=2.6, label="A*+B-Spline")
        ax3d.scatter([ta[ia, 0]], [ta[ia, 1]], [ta[ia, 2]], color="#EF4444", marker="X" if apf_crashed else "o", s=110 if apf_crashed else 65, zorder=9)
        ax3d.scatter([tp[ip, 0]], [tp[ip, 1]], [tp[ip, 2]], color="#38BDF8", s=75, zorder=9)
        ax3d.scatter([gl[0]], [gl[1]], [gl[2]], color="#FACC15", marker="*", s=220, zorder=9)
        ax3d.set_xlim(-30, 510); ax3d.set_ylim(-200, 200); ax3d.set_zlim(0, 140)
        ax3d.set_xlabel("East (m)", color="#CBD5E1", fontsize=9); ax3d.set_ylabel("North (m)", color="#CBD5E1", fontsize=9); ax3d.set_zlabel("Alt (m)", color="#CBD5E1", fontsize=9)
        ax3d.tick_params(colors="#94A3B8", labelsize=8)
        ax3d.legend(loc="upper left", fontsize=8, facecolor="#0F172A", edgecolor="#475569", labelcolor="#E2E8F0")
        ax3d.view_init(elev=30, azim=-62 + 22 * math.sin(2 * math.pi * f_i / n_frames))

        # 2D Map
        ax2d.set_facecolor("#1E293B"); ax2d.grid(True, color="#334155", ls="--", lw=0.5)
        for ox, oy, rad, _ in obs:
            ax2d.fill(ox + rad * np.cos(th), oy + rad * np.sin(th), color="#EF4444", alpha=0.35)
            ax2d.plot(ox + rad * np.cos(th), oy + rad * np.sin(th), color="#FCA5A5", lw=0.9)
        if sp_pts is not None:
            ax2d.plot(sp_pts[:, 0], sp_pts[:, 1], color="#4ADE80", ls=":", lw=1.4)
        ax2d.plot(ta[:ia+1, 0], ta[:ia+1, 1], color="#F87171", ls="--", lw=1.8)
        ax2d.plot(tp[:ip+1, 0], tp[:ip+1, 1], color="#38BDF8", lw=2.3)
        ax2d.scatter([ta[ia, 0]], [ta[ia, 1]], color="#EF4444", marker="X" if apf_crashed else "o", s=95 if apf_crashed else 45, zorder=8)
        ax2d.scatter([tp[ip, 0]], [tp[ip, 1]], color="#38BDF8", s=55, zorder=8)
        ax2d.scatter([gl[0]], [gl[1]], color="#FACC15", marker="*", s=140, zorder=8)
        ax2d.set_xlim(-30, 510); ax2d.set_ylim(-200, 200); ax2d.set_aspect("equal", adjustable="box")
        ax2d.set_title("俯视绕障对比 (红 X = APF 撞柱失败)", color="#E2E8F0", fontsize=9.5, pad=4)
        ax2d.tick_params(colors="#94A3B8", labelsize=7.5)
        for sp in ax2d.spines.values():
            sp.set_color("#475569")

        # Clearance curve
        ax_clr.set_facecolor("#1E293B"); ax_clr.grid(True, color="#334155", ls="--", lw=0.5)
        ax_clr.plot(np.arange(ia+1)*0.04, ca[:ia+1], color="#F87171", ls="--", lw=1.8, label="Reactive APF 裕度")
        ax_clr.plot(np.arange(ip+1)*0.04, cp[:ip+1], color="#38BDF8", lw=2.2, label="A*+B-Spline 裕度")
        ax_clr.axhline(0.0, color="#EF4444", ls="-", lw=1.2, label="碰撞红线 (0m)")
        ax_clr.set_xlim(0, n_max*0.04); ax_clr.set_ylim(-8, 75)
        ax_clr.set_xlabel("Time (s)", color="#CBD5E1", fontsize=8.5); ax_clr.set_ylabel("Clearance (m)", color="#CBD5E1", fontsize=8.5)
        ax_clr.set_title("实时最小障碍物安全裕度对比", color="#E2E8F0", fontsize=9.5, pad=4)
        ax_clr.legend(loc="upper right", fontsize=7.5, facecolor="#0F172A", edgecolor="#475569", labelcolor="#E2E8F0")
        ax_clr.tick_params(colors="#94A3B8", labelsize=7.5)
        for sp in ax_clr.spines.values():
            sp.set_color("#475569")

        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        fr = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape((h, w, 4))[:, :, :3].copy()
        writer.append_data(fr)
        if f_i % 2 == 0:
            g_frames.append(Image.fromarray(fr).resize((800, 450), Image.Resampling.LANCZOS))

    writer.close(); plt.close(fig)
    g_frames[0].save(gif, save_all=True, append_images=g_frames[1:], duration=100, loop=0, optimize=True)
    print(f"[6.2] Saved {mp4} & {gif}")


def render_6_3_pure_rl_v2():
    print(f"[6.3] Finding winning 100% Pure RL {PURE_RL_TAG} episode vs Reactive Blue F-16 (0.4s delay)...")
    sess = ort.InferenceSession(ONNX_V2, providers=["CPUExecutionProvider"])
    env = JSBSim1v1CombatV2Env(max_steps=150, delay_steps_range=(2, 2), opponent_pool=[])

    best_tr = None
    for seed in range(1000, 1060):
        obs, _ = env.reset(seed=seed)
        tr = []
        for s in range(150):
            act = sess.run(["action"], {"obs": obs.reshape(1, -1).astype(np.float32)})[0][0]
            obs, r, term, trunc, info = env.step(act)
            rs, bs = env.red.get_state(), env.blue.get_state()
            tr.append([
                (s+1)*0.2, rs["pos"][0], rs["pos"][1], rs["pos"][2],
                bs["pos"][0], bs["pos"][1], bs["pos"][2],
                info["dist"], info["ata_deg"], info["aa_deg"], info["red_lock"]
            ])
            if term or trunc:
                break
        if info["outcome"] == "win" and len(tr) >= 35:
            best_tr = np.array(tr)
            print(f"  Selected winning seed={seed}, duration={best_tr[-1,0]:.1f}s, frames={len(best_tr)}")
            break

    if best_tr is None:
        # Fallback: pick longest win
        for seed in range(1000, 1100):
            obs, _ = env.reset(seed=seed)
            tr = []
            for s in range(150):
                act = sess.run(["action"], {"obs": obs.reshape(1, -1).astype(np.float32)})[0][0]
                obs, r, term, trunc, info = env.step(act)
                rs, bs = env.red.get_state(), env.blue.get_state()
                tr.append([(s+1)*0.2, rs["pos"][0], rs["pos"][1], rs["pos"][2],
                           bs["pos"][0], bs["pos"][1], bs["pos"][2],
                           info["dist"], info["ata_deg"], info["aa_deg"], info["red_lock"]])
                if term or trunc:
                    break
            if info["outcome"] == "win":
                best_tr = np.array(tr)
                break

    arr = best_tr
    t = arr[:, 0]
    re, rn, ra = arr[:, 1], arr[:, 2], arr[:, 3]
    be, bn, ba = arr[:, 4], arr[:, 5], arr[:, 6]
    dist, ata, aa, lck = arr[:, 7], arr[:, 8], arr[:, 9], arr[:, 10]

    all_e, all_n = np.concatenate([re, be]), np.concatenate([rn, bn])
    span = max(all_e.max() - all_e.min(), all_n.max() - all_n.min(), 900.0) + 200
    em, nm = (all_e.max() + all_e.min()) / 2, (all_n.max() + all_n.min()) / 2
    a_min, a_max = min(ra.min(), ba.min()) - 80, max(ra.max(), ba.max()) + 100

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#0B1120")
    gs = GridSpec(2, 2, width_ratios=[1.45, 1.0], height_ratios=[1.0, 1.0],
                  left=0.04, right=0.97, top=0.89, bottom=0.07, wspace=0.22, hspace=0.34)
    ax3d = fig.add_subplot(gs[:, 0], projection="3d", facecolor="#0B1120")
    ax_ang = fig.add_subplot(gs[0, 1], facecolor="#1E293B")
    ax_lck = fig.add_subplot(gs[1, 1], facecolor="#1E293B")

    mp4 = os.path.join(OUT_DIR, f"rl_{PURE_RL_TAG}_pure_combat_demo.mp4")
    gif = os.path.join(OUT_DIR, f"rl_{PURE_RL_TAG}_pure_combat_demo.gif")
    writer = imageio.get_writer(mp4, fps=12, codec="libx264", quality=8, macro_block_size=16)
    g_frames = []

    for i in range(len(arr)):
        ax3d.cla(); ax_ang.cla(); ax_lck.cla(); fig.texts.clear()
        in_w = (120 <= dist[i] <= 1000) and (ata[i] < 25) and (aa[i] < 55)
        fig.text(0.03, 0.955, f"6.3 100% 纯 RL {PURE_RL_TAG} (零启发式 + 4帧历史 + PFSP) 对阵反应式防御蓝机 (0.4s 延迟)",
                 color="#F8FAFC", fontsize=12.6, fontweight="bold", va="center")
        hud = (f"时间: {t[i]:4.1f} s   |   距离: {dist[i]:5.1f} m   |   ATA: {ata[i]:4.1f}°   |   "
               f"AA: {aa[i]:4.1f}°   |   WEZ 锁定: {lck[i]:3.1f} / 2.2 s")
        fig.text(0.03, 0.922, hud, color="#4ADE80" if in_w else "#38BDF8", fontsize=10.0, fontweight="bold", va="center")

        ax3d.set_facecolor("#0B1120")
        ax3d.xaxis.pane.set_facecolor((0.10, 0.14, 0.22, 0.5))
        ax3d.yaxis.pane.set_facecolor((0.10, 0.14, 0.22, 0.5))
        ax3d.zaxis.pane.set_facecolor((0.06, 0.10, 0.16, 0.85))
        ax3d.grid(True, color="#334155", ls="--", lw=0.5)
        ax3d.plot(re[:i+1], rn[:i+1], ra[:i+1], color="#38BDF8", lw=2.5, label=f"红方: 纯 RL {PURE_RL_TAG} (ONNX 零启发式)")
        ax3d.plot(be[:i+1], bn[:i+1], ba[:i+1], color="#F87171", lw=2.0, ls="--", label="蓝方: 反应式破拆防御对手")
        ax3d.scatter([re[i]], [rn[i]], [ra[i]], color="#38BDF8", s=85, zorder=8)
        ax3d.scatter([be[i]], [bn[i]], [ba[i]], color="#F87171", s=85, zorder=8)
        ax3d.plot([re[i], be[i]], [rn[i], bn[i]], [ra[i], ba[i]],
                  color="#22C55E" if in_w else "#64748B", lw=2.0 if in_w else 0.9, ls="-" if in_w else ":")
        ax3d.set_xlim(em - span/2, em + span/2); ax3d.set_ylim(nm - span/2, nm + span/2); ax3d.set_zlim(a_min, a_max)
        ax3d.set_xlabel("East (m)", color="#CBD5E1", fontsize=9); ax3d.set_ylabel("North (m)", color="#CBD5E1", fontsize=9); ax3d.set_zlabel("Alt (m)", color="#CBD5E1", fontsize=9)
        ax3d.tick_params(colors="#94A3B8", labelsize=8)
        ax3d.legend(loc="upper left", fontsize=8.2, facecolor="#0F172A", edgecolor="#475569", labelcolor="#E2E8F0")
        ax3d.view_init(elev=26, azim=-48 + 24 * math.sin(2 * math.pi * i / len(arr)))

        ax_ang.set_facecolor("#1E293B"); ax_ang.grid(True, color="#334155", ls="--", lw=0.5)
        ax_ang.plot(t[:i+1], ata[:i+1], color="#38BDF8", lw=2.0, label="ATA 瞄准角 (°)")
        ax_ang.plot(t[:i+1], aa[:i+1], color="#FBBF24", lw=1.8, label="AA 进入角 (°)")
        ax_ang.axhline(25, color="#22C55E", ls=":", lw=1.2)
        ax_ang.set_xlim(0, t[-1]); ax_ang.set_ylim(0, 120)
        ax_ang.set_title("纯神经网络输出下的 ATA / AA 收敛", color="#E2E8F0", fontsize=9.5, pad=4)
        ax_ang.legend(loc="upper right", fontsize=7.8, facecolor="#0F172A", edgecolor="#475569", labelcolor="#E2E8F0")
        ax_ang.tick_params(colors="#94A3B8", labelsize=7.5)
        for sp in ax_ang.spines.values():
            sp.set_color("#475569")

        ax_lck.set_facecolor("#1E293B"); ax_lck.grid(True, color="#334155", ls="--", lw=0.5)
        ax_lck.plot(t[:i+1], lck[:i+1], color="#4ADE80", lw=2.2, label="WEZ 持续锁定计时 (s)")
        ax_lck.axhline(2.2, color="#FACC15", ls="--", lw=1.4, label="胜出锁定阈值 (2.2 s)")
        ax_lck.set_xlim(0, t[-1]); ax_lck.set_ylim(0, 2.6)
        ax_lck.set_xlabel("Time (s)", color="#CBD5E1", fontsize=8.5); ax_lck.set_ylabel("Lock Time (s)", color="#CBD5E1", fontsize=8.5)
        ax_lck.set_title("0.4s 延迟下纯 RL 锁定胜出过程", color="#E2E8F0", fontsize=9.5, pad=4)
        ax_lck.legend(loc="upper left", fontsize=7.8, facecolor="#0F172A", edgecolor="#475569", labelcolor="#E2E8F0")
        ax_lck.tick_params(colors="#94A3B8", labelsize=7.5)
        for sp in ax_lck.spines.values():
            sp.set_color("#475569")

        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        fr = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape((h, w, 4))[:, :, :3].copy()
        writer.append_data(fr)
        g_frames.append(Image.fromarray(fr).resize((800, 450), Image.Resampling.LANCZOS))

    writer.close(); plt.close(fig)
    g_frames[0].save(gif, save_all=True, append_images=g_frames[1:], duration=100, loop=0, optimize=True)
    print(f"[6.3] Saved {mp4} & {gif}")


if __name__ == "__main__":
    render_6_1_fair_ablation()
    render_6_2_astar_vs_apf()
    render_6_3_pure_rl_v2()
