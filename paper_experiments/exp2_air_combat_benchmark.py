# -*- coding: utf-8 -*-
"""
Paper Experiment 2 (revised): 1v1 air-combat benchmark, SITL (0.0 s) vs HITL (0.6 s) delay.

What changed vs the earlier version and why:
  - The old "PPO-DR (ONNX)" entry was a lead-pursuit law with larger gain (2.6 vs 2.2),
    wider bank limit (68 vs 62 deg), knowledge of the true delay in its lead time, plus a
    small RL residual. Its win rate could not be attributed to RL. It is removed.
  - The RL entry is now the v1 PPO policy (policy_1v1_f16.onnx) acting ALONE through the
    v1 environment's own observation and action mapping (build_obs_v1 / map_action_v1).
  - PurePursuit and LeadPursuit share the same gains, limits, pitch and throttle laws; they
    differ only in aiming at the current vs. the predicted (lead) position. No policy is told
    the delay.
  - Two opponents: the scripted S-weave the v1 policy was trained against, and the reactive
    Blue from the v2 environment (break turns, counter-pursuit). Blue can win under the
    reactive opponent.
  - N = 100 random initial states per cell; outcomes reported as win / loss / crash / draw;
    win-rate tests use Fisher's exact test, ATA tests use Welch's t-test.

Outputs (paper_experiments/): exp2_combat_table.csv, exp2_combat_benchmark.png
"""
import csv
import math
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "air_combat_1v1"))
from jsbsim_1v1_combat_env import (  # noqa: E402
    F16Unit, compute_combat_geometry, wrap_pi, build_obs_v1, map_action_v1, LOCK_WIN_S)
from jsbsim_1v1_v2_env import reactive_blue_action, map_action_v2  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = str(REPO / "paper_experiments")
os.makedirs(OUT_DIR, exist_ok=True)
ONNX_PATH = str(REPO / "air_combat_1v1" / "policy_1v1_f16.onnx")
CSV_OUT = os.path.join(OUT_DIR, "exp2_combat_table.csv")
PNG_OUT = os.path.join(OUT_DIR, "exp2_combat_benchmark.png")

POLICIES = ["PurePursuit", "LeadPursuit", "PPO v1 (pure ONNX)"]
OPPONENTS = ["scripted_weave", "reactive"]
REGIMES = [("SITL (0.0s)", 0), ("HITL (0.6s)", 3)]
MAX_STEPS = 130  # 26 s at 5 Hz

# Shared heuristic gains (identical for PurePursuit and LeadPursuit)
K_ROLL = 2.2
ROLL_LIM = math.radians(62.0)
K_PITCH = 0.0045
PITCH_LIM = (math.radians(-14.0), math.radians(16.0))


def build_obs(r_st, b_st):
    """Legacy alias kept for render_paper_exp_videos.py: (1, 16) obs + geometry."""
    obs, dist, ata, aa = build_obs_v1(r_st, b_st)
    return obs[None, :], dist, ata, aa


def heuristic_command(r_st, b_st, dist, lead: bool):
    aim = b_st["pos"] + b_st["vel"] * min(1.3, dist / 250.0) if lead else b_st["pos"]
    rel = aim - r_st["pos"]
    d_psi = wrap_pi(math.atan2(rel[0], rel[1]) - r_st["yaw"])
    cmd_r = float(np.clip(K_ROLL * d_psi, -ROLL_LIM, ROLL_LIM))
    cmd_p = float(np.clip(K_PITCH * rel[2], *PITCH_LIM))
    cmd_t = 0.76 if dist > 550 else 0.62
    return cmd_r, cmd_p, cmd_t


def wez(dist, ata_deg, aa_deg):
    return (120.0 <= dist <= 1000.0) and (ata_deg < 25.0) and (aa_deg < 55.0)


def run_episode(policy_name: str, opponent: str, sess, delay_steps: int, seed: int):
    rng = np.random.default_rng(seed)
    dt_sim, substeps = 0.02, 10
    dt_ctrl = dt_sim * substeps

    red, blue = F16Unit(dt_sim), F16Unit(dt_sim)
    r_hdg = float(rng.uniform(0.0, 360.0))
    b_dist = float(rng.uniform(650.0, 1050.0))
    side = 1.0 if rng.random() < 0.5 else -1.0
    b_off = math.radians(r_hdg + side * float(rng.uniform(22.0, 52.0)))
    b_hdg = (r_hdg + side * float(rng.uniform(15.0, 40.0))) % 360.0
    b_alt = 1520.0 + float(rng.uniform(-110.0, 110.0))
    b_phase = float(rng.uniform(0.0, 2.0 * math.pi))
    red.reset(0.0, 0.0, 1500.0, r_hdg, vc_kts=270.0)
    blue.reset(b_dist * math.sin(b_off), b_dist * math.cos(b_off), b_alt, b_hdg, vc_kts=235.0)

    q_cmd = deque([(0.0, 0.0, 0.72)] * delay_steps)
    red_lock = blue_lock = max_lock = 0.0
    ata_list, infer_ms = [], []
    outcome = "draw"

    for s in range(MAX_STEPS):
        t_sec = s * dt_ctrl
        r_st, b_st = red.get_state(), blue.get_state()
        obs, dist, ata, aa = build_obs_v1(r_st, b_st)
        ata_deg, aa_deg = math.degrees(ata), math.degrees(aa)
        ata_list.append(ata_deg)
        _, _, b_ata, b_aa = compute_combat_geometry(b_st, r_st)

        red_lock = red_lock + dt_ctrl if wez(dist, ata_deg, aa_deg) else max(0.0, red_lock - 0.35 * dt_ctrl)
        blue_lock = (blue_lock + dt_ctrl if wez(dist, math.degrees(b_ata), math.degrees(b_aa))
                     else max(0.0, blue_lock - 0.35 * dt_ctrl))
        max_lock = max(max_lock, red_lock)
        if red_lock >= LOCK_WIN_S - 1e-9:
            outcome = "win"
            break
        if blue_lock >= LOCK_WIN_S - 1e-9:
            outcome = "loss"
            break
        if r_st["pos"][2] < 350.0 or r_st["pos"][2] > 3500.0 or r_st["airspeed"] < 70.0:
            outcome = "crash"
            break

        if policy_name == "PPO v1 (pure ONNX)":
            t0 = time.perf_counter()
            act = sess.run(["action"], {"obs": obs[None, :]})[0][0]
            infer_ms.append((time.perf_counter() - t0) * 1000.0)
            cmd = map_action_v1(act)
        else:
            cmd = heuristic_command(r_st, b_st, dist, lead=(policy_name == "LeadPursuit"))

        q_cmd.append(cmd)
        ex_r, ex_p, ex_t = q_cmd.popleft()

        if opponent == "reactive":
            b_r, b_p, b_t = map_action_v2(reactive_blue_action(b_st, r_st, t_sec))
        else:
            b_r = math.radians(48.0) * math.sin(0.38 * t_sec + b_phase)
            b_alt_tgt = 1580.0 + 150.0 * math.cos(0.30 * t_sec + b_phase)
            b_p = float(np.clip(0.004 * (b_alt_tgt - b_st["pos"][2]), math.radians(-14), math.radians(16)))
            b_t = 0.63

        for _ in range(substeps):
            red.step_inner(ex_r, ex_p, ex_t)
            blue.step_inner(b_r, b_p, b_t)

    return {
        "outcome": outcome,
        "win": outcome == "win",
        "max_lock": max_lock,
        "mean_ata": float(np.mean(ata_list)),
        "infer_ms": float(np.mean(infer_ms)) if infer_ms else float("nan"),
    }


def fisher_p(a, b):
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    return stats.fisher_exact([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])[1]


def main():
    sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    seeds = list(range(100, 200))  # N = 100 per cell
    results = {}
    rows = []
    print(f"[Exp 2] {len(seeds)} episodes x {len(POLICIES)} policies x {len(OPPONENTS)} opponents "
          f"x {len(REGIMES)} delay regimes ...")
    for opp in OPPONENTS:
        for r_name, d_steps in REGIMES:
            for p in POLICIES:
                eps = [run_episode(p, opp, sess, d_steps, s) for s in seeds]
                results[(opp, r_name, p)] = eps
            lead = results[(opp, r_name, "LeadPursuit")]
            for p in POLICIES:
                eps = results[(opp, r_name, p)]
                oc = [e["outcome"] for e in eps]
                wins = [e["win"] for e in eps]
                atas = np.array([e["mean_ata"] for e in eps])
                locks = np.array([e["max_lock"] for e in eps])
                if p == "LeadPursuit":
                    p_w = p_a = "-"
                else:
                    p_w = f"{fisher_p(wins, [e['win'] for e in lead]):.3e}"
                    p_a = f"{stats.ttest_ind(atas, [e['mean_ata'] for e in lead], equal_var=False).pvalue:.3e}"
                im = np.nanmean([e["infer_ms"] for e in eps]) if p.startswith("PPO") else float("nan")
                pct = {k: 100.0 * oc.count(k) / len(oc) for k in ("win", "loss", "crash", "draw")}
                rows.append([opp, r_name, p, len(eps), f"{pct['win']:.1f}%", f"{pct['loss']:.1f}%",
                             f"{pct['crash']:.1f}%", f"{pct['draw']:.1f}%",
                             f"{locks.mean():.2f} ± {locks.std(ddof=1):.2f}",
                             f"{atas.mean():.1f} ± {atas.std(ddof=1):.1f}", p_w, p_a,
                             "-" if np.isnan(im) else f"{im:.4f}"])
                print(f"  {opp:14s} | {r_name:11s} | {p:20s} | Win={pct['win']:5.1f}% Loss={pct['loss']:4.1f}% "
                      f"Crash={pct['crash']:4.1f}% Draw={pct['draw']:4.1f}% | ATA={atas.mean():4.1f}° | "
                      f"p_win vs Lead={p_w}")

    with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Opponent", "Regime", "Policy", "Episodes", "Win", "Loss", "Crash", "Draw",
                    "Max_WEZ_Lock_s", "Mean_ATA_deg", "p_vs_Lead_Win_Fisher", "p_vs_Lead_ATA_Welch",
                    "Infer_Time_ms"])
        w.writerows(rows)
    print(f"[Exp 2] Saved table to {CSV_OUT}")

    fig, axs = plt.subplots(1, len(OPPONENTS), figsize=(13.0, 4.4), dpi=200)
    colors = ["#94A3B8", "#F59E0B", "#0284C7"]
    x = np.arange(len(REGIMES))
    width = 0.25
    for ax, opp in zip(axs, OPPONENTS):
        for i, p in enumerate(POLICIES):
            vals = [100.0 * np.mean([e["win"] for e in results[(opp, rn, p)]]) for rn, _ in REGIMES]
            bars = ax.bar(x + (i - 1) * width, vals, width, label=p, color=colors[i], edgecolor="#1E293B", lw=0.8)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels([rn for rn, _ in REGIMES])
        ax.set_ylim(0, 115)
        ax.set_ylabel("Win Rate (%)")
        ax.set_title(f"对手: {'固定蛇形脚本' if opp == 'scripted_weave' else '反应式蓝机'} (N={len(seeds)})")
        ax.grid(True, axis="y", ls="--", alpha=0.45)
        ax.legend(fontsize=8, loc="upper right")
    plt.tight_layout()
    plt.savefig(PNG_OUT, dpi=200)
    plt.close(fig)
    print(f"[Exp 2] Saved figure to {PNG_OUT}")


if __name__ == "__main__":
    main()
