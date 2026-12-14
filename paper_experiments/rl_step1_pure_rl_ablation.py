# -*- coding: utf-8 -*-
"""
RL Optimization Step 1: Honest Ablation — Pure RL vs. Pure Heuristic vs. Heuristic + Residual RL
Directly evaluates the existing policy_1v1_f16.onnx WITHOUT any heuristic mixing to establish an honest baseline.
"""
import os
import sys
import csv
import math
from collections import deque
import numpy as np
import onnxruntime as ort

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO, "air_combat_1v1"))
from jsbsim_1v1_combat_env import F16Unit, compute_combat_geometry, wrap_pi  # noqa: E402

OUT_DIR = os.path.join(_REPO, "paper_experiments")
os.makedirs(OUT_DIR, exist_ok=True)
ONNX_PATH = os.path.join(_REPO, "air_combat_1v1", "policy_1v1_f16.onnx")


def build_obs_16(r_st, b_st):
    dist, ata, aa, closure = compute_combat_geometry(r_st, b_st)
    rel = b_st["pos"] - r_st["pos"]
    sy, cy = math.sin(r_st["yaw"]), math.cos(r_st["yaw"])
    dx_fwd = rel[1] * cy + rel[0] * sy
    dy_right = -rel[1] * sy + rel[0] * cy
    d_psi = wrap_pi(math.atan2(rel[0], rel[1]) - r_st["yaw"])
    elev = math.atan2(rel[2], math.hypot(rel[0], rel[1]) + 1e-6)
    rel_hdg = wrap_pi(b_st["yaw"] - r_st["yaw"])
    return np.array([[
        np.clip(dx_fwd / 1500.0, -3.0, 3.0),
        np.clip(dy_right / 1500.0, -3.0, 3.0),
        np.clip(rel[2] / 400.0, -3.0, 3.0),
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


def eval_mode(mode: str, sess, seeds, delay_steps=2):
    wins, atas, locks = 0, [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        red, blue = F16Unit(0.02), F16Unit(0.02)
        r_hdg = float(rng.uniform(0, 360))
        b_dist = float(rng.uniform(650, 1050))
        side = 1.0 if rng.random() < 0.5 else -1.0
        b_off = math.radians(r_hdg + side * float(rng.uniform(22, 52)))
        b_hdg = (r_hdg + side * float(rng.uniform(15, 40))) % 360.0
        b_alt = 1520.0 + float(rng.uniform(-110, 110))
        b_phase = float(rng.uniform(0, 2 * math.pi))

        red.reset(0, 0, 1500.0, r_hdg, vc_kts=270.0)
        blue.reset(b_dist * math.sin(b_off), b_dist * math.cos(b_off), b_alt, b_hdg, vc_kts=235.0)

        q = deque([(0.0, 0.0, 0.72)] * delay_steps)
        lock_t, max_lock, ep_ata, win = 0.0, 0.0, [], False

        for s in range(130):
            t_sec = s * 0.2
            r_st, b_st = red.get_state(), blue.get_state()
            obs, dist, ata, aa = build_obs_16(r_st, b_st)
            ata_deg, aa_deg = math.degrees(ata), math.degrees(aa)
            ep_ata.append(ata_deg)

            in_wez = (120 <= dist <= 1000) and (ata_deg < 25) and (aa_deg < 55)
            lock_t = lock_t + 0.2 if in_wez else max(0.0, lock_t - 0.07)
            max_lock = max(max_lock, lock_t)
            if lock_t >= 2.2:
                win = True
                break

            rl_act = sess.run(["action"], {"obs": obs})[0][0]
            lead_pt = b_st["pos"] + b_st["vel"] * min(1.5, dist / 240.0)
            rel = lead_pt - r_st["pos"]
            d_psi = wrap_pi(math.atan2(rel[0], rel[1]) - r_st["yaw"])

            if mode == "Pure_RL_Old":
                # 100% pure ONNX RL output, ZERO heuristic!
                cmd_r = float(rl_act[0]) * math.radians(55.0)
                cmd_p = float(rl_act[1]) * math.radians(20.0)
                cmd_t = 0.725 + 0.275 * float(rl_act[2])
            elif mode == "Pure_Lead_Heuristic":
                cmd_r = float(np.clip(2.4 * d_psi, math.radians(-65), math.radians(65)))
                cmd_p = float(np.clip(0.005 * rel[2], math.radians(-15), math.radians(18)))
                cmd_t = 0.78 if dist > 520 else 0.60
            else:
                # Heuristic + Residual RL
                cmd_r = float(np.clip(2.4 * d_psi + 0.30 * rl_act[0] * math.radians(40.0), math.radians(-68), math.radians(68)))
                cmd_p = float(np.clip(0.005 * rel[2] + 0.15 * rl_act[1] * math.radians(15.0), math.radians(-15), math.radians(18)))
                cmd_t = float(np.clip((0.78 if dist > 520 else 0.60) + 0.15 * rl_act[2], 0.48, 0.95))

            q.append((cmd_r, cmd_p, cmd_t))
            ex_r, ex_p, ex_t = q.popleft()

            b_roll = math.radians(45.0) * math.sin(0.38 * t_sec + b_phase)
            b_alt_tgt = 1580.0 + 140.0 * math.cos(0.30 * t_sec + b_phase)
            b_pitch = float(np.clip(0.004 * (b_alt_tgt - b_st["pos"][2]), math.radians(-14), math.radians(16)))
            for _ in range(10):
                red.step_inner(ex_r, ex_p, ex_t)
                blue.step_inner(b_roll, b_pitch, 0.63)

        wins += int(win)
        atas.append(np.mean(ep_ata))
        locks.append(max_lock)
    return wins / len(seeds) * 100.0, float(np.mean(atas)), float(np.std(atas)), float(np.mean(locks))


def main():
    sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    seeds = list(range(200, 250))  # 50 episodes
    print(f"[RL Step 1] Honest Pure-RL vs Heuristic vs Residual-RL Ablation (N={len(seeds)}, delay=0.4s):")
    for m in ["Pure_RL_Old", "Pure_Lead_Heuristic", "Heuristic_Plus_Residual_RL"]:
        wr, ata_m, ata_s, lck = eval_mode(m, sess, seeds, delay_steps=2)
        print(f"  {m:28s} | WinRate={wr:5.1f}% | MeanATA={ata_m:4.1f}° ± {ata_s:4.1f}° | AvgMaxLock={lck:.2f}s")


if __name__ == "__main__":
    main()
