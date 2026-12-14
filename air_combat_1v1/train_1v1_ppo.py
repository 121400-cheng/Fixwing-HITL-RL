# -*- coding: utf-8 -*-
"""
Train 1v1 F-16 Air Combat PPO agent on JSBSim1v1CombatEnv, export to ONNX, and plot 3D dogfight results.
"""
import os
import time
import math
import csv
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from jsbsim_1v1_combat_env import JSBSim1v1CombatEnv

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_ZIP = os.path.join(OUT_DIR, "ppo_1v1_f16.zip")
ONNX_PATH = os.path.join(OUT_DIR, "policy_1v1_f16.onnx")
EVAL_PNG = os.path.join(OUT_DIR, "dogfight_1v1_eval.png")
LOG_CSV = os.path.join(OUT_DIR, "dogfight_1v1_log.csv")


class OnnxActor(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.mlp_extractor = policy.mlp_extractor
        self.action_net = policy.action_net

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        latent_pi, _ = self.mlp_extractor(obs)
        return torch.clamp(self.action_net(latent_pi), -1.0, 1.0)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    vec_env = DummyVecEnv([lambda: JSBSim1v1CombatEnv(max_steps=200, domain_rand=True) for _ in range(4)])

    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        policy_kwargs=dict(net_arch=[128, 128]),
        verbose=0,
        seed=42,
    )

    total_steps = 120_000
    print(f"[1v1 Train] Starting PPO on 4x Dual-F16 JSBSim for {total_steps:,} steps...")
    t0 = time.time()
    model.learn(total_timesteps=total_steps)
    dt = time.time() - t0
    print(f"[1v1 Train] Finished {total_steps:,} steps in {dt:.1f}s ({total_steps/dt:.0f} steps/s)")
    model.save(MODEL_ZIP)

    # Export ONNX
    actor = OnnxActor(model.policy).to("cpu").eval()
    torch.onnx.export(
        actor, torch.zeros((1, 16), dtype=torch.float32), ONNX_PATH,
        export_params=True, opset_version=17, do_constant_folding=True,
        input_names=["obs"], output_names=["action"], dynamo=False,
    )
    print(f"[1v1 Export] Saved {ONNX_PATH}")

    # Evaluate 10 episodes for win rate + record best showcase episode
    sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    eval_env = JSBSim1v1CombatEnv(max_steps=250, domain_rand=False)
    wins = 0
    best_hist = None

    for ep in range(6):
        obs, info = eval_env.reset(seed=100 + ep)
        hist = []
        for s in range(250):
            act = sess.run(["action"], {"obs": obs.reshape(1, -1).astype(np.float32)})[0][0]
            obs, r, term, trunc, info = eval_env.step(act)
            rp, bp = info["red"]["pos"], info["blue"]["pos"]
            hist.append([
                (s + 1) * eval_env.dt_ctrl,
                rp[0], rp[1], rp[2], bp[0], bp[1], bp[2],
                info["dist"], info["ata_deg"], info["aa_deg"],
                1 if info["in_wez"] else 0, info["lock_time"]
            ])
            if term or trunc:
                break
        if info["win"]:
            wins += 1
            if best_hist is None:
                best_hist = hist
        if best_hist is None and ep == 5:
            best_hist = hist

    print(f"[1v1 Eval] Win rate: {wins}/6 ({wins/6*100:.1f}%) | Showcase length: {len(best_hist)*0.2:.1f}s")

    with open(LOG_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "re", "rn", "ra", "be", "bn", "ba", "dist", "ata_deg", "aa_deg", "in_wez", "lock_time"])
        w.writerows(best_hist)

    arr = np.array(best_hist)
    fig = plt.figure(figsize=(14.2, 4.4), dpi=200)

    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    ax1.plot(arr[:, 1], arr[:, 2], arr[:, 3], color="#EF4444", lw=2.3, label="红方我机 (RL ONNX)")
    ax1.plot(arr[:, 4], arr[:, 5], arr[:, 6], color="#2563EB", lw=2.0, ls="--", label="蓝方敌机 (机动规避)")
    ax1.scatter([arr[0, 1]], [arr[0, 2]], [arr[0, 3]], color="#EF4444", s=50)
    ax1.scatter([arr[0, 4]], [arr[0, 5]], [arr[0, 6]], color="#2563EB", s=50)
    ax1.scatter([arr[-1, 1]], [arr[-1, 2]], [arr[-1, 3]], color="#16A34A", marker="*", s=140, label="尾追锁定胜出")
    ax1.set_title("1v1 F-16 空战对抗 3D 轨迹 (JSBSim 6-DOF)")
    ax1.set_xlabel("East (m)"); ax1.set_ylabel("North (m)"); ax1.set_zlabel("Alt (m)")
    ax1.legend(fontsize=8)

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.plot(arr[:, 0], arr[:, 8], color="#EF4444", lw=1.9, label="瞄准角 ATA (°)")
    ax2.plot(arr[:, 0], arr[:, 9], color="#2563EB", lw=1.9, label="进入角 AA (°)")
    ax2.axhline(30, color="#EF4444", ls=":", lw=1.2, label="WEZ 瞄准阈值 (30°)")
    ax2.axhline(60, color="#2563EB", ls=":", lw=1.2, label="WEZ 尾追阈值 (60°)")
    ax2.set_title("空战态势角收敛曲线 (ATA & AA)")
    ax2.set_xlabel("Time (s)"); ax2.set_ylabel("Angle (deg)")
    ax2.grid(True, ls="--", alpha=0.5); ax2.legend(fontsize=7.8)

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.plot(arr[:, 0], arr[:, 7], color="#7C3AED", lw=2.0, label="双机三维距离 (m)")
    ax3.fill_between(arr[:, 0], 0, arr[:, 7], where=(arr[:, 10] > 0.5), color="#22C55E", alpha=0.28, label="WEZ 持续锁定区间")
    ax3.set_title(f"双机距离与 WEZ 锁定判定 (胜率 {wins}/6)")
    ax3.set_xlabel("Time (s)"); ax3.set_ylabel("Distance (m)")
    ax3.grid(True, ls="--", alpha=0.5); ax3.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(EVAL_PNG, dpi=200)
    plt.close(fig)
    print(f"[1v1 Plot] Saved {EVAL_PNG}")


if __name__ == "__main__":
    main()
