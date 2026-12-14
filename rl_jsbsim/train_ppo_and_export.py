# -*- coding: utf-8 -*-
"""
Train a PPO policy on JSBSimFixedWingEnv (6-DOF with wind & delay domain randomization),
export the trained policy to ONNX for Jetson/ROS 2 deployment, and evaluate with onnxruntime.
"""
import argparse
import json
import os
import sys
import time
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jsbsim_fixwing_env import JSBSimFixedWingEnv  # noqa: E402
from fixwing_common import fixedwing_obs as fo  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = str(Path(__file__).resolve().parent)
MODEL_ZIP = os.path.join(OUT_DIR, "ppo_jsbsim_fixwing.zip")
ONNX_PATH = os.path.join(OUT_DIR, "policy_jsbsim_fixwing.onnx")
# Written next to the ONNX; ros2_onnx_policy_node.py refuses models whose obs_version differs.
META_PATH = os.path.join(OUT_DIR, "policy_jsbsim_fixwing.json")
EVAL_PNG = os.path.join(OUT_DIR, "rl_training_eval.png")


class RewardTrackerCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self.ep_rewards = []
        self.ep_steps = []
        self._cur_rewards = None

    def _on_training_start(self):
        self._cur_rewards = np.zeros(self.training_env.num_envs, dtype=np.float64)

    def _on_step(self) -> bool:
        rewards = self.locals["rewards"]
        dones = self.locals["dones"]
        self._cur_rewards += rewards
        for i, d in enumerate(dones):
            if d:
                self.ep_rewards.append(float(self._cur_rewards[i]))
                self.ep_steps.append(int(self.num_timesteps))
                self._cur_rewards[i] = 0.0
        return True


class OnnxablePolicy(nn.Module):
    """Wraps SB3 PPO deterministic actor into a clean obs -> clipped action ONNX graph."""
    def __init__(self, policy):
        super().__init__()
        self.mlp_extractor = policy.mlp_extractor
        self.action_net = policy.action_net

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        latent_pi, _ = self.mlp_extractor(obs)
        raw_action = self.action_net(latent_pi)
        return torch.clamp(raw_action, -1.0, 1.0)


def export_onnx(model: PPO, onnx_path: str):
    actor = OnnxablePolicy(model.policy).to("cpu").eval()
    dummy_obs = torch.zeros((1, fo.OBS_DIM), dtype=torch.float32)
    torch.onnx.export(
        actor,
        dummy_obs,
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["obs"],
        output_names=["action"],
        dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
        dynamo=False,
    )
    print(f"[Export] Saved ONNX policy to {onnx_path}")


def evaluate_onnx(onnx_path: str):
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    env = JSBSimFixedWingEnv(aircraft="c172p", max_steps=300, domain_rand=True, max_wind_mps=3.0, action_delay_steps=1)
    obs, info = env.reset(seed=2026)

    traj = {k: [] for k in ["t", "east", "north", "alt", "roll", "pitch", "airspeed", "cmd_roll", "cmd_pitch"]}
    targets_history = [info["target"].copy()]
    captured_pts = []
    total_reward = 0.0

    for step in range(300):
        action = sess.run(["action"], {"obs": obs.reshape(1, -1).astype(np.float32)})[0][0]
        obs, reward, term, trunc, info = env.step(action)
        total_reward += reward
        ego = info["ego"]

        traj["t"].append((step + 1) * env.dt_ctrl)
        traj["east"].append(ego["east"])
        traj["north"].append(ego["north"])
        traj["alt"].append(ego["alt"])
        traj["roll"].append(math.degrees(ego["roll"]))
        traj["pitch"].append(math.degrees(ego["pitch"]))
        traj["airspeed"].append(ego["airspeed"])
        traj["cmd_roll"].append(info["cmd_roll_deg"])
        traj["cmd_pitch"].append(info["cmd_pitch_deg"])

        if info["captured"]:
            captured_pts.append(targets_history[-1].copy())
            targets_history.append(info["target"].copy())

        if term or trunc:
            break

    print(f"[ONNX Eval] Steps={len(traj['t'])} | Total Reward={total_reward:.1f} | "
          f"3D Targets Captured={info['targets_captured']} | Final Alt={traj['alt'][-1]:.1f}m")
    return traj, targets_history, captured_pts, total_reward, info["targets_captured"]


def plot_results(cb: RewardTrackerCallback, traj, targets_history, captured_pts, n_cap):
    fig = plt.figure(figsize=(14.5, 4.6), dpi=200)

    # 1) Training Reward Curve
    ax1 = fig.add_subplot(1, 3, 1)
    steps = np.array(cb.ep_steps) / 1000.0
    rews = np.array(cb.ep_rewards)
    ax1.plot(steps, rews, color="#93C5FD", alpha=0.45, lw=1.0, label="单回合奖励")
    if len(rews) >= 10:
        win = min(20, len(rews) // 3 + 1)
        smooth = np.convolve(rews, np.ones(win) / win, mode="valid")
        ax1.plot(steps[win - 1:], smooth, color="#1D4ED8", lw=2.2, label=f"滑动均值 (N={win})")
    ax1.set_title("PPO 训练奖励收敛曲线 (JSBSim 6-DOF)")
    ax1.set_xlabel("训练步数 (×1000 steps)")
    ax1.set_ylabel("Episode Reward")
    ax1.grid(True, ls="--", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=8.5)

    # 2) 3D Flight Trajectory with ONNX Policy
    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    e = np.array(traj["east"])
    n = np.array(traj["north"])
    a = np.array(traj["alt"])
    ax2.plot(e, n, a, color="#0284C7", lw=2.2, label="ONNX 策略 3D 轨迹")
    ax2.scatter([e[0]], [n[0]], [a[0]], color="#16A34A", s=55, label="起点")
    if captured_pts:
        cp = np.array(captured_pts)
        ax2.scatter(cp[:, 0], cp[:, 1], cp[:, 2], color="#EF4444", marker="*", s=120, label=f"命中目标 ({n_cap}个)")
    ax2.set_title(f"ONNX 推理 6-DOF 三维目标拦截 (命中 {n_cap} 个)")
    ax2.set_xlabel("East (m)", fontsize=8.5)
    ax2.set_ylabel("North (m)", fontsize=8.5)
    ax2.set_zlabel("Alt (m)", fontsize=8.5)
    ax2.legend(loc="upper left", fontsize=8)

    # 3) Roll & Altitude Response
    ax3 = fig.add_subplot(1, 3, 3)
    t = np.array(traj["t"])
    ax3.plot(t, traj["cmd_roll"], color="#F97316", ls="--", lw=1.4, label="RL 滚转指令 (°)")
    ax3.plot(t, traj["roll"], color="#0284C7", lw=1.8, label="JSBSim 实测滚转 (°)")
    ax3.set_title("ONNX 策略姿态指令与 6-DOF 响应 (含延迟+风场)")
    ax3.set_xlabel("仿真时间 Time (s)")
    ax3.set_ylabel("Roll Angle (deg)")
    ax3.grid(True, ls="--", alpha=0.5)
    ax3.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(EVAL_PNG, dpi=200)
    plt.close(fig)
    print(f"[Plot] Saved evaluation figure to {EVAL_PNG}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=180_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    n_envs = 4
    vec_env = DummyVecEnv([
        lambda: JSBSimFixedWingEnv(aircraft="c172p", max_steps=250, domain_rand=True, max_wind_mps=4.0, action_delay_steps=1)
        for _ in range(n_envs)
    ])

    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        policy_kwargs=dict(net_arch=[128, 128]),
        verbose=0,
        seed=args.seed,
    )

    cb = RewardTrackerCallback()
    total_timesteps = args.timesteps
    print(f"[Train] Starting PPO on {n_envs}x JSBSimFixedWingEnv for {total_timesteps:,} steps...")
    t0 = time.time()
    model.learn(total_timesteps=total_timesteps, callback=cb)
    elapsed = time.time() - t0
    print(f"[Train] Completed {total_timesteps:,} steps in {elapsed:.1f}s ({total_timesteps/elapsed:.0f} steps/s) | "
          f"Episodes={len(cb.ep_rewards)} | Last-10 avg reward={np.mean(cb.ep_rewards[-10:]):.1f}")

    model.save(MODEL_ZIP)
    export_onnx(model, ONNX_PATH)
    meta = fo.policy_metadata(fo.C172P)
    meta.update({"timesteps": total_timesteps, "seed": args.seed})
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[Export] Saved policy metadata to {META_PATH}: {meta}")
    traj, targets_history, captured_pts, total_r, n_cap = evaluate_onnx(ONNX_PATH)
    plot_results(cb, traj, targets_history, captured_pts, n_cap)


if __name__ == "__main__":
    main()
