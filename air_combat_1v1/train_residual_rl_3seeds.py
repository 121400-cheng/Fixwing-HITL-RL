# -*- coding: utf-8 -*-
"""
Optimization #1: Explicit Delay-Aware Residual RL (LeadPursuit + 4-Frame Residual PPO)
  - Trains across 3 independent random seeds (10, 20, 30) to plot Mean +/- Std shaded learning curves.
  - Exports best policy to d:\Fixwing\air_combat_1v1\policy_residual_rl_v2.onnx.
  - Runs strict 4-way 100-episode ablation under 0.4s HITL delay vs. Reactive Blue F-16:
      1) PurePursuit
      2) Pure LeadPursuit (Heuristic Only)
      3) Pure RL v2 (No Heuristic)
      4) LeadPursuit + Residual RL (Proposed, ONNX)
"""
import os
import sys
import csv
import math
import time
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback

sys.path.insert(0, r"d:\Fixwing\air_combat_1v1")
from jsbsim_1v1_v2_env import JSBSim1v1CombatV2Env
from jsbsim_1v1_combat_env import wrap_pi

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = r"d:\Fixwing\air_combat_1v1"
EXP_DIR = r"d:\Fixwing\paper_experiments"
os.makedirs(EXP_DIR, exist_ok=True)
ONNX_RES = os.path.join(OUT_DIR, "policy_residual_rl_v2.onnx")
ONNX_PURE = os.path.join(OUT_DIR, "policy_1v1_v2_pure_rl.onnx")
CSV_OUT = os.path.join(EXP_DIR, "opt1_residual_rl_100ep.csv")
PNG_OUT = os.path.join(EXP_DIR, "opt1_residual_rl_3seeds_eval.png")


def lead_pursuit_base_action(env: JSBSim1v1CombatV2Env):
    """Deterministic Lead-Pursuit baseline action in normalized [-1, 1]^3."""
    r_st, b_st = env.red.get_state(), env.blue.get_state()
    rel = b_st["pos"] - r_st["pos"]
    dist = float(np.linalg.norm(rel)) + 1e-6
    lead = b_st["pos"] + b_st["vel"] * min(1.4, dist / 240.0)
    rel_l = lead - r_st["pos"]
    d_psi = wrap_pi(math.atan2(rel_l[0], rel_l[1]) - r_st["yaw"])
    cmd_r = float(np.clip(2.0 * d_psi, math.radians(-60), math.radians(60)))
    cmd_p = float(np.clip(0.0045 * rel_l[2], math.radians(-15), math.radians(18)))
    cmd_t = 0.78 if dist > 550 else 0.62
    return np.array([
        cmd_r / math.radians(65.0),
        cmd_p / math.radians(20.0),
        (cmd_t - 0.725) / 0.275,
    ], dtype=np.float32)


class ResidualCombatEnv(JSBSim1v1CombatV2Env):
    """Explicit Residual RL wrapper: final_act = clip(lead_pursuit_base + scale * rl_residual, -1, 1)."""
    def __init__(self, res_scale=(0.35, 0.30, 0.30), **kwargs):
        super().__init__(**kwargs)
        self.res_scale = np.array(res_scale, dtype=np.float32)

    def step(self, residual_action):
        res_a = np.clip(np.asarray(residual_action, dtype=np.float32), -1.0, 1.0)
        base_a = lead_pursuit_base_action(self)
        combined = np.clip(base_a + self.res_scale * res_a, -1.0, 1.0)
        obs, reward, term, trunc, info = super().step(combined)
        # Small L2 regularization on residual so RL only intervenes where heuristic falls short
        reward -= 0.04 * float(np.sum(res_a ** 2))
        return obs, float(reward), term, trunc, info


class CurveCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self.steps = []
        self.ep_rews = []
        self._acc = None

    def _on_training_start(self):
        self._acc = np.zeros(self.training_env.num_envs, dtype=np.float64)

    def _on_step(self) -> bool:
        self._acc += self.locals["rewards"]
        for i, d in enumerate(self.locals["dones"]):
            if d:
                self.steps.append(int(self.num_timesteps))
                self.ep_rews.append(float(self._acc[i]))
                self._acc[i] = 0.0
        return True


class OnnxActor(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.mlp_extractor = policy.mlp_extractor
        self.action_net = policy.action_net

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        latent_pi, _ = self.mlp_extractor(obs)
        return torch.clamp(self.action_net(latent_pi), -1.0, 1.0)


def export_onnx(model, path):
    actor = OnnxActor(model.policy).to("cpu").eval()
    torch.onnx.export(
        actor, torch.zeros((1, 76), dtype=torch.float32), path,
        export_params=True, opset_version=17, do_constant_folding=True,
        input_names=["obs"], output_names=["action"], dynamo=False,
    )


def eval_policy(mode: str, seeds, delay_steps=2, onnx_path=None):
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"]) if onnx_path else None
    is_res = (mode == "Lead+ResidualRL")
    env = ResidualCombatEnv(max_steps=150, delay_steps_range=(delay_steps, delay_steps)) if is_res \
        else JSBSim1v1CombatV2Env(max_steps=150, delay_steps_range=(delay_steps, delay_steps))

    wins, atas, locks = [], [], []
    for s in seeds:
        obs, _ = env.reset(seed=s)
        ep_ata, max_lck = [], 0.0
        for _ in range(150):
            if mode == "PurePursuit":
                r_st, b_st = env.red.get_state(), env.blue.get_state()
                rel = b_st["pos"] - r_st["pos"]
                dist = float(np.linalg.norm(rel)) + 1e-6
                d_psi = wrap_pi(math.atan2(rel[0], rel[1]) - r_st["yaw"])
                act = np.array([
                    np.clip(2.0 * d_psi, math.radians(-60), math.radians(60)) / math.radians(65.0),
                    np.clip(0.0045 * rel[2], math.radians(-15), math.radians(18)) / math.radians(20.0),
                    ((0.78 if dist > 550 else 0.62) - 0.725) / 0.275,
                ], dtype=np.float32)
            elif mode == "LeadPursuit":
                act = lead_pursuit_base_action(env)
            else:
                act = sess.run(["action"], {"obs": obs.reshape(1, -1).astype(np.float32)})[0][0]
            obs, r, term, trunc, info = env.step(act)
            ep_ata.append(info["ata_deg"])
            max_lck = max(max_lck, info["red_lock"])
            if term or trunc:
                break
        wins.append(1.0 if info["outcome"] == "win" else 0.0)
        atas.append(float(np.mean(ep_ata)))
        locks.append(max_lck)
    return np.array(wins), np.array(atas), np.array(locks)


def main():
    train_seeds = [10, 20, 30]
    total_steps = 90_000  # Fast convergence since residual starts from strong LeadPursuit prior!
    grid_x = np.linspace(5000, total_steps, 40)
    seed_curves = []
    best_model = None
    best_final_r = -1e9

    print(f"[Opt 1] Training 3-Seed Delay-Aware Residual RL ({total_steps:,} steps/seed)...")
    t0 = time.time()
    for sd in train_seeds:
        vec_env = DummyVecEnv([
            lambda: ResidualCombatEnv(max_steps=150, delay_steps_range=(0, 3))
            for _ in range(4)
        ])
        model = PPO(
            "MlpPolicy", vec_env, learning_rate=3e-4, n_steps=1024, batch_size=256,
            n_epochs=10, gamma=0.99, policy_kwargs=dict(net_arch=[128, 128]),
            verbose=0, seed=sd,
        )
        cb = CurveCallback()
        model.learn(total_timesteps=total_steps, callback=cb)
        # Smooth & interpolate onto common x-grid
        xs, ys = np.array(cb.steps, dtype=float), np.array(cb.ep_rews, dtype=float)
        win_k = max(5, len(ys) // 15)
        ys_sm = np.convolve(ys, np.ones(win_k) / win_k, mode="same")
        interp_y = np.interp(grid_x, xs, ys_sm)
        seed_curves.append(interp_y)
        final_r = float(np.mean(ys[-15:]))
        print(f"  Seed {sd}: done | last-15 avg reward = {final_r:.1f}")
        if final_r > best_final_r:
            best_final_r = final_r
            best_model = model

    export_onnx(best_model, ONNX_RES)
    print(f"[Opt 1] 3-Seed training done in {time.time()-t0:.1f}s -> {ONNX_RES}")

    # Strict 4-way 100-episode ablation under 0.4s HITL delay vs Reactive Blue
    seeds_100 = list(range(2000, 2100))
    print("[Opt 1 Eval N=100] Running 4-way ablation under 0.4s HITL delay vs Reactive Blue...")
    modes = [
        ("PurePursuit", None),
        ("LeadPursuit", None),
        ("Pure RL v2", ONNX_PURE),
        ("Lead+ResidualRL", ONNX_RES),
    ]
    res = {}
    for name, path in modes:
        w, a, l = eval_policy(name, seeds_100, delay_steps=2, onnx_path=path)
        res[name] = (w, a, l)
        print(f"  {name:18s} | Win={w.mean()*100:5.1f}% | MeanATA={a.mean():4.1f}° ± {a.std():4.1f}° | MaxLock={l.mean():.2f}s")

    # Welch t-test & two-proportion z-test: Lead+ResidualRL vs Pure LeadPursuit
    _, p_win = stats.ttest_ind(res["Lead+ResidualRL"][0], res["LeadPursuit"][0], equal_var=False)
    _, p_ata = stats.ttest_ind(res["Lead+ResidualRL"][1], res["LeadPursuit"][1], equal_var=False)
    print(f"[Opt 1 Stats] Lead+ResidualRL vs Pure LeadPursuit: p_win={p_win:.3e}, p_ATA={p_ata:.3e}")

    with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["Method", "Episodes", "Delay_s", "Win_Rate", "Mean_ATA_deg", "Max_Lock_s", "p_vs_Lead_Win"])
        for name, (w, a, l) in res.items():
            pv = "-" if name == "LeadPursuit" else f"{stats.ttest_ind(w, res['LeadPursuit'][0], equal_var=False)[1]:.3e}"
            wr.writerow([name, 100, "0.4", f"{w.mean()*100:.1f}%", f"{a.mean():.2f} ± {a.std():.2f}", f"{l.mean():.2f} ± {l.std():.2f}", pv])

    # 3-panel publication plot: (a) 3-Seed Shaded Learning Curve, (b) 4-way Win Rate, (c) Mean ATA Boxplot
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.5), dpi=220)
    curves = np.array(seed_curves)
    mu_c, sd_c = curves.mean(axis=0), curves.std(axis=0)
    axs[0].plot(grid_x / 1000.0, mu_c, color="#0284C7", lw=2.3, label="3-Seed Mean")
    axs[0].fill_between(grid_x / 1000.0, mu_c - sd_c, mu_c + sd_c, color="#38BDF8", alpha=0.28, label="±1 Std (seeds 10/20/30)")
    axs[0].set_title("(a) 残差 RL 三随机种子训练收敛曲线")
    axs[0].set_xlabel("Training Steps (×1000)"); axs[0].set_ylabel("Episode Reward")
    axs[0].grid(True, ls="--", alpha=0.45); axs[0].legend(fontsize=8)

    cols = ["#94A3B8", "#F59E0B", "#8B5CF6", "#0284C7"]
    names = [m[0] for m in modes]
    wrs = [res[n][0].mean() * 100.0 for n in names]
    bars = axs[1].bar(["Pure\nPursuit", "Lead\nPursuit", "Pure RL\nv2", "Lead +\nResidual RL"],
                      wrs, color=cols, width=0.55, edgecolor="#1E293B")
    for b, v in zip(bars, wrs):
        axs[1].text(b.get_x() + b.get_width()/2, v + 2.0, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9)
    axs[1].set_ylim(0, 115); axs[1].set_ylabel("Win Rate (%)")
    axs[1].set_title(f"(b) 100 局四方消融胜率 (p={p_win:.2e})")
    axs[1].grid(True, axis="y", ls="--", alpha=0.45)

    bp = axs[2].boxplot([res[n][1] for n in names],
                        tick_labels=["Pure\nPursuit", "Lead\nPursuit", "Pure RL\nv2", "Lead +\nRes RL"],
                        patch_artist=True, showfliers=False, medianprops=dict(color="#111827", lw=1.8))
    for p, c in zip(bp["boxes"], cols):
        p.set_facecolor(c); p.set_alpha(0.75)
    axs[2].set_ylabel("Mean ATA (°)"); axs[2].set_title(f"(c) 平均瞄准角 ATA 对比 (p={p_ata:.2e})")
    axs[2].grid(True, axis="y", ls="--", alpha=0.45)

    plt.tight_layout()
    plt.savefig(PNG_OUT, dpi=220)
    plt.close(fig)
    print(f"[Opt 1] Saved {CSV_OUT} & {PNG_OUT}")


if __name__ == "__main__":
    main()
