# -*- coding: utf-8 -*-
"""
RL Optimization #6: 3-Generation PFSP Self-Play Pure RL Training + 100-Episode Statistical Evaluation
Trains a 100% PURE RL policy (ZERO heuristic mixing!) on JSBSim1v1CombatV2Env,
exports policy_1v1_v2_pure_rl.onnx, and runs N=100 evaluation episodes with Welch t-test p-values.
"""
import os
import sys
import csv
import time
import math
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

sys.path.insert(0, r"d:\Fixwing\air_combat_1v1")
from jsbsim_1v1_v2_env import JSBSim1v1CombatV2Env
from jsbsim_1v1_combat_env import wrap_pi

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = r"d:\Fixwing\air_combat_1v1"
EXP_DIR = r"d:\Fixwing\paper_experiments"
os.makedirs(EXP_DIR, exist_ok=True)
ONNX_V2 = os.path.join(OUT_DIR, "policy_1v1_v2_pure_rl.onnx")
ZIP_V2 = os.path.join(OUT_DIR, "ppo_1v1_v2_pure_rl.zip")
CSV_OUT = os.path.join(EXP_DIR, "rl_v2_100ep_eval.csv")
PNG_OUT = os.path.join(EXP_DIR, "rl_v2_100ep_comparison.png")


class OnnxActorV2(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.mlp_extractor = policy.mlp_extractor
        self.action_net = policy.action_net

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        latent_pi, _ = self.mlp_extractor(obs)
        return torch.clamp(self.action_net(latent_pi), -1.0, 1.0)


def export_onnx_v2(model, path):
    actor = OnnxActorV2(model.policy).to("cpu").eval()
    torch.onnx.export(
        actor, torch.zeros((1, 76), dtype=torch.float32), path,
        export_params=True, opset_version=17, do_constant_folding=True,
        input_names=["obs"], output_names=["action"], dynamo=False,
    )


def make_onnx_callable(onnx_path):
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    def _fn(obs_76):
        return sess.run(["action"], {"obs": obs_76.reshape(1, -1).astype(np.float32)})[0][0]
    return _fn


def eval_pure_rl_v2(onnx_path, seeds, delay_steps=2):
    fn = make_onnx_callable(onnx_path)
    env = JSBSim1v1CombatV2Env(max_steps=150, delay_steps_range=(delay_steps, delay_steps), opponent_pool=[])
    wins, losses, atas, locks = [], [], [], []
    for s in seeds:
        obs, _ = env.reset(seed=s)
        ep_ata = []
        max_lck = 0.0
        for _ in range(150):
            act = fn(obs)
            obs, r, term, trunc, info = env.step(act)
            ep_ata.append(info["ata_deg"])
            max_lck = max(max_lck, info["red_lock"])
            if term or trunc:
                break
        wins.append(1.0 if info["outcome"] == "win" else 0.0)
        losses.append(1.0 if info["outcome"] in ("loss", "crash") else 0.0)
        atas.append(float(np.mean(ep_ata)))
        locks.append(max_lck)
    return np.array(wins), np.array(losses), np.array(atas), np.array(locks)


def eval_heuristic_on_v2(mode, seeds, delay_steps=2):
    """Evaluate PurePursuit or LeadPursuit against the EXACT same Reactive Blue opponent on V2 env."""
    env = JSBSim1v1CombatV2Env(max_steps=150, delay_steps_range=(delay_steps, delay_steps), opponent_pool=[])
    wins, losses, atas, locks = [], [], [], []
    for s in seeds:
        obs, _ = env.reset(seed=s)
        ep_ata = []
        max_lck = 0.0
        for _ in range(150):
            r_st, b_st = env.red.get_state(), env.blue.get_state()
            rel = b_st["pos"] - r_st["pos"]
            dist = float(np.linalg.norm(rel)) + 1e-6
            if mode == "LeadPursuit":
                lead = b_st["pos"] + b_st["vel"] * min(1.4, dist / 240.0)
                rel = lead - r_st["pos"]
            d_psi = wrap_pi(math.atan2(rel[0], rel[1]) - r_st["yaw"])
            cmd_r = float(np.clip(2.0 * d_psi, math.radians(-60), math.radians(60)))
            cmd_p = float(np.clip(0.0045 * rel[2], math.radians(-15), math.radians(18)))
            cmd_t = 0.78 if dist > 550 else 0.62
            act = np.array([
                cmd_r / math.radians(65.0),
                cmd_p / math.radians(20.0),
                (cmd_t - 0.725) / 0.275,
            ], dtype=np.float32)
            obs, r, term, trunc, info = env.step(act)
            ep_ata.append(info["ata_deg"])
            max_lck = max(max_lck, info["red_lock"])
            if term or trunc:
                break
        wins.append(1.0 if info["outcome"] == "win" else 0.0)
        losses.append(1.0 if info["outcome"] in ("loss", "crash") else 0.0)
        atas.append(float(np.mean(ep_ata)))
        locks.append(max_lck)
    return np.array(wins), np.array(losses), np.array(atas), np.array(locks)


def main():
    t0 = time.time()
    opp_pool = []
    model = None
    gen_steps = [90_000, 80_000, 80_000]  # 250k total steps across 3 PFSP generations

    for g_idx, steps in enumerate(gen_steps, start=1):
        # PFSP weights: favor newer/stronger snapshots
        probs = None
        if opp_pool:
            w = np.array([1.0 + 0.8 * i for i in range(len(opp_pool))], dtype=np.float64)
            probs = w / np.sum(w)

        vec_env = DummyVecEnv([
            lambda p=list(opp_pool), pr=probs: JSBSim1v1CombatV2Env(
                max_steps=150, delay_steps_range=(0, 3), opponent_pool=p, pfsp_probs=pr
            )
            for _ in range(4)
        ])

        if model is None:
            model = PPO(
                "MlpPolicy", vec_env, learning_rate=3e-4, n_steps=1024, batch_size=256,
                n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                policy_kwargs=dict(net_arch=[256, 256]), verbose=0, seed=42,
            )
        else:
            model.set_env(vec_env)

        print(f"[PFSP Gen {g_idx}/3] Training Pure RL ({steps:,} steps, opp_pool={len(opp_pool)})...")
        model.learn(total_timesteps=steps, reset_num_timesteps=False)

        snap_path = os.path.join(OUT_DIR, f"policy_1v1_v2_gen{g_idx}.onnx")
        export_onnx_v2(model, snap_path)
        opp_pool.append(make_onnx_callable(snap_path))

    model.save(ZIP_V2)
    export_onnx_v2(model, ONNX_V2)
    print(f"[PFSP] Total training done in {time.time()-t0:.1f}s -> {ONNX_V2}")

    # 100-Episode Statistical Evaluation against Reactive Blue Opponent under 0.4s HITL delay
    seeds_100 = list(range(1000, 1100))
    print("[Eval N=100] Evaluating PurePursuit, LeadPursuit, and Pure RL v2 (ZERO heuristic) under 0.4s delay...")
    res = {}
    for name, fn in [
        ("PurePursuit", lambda: eval_heuristic_on_v2("PurePursuit", seeds_100, delay_steps=2)),
        ("LeadPursuit", lambda: eval_heuristic_on_v2("LeadPursuit", seeds_100, delay_steps=2)),
        ("Pure RL v2 (PFSP+4F)", lambda: eval_pure_rl_v2(ONNX_V2, seeds_100, delay_steps=2)),
    ]:
        w, l, a, lck = fn()
        res[name] = (w, l, a, lck)
        print(f"  {name:22s} | Win={w.mean()*100:5.1f}% | Loss={l.mean()*100:4.1f}% | "
              f"MeanATA={a.mean():4.1f}° ± {a.std():4.1f}° | MaxLock={lck.mean():.2f}s ± {lck.std():.2f}s")

    # Statistical significance (Welch t-test on ATA & Lock Time: Pure RL v2 vs PurePursuit)
    _, p_ata = stats.ttest_ind(res["Pure RL v2 (PFSP+4F)"][2], res["PurePursuit"][2], equal_var=False)
    _, p_lck = stats.ttest_ind(res["Pure RL v2 (PFSP+4F)"][3], res["PurePursuit"][3], equal_var=False)
    print(f"[Stats N=100] Pure RL v2 vs PurePursuit: p_ATA={p_ata:.2e}, p_Lock={p_lck:.2e}")

    with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["Policy", "Episodes", "Delay_s", "Win_Rate", "Loss_Rate", "Mean_ATA_deg", "Max_Lock_s", "p_vs_PurePursuit_ATA"])
        for name, (w, l, a, lck) in res.items():
            pval = "-" if name == "PurePursuit" else f"{stats.ttest_ind(a, res['PurePursuit'][2], equal_var=False)[1]:.2e}"
            wr.writerow([name, 100, "0.4", f"{w.mean()*100:.1f}%", f"{l.mean()*100:.1f}%",
                         f"{a.mean():.2f} ± {a.std():.2f}", f"{lck.mean():.2f} ± {lck.std():.2f}", pval])

    # Plot 100-episode statistical comparison
    fig, axs = plt.subplots(1, 3, figsize=(14.2, 4.4), dpi=220)
    names = list(res.keys())
    cols = ["#94A3B8", "#F59E0B", "#0284C7"]

    wrs = [res[n][0].mean() * 100 for n in names]
    bars = axs[0].bar(names, wrs, color=cols, width=0.52, edgecolor="#1E293B")
    for b, v in zip(bars, wrs):
        axs[0].text(b.get_x() + b.get_width()/2, v + 2.0, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9)
    axs[0].set_ylim(0, 115); axs[0].set_ylabel("Win Rate (%)")
    axs[0].set_title("(a) 反应式蓝机 + 0.4s 延迟胜率 (N=100)")
    axs[0].grid(True, axis="y", ls="--", alpha=0.45)

    bp1 = axs[1].boxplot([res[n][2] for n in names], tick_labels=["Pure\nPursuit", "Lead\nPursuit", "Pure RL v2\n(No Heur)"],
                         patch_artist=True, showfliers=False, medianprops=dict(color="#111827", lw=1.8))
    for p, c in zip(bp1["boxes"], cols):
        p.set_facecolor(c); p.set_alpha(0.75)
    axs[1].set_ylabel("Mean ATA (°)"); axs[1].set_title(f"(b) 平均瞄准角分布 (p={p_ata:.1e})")
    axs[1].grid(True, axis="y", ls="--", alpha=0.45)

    bp2 = axs[2].boxplot([res[n][3] for n in names], tick_labels=["Pure\nPursuit", "Lead\nPursuit", "Pure RL v2\n(No Heur)"],
                         patch_artist=True, showfliers=False, medianprops=dict(color="#111827", lw=1.8))
    for p, c in zip(bp2["boxes"], cols):
        p.set_facecolor(c); p.set_alpha(0.75)
    axs[2].axhline(2.2, color="#16A34A", ls="--", lw=1.3, label="胜出阈值 (2.2s)")
    axs[2].set_ylabel("Max Continuous WEZ Lock (s)"); axs[2].set_title("(c) 持续锁定时间分布 (N=100)")
    axs[2].grid(True, axis="y", ls="--", alpha=0.45); axs[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(PNG_OUT, dpi=220)
    plt.close(fig)
    print(f"[Plot] Saved {PNG_OUT}")


if __name__ == "__main__":
    main()
