# -*- coding: utf-8 -*-
"""
3-generation self-play training of a pure RL policy (no heuristic in the action path) on
JSBSim1v1CombatV2Env, followed by a 100-episode evaluation against the reactive Blue.

Opponent sampling is Prioritized Fictitious Self-Play (PFSP): before each generation the
current learner plays N_PFSP_EVAL episodes against every snapshot in the pool, and snapshot
i is sampled with weight f(p_i) = (1 - p_i)^2 + PFSP_EPS, where p_i is the learner's win rate
against it (harder opponents are sampled more). The reactive rule opponent is used with
probability 1 - pool_prob (default 30%). The previous version weighted snapshots only by
recency (1 + 0.8 i), which is not PFSP.

Outcomes are reported separately (win / loss / crash / draw), with win-rate tests done by
Fisher's exact test and ATA / lock-time tests by Welch's t-test.
"""
import json
import os
import sys
import csv
import time
import math
from pathlib import Path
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jsbsim_1v1_v2_env import JSBSim1v1CombatV2Env  # noqa: E402
from jsbsim_1v1_combat_env import wrap_pi  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = str(Path(__file__).resolve().parent)
EXP_DIR = str(Path(__file__).resolve().parents[1] / "paper_experiments")
N_PFSP_EVAL = 20
PFSP_EPS = 0.05
PFSP_LOG = os.path.join(OUT_DIR, "pfsp_weights.json")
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


def learner_win_rate_vs(model, opponent_fn, n_episodes, seed0):
    """Win rate of the current (deterministic) learner against one pool snapshot."""
    env = JSBSim1v1CombatV2Env(max_steps=150, delay_steps_range=(0, 3),
                               opponent_pool=[opponent_fn], pfsp_probs=[1.0], pool_prob=1.0)
    wins = 0
    for k in range(n_episodes):
        obs, _ = env.reset(seed=seed0 + k)
        info = {"outcome": "draw"}
        for _ in range(150):
            act, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(act)
            if term or trunc:
                break
        wins += info["outcome"] == "win"
    return wins / n_episodes


def pfsp_weights(win_rates):
    w = (1.0 - np.asarray(win_rates, dtype=np.float64)) ** 2 + PFSP_EPS
    return w / w.sum()


def eval_pure_rl_v2(onnx_path, seeds, delay_steps=2):
    fn = make_onnx_callable(onnx_path)
    env = JSBSim1v1CombatV2Env(max_steps=150, delay_steps_range=(delay_steps, delay_steps), opponent_pool=[])
    wins, losses, crashes, atas, locks = [], [], [], [], []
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
        losses.append(1.0 if info["outcome"] == "loss" else 0.0)
        crashes.append(1.0 if info["outcome"] == "crash" else 0.0)
        atas.append(float(np.mean(ep_ata)))
        locks.append(max_lck)
    return np.array(wins), np.array(losses), np.array(crashes), np.array(atas), np.array(locks)


def eval_heuristic_on_v2(mode, seeds, delay_steps=2):
    """Evaluate PurePursuit or LeadPursuit against the EXACT same Reactive Blue opponent on V2 env."""
    env = JSBSim1v1CombatV2Env(max_steps=150, delay_steps_range=(delay_steps, delay_steps), opponent_pool=[])
    wins, losses, crashes, atas, locks = [], [], [], [], []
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
        losses.append(1.0 if info["outcome"] == "loss" else 0.0)
        crashes.append(1.0 if info["outcome"] == "crash" else 0.0)
        atas.append(float(np.mean(ep_ata)))
        locks.append(max_lck)
    return np.array(wins), np.array(losses), np.array(crashes), np.array(atas), np.array(locks)


def main():
    t0 = time.time()
    opp_pool = []
    model = None
    gen_steps = [90_000, 80_000, 80_000]  # 250k total steps across 3 PFSP generations

    pfsp_log = []
    for g_idx, steps in enumerate(gen_steps, start=1):
        # PFSP: weight each snapshot by how hard it is for the CURRENT learner.
        probs = None
        if opp_pool:
            win_rates = [learner_win_rate_vs(model, opp, N_PFSP_EVAL, seed0=50_000 + 1000 * g_idx + 100 * i)
                         for i, opp in enumerate(opp_pool)]
            probs = pfsp_weights(win_rates)
            pfsp_log.append({"generation": g_idx, "learner_win_rates": win_rates, "weights": probs.tolist()})
            print(f"[PFSP Gen {g_idx}] learner win rate vs snapshots {np.round(win_rates, 2).tolist()} "
                  f"-> sampling weights {np.round(probs, 3).tolist()}")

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
    with open(PFSP_LOG, "w", encoding="utf-8") as f:
        json.dump(pfsp_log, f, indent=2)
    print(f"[PFSP] Total training done in {time.time()-t0:.1f}s -> {ONNX_V2} (weights log: {PFSP_LOG})")

    # 100-Episode Statistical Evaluation against Reactive Blue Opponent under 0.4s HITL delay
    seeds_100 = list(range(1000, 1100))
    print("[Eval N=100] Evaluating PurePursuit, LeadPursuit, and Pure RL v2 (ZERO heuristic) under 0.4s delay...")
    res = {}
    for name, fn in [
        ("PurePursuit", lambda: eval_heuristic_on_v2("PurePursuit", seeds_100, delay_steps=2)),
        ("LeadPursuit", lambda: eval_heuristic_on_v2("LeadPursuit", seeds_100, delay_steps=2)),
        ("Pure RL v2 (PFSP+4F)", lambda: eval_pure_rl_v2(ONNX_V2, seeds_100, delay_steps=2)),
    ]:
        w, l, c, a, lck = fn()
        res[name] = (w, l, c, a, lck)
        draw = 1.0 - w.mean() - l.mean() - c.mean()
        print(f"  {name:22s} | Win={w.mean()*100:5.1f}% | Loss={l.mean()*100:4.1f}% | Crash={c.mean()*100:4.1f}% | "
              f"Draw={draw*100:4.1f}% | MeanATA={a.mean():4.1f}° ± {a.std(ddof=1):4.1f}° | "
              f"MaxLock={lck.mean():.2f}s ± {lck.std(ddof=1):.2f}s")

    rl_name = "Pure RL v2 (PFSP+4F)"
    n = len(seeds_100)

    def fisher_p(a, b):
        return stats.fisher_exact([[int(a.sum()), n - int(a.sum())], [int(b.sum()), n - int(b.sum())]])[1]

    p_ata = stats.ttest_ind(res[rl_name][3], res["PurePursuit"][3], equal_var=False).pvalue
    p_win = fisher_p(res[rl_name][0], res["PurePursuit"][0])
    print(f"[Stats N={n}] Pure RL v2 vs PurePursuit: p_win(Fisher)={p_win:.2e}, p_ATA(Welch)={p_ata:.2e}")

    with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["Policy", "Episodes", "Delay_s", "Win_Rate", "Loss_Rate", "Crash_Rate", "Draw_Rate",
                     "Mean_ATA_deg", "Max_Lock_s", "p_vs_PurePursuit_Win_Fisher", "p_vs_PurePursuit_ATA_Welch"])
        for name, (w, l, c, a, lck) in res.items():
            base = name == "PurePursuit"
            p_w = "-" if base else f"{fisher_p(w, res['PurePursuit'][0]):.2e}"
            p_a = "-" if base else f"{stats.ttest_ind(a, res['PurePursuit'][3], equal_var=False).pvalue:.2e}"
            wr.writerow([name, n, "0.4", f"{w.mean()*100:.1f}%", f"{l.mean()*100:.1f}%", f"{c.mean()*100:.1f}%",
                         f"{(1 - w.mean() - l.mean() - c.mean())*100:.1f}%",
                         f"{a.mean():.2f} ± {a.std(ddof=1):.2f}", f"{lck.mean():.2f} ± {lck.std(ddof=1):.2f}", p_w, p_a])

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

    bp1 = axs[1].boxplot([res[n][3] for n in names], tick_labels=["Pure\nPursuit", "Lead\nPursuit", "Pure RL v2\n(No Heur)"],
                         patch_artist=True, showfliers=False, medianprops=dict(color="#111827", lw=1.8))
    for p, c in zip(bp1["boxes"], cols):
        p.set_facecolor(c); p.set_alpha(0.75)
    axs[1].set_ylabel("Mean ATA (°)"); axs[1].set_title(f"(b) 平均瞄准角分布 (p={p_ata:.1e})")
    axs[1].grid(True, axis="y", ls="--", alpha=0.45)

    bp2 = axs[2].boxplot([res[n][4] for n in names], tick_labels=["Pure\nPursuit", "Lead\nPursuit", "Pure RL v2\n(No Heur)"],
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
