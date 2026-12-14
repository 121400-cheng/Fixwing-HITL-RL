# -*- coding: utf-8 -*-
"""
Reward-fix experiment for the air-combat RL results of 2026-12-12 (pure RL v2: 18% win /
82% draw; residual RL: no gain over LeadPursuit). Hypothesis: the v2 reward pays more for
staying behind the opponent than for finishing the lock (see the reward_mode="v3" note at the
top of jsbsim_1v1_v2_env.py). Everything except the reward is kept identical to the v2 runs
(PPO hyper-parameters, training steps, seeds, PFSP, evaluation seeds and opponents), so any
difference against v2 can be attributed to the reward.

Stages (run in order; tools/train_v3_reward_fix.ps1 does this):
  diagnose  No training. Plays LeadPursuit and the existing pure-RL v2 ONNX on the 6.3
            evaluation seeds and scores every episode under BOTH rewards. The hypothesis holds
            if, under v2, the draw-heavy RL policy earns at least as much return as the
            winning LeadPursuit, and under v3 it does not.
  pure      3-generation PFSP pure RL with reward v3 (same steps as v2), then N=100 eval
            against the reactive Blue at 0.4 s delay on seeds 1000-1099 (same as 6.3).
  residual  Lead + residual RL, seeds 10/20/30, reward v3 (same steps as v2), then N=100 eval
            on seeds 2000-2099 (same as 7.1), pooled tests against LeadPursuit.

Outputs never overwrite the v2 files:
  air_combat_1v1/policy_1v1_v3_gen{1,2,3}.onnx, policy_1v1_v3_pure_rl.onnx, pfsp_weights_v3.json,
  policy_residual_rl_v3_seed{10,20,30}.onnx
  paper_experiments/rl_v3_diagnose.csv, rl_v3_pure_eval.csv, opt1_residual_rl_v3_eval.csv

  python air_combat_1v1/train_v3_reward_fix.py diagnose|pure|residual [--quick] [--scale X]
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_1v1_v2_pfsp as pf  # noqa: E402  (v2 PFSP helpers + heuristic/ONNX evaluators)
import train_residual_rl_3seeds as rs  # noqa: E402  (residual env + evaluator)
from jsbsim_1v1_v2_env import JSBSim1v1CombatV2Env, V3_GAMMA  # noqa: E402

OUT_DIR = pf.OUT_DIR
EXP_DIR = pf.EXP_DIR
MAX_STEPS = 150
DELAY_EVAL = 2  # 0.4 s, as in 6.3 / 7.1
PURE_SEEDS = list(range(1000, 1100))
RES_SEEDS = list(range(2000, 2100))
PURE_GEN_STEPS = [90_000, 80_000, 80_000]  # = v2
RES_STEPS = 90_000                         # = v2
RES_TRAIN_SEEDS = [10, 20, 30]             # = v2

ONNX_V3 = os.path.join(OUT_DIR, "policy_1v1_v3_pure_rl.onnx")
ZIP_V3 = os.path.join(OUT_DIR, "ppo_1v1_v3_pure_rl.zip")


def res_v3_path(seed):
    return os.path.join(OUT_DIR, f"policy_residual_rl_v3_seed{seed}.onnx")


class OutcomeCallback(BaseCallback):
    """Counts training-episode outcomes so the log shows whether the policy learns to finish."""

    def __init__(self):
        super().__init__()
        self.outcomes = []

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.outcomes.append(info.get("outcome", "draw"))
        return True

    def summary(self, last=200):
        tail = self.outcomes[-last:]
        if not tail:
            return "no finished episodes"
        c = Counter(tail)
        return (f"last {len(tail)} training episodes: win {c['win'] / len(tail):.0%}, "
                f"draw {c['draw'] / len(tail):.0%}, loss {c['loss'] / len(tail):.0%}, "
                f"crash {c['crash'] / len(tail):.0%}")


def fisher_p(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return stats.fisher_exact([[int(a.sum()), len(a) - int(a.sum())],
                               [int(b.sum()), len(b) - int(b.sum())]])[1]


def welch_p(a, b):
    return stats.ttest_ind(a, b, equal_var=False).pvalue


def ms(a):
    return f"{np.mean(a):.2f} ± {np.std(a, ddof=1):.2f}"


# ---------------------------------------------------------------------------------------------
def diagnose(seeds):
    """Score the same episodes under both rewards (dynamics do not depend on reward_mode)."""
    onnx_v2 = pf.ONNX_V2
    policies = [("LeadPursuit", None)]
    if os.path.exists(onnx_v2):
        policies.append(("Pure RL v2", pf.make_onnx_callable(onnx_v2)))
    else:
        print(f"[diagnose] {onnx_v2} not found, only LeadPursuit is scored")

    rows, summary = [], {}
    for name, fn in policies:
        for mode in ("v2", "v3"):
            env = JSBSim1v1CombatV2Env(max_steps=MAX_STEPS, delay_steps_range=(DELAY_EVAL, DELAY_EVAL),
                                       opponent_pool=[], reward_mode=mode)
            rets, outs = [], []
            for s in seeds:
                obs, _ = env.reset(seed=s)
                ret, disc, info = 0.0, 1.0, {"outcome": "draw"}
                for _ in range(MAX_STEPS):
                    act = rs.lead_pursuit_base_action(env) if fn is None else fn(obs)
                    obs, r, term, trunc, info = env.step(act)
                    ret += disc * r
                    disc *= V3_GAMMA
                    if term or trunc:
                        break
                rets.append(ret)
                outs.append(info["outcome"])
            c = Counter(outs)
            summary[(name, mode)] = (np.array(rets), outs)
            print(f"  {name:12s} reward {mode} | discounted return {ms(rets):>16s} | "
                  f"win {c['win']:3d} draw {c['draw']:3d} loss {c['loss']:3d} crash {c['crash']:3d}")
            rows.append([name, mode, len(seeds), f"{np.mean(rets):.2f}", f"{np.std(rets, ddof=1):.2f}",
                         c["win"], c["draw"], c["loss"], c["crash"]])

    # Same policy -> same trajectories under both modes; a mismatch would mean non-determinism.
    for name, _ in policies:
        if summary[(name, "v2")][1] != summary[(name, "v3")][1]:
            print(f"  WARNING: {name} outcomes differ between reward modes (simulation not deterministic?)")

    path = os.path.join(EXP_DIR, "rl_v3_diagnose.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Policy", "Reward", "Episodes", "Mean_Disc_Return", "Std", "Win", "Draw", "Loss", "Crash"])
        w.writerows(rows)

    if ("Pure RL v2", "v2") in summary:
        rl2, ld2 = summary[("Pure RL v2", "v2")][0].mean(), summary[("LeadPursuit", "v2")][0].mean()
        rl3, ld3 = summary[("Pure RL v2", "v3")][0].mean(), summary[("LeadPursuit", "v3")][0].mean()
        print(f"[diagnose] reward v2: RL {rl2:.1f} vs Lead {ld2:.1f} -> "
              f"{'RL >= Lead: v2 rewards NOT finishing (hypothesis supported)' if rl2 >= ld2 else 'Lead > RL: hypothesis NOT supported'}")
        print(f"[diagnose] reward v3: RL {rl3:.1f} vs Lead {ld3:.1f} -> "
              f"{'Lead > RL: v3 ranks the winning policy higher' if ld3 > rl3 else 'v3 still does not prefer winning'}")
    print(f"[diagnose] Saved {path}")


# ---------------------------------------------------------------------------------------------
def train_pure(gen_steps, eval_seeds):
    t0 = time.time()
    opp_pool, model, pfsp_log = [], None, []
    for g_idx, steps in enumerate(gen_steps, start=1):
        probs = None
        if opp_pool:
            win_rates = [pf.learner_win_rate_vs(model, opp, pf.N_PFSP_EVAL, seed0=50_000 + 1000 * g_idx + 100 * i)
                         for i, opp in enumerate(opp_pool)]
            probs = pf.pfsp_weights(win_rates)
            pfsp_log.append({"generation": g_idx, "learner_win_rates": win_rates, "weights": probs.tolist()})
            print(f"[v3 PFSP Gen {g_idx}] learner win rate vs snapshots {np.round(win_rates, 2).tolist()} "
                  f"-> sampling weights {np.round(probs, 3).tolist()}")
        vec_env = DummyVecEnv([
            lambda p=list(opp_pool), pr=probs: JSBSim1v1CombatV2Env(
                max_steps=MAX_STEPS, delay_steps_range=(0, 3), opponent_pool=p, pfsp_probs=pr, reward_mode="v3")
            for _ in range(4)
        ])
        if model is None:
            model = PPO("MlpPolicy", vec_env, learning_rate=3e-4, n_steps=1024, batch_size=256,
                        n_epochs=10, gamma=V3_GAMMA, gae_lambda=0.95, clip_range=0.2,
                        policy_kwargs=dict(net_arch=[256, 256]), verbose=0, seed=42)
        else:
            model.set_env(vec_env)
        cb = OutcomeCallback()
        print(f"[v3 PFSP Gen {g_idx}/{len(gen_steps)}] training {steps:,} steps (pool={len(opp_pool)})...", flush=True)
        model.learn(total_timesteps=steps, reset_num_timesteps=False, callback=cb)
        print(f"[v3 PFSP Gen {g_idx}] {cb.summary()} | elapsed {time.time() - t0:.0f}s", flush=True)
        snap = os.path.join(OUT_DIR, f"policy_1v1_v3_gen{g_idx}.onnx")
        pf.export_onnx_v2(model, snap)
        opp_pool.append(pf.make_onnx_callable(snap))

    model.save(ZIP_V3)
    pf.export_onnx_v2(model, ONNX_V3)
    with open(os.path.join(OUT_DIR, "pfsp_weights_v3.json"), "w", encoding="utf-8") as f:
        json.dump(pfsp_log, f, indent=2)
    print(f"[v3 PFSP] training done in {time.time() - t0:.0f}s -> {ONNX_V3}")

    print(f"[v3 Eval N={len(eval_seeds)}] reactive Blue, 0.4 s delay, seeds {eval_seeds[0]}-{eval_seeds[-1]}")
    cands = [("PurePursuit", lambda: pf.eval_heuristic_on_v2("PurePursuit", eval_seeds, DELAY_EVAL)),
             ("LeadPursuit", lambda: pf.eval_heuristic_on_v2("LeadPursuit", eval_seeds, DELAY_EVAL))]
    if os.path.exists(pf.ONNX_V2):
        cands.append(("Pure RL v2", lambda: pf.eval_pure_rl_v2(pf.ONNX_V2, eval_seeds, DELAY_EVAL)))
    cands.append(("Pure RL v3", lambda: pf.eval_pure_rl_v2(ONNX_V3, eval_seeds, DELAY_EVAL)))
    res = {}
    for name, fn in cands:
        w, l, c, a, lck = fn()
        res[name] = (w, l, c, a, lck)
        print(f"  {name:12s} | Win={w.mean():6.1%} Loss={l.mean():6.1%} Crash={c.mean():6.1%} "
              f"Draw={1 - w.mean() - l.mean() - c.mean():6.1%} | ATA={ms(a)} | MaxLock={ms(lck)} s")

    v3 = res["Pure RL v3"]
    path = os.path.join(EXP_DIR, "rl_v3_pure_eval.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["Policy", "Episodes", "Delay_s", "Win_Rate", "Loss_Rate", "Crash_Rate", "Draw_Rate",
                     "Mean_ATA_deg", "Max_Lock_s", "p_v3_vs_this_Win_Fisher"])
        for name, (w, l, c, a, lck) in res.items():
            p = "-" if name == "Pure RL v3" else f"{fisher_p(v3[0], w):.3e}"
            wr.writerow([name, len(w), "0.4", f"{w.mean():.1%}", f"{l.mean():.1%}", f"{c.mean():.1%}",
                         f"{1 - w.mean() - l.mean() - c.mean():.1%}", ms(a), ms(lck), p])
    for ref in ("PurePursuit", "LeadPursuit", "Pure RL v2"):
        if ref in res:
            print(f"[v3 Stats] Pure RL v3 vs {ref}: p_win(Fisher)={fisher_p(v3[0], res[ref][0]):.3e}")
    print(f"[v3] Saved {path}")


# ---------------------------------------------------------------------------------------------
def train_residual(total_steps, eval_seeds):
    t0 = time.time()
    for sd in RES_TRAIN_SEEDS:
        vec_env = DummyVecEnv([
            lambda: rs.ResidualCombatEnv(max_steps=MAX_STEPS, delay_steps_range=(0, 3), reward_mode="v3")
            for _ in range(4)
        ])
        model = PPO("MlpPolicy", vec_env, learning_rate=3e-4, n_steps=1024, batch_size=256,
                    n_epochs=10, gamma=V3_GAMMA, policy_kwargs=dict(net_arch=[128, 128]),
                    verbose=0, seed=sd)
        cb = OutcomeCallback()
        print(f"[v3 Residual seed {sd}] training {total_steps:,} steps...", flush=True)
        model.learn(total_timesteps=total_steps, callback=cb)
        rs.export_onnx(model, res_v3_path(sd))
        print(f"[v3 Residual seed {sd}] {cb.summary()} -> {res_v3_path(sd)} | elapsed {time.time() - t0:.0f}s",
              flush=True)

    print(f"[v3 Residual Eval N={len(eval_seeds)}] reactive Blue, 0.4 s delay, seeds {eval_seeds[0]}-{eval_seeds[-1]}")
    modes = [("LeadPursuit", "LeadPursuit", None)]
    modes += [(f"Residual v2 seed{sd}", "Lead+ResidualRL", rs.onnx_res_path(sd))
              for sd in RES_TRAIN_SEEDS if os.path.exists(rs.onnx_res_path(sd))]
    modes += [(f"Residual v3 seed{sd}", "Lead+ResidualRL", res_v3_path(sd)) for sd in RES_TRAIN_SEEDS]
    res = {}
    for name, mode, path in modes:
        w, a, lck, outc = rs.eval_policy(mode, eval_seeds, delay_steps=DELAY_EVAL, onnx_path=path)
        res[name] = (w, a, lck, outc)
        c = Counter(outc)
        print(f"  {name:20s} | Win={w.mean():6.1%} Draw={c['draw'] / len(w):6.1%} Loss={c['loss'] / len(w):6.1%} "
              f"Crash={c['crash'] / len(w):6.1%} | ATA={ms(a)} | MaxLock={ms(lck)} s")

    lead_w, lead_a = res["LeadPursuit"][0], res["LeadPursuit"][1]
    out_rows = []
    for tag in ("v2", "v3"):
        names = [n for n in res if n.startswith(f"Residual {tag}")]
        if not names:
            continue
        wr_seeds = np.array([res[n][0].mean() * 100 for n in names])
        pooled_w = np.concatenate([res[n][0] for n in names])
        pooled_a = np.concatenate([res[n][1] for n in names])
        p_w, p_a = fisher_p(pooled_w, lead_w), welch_p(pooled_a, lead_a)
        print(f"[v3 Stats] Residual {tag}: win per seed {np.round(wr_seeds, 1).tolist()} -> "
              f"{wr_seeds.mean():.1f} ± {wr_seeds.std(ddof=1) if len(wr_seeds) > 1 else 0:.1f}% "
              f"(Lead {lead_w.mean():.1%}) | pooled vs Lead p_win={p_w:.3e}, p_ATA={p_a:.3e}")
        out_rows.append([f"Residual {tag} pooled ({len(names)} seeds)", len(pooled_w), f"{pooled_w.mean():.1%}",
                         f"{wr_seeds.mean():.1f} ± {wr_seeds.std(ddof=1) if len(wr_seeds) > 1 else 0:.1f}%",
                         ms(pooled_a), f"{p_w:.3e}", f"{p_a:.3e}"])

    path = os.path.join(EXP_DIR, "opt1_residual_rl_v3_eval.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["Method", "Episodes", "Win_Rate", "Across_Seed_Win", "Mean_ATA_deg",
                     "p_vs_Lead_Win_Fisher", "p_vs_Lead_ATA_Welch"])
        for name, (w, a, lck, outc) in res.items():
            p_w = "-" if name == "LeadPursuit" else f"{fisher_p(w, lead_w):.3e}"
            p_a = "-" if name == "LeadPursuit" else f"{welch_p(a, lead_a):.3e}"
            wr.writerow([name, len(w), f"{w.mean():.1%}", "-", ms(a), p_w, p_a])
        wr.writerows(out_rows)
    print(f"[v3] Saved {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["diagnose", "pure", "residual"])
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: ~2%% of the training steps and 10 eval episodes (numbers meaningless)")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="multiply training steps (default 1.0 = same budget as v2, for a fair comparison)")
    args = ap.parse_args()
    k = 0.02 if args.quick else args.scale
    n_eval = 10 if args.quick else 100
    if args.stage == "diagnose":
        diagnose(PURE_SEEDS[:n_eval])
    elif args.stage == "pure":
        train_pure([max(2048, int(s * k)) for s in PURE_GEN_STEPS], PURE_SEEDS[:n_eval])
    else:
        train_residual(max(2048, int(RES_STEPS * k)), RES_SEEDS[:n_eval])


if __name__ == "__main__":
    main()
