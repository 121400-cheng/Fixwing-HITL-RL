# -*- coding: utf-8 -*-
"""
Follow-up to the reward-v3 runs of 2026-12-13 (train_v3_reward_fix.py). Four questions:

  eval_big     Is residual RL v3's win-rate gain over LeadPursuit real? (75% vs 66%, p=0.092 at
               N=100.) No training: re-evaluate the existing models on 400 episodes per policy
               (seeds 2000-2399; the first 100 are the 7.1 seeds, so they must reproduce 7.1).
  pure_seeds   Is pure RL v3's 70% repeatable? Train seeds 43 and 44 with exactly the seed-42
               recipe, then evaluate all three seeds on 400 episodes (seeds 1000-1399).
  grid         Exp 2 rebuilt with the v3 models + screening of harder scenarios. Heuristics and
               the (normally trained) v3 models on: 0.0 / 0.4 / 0.6 s delay (Exp 2 SITL/HITL),
               head-on start, defensive start, defensive + 0.8 s + faster Blue. Shows where
               LeadPursuit actually struggles. Fresh seeds 3000+.
  hard_train   Train pure RL v3 (seeds 42/43/44) and residual RL v3 (10/20/30) on the hard
               distribution: random start (offensive / head-on / defensive), 0-0.8 s delay,
               Blue 245-285 kt. Same step budget as before.
  hard_eval    Normal-trained vs hard-trained models vs heuristics on the hard scenarios
               (seeds 4000+). Answers: does RL beat the heuristics where they struggle?

Existing v2/v3 models and CSVs are never overwritten. Trained models are skipped when their
file already exists (resume after an interruption); pass --retrain to force.
--quick runs every stage at toy size with *_smoke file names (code check only).

  python air_combat_1v1/train_v3_next.py eval_big|pure_seeds|grid|hard_train|hard_eval [--quick]
"""
import argparse
import csv
import functools
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_1v1_v2_pfsp as pf  # noqa: E402
import train_residual_rl_3seeds as rs  # noqa: E402
import train_v3_reward_fix as v3  # noqa: E402
from jsbsim_1v1_v2_env import JSBSim1v1CombatV2Env, V3_GAMMA  # noqa: E402
from jsbsim_1v1_combat_env import wrap_pi  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR, EXP_DIR = pf.OUT_DIR, pf.EXP_DIR
MAX_STEPS = 150
PURE_TRAIN_SEEDS = [42, 43, 44]
RES_TRAIN_SEEDS = [10, 20, 30]
PURE_GEN_STEPS = v3.PURE_GEN_STEPS
RES_STEPS = v3.RES_STEPS

NORMAL_TRAIN = dict(delay_steps_range=(0, 3), reward_mode="v3")  # = the seed-42 v3 recipe
HARD_TRAIN = dict(delay_steps_range=(0, 4), reward_mode="v3", start="mixed", blue_vc_kts=(245.0, 285.0))

SCENARIOS = {  # name: (start, delay steps at 5 Hz, Blue airspeed kt)
    "base_0.0s": ("offensive", 0, 245.0),
    "base_0.4s": ("offensive", 2, 245.0),
    "base_0.6s": ("offensive", 3, 245.0),
    "headon_0.4s": ("neutral", 2, 245.0),
    "defensive_0.4s": ("defensive", 2, 245.0),
    "defensive_0.8s_fastblue": ("defensive", 4, 285.0),
}
GRID = list(SCENARIOS)
HARD = ["base_0.4s", "headon_0.4s", "defensive_0.4s", "defensive_0.8s_fastblue"]

# Win counts on the first 100 seeds, from the 2026-12-13 run, used as a consistency check.
EXPECTED_2000 = {"PurePursuit": 57, "LeadPursuit": 66, "Residual v2 seed10": 74, "Residual v2 seed20": 58,
                 "Residual v2 seed30": 62, "Residual v3 seed10": 73, "Residual v3 seed20": 81,
                 "Residual v3 seed30": 71}
EXPECTED_1000 = {"PurePursuit": 68, "LeadPursuit": 73, "Pure v3 seed42": 70}

QUICK = False


def sfx():
    return "_smoke" if QUICK else ""


def pure_path(tag, seed):
    if tag == "v3" and seed == 42:
        return v3.ONNX_V3
    return os.path.join(OUT_DIR, f"policy_1v1_{tag}_pure_rl_seed{seed}{sfx()}.onnx")


def res_path(tag, seed):
    if tag == "v2":
        return rs.onnx_res_path(seed)
    if tag == "v3":
        return v3.res_v3_path(seed)
    return os.path.join(OUT_DIR, f"policy_residual_rl_{tag}_seed{seed}{sfx()}.onnx")


# ---------------------------------------------------------------------------------------------
class R:
    """Per-episode outcomes of one policy (or a pooled group)."""

    def __init__(self, outcomes, ata, lock):
        self.o = np.asarray(outcomes)
        self.ata = np.asarray(ata, dtype=float)
        self.lock = np.asarray(lock, dtype=float)

    def __add__(self, other):
        return R(np.concatenate([self.o, other.o]), np.concatenate([self.ata, other.ata]),
                 np.concatenate([self.lock, other.lock]))

    def __len__(self):
        return len(self.o)

    def rate(self, k):
        return float(np.mean(self.o == k))

    @property
    def win(self):
        return (self.o == "win").astype(float)


def pool(rs_list):
    return functools.reduce(lambda a, b: a + b, rs_list)


def pure_pursuit_action(env):
    r_st, b_st = env.red.get_state(), env.blue.get_state()
    rel = b_st["pos"] - r_st["pos"]
    dist = float(np.linalg.norm(rel)) + 1e-6
    d_psi = wrap_pi(math.atan2(rel[0], rel[1]) - r_st["yaw"])
    return np.array([
        np.clip(2.0 * d_psi, math.radians(-60), math.radians(60)) / math.radians(65.0),
        np.clip(0.0045 * rel[2], math.radians(-15), math.radians(18)) / math.radians(20.0),
        ((0.78 if dist > 550 else 0.62) - 0.725) / 0.275,
    ], dtype=np.float32)


def run_policy(kind, onnx, scenario, seeds):
    """kind: PurePursuit | LeadPursuit | pure | residual."""
    start, delay, blue_vc = SCENARIOS[scenario]
    kw = dict(max_steps=MAX_STEPS, delay_steps_range=(delay, delay), opponent_pool=[],
              start=start, blue_vc_kts=(blue_vc, blue_vc))
    env = rs.ResidualCombatEnv(**kw) if kind == "residual" else JSBSim1v1CombatV2Env(**kw)
    sess = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"]) if onnx else None
    outs, atas, locks = [], [], []
    for s in seeds:
        obs, _ = env.reset(seed=s)
        ep_ata, max_lock, info = [], 0.0, {"outcome": "draw"}
        for _ in range(MAX_STEPS):
            if kind == "PurePursuit":
                act = pure_pursuit_action(env)
            elif kind == "LeadPursuit":
                act = rs.lead_pursuit_base_action(env)
            else:
                act = sess.run(["action"], {"obs": obs.reshape(1, -1).astype(np.float32)})[0][0]
            obs, _, term, trunc, info = env.step(act)
            ep_ata.append(info["ata_deg"])
            max_lock = max(max_lock, info["red_lock"])
            if term or trunc:
                break
        outs.append(info["outcome"])
        atas.append(float(np.mean(ep_ata)))
        locks.append(max_lock)
    return R(outs, atas, locks)


def fisher_p(a, b):
    return stats.fisher_exact([[int(a.win.sum()), len(a) - int(a.win.sum())],
                               [int(b.win.sum()), len(b) - int(b.win.sum())]])[1]


def welch_p(a, b):
    return stats.ttest_ind(a.ata, b.ata, equal_var=False).pvalue


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def ms(a):
    return f"{np.mean(a):.2f} ± {np.std(a, ddof=1):.2f}" if len(a) > 1 else f"{np.mean(a):.2f}"


def report(name, r, ref=None, ref_name=""):
    lo, hi = wilson(int(r.win.sum()), len(r))
    line = (f"  {name:28s} n={len(r):4d} | Win={r.rate('win'):6.1%} [{lo:.0%}-{hi:.0%}] Draw={r.rate('draw'):6.1%} "
            f"Loss={r.rate('loss'):6.1%} Crash={r.rate('crash'):6.1%} | ATA={ms(r.ata)} | Lock={ms(r.lock)} s")
    if ref is not None:
        line += f" | vs {ref_name}: p_win={fisher_p(r, ref):.3g} p_ATA={welch_p(r, ref):.3g}"
    print(line, flush=True)


def csv_rows(scenario, items, ref_name):
    ref = dict(items).get(ref_name)
    rows = []
    for name, r in items:
        lo, hi = wilson(int(r.win.sum()), len(r))
        is_ref = name == ref_name or ref is None
        rows.append([scenario, name, len(r), f"{r.rate('win'):.1%}", f"{lo:.1%}-{hi:.1%}", f"{r.rate('draw'):.1%}",
                     f"{r.rate('loss'):.1%}", f"{r.rate('crash'):.1%}", ms(r.ata), ms(r.lock),
                     "-" if is_ref else f"{fisher_p(r, ref):.3e}", "-" if is_ref else f"{welch_p(r, ref):.3e}"])
    return rows


CSV_HEAD = ["Scenario", "Policy", "Episodes", "Win", "Win_95CI_Wilson", "Draw", "Loss", "Crash",
            "Mean_ATA_deg", "Max_Lock_s", "p_Win_vs_LeadPursuit_Fisher", "p_ATA_vs_LeadPursuit_Welch"]


def write_csv(name, rows):
    path = os.path.join(EXP_DIR, f"{name}{sfx()}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEAD)
        w.writerows(rows)
    print(f"[saved] {path}")


def plot_bars(table, scenarios, groups, title, name):
    """table[(scenario, group)] = R. Win-rate bars with Wilson 95% CI, plus loss-rate panel."""
    colors = ["#94A3B8", "#F59E0B", "#0284C7", "#7C3AED", "#16A34A", "#DC2626"]
    fig, axs = plt.subplots(2, 1, figsize=(max(8.0, 2.2 * len(scenarios)), 7.4), dpi=180, sharex=True)
    width = 0.8 / len(groups)
    x = np.arange(len(scenarios))
    for gi, g in enumerate(groups):
        for ax, key in ((axs[0], "win"), (axs[1], "loss")):
            vals, err_lo, err_hi = [], [], []
            for sc in scenarios:
                r = table[(sc, g)]
                k = int((r.o == key).sum())
                lo, hi = wilson(k, len(r))
                vals.append(100 * k / len(r))
                err_lo.append(100 * k / len(r) - 100 * lo)
                err_hi.append(100 * hi - 100 * k / len(r))
            ax.bar(x + (gi - (len(groups) - 1) / 2) * width, vals, width, yerr=[err_lo, err_hi], capsize=2,
                   color=colors[gi % len(colors)], label=g, edgecolor="#1E293B", lw=0.5)
    axs[0].set_ylabel("胜率 (%)，误差棒 = 95% Wilson CI")
    axs[1].set_ylabel("负率 (%)")
    axs[0].set_ylim(0, 105)
    axs[0].set_title(title)
    axs[1].set_xticks(x)
    axs[1].set_xticklabels(scenarios, fontsize=8.5)
    for ax in axs:
        ax.grid(True, axis="y", ls="--", alpha=0.45)
    axs[0].legend(fontsize=8, ncol=min(3, len(groups)))
    plt.tight_layout()
    path = os.path.join(EXP_DIR, f"{name}{sfx()}.png")
    plt.savefig(path)
    plt.close(fig)
    print(f"[saved] {path}")


def consistency(results, expected, seeds):
    if QUICK:
        return
    first = set(range(seeds[0], seeds[0] + 100))
    idx = [i for i, s in enumerate(seeds) if s in first]
    bad = []
    for name, want in expected.items():
        if name in results:
            got = int(results[name].win[idx].sum())
            if got != want:
                bad.append(f"{name}: {got} (expected {want})")
    if bad:
        print("[check] WARNING - first 100 seeds do not reproduce the 2026-12-13 run: " + "; ".join(bad))
    else:
        print("[check] OK - first 100 seeds reproduce the 2026-12-13 win counts exactly")


# ---------------------------------------------------------------------------------------------
def train_pure(tag, seed, train_kw, gen_steps, n_pfsp, retrain):
    final = pure_path(tag, seed)
    if not QUICK and not retrain and os.path.exists(final) and os.path.getsize(final) > 0:
        print(f"[train] {final} exists, skipping (use --retrain to force)")
        return
    t0 = time.time()
    opp_pool, model = [], None
    for g_idx, steps in enumerate(gen_steps, start=1):
        probs = None
        if opp_pool:
            wr = []
            for i, opp in enumerate(opp_pool):
                env = JSBSim1v1CombatV2Env(max_steps=MAX_STEPS, opponent_pool=[opp], pfsp_probs=[1.0],
                                           pool_prob=1.0, **train_kw)
                wins = 0
                for k in range(n_pfsp):
                    obs, _ = env.reset(seed=50_000 + 1000 * g_idx + 100 * i + k)
                    info = {"outcome": "draw"}
                    for _ in range(MAX_STEPS):
                        obs, _, term, trunc, info = env.step(model.predict(obs, deterministic=True)[0])
                        if term or trunc:
                            break
                    wins += info["outcome"] == "win"
                wr.append(wins / n_pfsp)
            probs = pf.pfsp_weights(wr)
            print(f"[{tag} pure s{seed} Gen {g_idx}] win rate vs snapshots {np.round(wr, 2).tolist()} "
                  f"-> weights {np.round(probs, 3).tolist()}", flush=True)
        vec_env = DummyVecEnv([
            lambda p=list(opp_pool), pr=probs: JSBSim1v1CombatV2Env(
                max_steps=MAX_STEPS, opponent_pool=p, pfsp_probs=pr, **train_kw)
            for _ in range(4)
        ])
        if model is None:
            model = PPO("MlpPolicy", vec_env, learning_rate=3e-4, n_steps=1024, batch_size=256,
                        n_epochs=10, gamma=V3_GAMMA, gae_lambda=0.95, clip_range=0.2,
                        policy_kwargs=dict(net_arch=[256, 256]), verbose=0, seed=seed)
        else:
            model.set_env(vec_env)
        cb = v3.OutcomeCallback()
        model.learn(total_timesteps=steps, reset_num_timesteps=False, callback=cb)
        print(f"[{tag} pure s{seed} Gen {g_idx}/{len(gen_steps)}] {steps:,} steps | {cb.summary()} | "
              f"{time.time() - t0:.0f}s", flush=True)
        snap = os.path.join(OUT_DIR, f"policy_1v1_{tag}_s{seed}_gen{g_idx}{sfx()}.onnx")
        pf.export_onnx_v2(model, snap)
        opp_pool.append(pf.make_onnx_callable(snap))
    pf.export_onnx_v2(model, final)
    print(f"[{tag} pure s{seed}] -> {final}", flush=True)


def train_residual(tag, seed, train_kw, steps, retrain):
    final = res_path(tag, seed)
    if not QUICK and not retrain and os.path.exists(final) and os.path.getsize(final) > 0:
        print(f"[train] {final} exists, skipping (use --retrain to force)")
        return
    t0 = time.time()
    vec_env = DummyVecEnv([lambda: rs.ResidualCombatEnv(max_steps=MAX_STEPS, **train_kw) for _ in range(4)])
    model = PPO("MlpPolicy", vec_env, learning_rate=3e-4, n_steps=1024, batch_size=256, n_epochs=10,
                gamma=V3_GAMMA, policy_kwargs=dict(net_arch=[128, 128]), verbose=0, seed=seed)
    cb = v3.OutcomeCallback()
    model.learn(total_timesteps=steps, callback=cb)
    rs.export_onnx(model, final)
    print(f"[{tag} residual s{seed}] {steps:,} steps | {cb.summary()} | {time.time() - t0:.0f}s -> {final}",
          flush=True)


# ---------------------------------------------------------------------------------------------
def stage_eval_big(n):
    seeds = list(range(2000, 2000 + n))
    print(f"[eval_big] base_0.4s, {n} episodes per policy, seeds {seeds[0]}-{seeds[-1]}")
    res = {"PurePursuit": run_policy("PurePursuit", None, "base_0.4s", seeds),
           "LeadPursuit": run_policy("LeadPursuit", None, "base_0.4s", seeds)}
    for tag in ("v2", "v3"):
        for sd in RES_TRAIN_SEEDS:
            res[f"Residual {tag} seed{sd}"] = run_policy("residual", res_path(tag, sd), "base_0.4s", seeds)
    consistency(res, EXPECTED_2000, seeds)
    lead = res["LeadPursuit"]
    for name, r in res.items():
        report(name, r, None if name == "LeadPursuit" else lead, "Lead")
    items = list(res.items())
    for tag in ("v2", "v3"):
        names = [f"Residual {tag} seed{sd}" for sd in RES_TRAIN_SEEDS]
        per = np.array([res[k].rate("win") * 100 for k in names])
        pooled = pool([res[k] for k in names])
        print(f"[eval_big] Residual {tag}: per-seed win {np.round(per, 1).tolist()} -> {per.mean():.1f} ± "
              f"{per.std(ddof=1):.1f}% (n=3 seeds)")
        report(f"Residual {tag} pooled", pooled, lead, "Lead")
        items.append((f"Residual {tag} pooled (3 seeds)", pooled))
    write_csv("opt1_residual_rl_v3_400ep", csv_rows("base_0.4s", items, "LeadPursuit"))
    table = {("base_0.4s", k): r for k, r in [("PurePursuit", res["PurePursuit"]), ("LeadPursuit", lead),
                                               ("Residual v2 (3 seeds)", items[-2][1]),
                                               ("Residual v3 (3 seeds)", items[-1][1])]}
    plot_bars(table, ["base_0.4s"], ["PurePursuit", "LeadPursuit", "Residual v2 (3 seeds)", "Residual v3 (3 seeds)"],
              f"7.1 残差 RL：每个策略 {n} 局（0.4 s 延迟，反应式蓝机）", "opt1_residual_rl_v3_400ep")


def stage_pure_seeds(n, gen_steps, n_pfsp, retrain):
    for sd in PURE_TRAIN_SEEDS[1:]:
        train_pure("v3", sd, NORMAL_TRAIN, gen_steps, n_pfsp, retrain)
    seeds = list(range(1000, 1000 + n))
    print(f"[pure_seeds] base_0.4s, {n} episodes per policy, seeds {seeds[0]}-{seeds[-1]}")
    res = {"PurePursuit": run_policy("PurePursuit", None, "base_0.4s", seeds),
           "LeadPursuit": run_policy("LeadPursuit", None, "base_0.4s", seeds)}
    for sd in PURE_TRAIN_SEEDS:
        res[f"Pure v3 seed{sd}"] = run_policy("pure", pure_path("v3", sd), "base_0.4s", seeds)
    consistency(res, EXPECTED_1000, seeds)
    lead = res["LeadPursuit"]
    for name, r in res.items():
        report(name, r, None if name == "LeadPursuit" else lead, "Lead")
    names = [f"Pure v3 seed{sd}" for sd in PURE_TRAIN_SEEDS]
    per = np.array([res[k].rate("win") * 100 for k in names])
    pooled = pool([res[k] for k in names])
    print(f"[pure_seeds] Pure v3: per-seed win {np.round(per, 1).tolist()} -> {per.mean():.1f} ± "
          f"{per.std(ddof=1):.1f}% (n=3 seeds)")
    report("Pure v3 pooled", pooled, lead, "Lead")
    report("Pure v3 pooled", pooled, res["PurePursuit"], "PurePursuit")
    items = list(res.items()) + [("Pure v3 pooled (3 seeds)", pooled)]
    write_csv("rl_v3_pure_3seeds_400ep", csv_rows("base_0.4s", items, "LeadPursuit"))
    table = {("base_0.4s", "PurePursuit"): res["PurePursuit"], ("base_0.4s", "LeadPursuit"): lead}
    table.update({("base_0.4s", k): res[k] for k in names})
    plot_bars(table, ["base_0.4s"], ["PurePursuit", "LeadPursuit"] + names,
              f"6.3 纯 RL v3 三个训练种子：每个策略 {n} 局（0.4 s 延迟）", "rl_v3_pure_3seeds_400ep")


def eval_matrix(scenarios, units, seed0, n, title, name):
    """units: list of (group label, kind, [onnx paths or None])."""
    table, rows = {}, []
    for si, sc in enumerate(scenarios):
        seeds = list(range(seed0 + 1000 * si, seed0 + 1000 * si + n))
        print(f"\n[{name}] scenario {sc} {SCENARIOS[sc]} | {n} episodes per model, seeds {seeds[0]}+", flush=True)
        items = []
        for label, kind, paths in units:
            rr = [run_policy(kind, p, sc, seeds) for p in (paths or [None])]
            if len(rr) > 1:
                per_seed = ", ".join(f"{r.rate('win'):.0%}" for r in rr)
                print(f"    {label}: per-seed win {per_seed}")
            table[(sc, label)] = pool(rr)
            items.append((label, table[(sc, label)]))
        lead = table[(sc, "LeadPursuit")]
        for label, r in items:
            report(label, r, None if label == "LeadPursuit" else lead, "Lead")
        rows += csv_rows(sc, items, "LeadPursuit")
        if lead.rate("win") < 0.5:
            print(f"  -> LeadPursuit wins only {lead.rate('win'):.0%} here: a scenario where heuristics struggle")
    write_csv(name, rows)
    plot_bars(table, scenarios, [u[0] for u in units], title, name)


def stage_grid(n):
    units = [("PurePursuit", "PurePursuit", None), ("LeadPursuit", "LeadPursuit", None),
             ("Pure RL v3 (3 seeds)", "pure", [pure_path("v3", s) for s in PURE_TRAIN_SEEDS]),
             ("Residual v3 (3 seeds)", "residual", [res_path("v3", s) for s in RES_TRAIN_SEEDS])]
    eval_matrix(GRID, units, 3000, n, "实验二(v3)及难度筛选：常规训练模型 vs 启发式（反应式蓝机）",
                "exp2_v3_scenario_grid")


def stage_hard_train(gen_steps, res_steps, n_pfsp, retrain):
    for sd in PURE_TRAIN_SEEDS:
        train_pure("v3hard", sd, HARD_TRAIN, gen_steps, n_pfsp, retrain)
    for sd in RES_TRAIN_SEEDS:
        train_residual("v3hard", sd, HARD_TRAIN, res_steps, retrain)


def stage_hard_eval(n):
    units = [("PurePursuit", "PurePursuit", None), ("LeadPursuit", "LeadPursuit", None),
             ("Pure v3 normal-trained", "pure", [pure_path("v3", s) for s in PURE_TRAIN_SEEDS]),
             ("Pure v3 hard-trained", "pure", [pure_path("v3hard", s) for s in PURE_TRAIN_SEEDS]),
             ("Residual v3 normal-trained", "residual", [res_path("v3", s) for s in RES_TRAIN_SEEDS]),
             ("Residual v3 hard-trained", "residual", [res_path("v3hard", s) for s in RES_TRAIN_SEEDS])]
    eval_matrix(HARD, units, 4000, n, "困难场景：常规训练 vs 困难训练 vs 启发式（RL 为 3 种子合并）",
                "rl_v3_hard_eval")


def main():
    global QUICK
    for stream in (sys.stdout, sys.stderr):  # Windows pipes default to cp1252
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["eval_big", "pure_seeds", "grid", "hard_train", "hard_eval"])
    ap.add_argument("--quick", action="store_true", help="toy-size run, *_smoke outputs (code check only)")
    ap.add_argument("--retrain", action="store_true", help="retrain even if the model file exists")
    args = ap.parse_args()
    QUICK = args.quick
    t0 = time.time()
    gen_steps = [2048] * 3 if QUICK else PURE_GEN_STEPS
    res_steps = 2048 if QUICK else RES_STEPS
    n_pfsp = 3 if QUICK else pf.N_PFSP_EVAL
    if args.stage == "eval_big":
        stage_eval_big(5 if QUICK else 400)
    elif args.stage == "pure_seeds":
        stage_pure_seeds(5 if QUICK else 400, gen_steps, n_pfsp, args.retrain)
    elif args.stage == "grid":
        stage_grid(3 if QUICK else 100)
    elif args.stage == "hard_train":
        stage_hard_train(gen_steps, res_steps, n_pfsp, args.retrain)
    else:
        stage_hard_eval(3 if QUICK else 100)
    print(f"[{args.stage}] done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
