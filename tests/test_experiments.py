"""Experiment-level invariants (need jsbsim; skipped otherwise)."""
import math
import re
from collections import deque
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def test_delay_estimator_starts_without_prior_and_converges():
    pytest.importorskip("jsbsim")
    pytest.importorskip("matplotlib")
    from exp4_adaptive_delay_mpc import OnlineDelayEstimator, TAU_INIT

    dt, true_lag = 0.04, 10  # 0.40 s
    est = OnlineDelayEstimator(dt=dt)
    assert est.tau_hat == TAU_INIT == 0.0
    alpha = dt / (0.66 + dt)
    phi_nom, hist = 0.0, deque([0.0] * (true_lag + 1), maxlen=true_lag + 1)
    for k in range(600):
        cmd = 0.4 * math.sin(2.0 * math.pi * k * dt / 4.0)
        phi_nom += alpha * (cmd - phi_nom)
        hist.append(phi_nom)
        est.update(cmd, hist[0])  # measured roll = nominal response delayed by true_lag steps
    assert est.tau_hat == pytest.approx(true_lag * dt, abs=0.06)


def test_exp1_methods_share_gains_and_names():
    pytest.importorskip("jsbsim")
    pytest.importorskip("matplotlib")
    import exp1_fair_ablation as e1
    assert e1.METHODS == [e1.M_BASE, e1.M_PREVIEW, e1.M_PRED, e1.M_PRED_FIXED]
    src = (REPO / "paper_experiments/exp1_fair_ablation.py").read_text(encoding="utf-8")
    assert "MPC" not in re.sub(r'""".*?"""', "", src, flags=re.S), "the predictor is not an MPC"


def test_combat_lock_rule_and_reactive_opponent():
    pytest.importorskip("jsbsim")
    pytest.importorskip("gymnasium")
    from jsbsim_1v1_combat_env import JSBSim1v1CombatEnv, LOCK_WIN_S
    from jsbsim_1v1_v2_env import JSBSim1v1CombatV2Env, reactive_blue_action

    env = JSBSim1v1CombatEnv()
    assert env.lock_goal_steps * env.dt_ctrl == pytest.approx(LOCK_WIN_S)
    v2 = JSBSim1v1CombatV2Env()
    v2.reset(seed=0)
    a = reactive_blue_action(v2.blue.get_state(), v2.red.get_state(), 0.0)
    assert a.shape == (3,) and np.all(np.abs(a) <= 1.0)


def test_pfsp_weights_prefer_hard_opponents():
    for mod in ("stable_baselines3", "onnxruntime", "jsbsim", "scipy", "torch", "matplotlib"):
        pytest.importorskip(mod)
    from train_1v1_v2_pfsp import pfsp_weights
    w = pfsp_weights([0.9, 0.5, 0.1])
    assert w.sum() == pytest.approx(1.0)
    assert w[0] < w[1] < w[2]


def test_no_hardcoded_drive_paths_in_code():
    pat = re.compile(r'''(=|\()\s*r?["'](?:[dD]:\\\\?Fixwing|/mnt/d/Fixwing)''')
    offenders = []
    for py in REPO.rglob("*.py"):
        if ".fixwing-runs" in py.parts or "tests" in py.parts:
            continue
        for i, line in enumerate(py.read_text(encoding="utf-8").splitlines(), 1):
            if pat.search(line):
                offenders.append(f"{py.relative_to(REPO)}:{i}")
    assert not offenders, offenders
