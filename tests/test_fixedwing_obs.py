"""Training/deployment observation contract (fixwing_common.fixedwing_obs)."""
import ast
import math
from pathlib import Path

import numpy as np
import pytest

from fixwing_common import fixedwing_obs as fo
from fixwing_common.geometry import euler_to_quat_frd, quat_to_euler_frd

REPO = Path(__file__).resolve().parents[1]


def test_quaternion_round_trip():
    for roll, pitch, yaw in [(0.0, 0.0, 0.0), (0.3, -0.2, 1.4), (-0.6, 0.25, -2.9)]:
        r, p, y = quat_to_euler_frd(euler_to_quat_frd(roll, pitch, yaw))
        assert r == pytest.approx(roll, abs=1e-9)
        assert p == pytest.approx(pitch, abs=1e-9)
        assert y == pytest.approx(yaw, abs=1e-9)


def test_reference_turn_radius():
    # R_ref = V^2 / (g tan 35 deg)
    assert fo.C172P.r_ref == pytest.approx(48.87 ** 2 / (9.81 * math.tan(math.radians(35.0))), rel=1e-3)
    assert fo.RC_CESSNA.r_ref == pytest.approx(18.0 ** 2 / (9.81 * math.tan(math.radians(35.0))), rel=1e-6)


def _scaled_state(profile, k_pos=(1.2, -0.4, 0.05), yaw=0.7, roll=0.2, pitch=0.05,
                  k_rate=0.6, k_speed=1.1, k_climb=0.08, band=-0.3):
    r, v = profile.r_ref, profile.v_cruise
    alt = profile.alt_floor + (band + 1.0) / 2.0 * (profile.alt_ceiling - profile.alt_floor)
    return dict(rel_e=k_pos[0] * r, rel_n=k_pos[1] * r, rel_up=k_pos[2] * r, yaw=yaw, roll=roll, pitch=pitch,
                yaw_rate=k_rate * v / r, ground_speed=k_speed * v, climb_rate=k_climb * v, alt=alt)


def test_observation_is_dimensionless_across_airframes():
    """The same flight situation in R_ref / V_c units must give the same observation on
    c172p (training) and gz_rc_cessna (deployment) - no hand-tuned scales."""
    o_train = fo.build_obs(fo.C172P, **_scaled_state(fo.C172P))
    o_deploy = fo.build_obs(fo.RC_CESSNA, **_scaled_state(fo.RC_CESSNA))
    assert o_train.shape == (fo.OBS_DIM,)
    assert o_train.dtype == np.float32
    np.testing.assert_allclose(o_train, o_deploy, atol=1e-5)


def test_map_action_limits():
    for prof in fo.PROFILES.values():
        r, p, t = fo.map_action(prof, [1.0, -1.0, 1.0])
        assert r == pytest.approx(prof.bank_limit)
        assert p == pytest.approx(-prof.pitch_limit)
        assert prof.thr_min <= t <= prof.thr_max
        r, p, t = fo.map_action(prof, [5.0, 5.0, -5.0])  # clipped
        assert r == pytest.approx(prof.bank_limit)
        assert t == pytest.approx(max(prof.thr_min, prof.thr_trim - prof.thr_span))


def _calls(src: str):
    names = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            names.add(f"{node.func.value.id}.{node.func.attr}")
    return names


@pytest.mark.parametrize("rel", ["rl_jsbsim/ros2_onnx_policy_node.py", "rl_jsbsim/jsbsim_fixwing_env.py"])
def test_train_and_deploy_use_shared_builder(rel):
    calls = _calls((REPO / rel).read_text(encoding="utf-8"))
    assert "fo.build_obs" in calls, f"{rel} must build observations through fixedwing_obs"
    assert "fo.map_action" in calls, f"{rel} must map actions through fixedwing_obs"


def test_deploy_node_decides_at_policy_rate():
    src = (REPO / "rl_jsbsim/ros2_onnx_policy_node.py").read_text(encoding="utf-8")
    assert "SETPOINT_HZ // fo.POLICY_HZ" in src
    assert "obs_version" in src


def test_env_observation_matches_shared_builder():
    jsbsim = pytest.importorskip("jsbsim")  # noqa: F841
    pytest.importorskip("gymnasium")
    from jsbsim_fixwing_env import JSBSimFixedWingEnv

    env = JSBSimFixedWingEnv(aircraft="c172p", domain_rand=False)
    obs, info = env.reset(seed=0)
    for _ in range(5):
        obs, _, term, trunc, info = env.step(np.array([0.3, 0.1, 0.0], dtype=np.float32))
    ego, tgt = info["ego"], info["target"]
    expected = fo.build_obs(fo.C172P, tgt[0] - ego["east"], tgt[1] - ego["north"], tgt[2] - ego["alt"],
                            yaw=ego["yaw"], roll=ego["roll"], pitch=ego["pitch"], yaw_rate=ego["yaw_rate"],
                            ground_speed=ego["ground_speed"], climb_rate=ego["vz"], alt=ego["alt"])
    np.testing.assert_allclose(obs, expected, atol=1e-6)
    assert env.dt_ctrl == pytest.approx(1.0 / fo.POLICY_HZ)
