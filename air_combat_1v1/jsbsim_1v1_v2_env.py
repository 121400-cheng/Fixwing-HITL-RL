# -*- coding: utf-8 -*-
"""
Upgraded 1v1 Fixed-Wing Air Combat Environment (v2) implementing RL Optimizations #2-#5:
  #2 Reactive Rule Opponent (defensive break turns + counter-pursuit) + self-play opponent pool
     (sampling weights are supplied by the trainer; train_1v1_v2_pfsp.py uses win-rate PFSP)
  #3 Redesigned Reward: ATA/AA/WEZ + Specific Energy (h + V^2/2g) + Enemy-Lock Penalty + Stall Penalty
  #4 Delay-Aware Observation: 4-Frame History Stacking + Previous Action (76-dim) for non-Markovian HITL delay
  #5 Normalization: distances by R_ref = V_cruise^2 / g and speeds by V_cruise. Note: V_cruise,
     the 600 m energy scale, and h_ref are F-16 constants, so another airframe needs its own values.
"""
import math
import sys
from collections import deque
from pathlib import Path
import numpy as np
import gymnasium as gym
from gymnasium import spaces

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jsbsim_1v1_combat_env import F16Unit, compute_combat_geometry, wrap_pi, LOCK_WIN_S  # noqa: E402

G = 9.81

# ---- reward_mode="v3" (2026-12-13) -------------------------------------------------------
# Problem with the v2 reward: the shaping terms (aim/tail/range/energy, +2..3 per step when
# well placed) are paid EVERY step, while a win pays +35 and ENDS the episode, i.e. it forfeits
# all later shaping (~12 steps' worth). Staying behind the opponent without completing the lock
# therefore earns more return than winning, which matches the observed 82% draws with low ATA
# and short lock time. v3 keeps the same terms but pays them as potential-based shaping
# F = gamma * Phi(s') - Phi(s) (Ng et al., 1999): the shaping telescopes over an episode, so
# prolonging the fight earns nothing. Lock progress is part of Phi, a small per-step time cost
# makes draws cost something, and crash is now as bad as loss (v2: crash -30 > loss -35, so a
# crash was the cheaper way out of being locked). Outcome rules (WEZ, lock time, crash limits)
# are unchanged, so win/loss/draw numbers stay directly comparable with v2.
V3_GAMMA = 0.99          # must match PPO gamma
V3_LOCK_POTENTIAL = 10.0  # Phi gain per full lock (red_lock / LOCK_WIN_S)
V3_TIME_COST = 0.05
V3_WIN, V3_LOSS, V3_CRASH = 50.0, -50.0, -50.0


def reactive_blue_action(b_st, r_st, t_sec: float):
    """
    Reactive tactical opponent (normalized v2 action):
      - If threatened (Red behind Blue & within 1150 m): hard break turn toward Red's side + altitude change.
      - If offensive (Red in front of Blue): counter-pursue Red.
      - Otherwise: tactical weave while conserving energy.
    """
    dist, b_ata, b_aa, _ = compute_combat_geometry(b_st, r_st)
    _, r_ata, r_aa, _ = compute_combat_geometry(r_st, b_st)
    rel_r = r_st["pos"] - b_st["pos"]
    d_psi = wrap_pi(math.atan2(rel_r[0], rel_r[1]) - b_st["yaw"])

    if dist < 1150.0 and math.degrees(r_ata) < 40.0 and math.degrees(r_aa) < 75.0:
        break_sign = 1.0 if d_psi >= 0 else -1.0
        cmd_r = break_sign * math.radians(58.0)
        alt_tgt = 1750.0 if (int(t_sec / 6.0) % 2 == 0) else 1380.0
        cmd_p = float(np.clip(0.004 * (alt_tgt - b_st["pos"][2]), math.radians(-14), math.radians(16)))
        cmd_t = 0.85
    elif math.degrees(b_ata) < 65.0:
        cmd_r = float(np.clip(2.0 * d_psi, math.radians(-58.0), math.radians(58.0)))
        cmd_p = float(np.clip(0.0045 * rel_r[2], math.radians(-14), math.radians(16)))
        cmd_t = 0.78
    else:
        cmd_r = math.radians(40.0) * math.sin(0.35 * t_sec)
        cmd_p = float(np.clip(0.004 * (1550.0 - b_st["pos"][2]), math.radians(-12), math.radians(14)))
        cmd_t = 0.68

    return np.array([
        np.clip(cmd_r / math.radians(65.0), -1.0, 1.0),
        np.clip(cmd_p / math.radians(20.0), -1.0, 1.0),
        np.clip((cmd_t - 0.725) / 0.275, -1.0, 1.0),
    ], dtype=np.float32)


def map_action_v2(act):
    """v2 action mapping: roll +-65 deg, pitch +-20 deg, throttle 0.725 +- 0.275."""
    act = np.clip(np.asarray(act, dtype=np.float32), -1.0, 1.0)
    return (float(act[0]) * math.radians(65.0), float(act[1]) * math.radians(20.0),
            0.725 + 0.275 * float(act[2]))


class JSBSim1v1CombatV2Env(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        sim_hz: int = 50,
        control_hz: int = 5,
        max_steps: int = 160,
        history_len: int = 4,
        delay_steps_range=(0, 3),   # 0.0s .. 0.6s random HITL delay
        opponent_pool=None,         # list of callable(obs_76) -> action_3
        pfsp_probs=None,
        pool_prob: float = 0.70,    # probability of drawing a pool opponent instead of the reactive rule
        reward_mode: str = "v2",    # "v2" = original (reproduces published runs), "v3" = see top of file
        start: str = "offensive",   # initial geometry, see reset(); "offensive" = original
        blue_vc_kts=(245.0, 245.0),  # Blue initial airspeed range; (245, 245) = original
    ):
        super().__init__()
        if reward_mode not in ("v2", "v3"):
            raise ValueError(f"reward_mode must be 'v2' or 'v3', got {reward_mode!r}")
        if start not in ("offensive", "neutral", "defensive", "mixed"):
            raise ValueError(f"unknown start {start!r}")
        self.reward_mode = reward_mode
        self.start = start
        self.blue_vc_kts = (float(blue_vc_kts[0]), float(blue_vc_kts[1]))
        self.active_start = start
        self._phi = 0.0
        self.substeps = max(1, sim_hz // control_hz)
        self.dt_sim = 1.0 / sim_hz
        self.dt_ctrl = self.substeps * self.dt_sim
        self.max_steps = max_steps
        self.history_len = history_len
        self.delay_steps_range = delay_steps_range
        self.opponent_pool = opponent_pool or []
        self.pfsp_probs = pfsp_probs
        self.pool_prob = pool_prob

        # Dimensionless reference scales (F-16 cruise ~140 m/s -> R_ref ~ 2000 m)
        self.v_cruise = 140.0
        self.r_ref = (self.v_cruise ** 2) / G  # ~1998 m
        self.h_ref = 1500.0
        self.e_ref = self.h_ref + 0.5 * (self.v_cruise ** 2) / G  # specific energy

        self.red = F16Unit(self.dt_sim)
        self.blue = F16Unit(self.dt_sim)

        # Pure RL Action space: [cmd_roll (-65..+65 deg), cmd_pitch (-18..+20 deg), cmd_thr (0.45..1.0)]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        # Single frame: 16 state features + 3 previous action = 19; stacked 4 frames = 76
        self.frame_dim = 19
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0, shape=(self.frame_dim * self.history_len,), dtype=np.float32
        )

        self.step_count = 0
        self.red_lock = 0.0
        self.blue_lock = 0.0
        self.red_prev_act = np.zeros(3, dtype=np.float32)
        self.blue_prev_act = np.zeros(3, dtype=np.float32)
        self.red_hist = deque(maxlen=self.history_len)
        self.blue_hist = deque(maxlen=self.history_len)
        self.cmd_queue = deque()
        self.active_opp_policy = None
        self.active_opp_idx = -1

    def _single_frame(self, ego, opp, prev_act):
        """Dimensionless 19-dim frame (identical for Red or Blue perspective -> enables Self-Play!)."""
        dist, ata, aa, closure = compute_combat_geometry(ego, opp)
        rel = opp["pos"] - ego["pos"]
        sy, cy = math.sin(ego["yaw"]), math.cos(ego["yaw"])
        dx_fwd = rel[1] * cy + rel[0] * sy
        dy_right = -rel[1] * sy + rel[0] * cy
        dz = rel[2]

        d_psi = wrap_pi(math.atan2(rel[0], rel[1]) - ego["yaw"])
        elev = math.atan2(dz, math.hypot(rel[0], rel[1]) + 1e-6)
        rel_hdg = wrap_pi(opp["yaw"] - ego["yaw"])

        # Dimensionless normalization using v_cruise & r_ref
        v_ratio = (ego["airspeed"] - self.v_cruise) / (0.4 * self.v_cruise)
        e_spec = ego["pos"][2] + 0.5 * (ego["airspeed"] ** 2) / G
        e_norm = (e_spec - self.e_ref) / 600.0

        frame = np.array([
            np.clip(dx_fwd / self.r_ref, -3.0, 3.0),
            np.clip(dy_right / self.r_ref, -3.0, 3.0),
            np.clip(dz / (0.3 * self.r_ref), -3.0, 3.0),
            math.sin(d_psi),
            math.cos(d_psi),
            np.clip(elev / (math.pi / 4.0), -2.0, 2.0),
            math.cos(ata),
            math.cos(aa),
            np.clip(closure / self.v_cruise, -3.0, 3.0),
            math.sin(rel_hdg),
            math.cos(rel_hdg),
            np.clip(v_ratio, -3.0, 3.0),
            np.clip(e_norm, -3.0, 3.0),
            np.clip(ego["roll"] / (math.pi / 2.0), -2.0, 2.0),
            np.clip(ego["pitch"] / (math.pi / 4.0), -2.0, 2.0),
            np.clip(ego["r"] / 1.0, -3.0, 3.0),
            float(prev_act[0]),
            float(prev_act[1]),
            float(prev_act[2]),
        ], dtype=np.float32)
        return frame, dist, ata, aa

    def _potential(self, r_st, dist, ata, aa):
        """v3 shaping potential: the v2 per-step position terms plus lock progress."""
        e_spec = r_st["pos"][2] + 0.5 * (r_st["airspeed"] ** 2) / G
        return (1.2 * math.cos(ata) + 0.8 * math.cos(aa)
                + 0.6 * math.exp(-((dist - 500.0) / 450.0) ** 2)
                + 0.35 * math.exp(-((e_spec - self.e_ref) / 500.0) ** 2)
                + V3_LOCK_POTENTIAL * (self.red_lock - self.blue_lock) / LOCK_WIN_S)

    def _reactive_blue_action(self, b_st, r_st, t_sec: float):
        return reactive_blue_action(b_st, r_st, t_sec)

    def _map_action(self, act):
        return map_action_v2(act)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.red_lock = 0.0
        self.blue_lock = 0.0
        self.red_prev_act = np.zeros(3, dtype=np.float32)
        self.blue_prev_act = np.zeros(3, dtype=np.float32)

        # Select opponent: pool snapshot (pool_prob) or reactive rule opponent
        if self.opponent_pool and self.np_random.random() < self.pool_prob:
            probs = self.pfsp_probs if self.pfsp_probs is not None else np.ones(len(self.opponent_pool)) / len(self.opponent_pool)
            self.active_opp_idx = int(self.np_random.choice(len(self.opponent_pool), p=probs))
            self.active_opp_policy = self.opponent_pool[self.active_opp_idx]
        else:
            self.active_opp_idx = -1
            self.active_opp_policy = None

        # Initial geometry. "offensive" is the original (Blue ahead of Red, similar heading, so
        # Red starts with the advantage) and consumes the RNG exactly as before.
        #   neutral   : head-on, Blue 1.5-2.2 km ahead flying toward Red.
        #   defensive : Blue 650-1150 m BEHIND Red, nose roughly on Red (Red must survive first).
        #   mixed     : one of the three, uniformly (used for the hard training distribution).
        start = self.start
        if start == "mixed":
            start = ("offensive", "neutral", "defensive")[int(self.np_random.integers(0, 3))]
        self.active_start = start
        r_hdg = float(self.np_random.uniform(0.0, 360.0))
        if start == "offensive":
            b_dist = float(self.np_random.uniform(650.0, 1150.0))
            side = 1.0 if self.np_random.random() < 0.5 else -1.0
            b_off = math.radians(r_hdg + side * float(self.np_random.uniform(20.0, 65.0)))
            b_hdg = (r_hdg + side * float(self.np_random.uniform(10.0, 55.0))) % 360.0
        elif start == "neutral":
            b_dist = float(self.np_random.uniform(1500.0, 2200.0))
            b_off = math.radians(r_hdg + float(self.np_random.uniform(-15.0, 15.0)))
            b_hdg = (r_hdg + 180.0 + float(self.np_random.uniform(-20.0, 20.0))) % 360.0
        else:  # defensive
            b_dist = float(self.np_random.uniform(650.0, 1150.0))
            b_off = math.radians(r_hdg + 180.0 + float(self.np_random.uniform(-35.0, 35.0)))
            b_hdg = (r_hdg + float(self.np_random.uniform(-25.0, 25.0))) % 360.0
        b_alt = 1500.0 + float(self.np_random.uniform(-140.0, 140.0))
        lo, hi = self.blue_vc_kts
        b_vc = float(self.np_random.uniform(lo, hi)) if hi > lo else lo

        self.red.reset(0.0, 0.0, 1500.0, r_hdg, vc_kts=265.0)
        self.blue.reset(b_dist * math.sin(b_off), b_dist * math.cos(b_off), b_alt, b_hdg, vc_kts=b_vc)

        r_st, b_st = self.red.get_state(), self.blue.get_state()
        r_f, dist, ata, aa = self._single_frame(r_st, b_st, self.red_prev_act)
        b_f, _, _, _ = self._single_frame(b_st, r_st, self.blue_prev_act)

        self.red_hist.clear()
        self.blue_hist.clear()
        for _ in range(self.history_len):
            self.red_hist.append(r_f)
            self.blue_hist.append(b_f)

        # Random HITL action delay in [delay_min, delay_max] steps
        d_lo, d_hi = self.delay_steps_range
        d_steps = int(self.np_random.integers(d_lo, d_hi + 1)) if d_hi >= d_lo else 0
        self.cmd_queue = deque([(0.0, 0.0, 0.72)] * d_steps)
        self._phi = self._potential(r_st, dist, ata, aa)

        return np.concatenate(list(self.red_hist)), {"dist": dist, "opp_idx": self.active_opp_idx, "delay_steps": d_steps}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self.step_count += 1
        t_sec = self.step_count * self.dt_ctrl

        # Red action with simulated HITL delay
        cmd_r, cmd_p, cmd_t = self._map_action(action)
        self.cmd_queue.append((cmd_r, cmd_p, cmd_t))
        ex_r, ex_p, ex_t = self.cmd_queue.popleft()

        # Blue opponent action (PFSP policy or reactive rule)
        r_st, b_st = self.red.get_state(), self.blue.get_state()
        if self.active_opp_policy is not None:
            b_obs = np.concatenate(list(self.blue_hist))
            b_act = self.active_opp_policy(b_obs)
        else:
            b_act = self._reactive_blue_action(b_st, r_st, t_sec)
        b_r, b_p, b_t = self._map_action(b_act)

        for _ in range(self.substeps):
            self.red.step_inner(ex_r, ex_p, ex_t)
            self.blue.step_inner(b_r, b_p, b_t)

        r_st, b_st = self.red.get_state(), self.blue.get_state()
        r_f, dist, r_ata, r_aa = self._single_frame(r_st, b_st, action)
        b_f, _, b_ata, b_aa = self._single_frame(b_st, r_st, b_act)
        self.red_hist.append(r_f)
        self.blue_hist.append(b_f)

        r_ata_deg, r_aa_deg = math.degrees(r_ata), math.degrees(r_aa)
        b_ata_deg, b_aa_deg = math.degrees(b_ata), math.degrees(b_aa)

        red_in_wez = (120.0 <= dist <= 1000.0) and (r_ata_deg < 25.0) and (r_aa_deg < 55.0)
        blue_in_wez = (120.0 <= dist <= 1000.0) and (b_ata_deg < 25.0) and (b_aa_deg < 55.0)

        self.red_lock = self.red_lock + self.dt_ctrl if red_in_wez else max(0.0, self.red_lock - 0.35 * self.dt_ctrl)
        self.blue_lock = self.blue_lock + self.dt_ctrl if blue_in_wez else max(0.0, self.blue_lock - 0.35 * self.dt_ctrl)

        # Redesigned Reward (#3): Aim + Tail + Range + WEZ - EnemyLock + Specific Energy - Stall/Smoothness
        r_aim = 1.2 * math.cos(r_ata)
        r_tail = 0.8 * math.cos(r_aa)
        r_range = 0.6 * math.exp(-((dist - 500.0) / 450.0) ** 2)
        r_wez = 2.5 if red_in_wez else 0.0
        r_threat = -2.5 if blue_in_wez else 0.0

        # Specific energy management: stay near ideal combat energy (h + V^2/2g)
        e_spec = r_st["pos"][2] + 0.5 * (r_st["airspeed"] ** 2) / G
        r_energy = 0.35 * math.exp(-((e_spec - self.e_ref) / 500.0) ** 2)

        # Stall / extreme-attitude & action-jerk penalties
        r_stall = -2.0 if r_st["airspeed"] < 90.0 else 0.0
        r_smooth = -0.06 * float(np.sum((action - self.red_prev_act) ** 2))

        if self.reward_mode == "v3":
            phi_next = self._potential(r_st, dist, r_ata, r_aa)
            reward = V3_GAMMA * phi_next - self._phi - V3_TIME_COST + r_stall + r_smooth
            self._phi = phi_next
            bonus = {"win": V3_WIN, "loss": V3_LOSS, "crash": V3_CRASH}
        else:
            reward = r_aim + r_tail + r_range + r_wez + r_threat + r_energy + r_stall + r_smooth
            bonus = {"win": 35.0, "loss": -35.0, "crash": -30.0}
        self.red_prev_act = action.copy()
        self.blue_prev_act = np.asarray(b_act, dtype=np.float32)

        terminated = False
        truncated = self.step_count >= self.max_steps
        outcome = "draw"

        if self.red_lock >= LOCK_WIN_S - 1e-9:
            outcome = "win"
        elif self.blue_lock >= LOCK_WIN_S - 1e-9:
            outcome = "loss"
        elif r_st["pos"][2] < 350.0 or r_st["pos"][2] > 3500.0 or r_st["airspeed"] < 70.0:
            outcome = "crash"
        if outcome != "draw":
            reward += bonus[outcome]
            terminated = True

        info = {
            "outcome": outcome,
            "win": outcome == "win",
            "dist": dist,
            "ata_deg": r_ata_deg,
            "aa_deg": r_aa_deg,
            "red_lock": self.red_lock,
            "blue_lock": self.blue_lock,
            "opp_idx": self.active_opp_idx,
        }
        return np.concatenate(list(self.red_hist)), float(reward), terminated, truncated, info


if __name__ == "__main__":
    env = JSBSim1v1CombatV2Env()
    obs, info = env.reset(seed=0)
    print(f"V2 Env OK | obs shape={obs.shape} | delay_steps={info['delay_steps']}")
    for _ in range(20):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        if term or trunc:
            break
    print(f"Step OK | outcome={info['outcome']} | dist={info['dist']:.1f}m | ATA={info['ata_deg']:.1f}°")
