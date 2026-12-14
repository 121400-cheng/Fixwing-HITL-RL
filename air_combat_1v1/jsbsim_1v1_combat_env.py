# -*- coding: utf-8 -*-
"""
1v1 Fixed-Wing Air Combat (WVR Dogfight) Environment based on Dual JSBSim 6-DOF F-16 Models.

Features:
  - Red (Ego RL Agent): Controlled via PX4-aligned [cmd_roll, cmd_pitch, cmd_throttle] -> 50 Hz inner-loop PD.
  - Blue (Maneuvering Opponent): Scripted evasive / weave / turn-back fighter in full 6-DOF JSBSim.
  - Standard Dogfight Geometry:
      * ATA (Antenna Train Angle): Red nose to Blue line-of-sight angle (0 deg = dead-on aim).
      * AA  (Aspect Angle): Blue tail to Red angle (0 deg = pure 6 o'clock tail-chase).
      * WEZ (Weapon Engagement Zone): dist in [150, 1100] m, ATA < 30 deg, AA < 60 deg.
  - Win: WEZ held for LOCK_WIN_S = 2.2 s (11 decision steps at 5 Hz). Earlier comments said
    2.4 s, but int(2.4 / 0.2) evaluates to 11 in floating point, so 2.2 s was always the rule.
"""
import math
from collections import deque
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import jsbsim

FT_TO_M = 0.3048
M_TO_FT = 1.0 / FT_TO_M
KT_TO_MPS = 0.514444
LOCK_WIN_S = 2.2


def wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class F16Unit:
    """Single 6-DOF JSBSim F-16 fighter with 50 Hz attitude PD inner loop."""
    def __init__(self, dt_sim: float = 0.02, lat0: float = 47.397971, lon0: float = 8.546164):
        self.dt_sim = dt_sim
        self.lat0 = lat0
        self.lon0 = lon0
        self.fdm = None
        self.kp_r, self.kd_r = 1.4, 0.28
        self.kp_p, self.kd_p = 1.8, 0.40
        self.kd_y = 0.25

    def reset(self, east_m: float, north_m: float, alt_m: float, heading_deg: float, vc_kts: float = 300.0):
        self.fdm = jsbsim.FGFDMExec(jsbsim.get_default_root_dir())
        self.fdm.set_debug_level(0)
        self.fdm.load_model("f16")
        self.fdm.set_dt(self.dt_sim)

        lat = self.lat0 + north_m / 111111.0
        lon = self.lon0 + east_m / (111111.0 * math.cos(math.radians(self.lat0)))

        self.fdm["ic/lat-geod-deg"] = lat
        self.fdm["ic/long-gc-deg"] = lon
        self.fdm["ic/h-sl-ft"] = alt_m * M_TO_FT
        self.fdm["ic/vc-kts"] = vc_kts
        self.fdm["ic/psi-true-deg"] = heading_deg % 360.0
        self.fdm["ic/phi-deg"] = 0.0
        self.fdm["ic/theta-deg"] = 1.0
        self.fdm["ic/gamma-deg"] = 0.0
        self.fdm["propulsion/set-running"] = -1
        self.fdm["fcs/throttle-cmd-norm"] = 0.78
        self.fdm.run_ic()

        for _ in range(10):
            self.step_inner(0.0, 0.02, 0.78)

    def step_inner(self, cmd_roll: float, cmd_pitch: float, cmd_thr: float):
        roll = self.fdm["attitude/phi-rad"]
        pitch = self.fdm["attitude/theta-rad"]
        p = self.fdm["velocities/p-rad_sec"]
        q = self.fdm["velocities/q-rad_sec"]
        r = self.fdm["velocities/r-rad_sec"]

        ail = float(np.clip(self.kp_r * (cmd_roll - roll) - self.kd_r * p, -1.0, 1.0))
        g_pull = 0.65 * (min(abs(roll), 1.25) / 1.25) ** 1.5
        elv = float(np.clip(-(self.kp_p * (cmd_pitch - pitch) - self.kd_p * q) - g_pull, -1.0, 1.0))
        rud = float(np.clip(-self.kd_y * r, -1.0, 1.0))
        thr = float(np.clip(cmd_thr, 0.35, 1.0))

        self.fdm["fcs/aileron-cmd-norm"] = ail
        self.fdm["fcs/elevator-cmd-norm"] = elv
        self.fdm["fcs/rudder-cmd-norm"] = rud
        self.fdm["fcs/throttle-cmd-norm"] = thr
        self.fdm.run()

    def get_state(self):
        lat = self.fdm["position/lat-geod-deg"]
        lon = self.fdm["position/long-gc-deg"]
        alt = self.fdm["position/h-sl-ft"] * FT_TO_M
        north = (lat - self.lat0) * 111111.0
        east = (lon - self.lon0) * 111111.0 * math.cos(math.radians(self.lat0))

        vn = self.fdm["velocities/v-north-fps"] * FT_TO_M
        ve = self.fdm["velocities/v-east-fps"] * FT_TO_M
        vu = -self.fdm["velocities/v-down-fps"] * FT_TO_M
        vt = self.fdm["velocities/vt-fps"] * FT_TO_M

        return {
            "pos": np.array([east, north, alt], dtype=np.float64),
            "vel": np.array([ve, vn, vu], dtype=np.float64),
            "roll": float(self.fdm["attitude/phi-rad"]),
            "pitch": float(self.fdm["attitude/theta-rad"]),
            "yaw": float(self.fdm["attitude/psi-rad"]),
            "r": float(self.fdm["velocities/r-rad_sec"]),
            "airspeed": float(vt),
        }


def compute_combat_geometry(red, blue):
    """Compute 3D distance, Antenna Train Angle (ATA), and Aspect Angle (AA)."""
    rel = blue["pos"] - red["pos"]
    dist = float(np.linalg.norm(rel)) + 1e-6
    los_u = rel / dist

    red_spd = float(np.linalg.norm(red["vel"])) + 1e-6
    blue_spd = float(np.linalg.norm(blue["vel"])) + 1e-6
    red_u = red["vel"] / red_spd
    blue_u = blue["vel"] / blue_spd

    # ATA: angle between Red velocity/nose vector and LOS(Red -> Blue)
    ata = math.acos(float(np.clip(np.dot(red_u, los_u), -1.0, 1.0)))
    # AA: angle between Blue forward vector and LOS(Red -> Blue) -> 0 means Red is directly behind Blue's tail!
    aa = math.acos(float(np.clip(np.dot(blue_u, los_u), -1.0, 1.0)))
    closure = float(np.dot(red["vel"] - blue["vel"], los_u))
    return dist, ata, aa, closure


def build_obs_v1(r_st, b_st):
    """16-dim observation of the v1 environment (policy_1v1_f16.onnx). Returns (obs, dist, ata, aa)."""
    dist, ata, aa, closure = compute_combat_geometry(r_st, b_st)
    rel = b_st["pos"] - r_st["pos"]
    sy, cy = math.sin(r_st["yaw"]), math.cos(r_st["yaw"])
    dx_fwd = rel[1] * cy + rel[0] * sy
    dy_right = -rel[1] * sy + rel[0] * cy
    dz = rel[2]

    d_psi = wrap_pi(math.atan2(rel[0], rel[1]) - r_st["yaw"])
    elev = math.atan2(dz, math.hypot(rel[0], rel[1]) + 1e-6)
    rel_hdg = wrap_pi(b_st["yaw"] - r_st["yaw"])

    obs = np.array([
        np.clip(dx_fwd / 1500.0, -3.0, 3.0),
        np.clip(dy_right / 1500.0, -3.0, 3.0),
        np.clip(dz / 400.0, -3.0, 3.0),
        math.sin(d_psi),
        math.cos(d_psi),
        np.clip(elev / (math.pi / 4.0), -2.0, 2.0),
        math.cos(ata),
        math.cos(aa),
        np.clip(closure / 120.0, -3.0, 3.0),
        math.sin(rel_hdg),
        math.cos(rel_hdg),
        np.clip((r_st["airspeed"] - 155.0) / 50.0, -3.0, 3.0),
        np.clip((r_st["pos"][2] - 1500.0) / 500.0, -3.0, 3.0),
        np.clip(r_st["roll"] / (math.pi / 2.0), -2.0, 2.0),
        np.clip(r_st["pitch"] / (math.pi / 4.0), -2.0, 2.0),
        np.clip(r_st["r"] / 1.0, -3.0, 3.0),
    ], dtype=np.float32)
    return obs, dist, ata, aa


def map_action_v1(act):
    """v1 action mapping: roll +-55 deg, pitch +-20 deg, throttle 0.725 +- 0.275."""
    act = np.clip(np.asarray(act, dtype=np.float32), -1.0, 1.0)
    return (float(act[0]) * math.radians(55.0), float(act[1]) * math.radians(20.0),
            0.725 + 0.275 * float(act[2]))


class JSBSim1v1CombatEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, sim_hz: int = 50, control_hz: int = 5, max_steps: int = 250, domain_rand: bool = True):
        super().__init__()
        self.substeps = max(1, sim_hz // control_hz)
        self.dt_sim = 1.0 / sim_hz
        self.dt_ctrl = self.substeps * self.dt_sim
        self.max_steps = max_steps
        self.domain_rand = domain_rand

        self.red = F16Unit(self.dt_sim)
        self.blue = F16Unit(self.dt_sim)

        # PX4-aligned action: [cmd_roll (-55..+55 deg), cmd_pitch (-20..+20 deg), cmd_throttle (0.45..1.0)]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(16,), dtype=np.float32)

        self.step_count = 0
        self.lock_steps = 0
        self.lock_goal_steps = int(round(LOCK_WIN_S / self.dt_ctrl))  # 11 steps at 5 Hz
        self.prev_dist = 0.0
        self.prev_action = np.zeros(3, dtype=np.float32)
        self.blue_maneuver_seed = 0.0
        self.action_queue = deque()

    def _blue_scripted_policy(self, b_st, r_st, t_sec: float):
        """Scripted Blue opponent: sinusoidal S-weave with altitude hold (NOT reactive to Red)."""
        # Sinusoidal evasive weave
        base_roll = math.radians(32.0) * math.sin(0.22 * t_sec + self.blue_maneuver_seed)
        # Altitude hold around 1550 m
        alt_err = 1550.0 - b_st["pos"][2]
        cmd_pitch = float(np.clip(0.004 * alt_err, math.radians(-10.0), math.radians(10.0)))
        return float(base_roll), cmd_pitch, 0.72

    def _build_obs(self, r_st, b_st):
        return build_obs_v1(r_st, b_st)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.lock_steps = 0
        self.prev_action = np.zeros(3, dtype=np.float32)
        self.blue_maneuver_seed = float(self.np_random.uniform(0.0, 2.0 * math.pi))

        # Neutral/slight-offset BFM setup: Blue 900-1400m ahead with random lateral offset
        r_hdg = float(self.np_random.uniform(0.0, 360.0)) if self.domain_rand else 0.0
        b_dist = float(self.np_random.uniform(850.0, 1350.0))
        b_off_ang = math.radians(r_hdg + float(self.np_random.uniform(-45.0, 45.0)))
        b_e = b_dist * math.sin(b_off_ang)
        b_n = b_dist * math.cos(b_off_ang)
        b_alt = 1500.0 + float(self.np_random.uniform(-120.0, 120.0))
        b_hdg = (r_hdg + float(self.np_random.uniform(-50.0, 50.0))) % 360.0

        self.red.reset(0.0, 0.0, 1500.0, r_hdg, vc_kts=305.0)
        self.blue.reset(b_e, b_n, b_alt, b_hdg, vc_kts=265.0)

        r_st = self.red.get_state()
        b_st = self.blue.get_state()
        obs, dist, ata, aa = self._build_obs(r_st, b_st)
        self.prev_dist = dist

        self.action_queue.clear()
        if self.domain_rand:
            self.action_queue.append(np.zeros(3, dtype=np.float32))
        return obs, {"red": r_st, "blue": b_st, "dist": dist, "ata_deg": math.degrees(ata), "aa_deg": math.degrees(aa)}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self.step_count += 1
        t_sec = self.step_count * self.dt_ctrl

        self.action_queue.append(action)
        exec_act = self.action_queue.popleft()

        cmd_roll, cmd_pitch, cmd_thr = map_action_v1(exec_act)

        b_st = self.blue.get_state()
        r_st = self.red.get_state()
        b_roll, b_pitch, b_thr = self._blue_scripted_policy(b_st, r_st, t_sec)

        for _ in range(self.substeps):
            self.red.step_inner(cmd_roll, cmd_pitch, cmd_thr)
            self.blue.step_inner(b_roll, b_pitch, b_thr)

        r_st = self.red.get_state()
        b_st = self.blue.get_state()
        obs, dist, ata, aa = self._build_obs(r_st, b_st)

        # WVR Dogfight shaped reward: aim nose (ATA -> 0) + get behind 6 o'clock (AA -> 0) + ideal range (~450m)
        ata_deg = math.degrees(ata)
        aa_deg = math.degrees(aa)
        in_wez = (150.0 <= dist <= 1100.0) and (ata_deg < 30.0) and (aa_deg < 60.0)

        r_aim = 1.2 * math.cos(ata)
        r_tail = 0.8 * math.cos(aa)
        r_range = 0.7 * math.exp(-((dist - 450.0) / 450.0) ** 2)
        r_wez = 2.5 if in_wez else 0.0
        r_smooth = -0.05 * float(np.sum((action - self.prev_action) ** 2))
        reward = r_aim + r_tail + r_range + r_wez + r_smooth

        self.prev_dist = dist
        self.prev_action = action.copy()

        if in_wez:
            self.lock_steps += 1
        else:
            self.lock_steps = max(0, self.lock_steps - 1)

        terminated = False
        truncated = self.step_count >= self.max_steps
        win = False

        if self.lock_steps >= self.lock_goal_steps:
            reward += 40.0
            terminated = True
            win = True
        elif r_st["pos"][2] < 350.0 or r_st["pos"][2] > 3500.0 or r_st["airspeed"] < 75.0:
            reward -= 25.0
            terminated = True

        info = {
            "red": r_st,
            "blue": b_st,
            "dist": dist,
            "ata_deg": ata_deg,
            "aa_deg": aa_deg,
            "in_wez": in_wez,
            "lock_time": self.lock_steps * self.dt_ctrl,
            "win": win,
        }
        return obs, float(reward), terminated, truncated, info


if __name__ == "__main__":
    import time
    env = JSBSim1v1CombatEnv()
    obs, info = env.reset(seed=7)
    t0 = time.time()
    for i in range(50):
        obs, r, term, trunc, info = env.step(np.array([0.1, 0.0, 0.3], dtype=np.float32))
        if term or trunc:
            break
    dt = time.time() - t0
    print(f"1v1 F-16 Combat Env OK: {i+1} steps in {dt:.3f}s ({(i+1)/dt:.0f} steps/s) | "
          f"Dist={info['dist']:.1f}m ATA={info['ata_deg']:.1f}° AA={info['aa_deg']:.1f}°")
