# -*- coding: utf-8 -*-
"""
JSBSim 6-DOF Fixed-Wing Gymnasium Environment (Aligned with PX4 Offboard Interface)

Key Design:
  - Physics engine: JSBSim 6-DOF nonlinear aerodynamics (supports 'c172p' or 'f16').
  - Action space (3-dim in [-1, 1]): mapped to PX4-compatible [cmd_roll, cmd_pitch, cmd_throttle].
    An internal 50 Hz attitude PD inner-loop converts attitude commands to JSBSim control surfaces
    (aileron, elevator, rudder, throttle), so policies trained here export directly to PX4 Offboard / Jetson!
  - Observation space (12-dim): ego-heading-frame relative target geometry + ego attitude/speed/climb,
    directly computable from PX4 /fmu/out/vehicle_local_position_v1 & /fmu/out/vehicle_attitude.
  - Domain randomization: optional wind gusts and 1-2 step action delay to match HITL latency.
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
MPS_TO_KT = 1.0 / KT_TO_MPS
DEG_TO_RAD = math.pi / 180.0
RAD_TO_DEG = 180.0 / math.pi


def wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class JSBSimFixedWingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        aircraft: str = "c172p",
        sim_hz: int = 50,
        control_hz: int = 5,
        max_steps: int = 300,
        domain_rand: bool = True,
        max_wind_mps: float = 4.0,
        action_delay_steps: int = 1,
    ):
        super().__init__()
        self.aircraft = aircraft
        self.sim_hz = sim_hz
        self.control_hz = control_hz
        self.substeps = max(1, sim_hz // control_hz)
        self.dt_sim = 1.0 / sim_hz
        self.dt_ctrl = self.substeps * self.dt_sim
        self.max_steps = max_steps
        self.domain_rand = domain_rand
        self.max_wind_mps = max_wind_mps
        self.action_delay_steps = action_delay_steps

        # Aircraft-specific cruise & inner-loop gains
        if aircraft == "f16":
            self.cruise_kt = 300.0
            self.init_alt_m = 1500.0
            self.min_alt_m = 300.0
            self.max_alt_m = 3500.0
            self.capture_radius = 120.0
            self.target_range = (800.0, 1600.0)
            self.kp_r, self.kd_r = 1.2, 0.25
            self.kp_p, self.kd_p = 1.5, 0.35
            self.kd_y = 0.25
        else:
            # c172p (Cessna 172P, close to gz_rc_cessna)
            self.cruise_kt = 95.0
            self.init_alt_m = 500.0
            self.min_alt_m = 150.0
            self.max_alt_m = 1200.0
            self.capture_radius = 60.0
            self.target_range = (350.0, 700.0)
            self.kp_r, self.kd_r = 1.6, 0.35
            self.kp_p, self.kd_p = 2.2, 0.55
            self.kd_y = 0.25

        self.cruise_mps = self.cruise_kt * KT_TO_MPS

        # Action: [cmd_roll_norm, cmd_pitch_norm, cmd_throttle_norm] in [-1, 1]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        # Observation (12-dim normalized float32)
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(12,), dtype=np.float32)

        self.fdm = None
        self.lat0_deg = 47.397971
        self.lon0_deg = 8.546164
        self.step_count = 0
        self.targets_captured = 0
        self.target_pos = np.zeros(3, dtype=np.float64)  # [East, North, Alt] (m)
        self.prev_dist = 0.0
        self.prev_action = np.zeros(3, dtype=np.float32)
        self.action_queue = deque()

    def _init_fdm(self):
        self.fdm = jsbsim.FGFDMExec(jsbsim.get_default_root_dir())
        self.fdm.set_debug_level(0)
        self.fdm.load_model(self.aircraft)
        self.fdm.set_dt(self.dt_sim)

        # Initial airborne trim state
        self.fdm["ic/lat-geod-deg"] = self.lat0_deg
        self.fdm["ic/long-gc-deg"] = self.lon0_deg
        self.fdm["ic/h-sl-ft"] = self.init_alt_m * M_TO_FT
        self.fdm["ic/vc-kts"] = self.cruise_kt
        init_psi = float(self.np_random.uniform(0.0, 360.0)) if self.domain_rand else 90.0
        self.fdm["ic/psi-true-deg"] = init_psi
        self.fdm["ic/phi-deg"] = 0.0
        self.fdm["ic/theta-deg"] = 1.5
        self.fdm["ic/gamma-deg"] = 0.0

        # Ensure engine is running
        self.fdm["propulsion/set-running"] = -1
        self.fdm["fcs/throttle-cmd-norm"] = 0.75
        self.fdm["fcs/mixture-cmd-norm"] = 1.0
        self.fdm.run_ic()

        # Apply wind domain randomization
        if self.domain_rand and self.max_wind_mps > 0:
            wn = float(self.np_random.uniform(-self.max_wind_mps, self.max_wind_mps)) * M_TO_FT
            we = float(self.np_random.uniform(-self.max_wind_mps, self.max_wind_mps)) * M_TO_FT
            self.fdm["atmosphere/wind-north-fps"] = wn
            self.fdm["atmosphere/wind-east-fps"] = we

        # Stabilize for 0.4s before episode begins
        for _ in range(20):
            self._apply_inner_loop(0.0, 0.02, 0.75)
            self.fdm.run()

    def _get_ego_state(self):
        """Return ego state in ENU meters & SI units."""
        lat = self.fdm["position/lat-geod-deg"]
        lon = self.fdm["position/long-gc-deg"]
        alt = self.fdm["position/h-sl-ft"] * FT_TO_M

        north = (lat - self.lat0_deg) * 111111.0
        east = (lon - self.lon0_deg) * 111111.0 * math.cos(math.radians(self.lat0_deg))

        roll = self.fdm["attitude/phi-rad"]
        pitch = self.fdm["attitude/theta-rad"]
        yaw = self.fdm["attitude/psi-rad"]  # true heading, 0=North, CW positive

        p = self.fdm["velocities/p-rad_sec"]
        q = self.fdm["velocities/q-rad_sec"]
        r = self.fdm["velocities/r-rad_sec"]

        airspeed = self.fdm["velocities/vt-fps"] * FT_TO_M
        vz = -self.fdm["velocities/v-down-fps"] * FT_TO_M  # Up positive

        return {
            "east": east, "north": north, "alt": alt,
            "roll": roll, "pitch": pitch, "yaw": yaw,
            "p": p, "q": q, "r": r,
            "airspeed": airspeed, "vz": vz,
        }

    def _apply_inner_loop(self, cmd_roll: float, cmd_pitch: float, cmd_throttle: float):
        """50 Hz inner-loop attitude PD matching PX4 fixed-wing attitude controller."""
        roll = self.fdm["attitude/phi-rad"]
        pitch = self.fdm["attitude/theta-rad"]
        p = self.fdm["velocities/p-rad_sec"]
        q = self.fdm["velocities/q-rad_sec"]
        r = self.fdm["velocities/r-rad_sec"]

        ail = np.clip(self.kp_r * (cmd_roll - roll) - self.kd_r * p, -1.0, 1.0)
        # JSBSim convention: negative elevator pitches nose UP
        elv = np.clip(-(self.kp_p * (cmd_pitch - pitch) - self.kd_p * q), -1.0, 1.0)
        rud = np.clip(-self.kd_y * r, -1.0, 1.0)
        thr = np.clip(cmd_throttle, 0.35, 1.0)

        self.fdm["fcs/aileron-cmd-norm"] = float(ail)
        self.fdm["fcs/elevator-cmd-norm"] = float(elv)
        self.fdm["fcs/rudder-cmd-norm"] = float(rud)
        self.fdm["fcs/throttle-cmd-norm"] = float(thr)

    def _spawn_target(self, ego):
        dist = float(self.np_random.uniform(*self.target_range))
        rel_bearing = float(self.np_random.uniform(-math.pi * 0.75, math.pi * 0.75))
        bearing = ego["yaw"] + rel_bearing
        te = ego["east"] + dist * math.sin(bearing)
        tn = ego["north"] + dist * math.cos(bearing)
        ta = float(np.clip(
            ego["alt"] + self.np_random.uniform(-60.0, 60.0),
            self.min_alt_m + 100.0,
            self.max_alt_m - 150.0,
        ))
        self.target_pos = np.array([te, tn, ta], dtype=np.float64)

    def _build_obs(self, ego):
        de = self.target_pos[0] - ego["east"]
        dn = self.target_pos[1] - ego["north"]
        da = self.target_pos[2] - ego["alt"]
        horiz_dist = math.hypot(de, dn) + 1e-6
        dist_3d = math.sqrt(de * de + dn * dn + da * da)

        # Rotate horizontal vector into ego heading frame (x=forward, y=right)
        sy, cy = math.sin(ego["yaw"]), math.cos(ego["yaw"])
        dx_fwd = dn * cy + de * sy
        dy_right = -dn * sy + de * cy

        target_bearing = math.atan2(de, dn)
        d_psi = wrap_pi(target_bearing - ego["yaw"])
        elev_err = math.atan2(da, horiz_dist)

        scale_d = 600.0 if self.aircraft != "f16" else 1500.0
        obs = np.array([
            np.clip(dx_fwd / scale_d, -3.0, 3.0),
            np.clip(dy_right / scale_d, -3.0, 3.0),
            np.clip(da / 150.0, -3.0, 3.0),
            math.sin(d_psi),
            math.cos(d_psi),
            np.clip(elev_err / (math.pi / 4.0), -2.0, 2.0),
            np.clip((ego["airspeed"] - self.cruise_mps) / 20.0, -3.0, 3.0),
            np.clip((ego["alt"] - self.init_alt_m) / 300.0, -3.0, 3.0),
            np.clip(ego["vz"] / 15.0, -3.0, 3.0),
            np.clip(ego["roll"] / (math.pi / 2.0), -2.0, 2.0),
            np.clip(ego["pitch"] / (math.pi / 4.0), -2.0, 2.0),
            np.clip(ego["r"] / 1.0, -3.0, 3.0),
        ], dtype=np.float32)
        return obs, dist_3d, abs(d_psi), abs(da)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._init_fdm()
        self.step_count = 0
        self.targets_captured = 0
        self.prev_action = np.zeros(3, dtype=np.float32)

        ego = self._get_ego_state()
        self._spawn_target(ego)
        obs, dist_3d, _, _ = self._build_obs(ego)
        self.prev_dist = dist_3d

        # Reset action delay queue
        self.action_queue.clear()
        delay = int(self.np_random.integers(0, self.action_delay_steps + 1)) if self.domain_rand else 0
        for _ in range(delay):
            self.action_queue.append(np.zeros(3, dtype=np.float32))

        return obs, {"ego": ego, "target": self.target_pos.copy()}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self.step_count += 1

        # Simulate realistic HITL/PX4 communication + actuator delay
        self.action_queue.append(action)
        exec_action = self.action_queue.popleft()

        # Map [-1, 1] -> PX4 Offboard attitude targets
        cmd_roll = float(exec_action[0]) * math.radians(35.0)
        cmd_pitch = float(exec_action[1]) * math.radians(15.0)
        cmd_throttle = 0.70 + 0.30 * float(exec_action[2])  # [0.40, 1.00]

        for _ in range(self.substeps):
            self._apply_inner_loop(cmd_roll, cmd_pitch, cmd_throttle)
            self.fdm.run()

        ego = self._get_ego_state()
        obs, dist_3d, abs_dpsi, abs_da = self._build_obs(ego)

        # Dense shaped reward
        progress = (self.prev_dist - dist_3d) / (self.cruise_mps * self.dt_ctrl + 1e-6)
        r_progress = 1.5 * np.clip(progress, -1.5, 1.5)
        r_heading = 0.6 * math.cos(abs_dpsi)
        r_alt = 0.4 * math.exp(-abs_da / 40.0)
        r_smooth = -0.05 * float(np.sum((action - self.prev_action) ** 2))
        reward = r_progress + r_heading + r_alt + r_smooth

        self.prev_dist = dist_3d
        self.prev_action = action.copy()

        terminated = False
        truncated = self.step_count >= self.max_steps

        # Check target capture -> respawn next 3D target for continuous maneuvering
        captured = False
        if dist_3d < self.capture_radius:
            reward += 25.0
            self.targets_captured += 1
            captured = True
            self._spawn_target(ego)
            obs, new_dist, _, _ = self._build_obs(ego)
            self.prev_dist = new_dist

        # Safety envelope termination (stall / crash / extreme attitude)
        if (
            ego["alt"] < self.min_alt_m
            or ego["alt"] > self.max_alt_m
            or ego["airspeed"] < self.cruise_mps * 0.48
            or abs(ego["roll"]) > math.radians(75.0)
            or abs(ego["pitch"]) > math.radians(45.0)
        ):
            reward -= 20.0
            terminated = True

        info = {
            "ego": ego,
            "target": self.target_pos.copy(),
            "dist_3d": dist_3d,
            "captured": captured,
            "targets_captured": self.targets_captured,
            "cmd_roll_deg": math.degrees(cmd_roll),
            "cmd_pitch_deg": math.degrees(cmd_pitch),
            "cmd_throttle": cmd_throttle,
        }
        return obs, float(reward), terminated, truncated, info


if __name__ == "__main__":
    import time
    env = JSBSimFixedWingEnv(aircraft="c172p", domain_rand=False)
    obs, info = env.reset(seed=42)
    t0 = time.time()
    for i in range(100):
        obs, r, term, trunc, info = env.step(np.array([0.0, 0.0, 0.2], dtype=np.float32))
        if term or trunc:
            break
    dt = time.time() - t0
    ego = info["ego"]
    print(f"Sanity test OK: {i+1} RL steps ({(i+1)*env.substeps} JSBSim steps) in {dt:.3f}s "
          f"({(i+1)/dt:.0f} RL-steps/s) | Alt={ego['alt']:.1f}m V={ego['airspeed']:.1f}m/s "
          f"Roll={math.degrees(ego['roll']):+.1f}° Pitch={math.degrees(ego['pitch']):+.1f}°")
