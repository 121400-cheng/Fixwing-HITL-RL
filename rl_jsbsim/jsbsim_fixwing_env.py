# -*- coding: utf-8 -*-
"""
JSBSim 6-DOF Fixed-Wing Gymnasium Environment (Aligned with PX4 Offboard Interface)

Key Design:
  - Physics engine: JSBSim 6-DOF nonlinear aerodynamics ('c172p' or 'f16').
  - Action space (3-dim in [-1, 1]) and the 12-dim observation are produced by
    ``fixwing_common.fixedwing_obs`` - the SAME code the ROS 2 deployment node uses.
    Observations are dimensionless (R_ref = V^2 / (g tan(phi_max)), V_cruise), so no
    coefficient is edited when the policy is flown on gz_rc_cessna.
  - Decision rate ``POLICY_HZ`` (5 Hz) is shared with the deployment node. An internal
    50 Hz attitude PD inner loop converts attitude commands to JSBSim surfaces.
  - Observed speed is ground speed and observed turn rate is the Euler yaw rate, because
    those are what PX4 ``vehicle_local_position`` / ``vehicle_attitude`` provide.
  - Domain randomization: wind and 0..N step action delay.
"""
import math
import sys
from collections import deque
from pathlib import Path

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import jsbsim

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fixwing_common.geometry import FT_TO_M, M_TO_FT, wrap_pi  # noqa: E402
from fixwing_common import fixedwing_obs as fo  # noqa: E402

__all__ = ["JSBSimFixedWingEnv", "wrap_pi"]


class JSBSimFixedWingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        aircraft: str = "c172p",
        sim_hz: int = 50,
        control_hz: int = fo.POLICY_HZ,
        max_steps: int = 300,
        domain_rand: bool = True,
        max_wind_mps: float = 4.0,
        action_delay_steps: int = 1,
    ):
        super().__init__()
        if control_hz != fo.POLICY_HZ:
            raise ValueError(f"control_hz must equal fixedwing_obs.POLICY_HZ={fo.POLICY_HZ} "
                             "so training and deployment share one decision rate")
        self.aircraft = aircraft
        self.profile = fo.PROFILES[aircraft]
        self.sim_hz = sim_hz
        self.control_hz = control_hz
        self.substeps = max(1, sim_hz // control_hz)
        self.dt_sim = 1.0 / sim_hz
        self.dt_ctrl = self.substeps * self.dt_sim
        self.max_steps = max_steps
        self.domain_rand = domain_rand
        self.max_wind_mps = max_wind_mps
        self.action_delay_steps = action_delay_steps

        # Aircraft-specific trim altitude & inner-loop gains (simulator side only)
        if aircraft == "f16":
            self.cruise_kt = 300.0
            self.init_alt_m = 1500.0
            self.kp_r, self.kd_r = 1.2, 0.25
            self.kp_p, self.kd_p = 1.5, 0.35
            self.kd_y = 0.25
        else:
            self.cruise_kt = 95.0
            self.init_alt_m = 500.0
            self.kp_r, self.kd_r = 1.6, 0.35
            self.kp_p, self.kd_p = 2.2, 0.55
            self.kd_y = 0.25

        self.cruise_mps = self.profile.v_cruise
        self.min_alt_m = self.profile.alt_floor
        self.max_alt_m = self.profile.alt_ceiling
        self.capture_radius = self.profile.capture_radius

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(fo.ACT_DIM,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(fo.OBS_DIM,), dtype=np.float32)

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

        self.fdm["ic/lat-geod-deg"] = self.lat0_deg
        self.fdm["ic/long-gc-deg"] = self.lon0_deg
        self.fdm["ic/h-sl-ft"] = self.init_alt_m * M_TO_FT
        self.fdm["ic/vc-kts"] = self.cruise_kt
        init_psi = float(self.np_random.uniform(0.0, 360.0)) if self.domain_rand else 90.0
        self.fdm["ic/psi-true-deg"] = init_psi
        self.fdm["ic/phi-deg"] = 0.0
        self.fdm["ic/theta-deg"] = 1.5
        self.fdm["ic/gamma-deg"] = 0.0

        self.fdm["propulsion/set-running"] = -1
        self.fdm["fcs/throttle-cmd-norm"] = 0.75
        self.fdm["fcs/mixture-cmd-norm"] = 1.0
        self.fdm.run_ic()

        if self.domain_rand and self.max_wind_mps > 0:
            wn = float(self.np_random.uniform(-self.max_wind_mps, self.max_wind_mps)) * M_TO_FT
            we = float(self.np_random.uniform(-self.max_wind_mps, self.max_wind_mps)) * M_TO_FT
            self.fdm["atmosphere/wind-north-fps"] = wn
            self.fdm["atmosphere/wind-east-fps"] = we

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

        vn = self.fdm["velocities/v-north-fps"] * FT_TO_M
        ve = self.fdm["velocities/v-east-fps"] * FT_TO_M
        return {
            "east": east, "north": north, "alt": alt,
            "roll": self.fdm["attitude/phi-rad"],
            "pitch": self.fdm["attitude/theta-rad"],
            "yaw": self.fdm["attitude/psi-rad"],  # true heading, 0=North, CW positive
            "p": self.fdm["velocities/p-rad_sec"],
            "q": self.fdm["velocities/q-rad_sec"],
            "r": self.fdm["velocities/r-rad_sec"],
            "yaw_rate": self.fdm["velocities/psidot-rad_sec"],
            "airspeed": self.fdm["velocities/vt-fps"] * FT_TO_M,
            "ground_speed": math.hypot(vn, ve),
            "vz": -self.fdm["velocities/v-down-fps"] * FT_TO_M,  # Up positive
        }

    def _apply_inner_loop(self, cmd_roll: float, cmd_pitch: float, cmd_throttle: float):
        """50 Hz inner-loop attitude PD standing in for the PX4 fixed-wing attitude controller."""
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
        r_ref = self.profile.r_ref
        lo, hi = fo.TARGET_RANGE_RREF
        dist = float(self.np_random.uniform(lo * r_ref, hi * r_ref))
        rel_bearing = float(self.np_random.uniform(-math.pi * 0.75, math.pi * 0.75))
        bearing = ego["yaw"] + rel_bearing
        te = ego["east"] + dist * math.sin(bearing)
        tn = ego["north"] + dist * math.cos(bearing)
        dz = fo.TARGET_DZ_RREF * r_ref
        band = self.max_alt_m - self.min_alt_m
        ta = float(np.clip(
            ego["alt"] + self.np_random.uniform(-dz, dz),
            self.min_alt_m + 0.1 * band,
            self.max_alt_m - 0.15 * band,
        ))
        self.target_pos = np.array([te, tn, ta], dtype=np.float64)

    def _build_obs(self, ego):
        de = self.target_pos[0] - ego["east"]
        dn = self.target_pos[1] - ego["north"]
        da = self.target_pos[2] - ego["alt"]
        obs = fo.build_obs(
            self.profile, de, dn, da,
            yaw=ego["yaw"], roll=ego["roll"], pitch=ego["pitch"], yaw_rate=ego["yaw_rate"],
            ground_speed=ego["ground_speed"], climb_rate=ego["vz"], alt=ego["alt"],
        )
        dist_3d = math.sqrt(de * de + dn * dn + da * da)
        d_psi = wrap_pi(math.atan2(de, dn) - ego["yaw"])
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

        self.action_queue.clear()
        delay = int(self.np_random.integers(0, self.action_delay_steps + 1)) if self.domain_rand else 0
        for _ in range(delay):
            self.action_queue.append(np.zeros(3, dtype=np.float32))

        return obs, {"ego": ego, "target": self.target_pos.copy()}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self.step_count += 1

        # Simulated HITL/PX4 communication + actuator delay
        self.action_queue.append(action)
        exec_action = self.action_queue.popleft()

        cmd_roll, cmd_pitch, cmd_throttle = fo.map_action(self.profile, exec_action)

        for _ in range(self.substeps):
            self._apply_inner_loop(cmd_roll, cmd_pitch, cmd_throttle)
            self.fdm.run()

        ego = self._get_ego_state()
        obs, dist_3d, abs_dpsi, abs_da = self._build_obs(ego)

        # Dense shaped reward (distances in R_ref units so it transfers across airframes)
        dz_scale = fo.DZ_SCALE_RREF * self.profile.r_ref
        progress = (self.prev_dist - dist_3d) / (self.cruise_mps * self.dt_ctrl + 1e-6)
        r_progress = 1.5 * np.clip(progress, -1.5, 1.5)
        r_heading = 0.6 * math.cos(abs_dpsi)
        r_alt = 0.4 * math.exp(-abs_da / (0.4 * dz_scale))
        r_smooth = -0.05 * float(np.sum((action - self.prev_action) ** 2))
        reward = r_progress + r_heading + r_alt + r_smooth

        self.prev_dist = dist_3d
        self.prev_action = action.copy()

        terminated = False
        truncated = self.step_count >= self.max_steps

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
