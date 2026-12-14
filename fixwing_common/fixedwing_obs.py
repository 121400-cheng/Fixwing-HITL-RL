"""Single source of truth for the single-aircraft pursuit policy interface.

Both ``rl_jsbsim/jsbsim_fixwing_env.py`` (training) and
``rl_jsbsim/ros2_onnx_policy_node.py`` (PX4 deployment) build observations and
map actions through this module. Do not hand-tune scales in either caller;
change an ``AircraftProfile`` instead and bump ``OBS_VERSION`` when the vector
layout or normalisation changes.

Normalisation is dimensionless so that a policy trained on JSBSim c172p can be
flown on the much smaller gz_rc_cessna without editing coefficients:

* lengths are divided by the reference turn radius ``R_ref = V^2 / (g tan(phi_max))``
* speeds are divided by the cruise speed ``V_c``
* yaw rate is multiplied by ``R_ref / V_c`` (1.0 == steady turn at the bank limit)
* altitude is expressed as a position inside the profile's safe altitude band

What remains aircraft-specific (and is stated explicitly in the profile) is the
throttle calibration, because throttle-to-thrust is not dimensionless.
"""
import math
from dataclasses import dataclass

import numpy as np

from .geometry import G, KT_TO_MPS, wrap_pi

OBS_VERSION = 2
OBS_DIM = 12
ACT_DIM = 3
POLICY_HZ = 5  # Decision rate used in training AND deployment.

DIST_SCALE_RREF = 2.0       # horizontal distances in units of 2 * R_ref
DZ_SCALE_RREF = 0.3         # vertical offset in units of 0.3 * R_ref
SPEED_SCALE_VC = 0.4        # speed error in units of 0.4 * V_c
VZ_SCALE_VC = 0.3           # climb rate in units of 0.3 * V_c
CAPTURE_RADIUS_RREF = 0.5
TARGET_RANGE_RREF = (1.0, 2.5)
TARGET_DZ_RREF = 0.15


@dataclass(frozen=True)
class AircraftProfile:
    name: str
    v_cruise: float          # m/s
    alt_floor: float         # m, lower edge of safe band (training terminates below)
    alt_ceiling: float       # m, upper edge of safe band
    thr_trim: float          # throttle at action[2] == 0
    thr_span: float          # throttle change for action[2] == +-1
    thr_min: float
    thr_max: float
    bank_limit_deg: float = 35.0
    pitch_limit_deg: float = 15.0

    @property
    def bank_limit(self) -> float:
        return math.radians(self.bank_limit_deg)

    @property
    def pitch_limit(self) -> float:
        return math.radians(self.pitch_limit_deg)

    @property
    def r_ref(self) -> float:
        return self.v_cruise ** 2 / (G * math.tan(self.bank_limit))

    @property
    def capture_radius(self) -> float:
        return CAPTURE_RADIUS_RREF * self.r_ref


C172P = AircraftProfile(
    name="c172p", v_cruise=95.0 * KT_TO_MPS, alt_floor=150.0, alt_ceiling=1200.0,
    thr_trim=0.70, thr_span=0.30, thr_min=0.40, thr_max=1.00,
)
F16 = AircraftProfile(
    name="f16", v_cruise=300.0 * KT_TO_MPS, alt_floor=300.0, alt_ceiling=3500.0,
    thr_trim=0.70, thr_span=0.30, thr_min=0.40, thr_max=1.00,
)
# PX4 gz_rc_cessna. Throttle calibration taken from the previous SITL flights
# (0.62 holds ~18 m/s level). This is the only per-airframe tuning.
RC_CESSNA = AircraftProfile(
    name="gz_rc_cessna", v_cruise=18.0, alt_floor=35.0, alt_ceiling=150.0,
    thr_trim=0.62, thr_span=0.25, thr_min=0.45, thr_max=0.85,
)

PROFILES = {p.name: p for p in (C172P, F16, RC_CESSNA)}


def build_obs(profile: AircraftProfile, rel_e: float, rel_n: float, rel_up: float,
              yaw: float, roll: float, pitch: float, yaw_rate: float,
              ground_speed: float, climb_rate: float, alt: float) -> np.ndarray:
    """12-dim observation.

    rel_* : target minus ego position, ENU metres.
    yaw   : heading, rad, 0 = North, clockwise positive (JSBSim psi / PX4 yaw).
    yaw_rate : d(yaw)/dt in rad/s (Euler rate, not body r).
    ground_speed : horizontal ground speed, m/s (what PX4 local position provides).
    climb_rate : up-positive vertical speed, m/s.
    """
    r_ref, vc = profile.r_ref, profile.v_cruise
    sy, cy = math.sin(yaw), math.cos(yaw)
    dx_fwd = rel_n * cy + rel_e * sy
    dy_right = -rel_n * sy + rel_e * cy
    d_psi = wrap_pi(math.atan2(rel_e, rel_n) - yaw)
    elev = math.atan2(rel_up, math.hypot(rel_e, rel_n) + 1e-6)
    band = 2.0 * (alt - profile.alt_floor) / (profile.alt_ceiling - profile.alt_floor) - 1.0
    return np.array([
        np.clip(dx_fwd / (DIST_SCALE_RREF * r_ref), -3.0, 3.0),
        np.clip(dy_right / (DIST_SCALE_RREF * r_ref), -3.0, 3.0),
        np.clip(rel_up / (DZ_SCALE_RREF * r_ref), -3.0, 3.0),
        math.sin(d_psi),
        math.cos(d_psi),
        np.clip(elev / (math.pi / 4.0), -2.0, 2.0),
        np.clip((ground_speed - vc) / (SPEED_SCALE_VC * vc), -3.0, 3.0),
        np.clip(band, -3.0, 3.0),
        np.clip(climb_rate / (VZ_SCALE_VC * vc), -3.0, 3.0),
        np.clip(roll / (math.pi / 2.0), -2.0, 2.0),
        np.clip(pitch / (math.pi / 4.0), -2.0, 2.0),
        np.clip(yaw_rate * r_ref / vc, -3.0, 3.0),
    ], dtype=np.float32)


def map_action(profile: AircraftProfile, action):
    """[-1, 1]^3 -> (roll_cmd rad, pitch_cmd rad, throttle)."""
    a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    roll = float(a[0]) * profile.bank_limit
    pitch = float(a[1]) * profile.pitch_limit
    thr = float(np.clip(profile.thr_trim + profile.thr_span * float(a[2]), profile.thr_min, profile.thr_max))
    return roll, pitch, thr


def policy_metadata(profile: AircraftProfile) -> dict:
    """Stored next to the exported ONNX so the deployment node can refuse a mismatch."""
    return {
        "obs_version": OBS_VERSION,
        "obs_dim": OBS_DIM,
        "policy_hz": POLICY_HZ,
        "train_profile": profile.name,
    }
