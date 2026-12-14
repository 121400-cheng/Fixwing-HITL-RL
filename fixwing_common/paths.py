"""Repository-relative paths.

Scripts used to hard-code ``d:\\Fixwing`` or ``/mnt/d/Fixwing``. Resolve paths
from this file instead so the same checkout runs on Windows, WSL, and Jetson.
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RL_DIR = REPO_ROOT / "rl_jsbsim"
COMBAT_DIR = REPO_ROOT / "air_combat_1v1"
PLANNING_DIR = REPO_ROOT / "traj_planning_3d"
EXP_DIR = REPO_ROOT / "paper_experiments"


def repo_path(*parts) -> Path:
    return REPO_ROOT.joinpath(*parts)


def add_to_sys_path(*dirs: Path) -> None:
    """Make sibling script folders importable (they are not packages)."""
    for d in dirs:
        s = str(d)
        if s not in sys.path:
            sys.path.insert(0, s)
