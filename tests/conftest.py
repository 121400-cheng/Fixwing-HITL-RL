import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for sub in ("", "traj_planning_3d", "rl_jsbsim", "air_combat_1v1", "paper_experiments"):
    p = str(REPO / sub) if sub else str(REPO)
    if p not in sys.path:
        sys.path.insert(0, p)
