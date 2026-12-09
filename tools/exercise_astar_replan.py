#!/usr/bin/env python3
"""Request one early replan evaluation in the A* Gazebo regression."""
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "traj_planning_3d"))
import ros2_astar_bspline_px4_node as controller


class ReplanExercise(controller.Px4AStarBSplineNode):
    def step_cb(self):
        if (not self.initialized or self.replan_count or (self.ticks + 1) % 25
                or not 6.0 <= time.monotonic() - self.start_time < 12.0):
            super().step_cb()
            return

        threshold = controller.REPLAN_DEVIATION_M
        self.get_logger().info("SITL test requesting in-flight replan evaluation.")
        try:
            # Keep candidate acceptance and the flight controller in the production path.
            controller.REPLAN_DEVIATION_M = -1.0
            super().step_cb()
            if self.replan_count:
                (Path(self.out_dir) / "replan-accepted.txt").write_text(
                    f"{self.replan_count}\n", encoding="utf-8")
        finally:
            controller.REPLAN_DEVIATION_M = threshold


if __name__ == "__main__":
    controller.Px4AStarBSplineNode = ReplanExercise
    raise SystemExit(controller.main())
