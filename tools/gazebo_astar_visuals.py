"""Draw the Humble A* demo in the running Gazebo GUI."""

import argparse
import csv
import json
import math
from pathlib import Path
import signal

from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.gui_camera_pb2 import GUICamera
from gz.msgs10.marker_pb2 import Marker
from gz.msgs10.marker_v_pb2 import Marker_V
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.transport13 import Node as GazeboNode
from px4_msgs.msg import VehicleLocalPosition
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String


MARKER_NAMESPACE = "fixwing_astar"
POSE_TOPIC = "/world/default/dynamic_pose/info"
SCENE_TOPIC = "/fixwing/astar/scene"
TOWER = (0.86, 0.24, 0.16, 0.66)
PLANNED = (0.06, 0.83, 0.94, 1.0)
FLOWN = (0.98, 0.55, 0.05, 1.0)
GOAL = (0.32, 0.92, 0.40, 1.0)
AIRCRAFT = (0.27, 0.12, 0.53, 1.0)


def add_marker(batch, marker_id, kind, rgba):
    marker = batch.marker.add(ns=MARKER_NAMESPACE, id=marker_id, type=kind)
    marker.material.lighting = False
    for color in (marker.material.ambient, marker.material.diffuse):
        color.r, color.g, color.b, color.a = rgba
    return marker


def add_ribbon(batch, marker_id, points, width, rgba, *, dashed=False):
    if len(points) < 2:
        return
    marker = add_marker(batch, marker_id, Marker.TRIANGLE_LIST, rgba)
    distance = 0.0
    for a, b in zip(points, points[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        if length < 0.01:
            continue
        distance += length
        if dashed and (distance - length / 2) % 18.0 >= 10.0:
            continue
        ox, oy = -dy * width / (2 * length), dx * width / (2 * length)
        a_left = (a[0] + ox, a[1] + oy, a[2])
        a_right = (a[0] - ox, a[1] - oy, a[2])
        b_left = (b[0] + ox, b[1] + oy, b[2])
        b_right = (b[0] - ox, b[1] - oy, b[2])
        for x, y, z in (a_right, b_right, b_left, a_right, b_left, a_left):
            marker.point.add(x=x, y=y, z=z)


class AStarGazeboVisuals(Node):
    def __init__(self, out_dir):
        super().__init__("fixwing_astar_gazebo_visuals")
        self.gazebo = GazeboNode()
        self.plane_world = None
        self.plane_enu = None
        self.scene = None
        self.scene_dirty = False
        self.anchor = None
        self.flown = []
        self.reported_error = False
        self.log_path = out_dir / "px4_astar_flight_log.csv"
        self.initial_log_time = self.log_timestamp()

        if not self.gazebo.subscribe(Pose_V, POSE_TOPIC, self.on_gazebo_pose):
            raise RuntimeError(f"Unable to subscribe to {POSE_TOPIC}")
        self.create_subscription(
            String, SCENE_TOPIC, self.on_scene,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.create_subscription(
            VehicleLocalPosition, "/fmu/out/vehicle_local_position_v1", self.on_px4_position,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
        )
        self.create_timer(0.25, self.draw)

    def on_gazebo_pose(self, msg):
        for pose in msg.pose:
            if pose.name.startswith("rc_cessna_"):
                self.plane_world = (pose.position.x, pose.position.y, pose.position.z)
                return

    def on_px4_position(self, msg):
        if msg.xy_valid and msg.z_valid:
            self.plane_enu = (msg.y, msg.x, -msg.z, math.pi / 2 - msg.heading)

    def on_scene(self, msg):
        self.scene = json.loads(msg.data)
        self.scene_dirty = True

    def in_world(self, point):
        return tuple(coordinate + offset for coordinate, offset in zip(point, self.anchor))

    def draw_static_scene(self, batch):
        batch.marker.add(ns=MARKER_NAMESPACE, action=Marker.DELETE_ALL)
        for marker_id, (east, north, radius, height) in enumerate(self.scene["obstacles"], start=1):
            marker = add_marker(batch, marker_id, Marker.CYLINDER, TOWER)
            marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = self.in_world(
                (east, north, height / 2)
            )
            marker.pose.orientation.w = 1.0
            marker.scale.x, marker.scale.y, marker.scale.z = 2 * radius, 2 * radius, height

        marker = add_marker(batch, 50, Marker.SPHERE, GOAL)
        marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = self.in_world(self.scene["goal"])
        marker.pose.orientation.w = 1.0
        marker.scale.x = marker.scale.y = marker.scale.z = 10.0

    def frame_corridor(self):
        goal_east, goal_north, goal_altitude = self.scene["goal"]
        length = math.hypot(goal_east, goal_north)
        forward_east, forward_north = goal_east / length, goal_north / length
        focus = (goal_east / 2, goal_north / 2, goal_altitude)
        dx = -95 * forward_east + 250 * forward_north
        dy = -95 * forward_north - 250 * forward_east
        dz = 215.0
        camera = GUICamera()
        camera.pose.position.x, camera.pose.position.y, camera.pose.position.z = self.in_world(
            (focus[0] + dx, focus[1] + dy, focus[2] + dz)
        )
        yaw, pitch = math.atan2(-dy, -dx), math.atan2(dz, math.hypot(dx, dy))
        cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
        cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
        camera.pose.orientation.x, camera.pose.orientation.y = -sy * sp, cy * sp
        camera.pose.orientation.z, camera.pose.orientation.w = sy * cp, cy * cp
        self.gazebo.request("/gui/move_to/pose", camera, GUICamera, Boolean, 400)

    def draw_aircraft_indicator(self, batch, plane, yaw):
        # A top-view aircraft silhouette stays visible when the corridor fills the viewport.
        marker = add_marker(batch, 102, Marker.TRIANGLE_LIST, AIRCRAFT)
        c, s = math.cos(yaw), math.sin(yaw)
        triangles = (
            ((14, 0), (-12, 2.0), (-12, -2.0)),
            ((5, 0), (-4, 16), (-6, 0)),
            ((5, 0), (-6, 0), (-4, -16)),
            ((-8, 0), (-13, 6), (-15, 0)),
            ((-8, 0), (-15, 0), (-13, -6)),
        )
        for triangle in triangles:
            for x, y in triangle:
                marker.point.add(x=plane[0] + x * c - y * s, y=plane[1] + x * s + y * c, z=plane[2] + 2.0)

    def draw(self):
        if self.scene is None or self.plane_world is None or self.plane_enu is None:
            return

        east, north, altitude, yaw = self.plane_enu
        origin_east, origin_north = self.scene["origin"]
        first_frame = self.anchor is None
        if first_frame:
            # Align the planner's relative ENU coordinates to Gazebo's world using the same aircraft.
            wx, wy, wz = self.plane_world
            self.anchor = (wx - east + origin_east, wy - north + origin_north, wz - altitude)
        # Use PX4 telemetry for the changing position after the initial Gazebo alignment.
        plane = self.in_world((east - origin_east, north - origin_north, altitude))

        batch = Marker_V()
        if first_frame:
            self.draw_static_scene(batch)
        if self.scene_dirty:
            add_ribbon(batch, 100, [self.in_world(p) for p in self.scene["path"]], 3.0, PLANNED, dashed=True)
        if not self.flown or math.dist(plane, self.flown[-1]) >= 0.75:
            self.flown.append(plane)
        add_ribbon(batch, 101, [(x, y, z + 0.5) for x, y, z in self.flown], 5.0, FLOWN)
        self.draw_aircraft_indicator(batch, plane, yaw)
        executed, response = self.gazebo.request("/marker_array", batch, Marker_V, Boolean, 350)
        if not executed or not response.data:
            if not self.reported_error:
                self.get_logger().warning("Waiting for the Gazebo 3D marker service.")
                self.reported_error = True
            if first_frame:
                self.anchor = None
            return

        self.scene_dirty = False
        if first_frame:
            self.gazebo.unsubscribe(POSE_TOPIC)
            self.frame_corridor()
            self.get_logger().info("Gazebo overlay: red towers, cyan plan, gold trail, purple aircraft, green goal.")

    def log_timestamp(self):
        try:
            return self.log_path.stat().st_mtime_ns
        except FileNotFoundError:
            return None

    def finished_trail(self):
        timestamp = self.log_timestamp()
        if timestamp is None or timestamp == self.initial_log_time:
            return self.flown

        # The flight log records every control tick, including samples between display updates.
        with self.log_path.open(newline="", encoding="utf-8") as csvfile:
            points = [self.in_world((float(row["east"]), float(row["north"]), float(row["alt"])))
                      for row in csv.DictReader(csvfile)]
        if not points:
            return self.flown
        sampled = points[::5]
        if sampled[-1] != points[-1]:
            sampled.append(points[-1])
        return sampled

    def finish_overlay(self):
        if self.anchor is None:
            return
        batch = Marker_V()
        batch.marker.add(ns=MARKER_NAMESPACE, id=102, action=Marker.DELETE_MARKER)
        trail = self.finished_trail()
        if trail:
            add_ribbon(batch, 101, [(x, y, z + 0.5) for x, y, z in trail], 5.0, FLOWN)
            marker = add_marker(batch, 103, Marker.SPHERE, FLOWN)
            marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = trail[-1]
            marker.pose.orientation.w = 1.0
            marker.scale.x = marker.scale.y = marker.scale.z = 9.0
        self.gazebo.request("/marker_array", batch, Marker_V, Boolean, 400)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    running = True

    def stop(_signum, _frame):
        nonlocal running
        running = False

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = AStarGazeboVisuals(args.out_dir)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        while running and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.2)
    finally:
        if node.anchor is None:
            node.gazebo.unsubscribe(POSE_TOPIC)
        node.finish_overlay()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
