"""Inspect the ROS 2 DDS graph and receive PX4 samples without publishing commands."""

import argparse
from functools import partial
from pathlib import Path
import sys
import time

from ament_index_python.packages import get_package_prefix
import rclpy
from rclpy.qos import DurabilityPolicy, QoSCompatibility, QoSProfile, ReliabilityPolicy
from rclpy.qos import qos_check_compatible
from rclpy.utilities import get_rmw_implementation_identifier
from px4_msgs import msg


FEEDBACK_STATUS = "/fmu/out/vehicle_status_v1"
FEEDBACK = {
    FEEDBACK_STATUS: msg.VehicleStatus,
    "/fmu/out/vehicle_local_position_v1": msg.VehicleLocalPosition,
    "/fmu/out/vehicle_attitude": msg.VehicleAttitude,
}
COMMANDS = {
    "/fmu/in/offboard_control_mode": msg.OffboardControlMode,
    "/fmu/in/vehicle_attitude_setpoint_v1": msg.VehicleAttitudeSetpoint,
    "/fmu/in/trajectory_setpoint": msg.TrajectorySetpoint,
    "/fmu/in/vehicle_command": msg.VehicleCommand,
}
ACK = "/fmu/out/vehicle_command_ack"
FEEDBACK_QOS = QoSProfile(
    depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE,
)
CONTROL_QOS = QoSProfile(
    depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
)


def compatible(publisher, subscriber):
    res = qos_check_compatible(publisher, subscriber)
    compat = res[0] if isinstance(res, tuple) else res.compatibility
    if compat != QoSCompatibility.ERROR:
        return True
    # Bare DDS endpoints (PX4 uXRCE-DDS) often report HistoryPolicy.UNKNOWN / depth=0
    return (
        publisher.reliability.value <= subscriber.reliability.value
        and publisher.durability.value <= subscriber.durability.value
    )


def print_endpoints(topic, endpoints, direction):
    for endpoint in endpoints:
        qos = endpoint.qos_profile
        print(f"{direction} {topic}: {endpoint.topic_type} "
              f"node={endpoint.node_namespace.rstrip('/')}/{endpoint.node_name} "
              f"qos={qos.reliability.name}/{qos.durability.name}/{qos.history.name}, depth={qos.depth}")


def inspect(node, samples, require_idle):
    good = True
    for topic, message in {**FEEDBACK, ACK: msg.VehicleCommandAck}.items():
        publishers = node.get_publishers_info_by_topic(topic)
        print_endpoints(topic, publishers, "pub")
        expected = f"px4_msgs/msg/{message.__name__}"
        if not any(ep.topic_type == expected and compatible(ep.qos_profile, CONTROL_QOS)
                   for ep in publishers):
            print(f"No compatible PX4 publisher for {topic}", file=sys.stderr)
            good = False
    for topic, message in COMMANDS.items():
        subscribers = node.get_subscriptions_info_by_topic(topic)
        print_endpoints(topic, subscribers, "sub")
        expected = f"px4_msgs/msg/{message.__name__}"
        if not any(ep.topic_type == expected and compatible(CONTROL_QOS, ep.qos_profile)
                   for ep in subscribers):
            print(f"No compatible PX4 subscriber for {topic}", file=sys.stderr)
            good = False
        if require_idle and node.get_publishers_info_by_topic(topic):
            print(f"Existing control publisher on {topic}", file=sys.stderr)
            good = False
    for topic, timestamps in samples.items():
        print(f"Samples {topic}: {'advancing' if len(timestamps) == 2 else 'missing or static'}")
        good = good and len(timestamps) == 2
    legacy = "/fmu/out/vehicle_local_position"
    legacy_publishers = node.get_publishers_info_by_topic(legacy)
    print(f"Legacy {legacy}: {len(legacy_publishers)} publisher(s)")
    print(f"ROS PX4 status received: {'yes' if len(samples[FEEDBACK_STATUS]) == 2 else 'no'}")
    print(f"ROS DDS interfaces and feedback: {'ready' if good else 'not ready'}")
    return good


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", type=int)
    parser.add_argument("--overlay", required=True, type=Path)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--require-idle", action="store_true")
    args = parser.parse_args()
    prefix = Path(get_package_prefix("px4_msgs")).resolve()
    if prefix != (args.overlay / "px4_msgs").resolve() or not Path(msg.__file__).resolve().is_relative_to(prefix):
        print(f"px4_msgs resolved outside the verified overlay: {prefix} ({msg.__file__})", file=sys.stderr)
        return 1
    rclpy.init(args=["--ros-args", "--disable-external-lib-logs"])
    try:
        node = rclpy.create_node("fixwing_sitl_readiness")
        try:
            domain = node.context.get_domain_id()
            print(f"ROS domain={domain}, RMW={get_rmw_implementation_identifier()}, px4_msgs={prefix}")
            if args.domain is not None and domain != args.domain:
                print(f"PX4 domain {args.domain} differs from ROS domain {domain}", file=sys.stderr)
                return 1
            samples = {topic: [] for topic in FEEDBACK}

            def record(topic, message):
                timestamps = samples[topic]
                if len(timestamps) < 2 and message.timestamp > (timestamps[-1] if timestamps else 0):
                    timestamps.append(message.timestamp)

            for topic, message in FEEDBACK.items():
                node.create_subscription(message, topic, partial(record, topic), FEEDBACK_QOS)
            deadline = time.monotonic() + args.timeout
            # Allow inbound subscriptions and the ACK publisher to be discovered, too.
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=min(0.2, max(0.0, deadline - time.monotonic())))
            return 0 if inspect(node, samples, args.require_idle) else 1
        finally:
            node.destroy_node()
    finally:
        rclpy.try_shutdown()


if __name__ == "__main__":
    sys.exit(main())
