"""Stage the SITL interfaces or verify an overlay against a PX4 firmware revision."""

import argparse
from pathlib import Path
import re
import subprocess
import sys


PX4_COMMIT = "7d8e79c49d7da1de90ea07a77c690058b6593b4a"
PACKAGING_COMMIT = "e14a9d4dc504420618dc50b1f94063357e543802"
MESSAGES = (
    "VehicleLocalPosition", "VehicleAttitude", "VehicleAttitudeSetpoint",
    "OffboardControlMode", "TrajectorySetpoint", "VehicleCommand",
    "VehicleCommandAck", "VehicleStatus", "PositionSetpoint", "PositionSetpointTriplet",
    "TimesyncStatus",
)
HOME = Path.home()
PX4 = HOME / "PX4-Autopilot"
PACKAGING = HOME / "fixwing_ws/src/px4_msgs"
WORKSPACE = HOME / ".local/share/fixwing-sitl/ros"


def git(repo, *args):
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(repo), *args],
    )


def check_firmware():
    head = git(PX4, "rev-parse", "HEAD").decode().strip()
    version = (
        PX4 / "build/px4_sitl_default/src/lib/version/build_git_version.h"
    ).read_text(encoding="utf-8")
    if head != PX4_COMMIT or f'#define PX4_GIT_VERSION_STR "{PX4_COMMIT}"' not in version:
        raise ValueError("PX4 HEAD and the existing SITL build must both match the pinned commit")


def firmware_interfaces(px4, commit):
    paths = git(px4, "ls-tree", "-r", "--name-only", commit, "--", "msg", "srv")
    interfaces = {}
    for path in paths.decode().splitlines():
        if re.fullmatch(r"msg/(?:versioned/)?[A-Za-z0-9_]+\.msg|srv/[A-Za-z0-9_]+\.srv", path):
            name = Path(path)
            relative = Path(name.parts[0]) / name.name
            if relative in interfaces:
                raise ValueError(f"Duplicate PX4 definition for {relative}")
            interfaces[relative] = path
    return interfaces


def schema(data):
    version = 0
    fields = []
    for line in data.decode().splitlines():
        declaration = line.split("#", 1)[0].strip()
        declared_version = re.fullmatch(r"uint32\s+MESSAGE_VERSION\s*=\s*(\d+)", declaration)
        if declared_version:
            version = int(declared_version[1])
        elif declaration and "=" not in declaration:
            fields.append(tuple(declaration.split()))
    return version, fields


def verify(message_dir, interfaces, px4, commit):
    mismatches = []
    for name in MESSAGES:
        relative = Path("msg") / f"{name}.msg"
        expected = schema(git(px4, "show", f"{commit}:{interfaces[relative]}"))
        actual = schema((message_dir / relative.name).read_bytes())
        matches = actual == expected
        if not matches:
            mismatches.append(name)
        print(f"{name}: PX4 v{expected[0]}, ROS v{actual[0]}, "
              f"ordered fields {'match' if actual[1] == expected[1] else 'DIFFER'}")
    if mismatches:
        raise ValueError(f"Incompatible overlay: {', '.join(mismatches)}")


def stage(interfaces):
    package = WORKSPACE / "src/px4_msgs"
    files = {
        Path(name): git(PACKAGING, "show", f"{PACKAGING_COMMIT}:{name}")
        for name in ("CMakeLists.txt", "package.xml", "LICENSE")
    }
    for relative, path in interfaces.items():
        files[relative] = git(PX4, "show", f"{PX4_COMMIT}:{path}")
    for folder in ("msg", "srv"):
        extras = set((package / folder).glob("*")) - {package / name for name in files}
        if extras:
            raise ValueError(f"Unexpected interfaces in {package / folder}: {sorted(extras)}")
    # Validate the entire destination before writing so a retry preserves local edits.
    for name, contents in files.items():
        target = package / name
        if target.exists() and target.read_bytes() != contents:
            raise ValueError(f"Existing staged file differs: {target}")
    for name, contents in files.items():
        target = package / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with target.open("xb") as stream:
                stream.write(contents)
    print(f"Staged {len(interfaces)} firmware interfaces in {package}")
    verify(package / "msg", interfaces, PX4, PX4_COMMIT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "verify"))
    parser.add_argument("--message-dir", type=Path)
    parser.add_argument("--firmware-source", type=Path, help="PX4 source checkout used for the board firmware")
    parser.add_argument("--firmware-commit", help="Git hash reported by the board firmware")
    args = parser.parse_args()
    explicit_firmware = args.firmware_source is not None or args.firmware_commit is not None
    if explicit_firmware and (args.action != "verify" or args.firmware_source is None
                              or args.firmware_commit is None or args.message_dir is None):
        parser.error("board verification requires verify, --firmware-source, --firmware-commit and --message-dir")
    if explicit_firmware and not re.fullmatch(r"[A-Fa-f0-9]{7,40}", args.firmware_commit):
        parser.error("--firmware-commit must be a hexadecimal PX4 Git hash")
    try:
        if explicit_firmware:
            px4 = args.firmware_source
            commit = git(px4, "rev-parse", "--verify", f"{args.firmware_commit}^{{commit}}").decode().strip()
        else:
            check_firmware()
            px4, commit = PX4, PX4_COMMIT
        interfaces = firmware_interfaces(px4, commit)
        if args.action == "stage":
            stage(interfaces)
        else:
            print(f"Checking ROS interfaces against PX4 {commit}")
            verify(args.message_dir or WORKSPACE / "install/px4_msgs/share/px4_msgs/msg", interfaces, px4, commit)
    except (OSError, subprocess.CalledProcessError, KeyError, ValueError) as error:
        print(f"Fixwing interface check: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
