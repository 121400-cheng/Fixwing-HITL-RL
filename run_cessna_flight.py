# -*- coding: utf-8 -*-
"""
Connect to PX4 SITL (gz_rc_cessna) via MAVLink, execute autonomous fixed-wing
Takeoff -> Climb -> Orbit 1 -> Cruise Reposition -> Orbit 2,
and record real-time telemetry to cessna_flight_log.csv next to this script.
"""
import os
import sys
import time
import math
import csv
from pymavlink import mavutil

LOG_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cessna_flight_log.csv")


def get_phase_label(alt, spd, t_rel, reposition_sent):
    if alt < 3.0 and spd < 8.0:
        return "待命准备"
    if alt < 5.0:
        return "跑道滑跑起飞"
    if alt < 35.0 and not reposition_sent:
        return "起飞爬升"
    if not reposition_sent:
        return "自主盘旋 (Orbit 1)"
    if t_rel < 55.0:
        return "航段转场巡航"
    return "目标点盘旋 (Orbit 2)"


def main():
    target_ip = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
    conn_str = f"udpout:{target_ip}:18570"
    print(f"[MAVLink] Connecting to PX4 SITL at {conn_str} ...")
    mav = mavutil.mavlink_connection(conn_str, source_system=255, source_component=190)

    # Send initial heartbeats so PX4 registers GCS connection
    for _ in range(5):
        mav.mav.heartbeat_send(
            mavutil.mavlink.MAV_TYPE_GCS,
            mavutil.mavlink.MAV_AUTOPILOT_INVALID,
            0, 0, 0
        )
        time.sleep(0.2)

    print("[MAVLink] Waiting for PX4 heartbeat...")
    hb = mav.wait_heartbeat(timeout=20)
    if not hb:
        print("[ERROR] No heartbeat received from PX4!")
        sys.exit(1)
    print(f"[MAVLink] Heartbeat OK (sys={mav.target_system}, comp={mav.target_component})")

    # Request high-rate telemetry streams (20-30 Hz)
    for msg_id, interval_us in [
        (mavutil.mavlink.MAVLINK_MSG_ID_LOCAL_POSITION_NED, 40000),  # 25 Hz
        (mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE, 40000),            # 25 Hz
        (mavutil.mavlink.MAVLINK_MSG_ID_VFR_HUD, 50000),             # 20 Hz
        (mavutil.mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, 100000) # 10 Hz
    ]:
        mav.mav.command_long_send(
            mav.target_system, mav.target_component,
            mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
            0, msg_id, interval_us, 0, 0, 0, 0, 0
        )

    # Wait for home global position & EKF ready
    home_lat = None
    home_lon = None
    home_alt = None
    state = {
        "east": 0.0, "north": 0.0, "alt": 0.0,
        "ve": 0.0, "vn": 0.0, "vu": 0.0,
        "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
        "airspeed": 0.0, "groundspeed": 0.0, "throttle": 0.0
    }

    print("[MAVLink] Waiting for EKF2 GPS lock & home position...")
    t_wait = time.time()
    last_hb = 0.0
    while time.time() - t_wait < 20.0:
        if time.time() - last_hb > 0.5:
            mav.mav.heartbeat_send(
                mavutil.mavlink.MAV_TYPE_GCS,
                mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0
            )
            last_hb = time.time()
        msg = mav.recv_match(blocking=True, timeout=0.1)
        if not msg:
            continue
        mtype = msg.get_type()
        if mtype == "GLOBAL_POSITION_INT" and msg.lat != 0:
            home_lat = msg.lat / 1e7
            home_lon = msg.lon / 1e7
            home_alt = msg.alt / 1000.0
            print(f"[MAVLink] Home locked: lat={home_lat:.6f}, lon={home_lon:.6f}, alt={home_alt:.1f}m")
            break

    if home_lat is None:
        print("[ERROR] Could not acquire GPS lock.")
        sys.exit(1)

    # Small settle delay for preflight checks to pass
    time.sleep(2.0)

    # Command Auto Takeoff (MAV_CMD_NAV_TAKEOFF)
    takeoff_alt_amsl = home_alt + 45.0
    print(f"[Mission] Sending TAKEOFF command (target alt={takeoff_alt_amsl:.1f}m AMSL, +45m AGL)...")
    mav.mav.command_long_send(
        mav.target_system, mav.target_component,
        mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
        0,
        15.0,  # minimum pitch (deg)
        0, 0,
        float("nan"),  # yaw
        home_lat,
        home_lon,
        takeoff_alt_amsl
    )
    time.sleep(0.5)

    # Arm vehicle
    print("[Mission] Arming gz_rc_cessna...")
    mav.mav.command_long_send(
        mav.target_system, mav.target_component,
        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
        0,
        1, 0, 0, 0, 0, 0, 0
    )

    # Record flight for ~75 seconds
    flight_duration = 75.0
    t_start = time.time()
    last_log = 0.0
    last_print = 0.0
    reposition_sent = False
    rearm_attempts = 0
    rows = []

    print("[Mission] Recording real-time PX4 SITL telemetry...")
    while True:
        now = time.time()
        t_rel = now - t_start
        if t_rel > flight_duration:
            break

        # Keep GCS heartbeat alive
        if now - last_hb > 0.5:
            mav.mav.heartbeat_send(
                mavutil.mavlink.MAV_TYPE_GCS,
                mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0
            )
            last_hb = now

        # Retry arm+takeoff at t=3s if still stationary on runway
        if t_rel > 3.0 and state["groundspeed"] < 1.0 and rearm_attempts < 2:
            rearm_attempts += 1
            print(f"[Mission] Re-sending ARM & TAKEOFF (attempt {rearm_attempts})...")
            mav.mav.command_long_send(
                mav.target_system, mav.target_component,
                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                0, 1, 21196, 0, 0, 0, 0, 0  # force arm fallback if needed
            )
            time.sleep(0.2)
            mav.mav.command_long_send(
                mav.target_system, mav.target_component,
                mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
                0, 15.0, 0, 0, float("nan"), home_lat, home_lon, takeoff_alt_amsl
            )

        # At t=38s, command reposition to a second orbit 180m NE at +55m AGL
        if t_rel >= 38.0 and not reposition_sent and state["alt"] > 20.0:
            reposition_sent = True
            d_north = 160.0
            d_east = 140.0
            new_lat = home_lat + (d_north / 111111.0)
            new_lon = home_lon + (d_east / (111111.0 * math.cos(math.radians(home_lat))))
            new_alt = home_alt + 55.0
            print(f"[Mission] t={t_rel:.1f}s -> Commanding DO_REPOSITION to (+140m E, +160m N, +55m AGL)...")
            mav.mav.command_int_send(
                mav.target_system, mav.target_component,
                mavutil.mavlink.MAV_FRAME_GLOBAL,
                mavutil.mavlink.MAV_CMD_DO_REPOSITION,
                0, 0,
                -1.0,  # default cruise speed
                mavutil.mavlink.MAV_DO_REPOSITION_FLAGS_CHANGE_MODE,
                0.0,   # radius (default loiter radius)
                float("nan"),
                int(new_lat * 1e7),
                int(new_lon * 1e7),
                new_alt
            )

        msg = mav.recv_match(blocking=True, timeout=0.05)
        if msg:
            mtype = msg.get_type()
            if mtype == "LOCAL_POSITION_NED":
                state["north"] = msg.x
                state["east"] = msg.y
                state["alt"] = max(0.0, -msg.z)
                state["vn"] = msg.vx
                state["ve"] = msg.vy
                state["vu"] = -msg.vz
            elif mtype == "ATTITUDE":
                state["roll"] = msg.roll
                state["pitch"] = msg.pitch
                state["yaw"] = msg.yaw
            elif mtype == "VFR_HUD":
                state["airspeed"] = msg.airspeed
                state["groundspeed"] = msg.groundspeed
                state["throttle"] = msg.throttle

        # Log at 20 Hz
        if now - last_log >= 0.05:
            last_log = now
            spd = state["airspeed"] if state["airspeed"] > 0.5 else state["groundspeed"]
            phase = get_phase_label(state["alt"], spd, t_rel, reposition_sent)
            rows.append([
                f"{t_rel:.3f}",
                f"{state['east']:.3f}", f"{state['north']:.3f}", f"{state['alt']:.3f}",
                f"{state['ve']:.3f}", f"{state['vn']:.3f}", f"{state['vu']:.3f}",
                f"{state['airspeed']:.3f}", f"{state['groundspeed']:.3f}",
                f"{state['roll']:.4f}", f"{state['pitch']:.4f}", f"{state['yaw']:.4f}",
                f"{state['throttle']:.1f}", phase
            ])

        if now - last_print >= 5.0:
            last_print = now
            print(f"  t={t_rel:5.1f}s | E={state['east']:6.1f}m N={state['north']:6.1f}m "
                  f"Alt={state['alt']:5.1f}m | V={state['groundspeed']:4.1f}m/s | "
                  f"Roll={math.degrees(state['roll']):+5.1f}° Pitch={math.degrees(state['pitch']):+5.1f}°")

    with open(LOG_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "t", "east", "north", "alt", "ve", "vn", "vu",
            "airspeed", "groundspeed", "roll", "pitch", "yaw", "throttle", "phase"
        ])
        writer.writerows(rows)

    print(f"[Mission] Done! Saved {len(rows)} telemetry frames to {LOG_CSV}")


if __name__ == "__main__":
    main()
