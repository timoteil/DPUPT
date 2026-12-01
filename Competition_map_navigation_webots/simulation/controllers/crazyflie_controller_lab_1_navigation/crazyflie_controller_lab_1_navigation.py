"""3D obstacle-avoiding navigation in Webots for the edited lab scene.

Navigates the Crazyflie from (0, 0) through all 35 setpoints in
data/setpoints.json (SP00 -> SP34) along the collision-free 3D legs in
data/setpoints_35_path.csv using the Crazyflie Z-up world frame
(x_cf = -x_motive, y_cf = +z_motive, z_cf = +y_motive).

Launch:
    ./scripts/run-lab-world.sh
"""

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from controller import Supervisor

_REPO_ROOT = Path(__file__).resolve().parents[3]
_LAB_ROOT = _REPO_ROOT / "Lab_1_navigation"
_SHARED = _REPO_ROOT / "controllers_shared" / "python_based"
_DATA_DIR = _REPO_ROOT / "data"

for path in (_LAB_ROOT, _SHARED):
    text = str(path)
    if text not in sys.path:
        sys.path.insert(0, text)

from pid_controller import pid_velocity_fixed_height_controller  # noqa: E402

from geometry import body_velocity, clip, wrap  # noqa: E402

SETPOINTS_JSON = _DATA_DIR / "setpoints.json"
PATH_CSV = _DATA_DIR / "setpoints_35_path.csv"

TAKEOFF_ALTITUDE_TOLERANCE = 0.08
TAKEOFF_SETTLE_TIME = 0.8

# Conservative 3D tracking parameters matched to Bitcraze's pid_controller.py
V_CRUISE = 0.35         # m/s nominal 3D cruise speed (matches gains.py)
V_MAX_XY = 0.40         # m/s max horizontal velocity command
A_MAX_XY = 0.45         # m/s^2 horizontal acceleration limit (gentle tilt)
VZ_CLIMB_MAX = 0.25     # m/s max climb rate of altitude setpoint
VZ_DESCEND_MAX = 0.18   # m/s max descent rate (prevents thrust drop / tumble)
Z_LEASH = 0.12          # m max offset of z_cmd from actual z (prevents I windup)
L_LOOKAHEAD = 0.25      # m arc-length lookahead along the active leg
K_CROSS_XY = 0.70       # 1/s horizontal cross-track correction gain
D_SLOW_LEG = 0.50       # m slowdown radius approaching each setpoint
D_SLOW_FINAL = 0.60     # m deceleration distance approaching SP34
KP_HOLD = 0.80          # 1/s position hold gain at final setpoint
KY_YAW = 0.80           # 1/s yaw-hold proportional gain (holds yaw = 0)
R_MAX_YAW = 0.40        # rad/s max yaw rate
VEL_EMA_ALPHA = 0.35    # low-pass filter on finite-difference velocity
SEARCH_WINDOW = 20      # max forward polyline indices to search per step


def _leg_with_arc_length(points):
    pts = np.asarray(points, dtype=float)
    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    return pts, cum_s


def load_mission():
    """Load setpoints (Crazyflie Z-up) and collision-free 3D legs."""
    with SETPOINTS_JSON.open("r", encoding="utf-8") as f:
        sp_doc = json.load(f)

    setpoints = []
    for entry in sp_doc["setpoints"]:
        setpoints.append({
            "order": int(entry["order"]),
            "id": str(entry["id"]),
            "pos": np.array(entry["position_crazyflie_zup_m"], dtype=float),
            "radius": float(entry.get("acceptance_radius_m", 0.20)),
        })

    # Leg 0: smooth approach from (0, 0, z_SP00) to SP00
    sp0_pos = setpoints[0]["pos"]
    start_hover = np.array([0.0, 0.0, float(sp0_pos[2])], dtype=float)
    approach_dist = float(np.linalg.norm(sp0_pos - start_hover))
    n_approach = max(2, int(math.ceil(approach_dist / 0.11)))
    approach_pts = [
        start_hover + (i / n_approach) * (sp0_pos - start_hover)
        for i in range(n_approach + 1)
    ]
    legs = [_leg_with_arc_length(approach_pts)]

    # Legs 1..34: obstacle-avoiding paths from setpoints_35_path.csv
    legs_by_idx = {}
    if PATH_CSV.exists():
        with PATH_CSV.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                idx = int(row["leg_index"])
                pt = np.array([
                    float(row["x_cf_m"]),
                    float(row["y_cf_m"]),
                    float(row["z_cf_up_m"]),
                ], dtype=float)
                pts = legs_by_idx.setdefault(idx, [])
                if not pts or np.linalg.norm(pt - pts[-1]) > 1e-4:
                    pts.append(pt)
        for idx in sorted(legs_by_idx):
            legs.append(_leg_with_arc_length(legs_by_idx[idx]))
    else:
        for i in range(len(setpoints) - 1):
            legs.append(_leg_with_arc_length([setpoints[i]["pos"], setpoints[i + 1]["pos"]]))

    full_path = np.vstack([pts for pts, _ in legs])
    total_len = sum(float(cum_s[-1]) for _, cum_s in legs)
    return setpoints, legs, full_path, total_len


def draw_mission(robot, setpoints, full_path):
    """Draw the 3D collision-free path and all 35 setpoint spheres in Webots."""
    coords = " ".join("%.4f %.4f %.4f" % (p[0], p[1], p[2]) for p in full_path)
    index_line = " ".join(str(i) for i in range(len(full_path))) + " -1"

    markers = []
    n_sp = len(setpoints)
    for i, sp in enumerate(setpoints):
        p = sp["pos"]
        if i == 0:
            color = "0.15 0.90 0.30"   # green: SP00 start
            radius = 0.030
        elif i == n_sp - 1:
            color = "0.95 0.20 0.20"   # red: SP34 finish
            radius = 0.030
        else:
            color = "1.0 0.55 0.12"    # amber: intermediate setpoints
            radius = 0.022
        markers.append(
            "Transform { translation %.4f %.4f %.4f children [ Shape { "
            "appearance Appearance { material Material { emissiveColor %s } } "
            "geometry Sphere { radius %.3f } } ] }" % (p[0], p[1], p[2], color, radius)
        )

    node = (
        "DEF SetpointsMission Group { children [ "
        "Shape { appearance Appearance { material Material { emissiveColor 0.15 0.70 0.95 } } "
        "geometry IndexedLineSet { coord Coordinate { point [ %s ] } coordIndex [ %s ] } } "
        "%s ] }" % (coords, index_line, " ".join(markers))
    )
    robot.getRoot().getField("children").importMFNodeFromString(-1, node)


class LegPathTracker3D:
    """Leg-by-leg 3D lookahead tracker that visits every setpoint cleanly."""

    def __init__(self, legs, setpoints):
        self.legs = legs
        self.setpoints = setpoints
        self.leg_idx = 0
        self.pt_idx = 0
        self.velocity_sent = np.zeros(2, dtype=float)
        self.z_cmd = float(legs[0][0][0, 2])
        self.yaw_hold = 0.0
        self.finished = False
        self.completed_len = 0.0
        self.total_len = sum(float(cum_s[-1]) for _, cum_s in legs)

    def _advance_progress(self, position, pts):
        hi = min(len(pts), self.pt_idx + SEARCH_WINDOW + 1)
        window = pts[self.pt_idx:hi]
        dists = np.linalg.norm(window - position, axis=1)
        self.pt_idx += int(np.argmin(dists))
        return pts[self.pt_idx]

    def _lookahead_point(self, pts, cum_s):
        target_s = cum_s[self.pt_idx] + L_LOOKAHEAD
        if target_s >= cum_s[-1]:
            return pts[-1]
        j = int(np.searchsorted(cum_s, target_s, side="right")) - 1
        j = max(self.pt_idx, min(j, len(pts) - 2))
        seg_len = cum_s[j + 1] - cum_s[j]
        alpha = (target_s - cum_s[j]) / seg_len if seg_len > 1e-6 else 0.0
        return pts[j] + alpha * (pts[j + 1] - pts[j])

    def step(self, position, yaw, dt):
        pos = np.asarray(position, dtype=float)
        reached_sp = None

        if self.finished:
            final_pos = self.setpoints[-1]["pos"]
            err_xy = final_pos[:2] - pos[:2]
            v_des = KP_HOLD * err_xy
            spd = float(np.hypot(v_des[0], v_des[1]))
            if spd > 0.25:
                v_des = v_des * (0.25 / spd)
            z_target = float(final_pos[2])
            progress_s = self.total_len
        else:
            pts, cum_s = self.legs[self.leg_idx]
            sp = self.setpoints[self.leg_idx]
            sp_err = float(np.linalg.norm(sp["pos"] - pos))

            is_last_leg = self.leg_idx == len(self.legs) - 1
            accept_r = sp["radius"] if not is_last_leg else min(sp["radius"], 0.16)
            if sp_err <= accept_r:
                reached_sp = (sp["id"], self.leg_idx + 1, len(self.setpoints), sp_err)
                self.completed_len += float(cum_s[-1])
                if is_last_leg:
                    self.finished = True
                else:
                    self.leg_idx += 1
                    self.pt_idx = 0
                    pts, cum_s = self.legs[self.leg_idx]
                    sp = self.setpoints[self.leg_idx]

            if self.finished:
                final_pos = self.setpoints[-1]["pos"]
                v_des = KP_HOLD * (final_pos[:2] - pos[:2])
                z_target = float(final_pos[2])
                progress_s = self.total_len
            else:
                closest = self._advance_progress(pos, pts)
                lookahead = self._lookahead_point(pts, cum_s)
                remaining_leg_s = float(cum_s[-1] - cum_s[self.pt_idx])
                dist_to_sp = float(np.linalg.norm(sp["pos"] - pos))

                delta = lookahead - pos
                dist_3d = float(np.linalg.norm(delta))

                # Gentle slowdown near every setpoint (smooth hairpin turns)
                speed = V_CRUISE
                if self.leg_idx == len(self.legs) - 1 and remaining_leg_s < D_SLOW_FINAL:
                    speed = V_CRUISE * clip(dist_to_sp / D_SLOW_FINAL, 0.10, 1.0)
                elif remaining_leg_s < D_SLOW_LEG:
                    speed = V_CRUISE * clip(dist_to_sp / D_SLOW_LEG, 0.40, 1.0)

                # Prioritize calm vertical tracking on steep climbs / drops
                z_err = abs(float(lookahead[2] - pos[2]))
                if z_err > 0.12:
                    speed *= clip(1.0 - (z_err - 0.12) / 0.25, 0.20, 1.0)

                v_3d = (delta / dist_3d) * speed if dist_3d > 1e-5 else np.zeros(3, dtype=float)
                cross_xy = closest[:2] - pos[:2]
                v_des = v_3d[:2] + K_CROSS_XY * cross_xy
                spd_xy = float(np.hypot(v_des[0], v_des[1]))
                if spd_xy > V_MAX_XY:
                    v_des = v_des * (V_MAX_XY / spd_xy)

                z_target = float(lookahead[2])
                progress_s = self.completed_len + float(cum_s[self.pt_idx])

        # Acceleration-limit horizontal velocity command
        dv = v_des - self.velocity_sent
        dv_norm = float(np.hypot(dv[0], dv[1]))
        max_dv = A_MAX_XY * dt
        if dv_norm > max_dv and dv_norm > 0.0:
            dv = dv * (max_dv / dv_norm)
        self.velocity_sent = self.velocity_sent + dv

        # Asymmetric slew-limit + leash on altitude setpoint so the unmodified
        # Bitcraze altitude PID never starves thrust on descents or winds up on climbs
        dz = clip(z_target - self.z_cmd, -VZ_DESCEND_MAX * dt, VZ_CLIMB_MAX * dt)
        self.z_cmd = clip(self.z_cmd + dz, pos[2] - Z_LEASH, pos[2] + Z_LEASH)

        # Hold constant heading (omnidirectional quadrotor — avoids 180 deg yaw spins)
        yaw_rate = clip(KY_YAW * wrap(self.yaw_hold - yaw), -R_MAX_YAW, R_MAX_YAW)

        return {
            "vx": float(self.velocity_sent[0]),
            "vy": float(self.velocity_sent[1]),
            "yaw_rate": float(yaw_rate),
            "height": float(self.z_cmd),
            "reached_sp": reached_sp,
            "next_sp": (
                self.setpoints[self.leg_idx]["id"]
                if not self.finished
                else "DONE"
            ),
            "progress_pct": 100.0 * progress_s / max(self.total_len, 1e-6),
            "finished": self.finished,
        }


def main():
    robot = Supervisor()
    timestep = int(robot.getBasicTimeStep())

    motors = []
    for name, sign in (("m1_motor", -1), ("m2_motor", 1), ("m3_motor", -1), ("m4_motor", 1)):
        motor = robot.getDevice(name)
        motor.setPosition(float("inf"))
        motor.setVelocity(sign)
        motors.append((motor, sign))

    imu = robot.getDevice("inertial_unit")
    imu.enable(timestep)
    gps = robot.getDevice("gps")
    gps.enable(timestep)
    gyro = robot.getDevice("gyro")
    gyro.enable(timestep)

    setpoints, legs, full_path, total_len = load_mission()
    takeoff_z = float(setpoints[0]["pos"][2])
    print(
        "Loaded %d setpoints (%s -> %s), %d collision-free legs, total %.2f m."
        % (len(setpoints), setpoints[0]["id"], setpoints[-1]["id"], len(legs), total_len),
        flush=True,
    )

    try:
        draw_mission(robot, setpoints, full_path)
    except Exception as error:
        print("Could not draw mission overlay: %s" % error, flush=True)

    tracker = LegPathTracker3D(legs, setpoints)
    pid = pid_velocity_fixed_height_controller()

    robot.step(timestep)
    past_position = np.array(gps.getValues(), dtype=float)
    past_time = robot.getTime()
    vel_filtered = np.zeros(3, dtype=float)
    phase = "takeoff"
    settle_time = 0.0
    reported_done = False

    while robot.step(timestep) != -1:
        time = robot.getTime()
        dt = time - past_time
        if dt <= 1e-6:
            continue

        position = np.array(gps.getValues(), dtype=float)
        raw_velocity = (position - past_position) / dt
        vel_filtered = VEL_EMA_ALPHA * raw_velocity + (1.0 - VEL_EMA_ALPHA) * vel_filtered
        roll, pitch, yaw = imu.getRollPitchYaw()
        yaw_rate_measured = gyro.getValues()[2]

        if phase == "takeoff":
            vx_cmd = 0.0
            vy_cmd = 0.0
            yaw_rate_cmd = 0.0
            height_cmd = takeoff_z
            if abs(position[2] - takeoff_z) < TAKEOFF_ALTITUDE_TOLERANCE and abs(vel_filtered[2]) < 0.15:
                settle_time += dt
            else:
                settle_time = 0.0
            if settle_time >= TAKEOFF_SETTLE_TIME:
                phase = "track"
                tracker.z_cmd = float(position[2])
                tracker.yaw_hold = float(yaw)
                print(
                    "Hover settled at (%.2f, %.2f, %.2f). Navigating %s -> %s."
                    % (position[0], position[1], position[2], setpoints[0]["id"], setpoints[-1]["id"]),
                    flush=True,
                )
        else:
            cmd = tracker.step(position, yaw, dt)
            vx_cmd = cmd["vx"]
            vy_cmd = cmd["vy"]
            yaw_rate_cmd = cmd["yaw_rate"]
            height_cmd = cmd["height"]

            if cmd["reached_sp"] is not None:
                sp_id, k, total, err = cmd["reached_sp"]
                print(
                    "t=%6.2f  Reached %s (%d/%d)  err=%.2f m  pos=(%.2f, %.2f, %.2f)"
                    % (time, sp_id, k, total, err, position[0], position[1], position[2]),
                    flush=True,
                )

            if cmd["finished"] and not reported_done:
                reported_done = True
                print(
                    "t=%6.2f  Mission complete! All %d setpoints visited. Holding %s."
                    % (time, len(setpoints), setpoints[-1]["id"]),
                    flush=True,
                )

            if int(time / 2.0) != int(past_time / 2.0):
                print(
                    "t=%6.2f  next=%s  progress=%5.1f%%  pos=(%5.2f,%5.2f,%4.2f)  spd=%.2f m/s"
                    % (
                        time,
                        cmd["next_sp"],
                        cmd["progress_pct"],
                        position[0],
                        position[1],
                        position[2],
                        float(np.linalg.norm(vel_filtered)),
                    ),
                    flush=True,
                )

        forward, sideways = body_velocity(vx_cmd, vy_cmd, yaw)
        motor_power = pid.pid(
            dt, forward, sideways, yaw_rate_cmd, height_cmd,
            roll, pitch, yaw_rate_measured, position[2],
            vel_filtered[0] * math.cos(yaw) + vel_filtered[1] * math.sin(yaw),
            -vel_filtered[0] * math.sin(yaw) + vel_filtered[1] * math.cos(yaw),
        )
        for (motor, sign), power in zip(motors, motor_power):
            motor.setVelocity(sign * float(power))

        past_time = time
        past_position = position


if __name__ == "__main__":
    main()
