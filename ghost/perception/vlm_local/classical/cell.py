"""Cell geometry the policy assumes: robot base, cameras, table, fixture nominal pose. Config-driven (GHOST).

Two known cells:
  * "pack"  - the contestant-pack engine (742e99b): robot base at the world origin, observations in that frame,
              fixture nominal (0.66, 0.15, 0 deg), side cameras from engine/rc_engine/cameras.py, wrist fovy 55.
  * "real"  - the real-arm cell (engine ad65e2e, assets/cell/cell.json): table top z = 0, robot base at
              (0, 0, 0.187), observations in the base frame, fixture nominal (0.594, 0.009, -90 deg), tripod
              poses from cell.json (fovy 54.9), wrist Gemini 335Lg fovy 61.1. Values from the organiser's v3-cell
              port (w3joe/rc-qwen-visionik-policy 8d67140, Apache-2.0).

Selection, read once at import: $RC_CELL ("pack" | "real" | a JSON path), else $RC_WEIGHTS_DIR/perception/cell.json,
else "pack". A JSON file holds the same keys as the PROFILES entries. `check_home_pose(ee_pos)` warns when the step-0
observation doesn't look like the chosen cell (the two cells report the home pose 0.187 m apart in z).

Frames. The policy works internally in the world frame (table top z = 0 for "real"; the engine world for "pack").
Observations arrive in the robot base frame; `BASE_WORLD` is added on the way in. No rotation between the two.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

PROFILES: dict[str, dict] = {
    "pack": {
        "name": "pack",
        "base_z": 0.0,
        "table_centre_xy": [0.48, 0.0], "table_size_xy": [1.44, 1.04],
        "fixture_nominal": [0.66, 0.15, 0.0],
        "reference_origin": [0.66, 0.15],
        "side_fovy": 55.0, "wrist_fovy": 55.0,
        # look-at form (eye, target), world frame; converted to xyaxes below
        "side_cameras_lookat": {"left": [[0.68, 0.66, 0.66], [0.73, -0.04, 0.03]],
                                "right": [[1.02, -0.62, 0.65], [0.73, -0.04, 0.03]]},
        # the pack engine renders the goal from its own camera (engine/rc_engine/tasks/tabletop.py GOAL_CAMERA_*)
        "goal_camera_lookat": [[0.42, -0.52, 0.52], [0.74, -0.03, 0.03]], "goal_fovy": 50.0,
        "home_ee_z_obs": 0.2016,
    },
    "real": {
        "name": "real",
        "base_z": 0.187,
        "table_centre_xy": [0.621, 0.0361], "table_size_xy": [1.0639, 2.5473],
        "fixture_nominal": [0.594, 0.009, -90.0],
        "reference_origin": [0.66, 0.15],
        "side_fovy": 54.9, "wrist_fovy": 61.1,
        # base-frame position and MuJoCo xyaxes (camera +x right, +y up, looks along -z)
        "side_cameras_base": {"left": [[1.0258, 0.3027, 0.0043], [-0.57209, 0.82018, -0.00376, -0.09034, -0.05846, 0.99419]],
                              "right": [[1.1212, -0.1976, 0.3731], [0.43279, 0.90074, -0.03695, -0.59615, 0.3167, 0.73777]]},
        "home_ee_z_obs": 0.0146,
        # printed fixture rgba (0.27, 0.79, 0.95): bright cyan on a dark wood table (new engine 8eda78f renders:
        # fixture B-R +130..+165, lum 150-190; table B-R -10..-15, lum 50-70; grey parts B-R ~0, lum 105-130)
        "fixture_colour": "cyan",
        # real cell: bracket, wrist camera and 2F-140 clocked Rz(7*pi/8) about tool0 +z (embodiment.py
        # TOOL_MOUNT_YAW), and the engine's START_POSE
        "tool_mount_yaw_deg": 157.5,
        "home_q": [-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307],
        # step-0 palm position in the observation frame at the engine's START_POSE (pack 8eda78f), and the seat-rim
        # biases of that wrist view (world xy, metres; tools/diag_seat_refine.py --calib-out, seeds 0-14): the
        # strongest rim edge is partly an inner wall or floor, so it sits toward the robot (-x) in this view.
        # STALE since the 157.5 deg tool mount: rim refinement is off by default (RC_SEAT_RIMS=1 to use it)
        "home_ee_obs": [0.5254, -0.0662, 0.3973],
        "seat_rim_bias": {"bore_m16": [-0.0013, -0.0017], "bore_m24": [-0.0044, -0.0017], "bore_m30": [-0.0031, -0.0001],
                          "hex_m24": [-0.0030, 0.0005], "hex_m30": [-0.0071, 0.0002], "hex_m36": [-0.0062, 0.0004]},
    },
}


def _load() -> dict:
    sel = os.environ.get("RC_CELL", "").strip()
    if sel in PROFILES:
        return dict(PROFILES[sel])
    path = Path(sel) if sel else Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights") / "perception" / "cell.json"
    if path.is_file():
        cfg = json.loads(path.read_text())
        base = dict(PROFILES.get(cfg.get("extends", ""), {}))
        base.update(cfg)
        return base
    # default: the real-arm cell, the engine the judges run since the 28 Nov pack (8eda78f). RC_CELL=pack for 742e99b.
    return dict(PROFILES["real"])


CELL = _load()
CELL_NAME = str(CELL.get("name", "custom"))

BASE_Z = float(CELL["base_z"])
TABLE_Z_IN_BASE = -BASE_Z
BASE_WORLD = np.array([0.0, 0.0, BASE_Z], dtype=np.float64)

_tc, _ts = CELL["table_centre_xy"], CELL["table_size_xy"]
TABLE_X = (_tc[0] - 0.5 * _ts[0], _tc[0] + 0.5 * _ts[0])
TABLE_Y = (_tc[1] - 0.5 * _ts[1], _tc[1] + 0.5 * _ts[1])

FIXTURE_NOMINAL_XY = (float(CELL["fixture_nominal"][0]), float(CELL["fixture_nominal"][1]))
FIXTURE_NOMINAL_YAW = math.radians(float(CELL["fixture_nominal"][2]))
FIXTURE_COLOUR = str(CELL.get("fixture_colour", "pack"))
HOME_EE_OBS = tuple(CELL["home_ee_obs"]) if "home_ee_obs" in CELL else None
TOOL_MOUNT_YAW = math.radians(float(CELL.get("tool_mount_yaw_deg", 0.0)))
HOME_Q_CELL = tuple(CELL["home_q"]) if "home_q" in CELL else None
SEAT_RIM_BIAS = {k: tuple(v) for k, v in (CELL.get("seat_rim_bias") or {}).items()}   # "pack": light fixture on a blue table; "cyan": real cell

REFERENCE_ORIGIN = tuple(CELL["reference_origin"])
LAYOUT_SHIFT = (FIXTURE_NOMINAL_XY[0] - REFERENCE_ORIGIN[0], FIXTURE_NOMINAL_XY[1] - REFERENCE_ORIGIN[1])

SIDE_FOVY = float(CELL["side_fovy"])
WRIST_FOVY = float(CELL["wrist_fovy"])


def _lookat_xyaxes(eye, target) -> tuple[float, ...]:
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return (*right.tolist(), *up.tolist())


# Tripod cameras: base-frame position and MuJoCo xyaxes.
if "side_cameras_base" in CELL:
    SIDE_CAMERAS_BASE = {k: (tuple(v[0]), tuple(v[1])) for k, v in CELL["side_cameras_base"].items()}
else:
    SIDE_CAMERAS_BASE = {k: (tuple(np.asarray(v[0], float) - BASE_WORLD), _lookat_xyaxes(v[0], v[1]))
                         for k, v in CELL["side_cameras_lookat"].items()}


# Goal picture camera: its own camera in the pack engine; the left tripod in the real cell (schema v3 sends one goal
# image per camera and the single-image paths use the left one).
GOAL_CAMERA_LOOKAT = CELL.get("goal_camera_lookat")
GOAL_FOVY = float(CELL.get("goal_fovy", SIDE_FOVY))


def check_home_pose(ee_pos) -> bool:
    """True when a step-0 ee_pos z matches this cell's home pose; prints a warning to stderr otherwise."""
    try:
        z = float(ee_pos[2])
    except Exception:  # noqa: BLE001
        return True
    want = float(CELL.get("home_ee_z_obs", z))
    ok = abs(z - want) < 0.06
    if not ok:
        other = [n for n, p in PROFILES.items() if abs(z - p["home_ee_z_obs"]) < 0.06]
        print(f"[cell] WARNING: cell '{CELL_NAME}' expects home ee z {want:.3f}, got {z:.3f}"
              f" (looks like {other or 'an unknown cell'}); set RC_CELL or perception/cell.json", file=sys.stderr, flush=True)
    return ok


def shifted(p):
    """A point of the engine's reference layout -> this cell's layout (xy shift, z unchanged)."""
    return (float(p[0]) + LAYOUT_SHIFT[0], float(p[1]) + LAYOUT_SHIFT[1], *[float(v) for v in p[2:]])


def xyaxes_to_mat(xyaxes) -> np.ndarray:
    x = np.asarray(xyaxes[:3], float)
    x = x / np.linalg.norm(x)
    y = np.asarray(xyaxes[3:6], float)
    y = y - float(np.dot(x, y)) * x
    y = y / np.linalg.norm(y)
    return np.column_stack([x, y, np.cross(x, y)])


def side_camera_pose(name: str) -> tuple[np.ndarray, np.ndarray]:
    """(world position, 3x3 camera-to-world rotation with OpenGL/MuJoCo axes) of a tripod camera."""
    pos, xyaxes = SIDE_CAMERAS_BASE[name]
    return np.asarray(pos, float) + BASE_WORLD, xyaxes_to_mat(xyaxes)


def base_to_world(p) -> np.ndarray:
    return np.asarray(p, float) + BASE_WORLD


def wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def yaw_off_nominal(yaw: float) -> float:
    return abs(wrap(float(yaw) - FIXTURE_NOMINAL_YAW))


# Approach and grasp headings were designed for a fixture at yaw 0; they use the deviation from nominal.
REACH_YAW_OFFSET = -FIXTURE_NOMINAL_YAW


def reach_yaw(fyaw: float) -> float:
    return float(fyaw) + REACH_YAW_OFFSET
