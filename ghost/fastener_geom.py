# Vendored from rc/oracle/fastener_geom.py by tools/build_teacher_submission.py. Do not edit here.
"""Pure-NumPy constants and rotation helpers shared by the teacher's runtime modules (judge-safe).

Frame constants depend on the cell (the engine the policy runs in), chosen like perception's cell profile:
$RC_CELL ("real" | "pack" | a JSON path), else $RC_WEIGHTS_DIR/perception/cell.json, else "real".
  * "real": the real-arm cell engine (contestant pack 8eda78f, 28 Nov; what the judges run). Observations are in the
    robot base frame with the table top at z = -0.187; every joint steps at most 0.05 rad per 50 ms step.
  * "pack": the earlier contestant-pack engine (742e99b): table at z = 0, 0.10472 / 0.15708 rad per step.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np


def cell_name() -> str:
    sel = os.environ.get("RC_CELL", "").strip()
    if sel in ("real", "pack"):
        return sel
    path = Path(sel) if sel else Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights") / "perception" / "cell.json"
    try:
        cfg = json.loads(path.read_text())
    except (OSError, ValueError):
        return "real"
    return "pack" if "pack" in (cfg.get("name"), cfg.get("extends")) else "real"


CELL = cell_name()
_PACK = CELL == "pack"
TABLE_Z = 0.0 if _PACK else -0.187   # table top in the observation frame
ARM_DOF = 6
STEP_LIMIT = (np.array([0.10472, 0.10472, 0.15708, 0.15708, 0.15708, 0.15708]) if _PACK
              else np.full(6, 0.05))   # rad per 20 Hz step (RULES "action boundary")
STEP_SAFE = 0.92 * STEP_LIMIT    # stay clear of the clamp (float32 margin)
CONTROL_DT = 0.05
JOINT_LO = np.array([-6.28319, -6.28319, -2.792526803190927, -6.28319, -6.28319, -6.28319])
JOINT_HI = -JOINT_LO
HOME_Q = (np.array([-0.2055, -1.1091, 1.6007, -1.9708, -1.5708, 1.5708]) if _PACK
          else np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307]))   # engine START_POSE
# The tool assembly (bracket, wrist camera, 2F-140) is clocked Rz(7 pi / 8) about tool0 +z on the real cell (event
# pack f864e36, embodiment.TOOL_MOUNT_YAW, as on the real arm). RC_TOOL_MOUNT_YAW overrides it (0 for the GitHub
# pack 8eda78f, which mounted the gripper coaxially with no clocking).
TOOL_MOUNT_YAW = float(os.environ.get("RC_TOOL_MOUNT_YAW", "0" if _PACK else str(7 * math.pi / 8)))


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def exp_rot(v: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(v, float) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    """wxyz quaternion of a rotation matrix (Shepperd)."""
    m = np.asarray(R, float)
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot_err(R_des: np.ndarray, R: np.ndarray) -> np.ndarray:
    """World-frame axis-angle vector taking R to R_des."""
    q = mat_to_quat(R_des @ R.T)
    if q[0] < 0:
        q = -q
    v = q[1:]
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        return np.zeros(3)
    return v / s * 2.0 * math.atan2(s, q[0])


def frame(x: np.ndarray | None = None, y: np.ndarray | None = None, z: np.ndarray | None = None) -> np.ndarray:
    """Right-handed rotation from two of its column axes (the first given of z, x is kept exactly)."""
    if z is not None and y is not None:
        z = z / np.linalg.norm(z)
        y = y - (y @ z) * z
        y /= np.linalg.norm(y)
        return np.column_stack([np.cross(y, z), y, z])
    if z is not None and x is not None:
        z = z / np.linalg.norm(z)
        x = x - (x @ z) * z
        x /= np.linalg.norm(x)
        return np.column_stack([x, np.cross(z, x), z])
    if x is not None and y is not None:
        x = x / np.linalg.norm(x)
        y = y - (y @ x) * x
        y /= np.linalg.norm(y)
        return np.column_stack([x, y, np.cross(x, y)])
    raise ValueError("need two axes")


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi
