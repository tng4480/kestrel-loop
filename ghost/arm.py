"""Engine-free drop-in for `rc/oracle/fastener_arm.Arm` (judge time: NumPy only, no MuJoCo model).

Same methods and algorithms as the teacher's MuJoCo `Arm`: `fk`, `jac`, `step_toward` (one resolved-rate control step
on the commanded joint target), `solve` (damped least squares) and `collisions`. FK and the Jacobian come from the
vendored exact NumPy chain (`kin.py`; matches the engine's `gripperframe` site to 1e-12 m). `collisions` is an
approximation: the arm's collision geoms and the gripper (at the current pad gap) as sphere sets measured from the
engine (`calib.json`, `tools/calib_teacher_runtime.py`), tested against the table plane and the fixture's block and
tray walls placed at the fixture pose the state reports.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .kin import forward_kinematics, jacobian

ARM_DOF = 6
CONTROL_DT = 0.05
from .fastener_geom import STEP_LIMIT, STEP_SAFE  # noqa: E402  per cell (real: 0.05 rad on every joint)
JOINT_LO = np.array([-6.28319, -6.28319, -2.7925268, -6.28319, -6.28319, -6.28319])
JOINT_HI = -JOINT_LO
# Table height comes from the teacher's fastener_geom.TABLE_Z (read at call time), so one constant moves the table for
# the real-cell engine (observations in the robot base frame, table at z = -0.187).

# Fixture solid boxes in the fixture frame (metres): (x0, x1, y0, y1, z0, z1). fixture_v3.json: block x[-26, 125]
# y[-115, 115] top 115 mm; tray inner x[-121, -26] y[-111, 111], walls 4 mm to z 22, floor 4 mm.
FIXTURE_BOXES = (
    (-0.026, 0.125, -0.115, 0.115, 0.0, 0.115),     # block
    (-0.125, -0.121, -0.115, 0.115, 0.0, 0.022),    # tray far wall (-x)
    (-0.125, -0.026, -0.115, -0.111, 0.0, 0.022),   # tray side wall (-y)
    (-0.125, -0.026, 0.111, 0.115, 0.0, 0.022),     # tray side wall (+y)
    (-0.125, -0.026, -0.115, 0.115, 0.0, 0.004),    # tray floor
)

_CALIB = None


def calib() -> dict:
    global _CALIB
    if _CALIB is None:
        _CALIB = json.loads((Path(__file__).resolve().parent / "calib.json").read_text())
    return _CALIB


def _table_z() -> float:
    try:
        from . import fastener_geom
        return float(fastener_geom.TABLE_Z)
    except ImportError:
        return 0.0


def exp_rot(v: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def mat2quat(R: np.ndarray) -> np.ndarray:
    """wxyz quaternion of a rotation matrix (MuJoCo's mju_mat2Quat convention)."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    return q / np.linalg.norm(q)


def rot_err(R_des: np.ndarray, R: np.ndarray) -> np.ndarray:
    """World-frame axis-angle vector taking R to R_des (same as fastener_engine.rot_err)."""
    q = mat2quat(R_des @ R.T)
    if q[0] < 0:
        q = -q
    v = q[1:]
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        return np.zeros(3)
    return v / s * 2.0 * math.atan2(s, q[0])


def _boxes_world(fixture_xyyaw) -> list[tuple[np.ndarray, float, float, tuple]]:
    fx, fy, fyaw = (float(v) for v in fixture_xyyaw)
    return [(np.array([fx, fy]), math.cos(fyaw), math.sin(fyaw), b) for b in FIXTURE_BOXES]


class NumpyArm:
    """API-compatible with rc/oracle/fastener_arm.Arm (minus the MjData-based collision call signature)."""

    def __init__(self) -> None:
        self.lo = JOINT_LO.copy()
        self.hi = JOINT_HI.copy()
        self._q = None
        self._fk = None
        c = calib()
        self._arm_sph = [np.asarray(s, float).reshape(-1, 4) for s in c["arm_spheres"]]
        self._grip_sph = [np.asarray(s, float).reshape(-1, 4) for s in c["grip_spheres"]]
        self._grip_gap = np.asarray(c["grip_sphere_gap"], float)

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._q = np.asarray(q, float).copy()
        self._fk = forward_kinematics(self._q)
        return self._fk.ee_pos.copy(), self._fk.ee_rot.copy()

    def jac(self) -> np.ndarray:
        return jacobian(self._q, self._fk)

    def _dls(self, q, p_w, R_w, lam=0.02):
        p, R = self.fk(q)
        e = np.concatenate([p_w - p, rot_err(R_w, R)])
        J = self.jac()
        JJt = J @ J.T + (lam ** 2) * np.eye(6)
        return J.T @ np.linalg.solve(JJt, e), e

    def step_toward(self, q: np.ndarray, p_des: np.ndarray, R_des: np.ndarray, vmax: float, wmax: float,
                    iters: int = 2) -> tuple[np.ndarray, float, float]:
        p0, R0 = self.fk(q)
        ep = p_des - p0
        er = rot_err(R_des, R0)
        dp, dr = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
        lp, lr = vmax * CONTROL_DT, wmax * CONTROL_DT
        s = min(1.0, lp / max(dp, 1e-9), lr / max(dr, 1e-9))
        p_w = p0 + s * ep
        R_w = exp_rot(s * er) @ R0
        q1 = q.copy()
        for _ in range(iters):
            dq, _ = self._dls(q1, p_w, R_w)
            q1 = q1 + dq
        dq = q1 - q
        k = float(np.max(np.abs(dq) / STEP_SAFE))
        if k > 1.0:
            dq = dq / k
        q_new = np.clip(q + dq, self.lo + 1e-3, self.hi - 1e-3)
        return q_new - q, dp, dr

    def solve(self, q0: np.ndarray, p: np.ndarray, R: np.ndarray, iters: int = 200,
              tol: float = 1e-4) -> tuple[np.ndarray, bool]:
        q = np.asarray(q0, float).copy()
        for _ in range(iters):
            dq, e = self._dls(q, p, R, lam=0.05)
            n = float(np.max(np.abs(dq)))
            if n > 0.2:
                dq *= 0.2 / n
            q = np.clip(q + dq, self.lo + 1e-3, self.hi - 1e-3)
            if np.linalg.norm(e[:3]) < tol and np.linalg.norm(e[3:]) < 10 * tol:
                return q, True
        p1, R1 = self.fk(q)
        return q, bool(np.linalg.norm(p1 - p) < 1e-3 and np.linalg.norm(rot_err(R, R1)) < 1e-2)

    # ------------------------------------------------------------ approximate collisions
    def robot_spheres(self, q: np.ndarray, gap: float) -> np.ndarray:
        """(N, 4) world sphere centres + radii of the arm links and the gripper at pad gap `gap`."""
        fk = forward_kinematics(np.asarray(q, float))
        out = []
        for i in range(6):
            s = self._arm_sph[i]
            if len(s):
                out.append(np.column_stack([fk.joint_pos_world[i] + s[:, :3] @ fk.link_rots[i].T, s[:, 3]]))
        k = int(np.argmin(np.abs(self._grip_gap - gap)))
        g = self._grip_sph[k]
        out.append(np.column_stack([fk.ee_pos + g[:, :3] @ fk.ee_rot.T, g[:, 3]]))
        return np.concatenate(out, 0)

    def self_collision(self, q: np.ndarray, gap: float = 0.06, margin: float = 0.004) -> float:
        """Deepest penetration (m, > margin to count) of the wrist links and the gripper/bracket into the upper arm
        or the forearm (a folded elbow: forearm vs wrist_3, as MuJoCo's own self-contacts would flag). 0 = clear."""
        fk = forward_kinematics(np.asarray(q, float))

        def link(i):
            s = self._arm_sph[i]
            return np.column_stack([fk.joint_pos_world[i] + s[:, :3] @ fk.link_rots[i].T, s[:, 3]]) if len(s) else None
        k = int(np.argmin(np.abs(self._grip_gap - gap)))
        g = self._grip_sph[k][::6]
        far = [x for x in (link(4), link(5), np.column_stack([fk.ee_pos + g[:, :3] @ fk.ee_rot.T, g[:, 3]]))
               if x is not None]
        near = [x for x in (link(1), link(2)) if x is not None]
        worst = 0.0
        for A in far:
            for B in near:
                d = np.linalg.norm(A[:, None, :3] - B[None, :, :3], axis=2) - A[:, None, 3] - B[None, :, 3]
                worst = max(worst, float(-d.min()))
        return worst if worst > margin else 0.0

    def collisions(self, q: np.ndarray, fixture_xyyaw=None, gap: float = 0.06, margin: float = 0.0,
                   table: bool = True) -> list[tuple[str, float]]:
        """Approximate robot contacts at arm pose q: ("table" | "fixture<i>" | "self", penetration depth). Empty =
        clear."""
        sph = self.robot_spheres(q, gap)
        out = []
        pen_self = self.self_collision(q, gap)
        if pen_self > 0:
            out.append(("self", pen_self))
        if table:
            pen = (_table_z() + margin) - (sph[:, 2] - sph[:, 3])
            if float(pen.max()) > 0:
                out.append(("table", float(pen.max())))
        if fixture_xyyaw is not None:
            for i, (o, c, s, (x0, x1, y0, y1, z0, z1)) in enumerate(_boxes_world(fixture_xyyaw)):
                d = sph[:, :2] - o
                lx, ly = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
                z = sph[:, 2] - _table_z()
                # distance from sphere centre to the box (0 inside)
                dx = np.maximum(np.maximum(x0 - lx, lx - x1), 0.0)
                dy = np.maximum(np.maximum(y0 - ly, ly - y1), 0.0)
                dz = np.maximum(np.maximum(z0 - z, z - z1), 0.0)
                pen = sph[:, 3] + margin - np.sqrt(dx * dx + dy * dy + dz * dz)
                if float(pen.max()) > 0:
                    out.append((f"fixture{i}", float(pen.max())))
        return out
