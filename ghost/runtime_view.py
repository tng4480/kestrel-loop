"""Engine-free half of the teacher's `EngineView` (judge time), fed only by the /act request's proprio.

What the skills may read here (the privileged half, part poses, goals and seats, is `FastenerState` from perception):

    target()            commanded joint target, tracked from HOME_Q plus every delta this policy emitted (the
                        engine adds deltas to the target, not to joint_pos; docs/api.md)
    live_q()            measured joint_pos
    site_pose()         palm (gripperframe) pose: FK of proprio joint_pos (ee_pos / ee_quat only without joints)
    gripper_obs()       proprio gripper reading (measured opening, 1 = open)
    pad_frame()         (pad inner gap, pad-centre reach along site z) from the reading
    grip_for_gap(gap)   command that opens the pads to `gap` (free motion)
    reach_for_gap(gap)  pad-centre reach along the site z at that gap
    pad_half            pad box half sizes (x width, z length, y thickness as in the engine)
    pad_corners(gap)    the 16 pad box corners in the site frame (for pad_low_z)
    holding(width)      gripper closed on something about `width` wide (replaces pad_contacts >= 2)
    robot_touching()    best proprio guess: holding something

All tables come from `calib.json` (`tools/calib_teacher_runtime.py`, measured on the engine).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .arm import JOINT_HI, JOINT_LO, STEP_LIMIT, calib
from .fastener_safety import govern
from .kin import HOME_Q, fk_pose, forward_kinematics, jacobian, quat_to_mat

RESYNC_RAD = 1.5     # only a gross mismatch (a lost step cannot be seen otherwise: joint_pos lags the command by design)
SPEED_LIMIT = 1.5     # m/s, TCP (gripperframe) and elbow (forearm_link origin): engine arm_limits.scale_step
CONTROL_DT = 0.05
# Backstop of the teacher's safety governor (fastener_teacher._emit, TeacherConfig.flange_vmax 0.50 / box_margin
# 0.01): any step that reaches commit() is governed again with a slightly looser envelope, so it only acts on a step
# that bypassed the teacher. The engine protective-stops at 0.6 m/s flange speed (contestants/SAFETY.md).
BACKSTOP_VMAX = 0.53
BACKSTOP_BOX_MARGIN = 0.005
BACKSTOP_JOINT_MARGIN_DEG = 1.0


def speed_scale(start: np.ndarray, dq: np.ndarray) -> float:
    """The engine's step scaling (rc_engine/arm_limits.py SpeedScaler.scale_step): speeds from the position
    Jacobians at the commanded target start + dq; if the faster of TCP / elbow exceeds 1.5 m/s, the whole step is
    scaled so it is exactly 1.5 m/s."""
    q1 = start + dq
    fk = forward_kinematics(q1)
    J = jacobian(q1, fk)
    tcp = float(np.linalg.norm(J[:3] @ dq)) / CONTROL_DT
    pe = fk.joint_pos_world[2]          # forearm_link origin = the elbow
    Je = np.zeros((3, 6))
    for i in range(2):                   # only base and shoulder move the elbow joint's origin
        Je[:, i] = np.cross(fk.joint_axes_world[i], pe - fk.joint_pos_world[i])
    elbow = float(np.linalg.norm(Je @ dq)) / CONTROL_DT
    worst = max(tcp, elbow) / SPEED_LIMIT
    return 1.0 if worst <= 1.0 else 1.0 / worst


class RuntimeView:
    # Per-joint step limit the action boundary applies (official: RULES "action boundary"). Evaluation through
    # rc.sim.TabletopCell clips to 0.05 rad instead (rc/common/types.MAX_JOINT_DELTA); tools/eval_teacher_submission.py
    # sets this to match whichever boundary it runs.
    step_limit = STEP_LIMIT

    def __init__(self) -> None:
        c = calib()
        self.pad_half = np.asarray(c["pad_half"], float)
        g = np.asarray(c["gap"], float)
        order = np.argsort(g, kind="stable")
        self._gap = g[order]
        self._cmd = np.asarray(c["cmd"], float)[order]
        self._reach = np.asarray(c["reach"], float)[order]
        self._corners = np.asarray(c["corners"], float)[order]
        # reading -> gap: monotone in the reading
        rd = np.asarray(c["reading"], float)
        o2 = np.argsort(rd, kind="stable")
        self._rd, self._rd_gap = rd[o2], g[o2]
        self.reset(None)

    # ------------------------------------------------------------ episode bookkeeping
    def reset(self, proprio: dict[str, Any] | None) -> None:
        self.q_cmd = HOME_Q.copy()
        self.proprio = {}
        self.grip_cmd = 1.0
        if proprio:
            self.update(proprio)
            jp = self.live_q()
            if float(np.max(np.abs(jp - HOME_Q))) > 0.25:   # not at HOME (synthetic tests, odd starts)
                self.q_cmd = jp.copy()

    def update(self, proprio: dict[str, Any]) -> None:
        self.proprio = proprio if isinstance(proprio, dict) else {}
        jp = self.live_q()
        if float(np.max(np.abs(jp - self.q_cmd))) > RESYNC_RAD:
            self.q_cmd = jp.copy()

    def commit(self, dq: np.ndarray, grip: float) -> tuple[np.ndarray, float]:
        """Clamp an action to the rules and advance the tracked command by what the engine will apply."""
        lim = np.asarray(self.step_limit, float) * 0.999
        dq = np.clip(np.nan_to_num(np.asarray(dq, float)), -lim, lim)
        q_new = np.clip(self.q_cmd + dq, JOINT_LO, JOINT_HI)
        dq = q_new - self.q_cmd
        dq = govern(self.q_cmd, dq, BACKSTOP_VMAX, BACKSTOP_BOX_MARGIN, BACKSTOP_JOINT_MARGIN_DEG, lim)
        k = speed_scale(self.q_cmd, dq)
        if k < 1.0:
            # Send the scaled step ourselves, so the engine applies exactly what we track.
            dq = dq * k * 0.999
        self.q_cmd = self.q_cmd + dq
        self.grip_cmd = float(np.clip(grip if math.isfinite(grip) else 1.0, 0.0, 1.0))
        return dq, self.grip_cmd

    # ------------------------------------------------------------ arm
    def target(self) -> np.ndarray:
        return self.q_cmd.copy()

    def live_q(self) -> np.ndarray:
        jp = np.asarray(self.proprio.get("joint_pos", self.q_cmd), float).reshape(-1)
        return jp if jp.size == 6 and np.all(np.isfinite(jp)) else self.q_cmd.copy()

    def live_qd(self) -> np.ndarray:
        jv = np.asarray(self.proprio.get("joint_vel", np.zeros(6)), float).reshape(-1)
        return jv if jv.size == 6 and np.all(np.isfinite(jv)) else np.zeros(6)

    def site_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Palm (gripperframe site) pose. FK of the measured joints first: the real runner's native ee_pos / ee_quat
        use a different palm frame (docs/api.md, 'Request'), while joint_pos means the same everywhere. In the sim the
        two agree to 1e-15 m. proprio ee_* only when joint_pos is missing or malformed."""
        jp = self.proprio.get("joint_pos")
        try:
            jq = np.asarray(jp, float).reshape(-1) if jp is not None else None
        except (TypeError, ValueError):
            jq = None
        if jq is not None and jq.size == 6 and np.all(np.isfinite(jq)):
            return fk_pose(jq)
        p, q = self.proprio.get("ee_pos"), self.proprio.get("ee_quat")
        try:
            p, q = np.asarray(p, float).reshape(3), np.asarray(q, float).reshape(4)
            if np.all(np.isfinite(p)) and np.all(np.isfinite(q)):
                return p, quat_to_mat(q)
        except (TypeError, ValueError):
            pass
        return fk_pose(self.live_q())

    # ------------------------------------------------------------ gripper
    def gripper_obs(self) -> float:
        try:
            g = float(self.proprio.get("gripper", self.grip_cmd))
            return g if math.isfinite(g) else self.grip_cmd
        except (TypeError, ValueError):
            return self.grip_cmd

    def gap_from_reading(self, reading: float) -> float:
        return float(np.interp(reading, self._rd, self._rd_gap))

    def pad_frame(self) -> tuple[float, float]:
        gap = self.gap_from_reading(self.gripper_obs())
        return gap, self.reach_for_gap(gap)

    def grip_for_gap(self, gap: float) -> float:
        return float(np.clip(np.interp(gap, self._gap, self._cmd), 0.0, 1.0))

    def reach_for_gap(self, gap: float) -> float:
        return float(np.interp(gap, self._gap, self._reach))

    def pad_corners(self, gap: float | None = None) -> np.ndarray:
        gap = self.pad_frame()[0] if gap is None else gap
        k = int(np.argmin(np.abs(self._gap - gap)))
        return self._corners[k]

    def holding(self, width: float | None = None, tol: float = 0.006) -> bool:
        """Closed (command < 0.3) yet the pads stopped open: something is between them."""
        gap = self.pad_frame()[0]
        if self.grip_cmd > 0.3 or gap < 0.003:
            return False
        return True if width is None else abs(gap - width) < tol + 0.25 * width

    def robot_touching(self) -> bool:
        """Proprio cannot see contact; holding something is the only reliable sign (command lag is not: the
        servo's 0.1 s lookahead lags the command by centimetres during fast moves)."""
        return self.holding()
