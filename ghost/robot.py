"""Judge-time `RobotIO` for the teacher (see `fastener_teacher.RobotIO`): proprio + tracked command + NumPy arm.

Everything comes from the /act request (through `RuntimeView`) and the engine-measured tables in `calib.json`.
`collisions` is the approximate sphere-set check of `arm.NumpyArm` against the table and the fixture at the pose
the latest `FastenerState` reports.
"""
from __future__ import annotations

import numpy as np

from .arm import NumpyArm
from .fastener_arm import ArmBase
from .kin import forward_kinematics, jacobian


class JudgeArm(ArmBase):
    """The teacher's control law (`ArmBase`) on the exact NumPy FK chain."""

    def __init__(self) -> None:
        self._q = None
        self._fk = None

    def fk(self, q):
        self._q = np.asarray(q, float).copy()
        self._fk = forward_kinematics(self._q)
        return self._fk.ee_pos.copy(), self._fk.ee_rot.copy()

    def jac(self):
        return jacobian(self._q, self._fk)


class JudgeRobot:
    def __init__(self, view, state_ref) -> None:
        self.view = view
        self._state = state_ref          # callable -> latest FastenerState (for the fixture pose)
        self.arm = JudgeArm()
        self._coll = NumpyArm()
        self.pad_half = view.pad_half

    def q_cmd(self) -> np.ndarray:
        return self.view.target()

    def joint_pos(self) -> np.ndarray:
        return self.view.live_q()

    def joint_vel(self) -> np.ndarray:
        return self.view.live_qd()

    def site_live(self):
        return self.view.site_pose()

    def gripper_obs(self) -> float:
        return self.view.gripper_obs()

    def gap(self) -> float:
        return self.view.pad_frame()[0]

    def grip_for_gap(self, gap: float) -> float:
        return self.view.grip_for_gap(gap)

    def reach_for_gap(self, gap: float) -> float:
        return self.view.reach_for_gap(gap)

    def pad_mid_y(self, gap: float) -> float:
        """Midpoint of the two pads along the site y (closing axis) at this gap: a squeezed part centres there,
        +0.6 mm off the site axis on the 2F-140 (calib.json pad corners)."""
        return float(np.mean(self.view.pad_corners(gap)[:, 1]))

    def pad_mid_x(self, gap: float) -> float:
        """Midpoint of the pads along the site x (the pad width): after the teacher's centring squeezes a flat part
        centres there too."""
        return float(np.mean(self.view.pad_corners(gap)[:, 0]))

    def collisions(self, q, held: str | None = None) -> list:
        s = self._state()
        fx = (s.fixture.x, s.fixture.y, s.fixture.yaw) if s is not None and getattr(s, "fixture", None) else None
        return self._coll.collisions(q, fx, gap=max(self.gap(), 0.0))
