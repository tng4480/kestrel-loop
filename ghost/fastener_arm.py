# Vendored from rc/oracle/fastener_arm.py by tools/build_teacher_submission.py --sync. Do not edit here.
"""Resolved-rate Cartesian control and DLS IK for the fastener teacher (pure NumPy, judge-safe).

`ArmBase` holds the control law; a subclass supplies `fk(q) -> (p, R)` of the gripperframe site and
`jac() -> 6x6` at the last fk. In the simulator `fastener_engine.MujocoArm` does that on a scratch MjData of the
engine model; at judge time a NumPy FK chain does (e.g. submission/fastener/vlm_local/classical/kinematics.py).

The controller works on the *commanded* joint target (docs/api.md "How actions move the arm"), one 20 Hz step at
a time: clamp the Cartesian error to a speed, take two damped least-squares steps, clamp the joint deltas to the
rules' per-step limits with one common scale.
"""
from __future__ import annotations

import numpy as np

from .fastener_geom import CONTROL_DT, JOINT_HI, JOINT_LO, STEP_SAFE, exp_rot, rot_err


class ArmBase:
    lo = JOINT_LO
    hi = JOINT_HI

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def jac(self) -> np.ndarray:
        """6x6 [Jp; Jr] at the configuration of the last fk() call."""
        raise NotImplementedError

    def _dls(self, q, p_w, R_w, lam=0.02):
        p, R = self.fk(q)
        e = np.concatenate([p_w - p, rot_err(R_w, R)])
        J = self.jac()
        JJt = J @ J.T + (lam ** 2) * np.eye(6)
        return J.T @ np.linalg.solve(JJt, e), e

    def step_toward(self, q: np.ndarray, p_des: np.ndarray, R_des: np.ndarray, vmax: float, wmax: float,
                    iters: int = 2) -> tuple[np.ndarray, float, float]:
        """One control step from commanded q toward (p_des, R_des). Returns (dq, pos_err, rot_err) where the
        errors are of q (before the step)."""
        p0, R0 = self.fk(q)
        ep = p_des - p0
        er = rot_err(R_des, R0)
        dp, dr = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
        lp, lr = vmax * CONTROL_DT, wmax * CONTROL_DT
        # one common time scale so position and rotation arrive together
        s = min(1.0, lp / max(dp, 1e-9), lr / max(dr, 1e-9))
        p_w = p0 + s * ep
        R_w = exp_rot(s * er) @ R0
        q1 = q.copy()
        for _ in range(iters):
            dq, _ = self._dls(q1, p_w, R_w)
            q1 = q1 + dq
        dq = q1 - q
        k = float(np.max(np.abs(dq) / (getattr(self, "step_safe", 0.0) or STEP_SAFE)))
        if k > 1.0:
            dq = dq / k
        q_new = np.clip(q + dq, self.lo + 1e-3, self.hi - 1e-3)
        return q_new - q, dp, dr

    def solve(self, q0: np.ndarray, p: np.ndarray, R: np.ndarray, iters: int = 200,
              tol: float = 1e-4) -> tuple[np.ndarray, bool]:
        q = q0.copy()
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
