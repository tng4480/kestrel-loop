# Vendored from rc/oracle/fastener_safety.py by tools/build_teacher_submission.py --sync. Do not edit here.
"""Safety governor for the UR12e safety box of the real-arm engine (contestants/SAFETY.md; pure NumPy, judge-safe).

The engine checks every 5 ms physics substep, in practice and in judged runs, and ends the repetition as an
unsuccessful `protective_stop` on the first step with
  * any UR joint origin (shoulder .. wrist 3, flange tool0; not the gripper) outside the base-frame planes
    z >= -0.20, -0.60 <= y <= 0.45, -0.50 <= x <= 0.95,
  * J1 outside HOME +- 90 deg ([-258, -78] deg) or J3 outside [-160, -30] deg,
  * the flange (tool0 origin) faster than 0.6 m/s. Nothing is scaled for the policy.

`govern(q0, dq)` turns one 50 ms joint step from the commanded target q0 into a step that keeps all three inside
with a margin:
  1. J1 / J3 kept `joint_margin_deg` inside their ranges (a joint already in the margin may only move back in);
  2. a linear barrier on every joint origin: a step may not move an origin closer than `box_margin` to a plane
     (an origin already inside the margin may only move back in or along the plane), checked again with the exact
     FK at the new target (falls back to the largest safe fraction of the step);
  3. the predicted flange speed, max(|J_tool0(q0 + dq) dq|, |p_tool0(q0 + dq) - p_tool0(q0)|) / 50 ms, scaled down
     to `vmax`. The engine's servo (lookahead filter + velocity feed-forward) tracks a constant step to within 1 %
     and a step after a faster one to within ~3 % of the larger of the two (servo study on the engine), so 0.50 m/s
     keeps the real peak near 0.52 m/s, well under 0.6.

The FK chain is the engine's ur12e.xml (the same static transforms as submission/teacher/ghost/kin.py; its joint
origins match the engine's `SafetyBox.points` to 1e-12 m).
"""
from __future__ import annotations

import math

import numpy as np

CONTROL_DT = 0.05
STOP_SPEED = 0.6                    # m/s, flange (tool0 origin)
HOME_J1 = -2.932028                 # engine START_POSE / HOME_Q[0]
J1_RANGE = (HOME_J1 - math.radians(90.0), HOME_J1 + math.radians(90.0))
J3_RANGE = (math.radians(-160.0), math.radians(-30.0))
JOINT_RANGES = {"J1": (0, J1_RANGE), "J3": (2, J3_RANGE)}
# name -> (base-frame axis, bound m, +1 lower bound / -1 upper bound). No top plane.
PLANES = {"bottom": (2, -0.20, 1), "left": (1, 0.45, -1), "right": (1, -0.60, 1),
          "back": (0, -0.50, 1), "front": (0, 0.95, -1)}
BODIES = ("shoulder", "upper_arm", "forearm", "wrist_1", "wrist_2", "wrist_3", "tool0")


def _quat(w, x, y, z) -> np.ndarray:
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


_S = 0.707107
_R_BASE = _quat(0.0, 0.0, 0.0, 1.0)
_LINKS = ((np.array([0.0, 0.0, 0.1807]), np.eye(3)),
          (np.zeros(3), _quat(_S, _S, 0.0, 0.0)),
          (np.array([-0.6127, 0.0, 0.0]), np.eye(3)),
          (np.array([-0.57155, 0.0, 0.17415]), np.eye(3)),
          (np.array([0.0, -0.11985, 0.0]), _quat(_S, _S, 0.0, 0.0)),
          (np.array([0.0, 0.11655, 0.0]), _quat(_S, -_S, 0.0, 0.0)))


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def chain(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(points 7x3, axes 6x3): the safety-box joint origins (BODIES; tool0 = the wrist 3 origin) and the joint axes,
    in the robot base frame."""
    p, R = np.zeros(3), _R_BASE.copy()
    pts, axes = np.empty((7, 3)), np.empty((6, 3))
    for i, (off, Rs) in enumerate(_LINKS):
        p = p + R @ off
        R = R @ Rs @ _rz(float(q[i]))
        pts[i], axes[i] = p, R[:, 2]
    pts[6] = p
    return pts, axes


def point_jacobians(pts: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """7x3x6 position Jacobians of the joint origins (joint i turns about the origin of body i)."""
    J = np.zeros((7, 3, 6))
    for b in range(7):
        for j in range(min(b, 6)):
            J[b, :, j] = np.cross(axes[j], pts[b] - pts[j])
    return J


def flange_speed(q0: np.ndarray, dq: np.ndarray) -> float:
    """Predicted flange speed (m/s) of the step q0 -> q0 + dq (Jacobian at the target, and the chord)."""
    q1 = np.asarray(q0, float) + dq
    pts1, ax1 = chain(q1)
    J = point_jacobians(pts1, ax1)[6]
    chord = float(np.linalg.norm(pts1[6] - chain(q0)[0][6]))
    return max(float(np.linalg.norm(J @ dq)), chord) / CONTROL_DT


def violation(q: np.ndarray, box_margin: float = 0.0, joint_margin: float = 0.0) -> tuple[str, float] | None:
    """("joint:J1" | "joint:J3", deg) or ("plane:<name>", coordinate m) of the first limit q is inside the margin
    of (or past), else None. With zero margins this is the engine's check at a static pose."""
    for name, (i, (lo, hi)) in JOINT_RANGES.items():
        if not lo + joint_margin <= q[i] <= hi - joint_margin:
            return f"joint:{name}", math.degrees(float(q[i]))
    pts = chain(q)[0]
    for name, (axis, bound, sign) in PLANES.items():
        v = pts[:, axis]
        worst = float(v.min() if sign > 0 else v.max())
        if sign * (worst - bound) < box_margin:
            return f"plane:{name}", worst
    return None


def _joint_guard(q0: np.ndarray, dq: np.ndarray, margin: float) -> np.ndarray:
    dq = dq.copy()
    for i, (lo, hi) in (v for v in JOINT_RANGES.values()):
        lo_m, hi_m = min(lo + margin, q0[i]), max(hi - margin, q0[i])
        dq[i] = float(np.clip(q0[i] + dq[i], lo_m, hi_m) - q0[i])
    return dq


def plane_clearance(q: np.ndarray) -> float:
    """Smallest distance (m) of a joint origin to a safety-box plane at q (negative: outside)."""
    pts = chain(q)[0]
    return min(float((sign * (pts[:, axis] - bound)).min()) for axis, bound, sign in PLANES.values())


def _barrier(q0: np.ndarray, dq: np.ndarray, margin: float, passes: int = 3) -> np.ndarray:
    pts, axes = chain(q0)
    J = point_jacobians(pts, axes)
    rows = []
    for b in range(7):
        for axis, bound, sign in PLANES.values():
            h0 = sign * (pts[b, axis] - bound) - margin      # >= 0: outside the margin band
            if h0 < 0.08:                                    # only planes within reach of one step matter
                rows.append((sign * J[b, axis], max(h0, 0.0)))
    for _ in range(passes):
        ok = True
        for g, allowed in rows:
            gg = float(g @ g)
            d = float(g @ dq)
            if gg > 1e-12 and d < -allowed - 1e-9:
                dq = dq - ((d + allowed) / gg) * g
                ok = False
        if ok:
            break
    return dq


def contact_excess(q0: np.ndarray, q_live: np.ndarray, dq_prev: np.ndarray) -> float:
    """How far (rad) the live joints trail the command beyond the servo lag of the recent steps (`dq_prev`: per
    joint, the largest |step| sent over the last few steps): > ~0.05 means a contact is holding the arm back."""
    return float(np.max(np.abs(np.asarray(q0, float) - q_live) - 2.2 * np.abs(np.asarray(dq_prev, float))))


# Servo time constants (s) of the engine's arm joints, kv / kp (rc_engine/embodiment.py ARM_KP, ARM_KV): an error the
# servo has stored against a contact closes at about error / tau once the contact lets go.
SERVO_TAU = np.array([237.0 / 2000.0, 232.0 / 2000.0, 105.0 / 2000.0, 13.0 / 500.0, 11.0 / 500.0, 10.0 / 500.0])
# The engine's servo setpoint filter (rc_engine/tasks/tabletop.py _drive): each 5 ms substep the setpoint moves
# PHYSICS_DT / SERVOJ_LOOKAHEAD = 0.05 of the way to the step's target, 10 substeps per 50 ms step. The policy knows
# every target it sent, so it can carry the filter state exactly (`servo_filter_step`).
SERVO_DECAY = (1.0 - 0.005 / 0.1) ** 10
# Counters of the servo-model guard (#137), reset by the caller per repetition (eval diagnostics only).
HARDEN = {"acted": 0, "backoff": 0, "scaled": 0}


def servo_filter_step(q_filt: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The engine's servo setpoint after one 50 ms step toward the joint target `target`."""
    target = np.asarray(target, float)
    return target + (np.asarray(q_filt, float) - target) * SERVO_DECAY


def servo_speed(q_live: np.ndarray, q_filt: np.ndarray, dq: np.ndarray) -> float:
    """Flange speed (m/s) the servo drives during the next step: joint rates = the step's velocity feed-forward
    dq / 50 ms plus the setpoint error (q_filt - q_live) / tau, through the flange Jacobian at the live pose. Unlike
    `snap_speed` it needs no lag allowance: the setpoint filter already holds the normal lag, so a contact-held error
    shows up in full (#137: s1_053_yaw s6200, tr098 s1987001, tr121 s2702 stopped at 0.60-0.61 m/s with this at
    0.6-1.1 m/s while snap_speed read 0-0.26 under its 2.2-step allowance)."""
    q_live = np.asarray(q_live, float)
    pts, axes = chain(q_live)
    J = point_jacobians(pts, axes)[6]
    return float(np.linalg.norm(J @ (np.asarray(dq, float) / CONTROL_DT
                                      + (np.asarray(q_filt, float) - q_live) / SERVO_TAU)))


def snap_speed(q0: np.ndarray, q_live: np.ndarray, dq_prev: np.ndarray) -> float:
    """Flange speed (m/s) the servo error stored beyond the normal lag would add if the contact holding the arm back
    let go now: |J_tool0(q_live) (excess / tau)|, excess = how far each joint trails the command beyond the lag of
    the recent steps (`dq_prev`, per joint the largest |step| over the last few steps)."""
    q_live = np.asarray(q_live, float)
    e = np.asarray(q0, float) - q_live
    ex = np.sign(e) * np.maximum(0.0, np.abs(e) - 2.2 * np.abs(np.asarray(dq_prev, float)))
    if not np.any(ex):
        return 0.0
    pts, axes = chain(q_live)
    J = point_jacobians(pts, axes)[6]
    return float(np.linalg.norm(J @ (ex / SERVO_TAU)))


def govern(q0: np.ndarray, dq: np.ndarray, vmax: float = 0.50, box_margin: float = 0.01,
           joint_margin_deg: float = 2.0, step_max: np.ndarray | float | None = None,
           near_band: float = 0.03, vmax_near: float = 0.12, q_live: np.ndarray | None = None,
           dq_prev: np.ndarray | None = None, snap_tol: float = 0.08, snap_v: float = 0.30,
           stop_v: float = 0.55, q_filt: np.ndarray | None = None, servo_vmax: float = 0.65,
           servo_floor: float = 0.0) -> np.ndarray:
    """The safe version of the joint step dq from the commanded target q0 (see the module docstring).
    `step_max`: per-joint step bound to respect after the barrier projection (common scale).
    Within `near_band` of the margin the flange speed cap falls linearly to `vmax_near`: the live arm trails the
    command by ~0.1 s (servo lookahead), and while the command slides along a plane the trailing pose cuts the
    corner outside it.
    `q_live` (measured joints): when the live arm itself is within half the margin of a plane or a J1 / J3 limit
    (a command pressed into a contact deflects the arm away from it: cov_bolt_standing_tray s721, wrist 1 live
    1.3 cm past a command held at 0.939 m, J2 / J4 0.08 / 0.12 rad off), the command steps back toward the live
    pose instead, which takes the push out of the contact.
    `dq_prev` (per joint, the largest |step| sent over the last few steps) with `q_live`: the servo trails a moving
    command by about two steps (0.1 s lookahead); a joint further than `snap_tol` beyond that is held back by a contact, and when the contact lets go
    the stored error snaps the flange well past 0.6 m/s (cov_bolt_m16_tray s720: J5 0.25 rad behind a still
    command, 1.2 m/s on release). The command then steps halfway back toward the live pose. The same happens when
    the stored error's `snap_speed` is over `snap_v` (big joints: a gripped tilted M24 pressed into a contact,
    v4_01_tray_bolt_m24x70 s800 wide profile, J2-J4 0.05-0.08 rad behind, 0.63-0.70 m/s on release under a
    0.15 m/s command), and the speed cap is lowered to `stop_v` - the snap speed left after the step, so command
    and snap together stay under the engine's 0.6 m/s.
    `q_filt` (the engine's servo setpoint, `servo_filter_step` over every target sent) with `q_live`: the servo-model
    guard (#137). If the setpoint error alone would drive the flange over `servo_vmax` (`servo_speed` with no step),
    the command steps halfway back toward the live pose; otherwise the step is scaled so that `servo_speed` stays
    under `servo_vmax`, though never under `servo_floor` m/s of commanded flange speed (a slow press into a contact
    keeps moving). None = off (the behaviour before #137)."""
    q0 = np.asarray(q0, float)
    dq = np.nan_to_num(np.asarray(dq, float))
    jm = math.radians(joint_margin_deg)
    servo_check = False
    if q_live is not None:
        q_live = np.asarray(q_live, float)
        if violation(q_live, 0.5 * box_margin, 0.5 * jm) is not None:
            dq = q_live - q0
        elif dq_prev is not None and ((snap_tol > 0 and contact_excess(q0, q_live, dq_prev) > snap_tol)
                                      or (snap_v > 0 and snap_speed(q0, q_live, dq_prev) > snap_v)):
            dq = 0.5 * (q_live - q0)
        elif q_filt is not None and servo_vmax > 0 and servo_speed(q_live, q_filt, np.zeros(6)) > servo_vmax:
            dq = 0.5 * (q_live - q0)
            HARDEN["acted"] += 1
            HARDEN["backoff"] += 1
        else:
            servo_check = q_filt is not None and servo_vmax > 0
    dq = _joint_guard(q0, _barrier(q0, _joint_guard(q0, dq, jm), box_margin), jm)
    if step_max is not None:
        k = float(np.max(np.abs(dq) / np.asarray(step_max, float)))
        if k > 1.0:
            dq = dq / k
    # exact check at the new target: a linearisation miss falls back to the largest safe fraction of the step
    if violation(q0 + dq, 0.5 * box_margin, 0.5 * jm) is not None and violation(q0, 0.5 * box_margin, 0.5 * jm) is None:
        lo, hi = 0.0, 1.0
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if violation(q0 + mid * dq, 0.5 * box_margin, 0.5 * jm) is None else (lo, mid)
        dq = lo * dq
    if vmax > 0:
        if q_live is not None and dq_prev is not None and snap_v > 0:
            vmax = min(vmax, max(0.05, stop_v - snap_speed(q0 + dq, q_live, dq_prev)))
        if near_band > 0:
            h = min(plane_clearance(q0), plane_clearance(q0 + dq)) - box_margin
            if h < near_band:
                vmax = min(vmax, vmax_near + (vmax - vmax_near) * max(h, 0.0) / near_band)
        v = flange_speed(q0, dq)
        if v > vmax:
            dq = dq * (vmax / v)
    if servo_check:
        # largest a in [0, 1] with |a A + B| <= servo_vmax (A: feed-forward of the step, B: setpoint error term);
        # |B| <= servo_vmax here (else the back-off above), so a >= 0 exists
        pts, axes = chain(q_live)
        J = point_jacobians(pts, axes)[6]
        A = J @ (dq / CONTROL_DT)
        B = J @ ((np.asarray(q_filt, float) - q_live) / SERVO_TAU)
        if float(np.linalg.norm(A + B)) > servo_vmax:
            aa, ab, bb = float(A @ A), float(A @ B), float(B @ B)
            disc = ab * ab - aa * (bb - servo_vmax * servo_vmax)
            a = max(0.0, min(1.0, (-ab + math.sqrt(max(disc, 0.0))) / aa)) if aa > 1e-12 else 1.0
            if servo_floor > 0:
                vs = flange_speed(q0, dq)
                if vs > 1e-9:
                    a = max(a, min(1.0, servo_floor / vs))
            dq = dq * a
            HARDEN["acted"] += 1
            HARDEN["scaled"] += 1
    return dq


def path_safe(q0: np.ndarray, q1: np.ndarray, n: int = 10, box_margin: float = 0.01,
              joint_margin_deg: float = 2.0) -> bool:
    """The straight joint line q0 -> q1 (end point included) stays inside the box and the J1 / J3 ranges."""
    jm = math.radians(joint_margin_deg)
    return all(violation(q0 + t * (q1 - q0), box_margin, jm) is None for t in np.linspace(0.0, 1.0, n + 1)[1:])
