"""Glue between the policy wrapper and the vendored teacher: `make_controller(view, state)` -> object with
`step(state, view) -> (dq, grip)`, one call per /act.

The teacher is a generator that reads `source.observe(step)` and `robot.q_cmd()` after every yielded action; here
the source returns the latest perception state handed to `step`, and the robot reads the wrapper's `RuntimeView`
(whose tracked command the wrapper advances with exactly the delta it sends). A finished generator holds still.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .fastener_teacher import Teacher, TeacherConfig
from .robot import JudgeRobot


import os

# A/B with real perception, bolt_and_nut seeds 100-111: perception 2aa1db4 on 3/12 vs off 4/12; perception 3ee (latest,
# second hover look) on 4/12 (small bolt seated 8/12, nut 7/12) vs off 1/12 (5/12, 5/12). On by default; RC_TEACHER_TRACKER=0 off.
# Teacher 8fbfb07+ tracks the held part itself (pose() = palm x grasp frame for camera sources) and checks placement
# from fresh looks: on seeds 100-111 tracker on/off give identical results (4/12, 34.42 pts). Off: one owner.
TRACKER = os.environ.get("RC_TEACHER_TRACKER", "0") == "1"
# DescentFreeze A/B, bolt_and_nut seeds 100-111: 4/12 both (seed 106 fixed, 111 lost); kept for the mechanism above.
FREEZE = os.environ.get("RC_TEACHER_FREEZE", "1") != "0"


class _LatestState:
    """StateSource for the teacher: the latest perception state; hints go on to perception (wrist re-looks)."""

    def __init__(self, state, hint_fn=None) -> None:
        self.state = state
        self.hints: list = []
        self.hint_fn = hint_fn

    def observe(self, step: int):
        return self.state

    def hint(self, event: str, part: str, step: int) -> None:
        self.hints.append((step, event, part))
        if self.hint_fn is not None:
            try:
                self.hint_fn(event, part, step)
            except Exception:  # noqa: BLE001  a perception hiccup must not stop the skills
                pass


class HeldPartTracker:
    """Keeps a moved part's pose current when perception cannot see it (in the hand, or just let go).

    When the teacher enters `lift:<part>` (grasp verified, palm still at the grasp pose) the part's pose in the palm
    frame is frozen from the current estimate. While held, the part's pose = measured palm pose x that transform.
    After release the last pose is kept. The override ends when perception reports that part with a newer stamp
    than the override (a re-look found it)."""

    def __init__(self) -> None:
        self.name: str | None = None
        self.T: tuple[np.ndarray, np.ndarray] | None = None
        self.frozen: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
        self.holding = False
        self.T_stamp = 0

    def update(self, teacher, state, view, step: int):
        if state is None or not getattr(state, "parts", None):
            return state
        phase = getattr(teacher, "phase", "") or ""
        if phase.startswith("lift:") and self.name is None:
            name = phase.split(":", 1)[1]
            if name in state.parts:
                ps, Rs = view.site_pose()
                p = state.parts[name]
                self.name, self.T, self.holding = name, (Rs.T @ (p.pos - ps), Rs.T @ p.R), True
                self.T_stamp = step
        parts = None
        if self.name is not None:
            ps, Rs = view.site_pose()
            # No re-anchoring on perception while held: in-hand wrist re-looks measured 3-5 cm off (seed 101,
            # M16 and M30 nut), while the frozen grasp-time transform stayed within ~4 mm.
            pos, R = ps + Rs @ self.T[0], Rs @ self.T[1]
            released = phase.startswith("release:") and not view.holding()
            self.frozen[self.name] = (pos, R, step)
            if released or (teacher.held is None and not phase.startswith(("lift:", "carry:", "lower:", "insert:", "release:"))
                            and not view.holding()):
                self.name, self.T, self.holding = None, None, False
        for name, (pos, R, st) in list(self.frozen.items()):
            p = state.parts.get(name)
            if p is None:
                continue
            if name != self.name and int(getattr(p, "stamp", 0) or 0) > st:
                del self.frozen[name]          # perception re-looked: trust it again
                continue
            if parts is None:
                parts = dict(state.parts)
            parts[name] = replace(p, pos=pos.copy(), R=R.copy(), stamp=st)
        return replace(state, parts=parts) if parts is not None else state


class DescentFreeze:
    """Commit to the target's pose from the start of the final descent until the grasp is done (`descend:<p>` and
    `close:<p>`). Perception may re-look during the descent, but with the fingers in view those looks are wrong:
    seed 101, flat M30 nut, the estimate went from 3 mm (start of descent) to 26 mm and z -18 mm (at close) while
    the nut had not moved, and the in-hand frame built from it put the nut ~2 cm off the pocket."""

    PHASES = ("descend", "close", "lift")

    def __init__(self) -> None:
        self.name: str | None = None
        self.pose = None

    def update(self, teacher, state):
        if state is None or not getattr(state, "parts", None):
            return state
        phase = getattr(teacher, "phase", "") or ""
        kind, _, name = phase.partition(":")
        if kind in self.PHASES and name in state.parts:
            if self.name != name:
                p = state.parts[name]
                self.name, self.pose = name, (p.pos.copy(), p.R.copy())
            parts = dict(state.parts)
            parts[name] = replace(parts[name], pos=self.pose[0].copy(), R=self.pose[1].copy())
            return replace(state, parts=parts)
        self.name, self.pose = None, None
        return state


class TeacherController:
    def __init__(self, view, state, cfg: TeacherConfig | None = None, seed: int = 0, hint_fn=None) -> None:
        self.src = _LatestState(state, hint_fn)
        self.robot = JudgeRobot(view, lambda: self.src.state)
        self.teacher = Teacher(self.src, self.robot, cfg, rng=np.random.default_rng(seed + 7919))
        self.gen = self.teacher.actions()
        self.done = False
        self._grip = 1.0
        self.tracker = HeldPartTracker()
        self.freeze = DescentFreeze()
        self.view = view
        self.n = 0

    def step(self, state, view):
        if state is not None:
            st = self.tracker.update(self.teacher, state, view, self.n) if TRACKER else state
            self.src.state = self.freeze.update(self.teacher, st) if FREEZE else st
        self.n += 1
        if self.done:
            return np.zeros(6), self._grip
        try:
            dq, g = next(self.gen)
        except StopIteration:
            self.done = True
            return np.zeros(6), self._grip
        self._grip = float(g)
        return np.asarray(dq, float), float(g)

    @property
    def hints(self):
        return self.src.hints


def make_controller(view, state, cfg: TeacherConfig | None = None, hint_fn=None) -> TeacherController:
    return TeacherController(view, state, cfg, hint_fn=hint_fn)
