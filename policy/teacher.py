"""GHOST teacher-line policy: perception -> FastenerState -> scripted teacher skills -> joint deltas.

Judge-time code: imports only this folder (`ghost/`), NumPy and what the judged image ships. No simulator, no
network; everything else loads from RC_WEIGHTS_DIR (/weights). act() is a pure function of the request: answers are
memoised by (episode_id, step), and a new episode (new id or step 0) resets the controller.

The controller is `ghost.controller.make_controller(view, state)` once the teacher skills are vendored into
`ghost/` (`tools/build_teacher_submission.py`); until then, and whenever the controller raises, the policy holds
still with the gripper open (a valid, safe action).
"""
from __future__ import annotations

import math
import os
import sys
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# The judged image ships rc_sdk; outside it use ./rc_sdk (appended, so an installed copy wins). `HERE` on sys.path
# makes ./rc_sdk look like a namespace package; a regular package later on the path still takes precedence.
if str(HERE / "rc_sdk") not in sys.path:
    sys.path.append(str(HERE / "rc_sdk"))
from rc_sdk.policy import Policy  # noqa: E402

MAX_JOINT_DELTA = (0.05,) * 6     # schema v3 action boundary: 0.05 rad per step on every joint
DEBUG = os.environ.get("RC_TEACHER_DEBUG") == "1"
# Per-episode compute guards. The judge allows 90 s of /act time per episode (transport included, ~23 ms a call:
# up to ~28 s over 1200 calls). Past EP_LEAN_S of our own compute, perception is skipped (the teacher runs on the
# last state); past EP_HOLD_S the policy only holds still, so the episode can never run out of /act budget.
EP_LEAN_S = float(os.environ.get("RC_TEACHER_LEAN_S", "35"))
EP_HOLD_S = float(os.environ.get("RC_TEACHER_HOLD_S", "50"))
GOAL_VIEWS = os.environ.get("RC_GOAL_VIEWS", "1") == "1"     # ghost/goal_views.py cross-check (on since sub6; RC_GOAL_VIEWS=0 turns it off)


def weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


class TeacherPolicy(Policy):
    def __init__(self) -> None:
        self._ep: Any = None
        self._last: tuple | None = None
        self.view = None
        self.state = None
        self.ctrl = None
        self.errors = 0
        self.act_times: deque = deque(maxlen=4096)    # bounded: the server lives across many episodes
        self.ep_compute = 0.0           # this episode's act() seconds (the judge's /act budget is 90 s per episode)
        self.lean = False               # over EP_LEAN_S: skip perception, keep the last state
        self._goals, self._ordered, self.plan_notes = None, False, []

    def load(self) -> None:
        pdir = str(HERE / "ghost" / "perception")       # vendored vlm_local (perception) imports as top level
        if pdir not in sys.path:
            sys.path.insert(0, pdir)
        from ghost import perception
        from ghost.arm import NumpyArm
        from ghost.runtime_view import RuntimeView
        perception.load(str(weights_dir()))
        self._perception = perception
        self.view = RuntimeView()
        NumpyArm().solve(self.view.target(), np.array([0.6, 0.0, 0.3]),
                         np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]]), iters=5)  # warm the NumPy paths
        try:
            from ghost.controller import make_controller  # vendored teacher skills
            self._make_controller = make_controller
        except ImportError:
            self._make_controller = None
        print(f"[teacher] loaded (controller={'teacher' if self._make_controller else 'hold'}, "
              f"perception={'stub' if getattr(perception, 'STUB', False) else 'real'})", flush=True)

    def _plan(self, obs: dict[str, Any]) -> None:
        """Perception gave parts but no goals: ground the instruction on them (vendored planner). Re-planned until
        it yields goals; then the goals ride along in every later state (the source keeps them)."""
        from ghost.goals import plan_goals
        goals, ordered, notes = plan_goals(str(obs.get("instruction") or ""), self.state)
        self.plan_notes = notes
        if goals:                       # keep the first non-empty plan for the whole episode
            self._goals, self._ordered = goals, ordered

    def _goal_views(self, obs: dict[str, Any]) -> None:
        """RC_GOAL_VIEWS=1: cross-check the step-0 goals (part identity, size, decoys) against the goal views
        (ghost/goal_views.py). Rewrites the estimator's state, so later looks keep the result."""
        est = getattr(self._perception, "_EST", None)
        if est is None or getattr(est, "state", None) is None:
            return
        try:
            from ghost import goal_views
            gv = goal_views.apply(obs, est)
        except Exception:  # noqa: BLE001  the planner's goals stand
            self.errors += 1
            if DEBUG:
                traceback.print_exc()
            return
        if gv is not None:
            self.state = est._out(est.state)
            self.plan_notes = [f"goal_views: {n}" for n in gv.get("notes", [])]

    # ------------------------------------------------------------ act
    @staticmethod
    def _wire(dq: np.ndarray, grip: float) -> dict[str, Any]:
        vals = []
        for i in range(6):
            v = float(dq[i]) if i < len(dq) and math.isfinite(float(dq[i])) else 0.0
            vals.append(max(-MAX_JOINT_DELTA[i] * 0.999, min(MAX_JOINT_DELTA[i] * 0.999, v)))
        g = float(grip) if math.isfinite(float(grip)) else 1.0
        return {"type": "joint_delta", "values": vals, "gripper": max(0.0, min(1.0, g))}

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Never raises, whatever happens inside: an exception escaping the server's handler thread (even a
        BaseException such as SystemExit) closes the connection without a response, which the judge counts as
        `policy_timeout`. Any failure answers with a hold (zero delta, last gripper command)."""
        t0 = time.perf_counter()
        try:
            return self._act(obs)
        except BaseException:  # noqa: BLE001
            self.errors += 1
            if DEBUG:
                traceback.print_exc()
            g = 1.0
            try:
                g = float(self.view.grip_cmd) if self.view is not None and self.ctrl is not None else 1.0
            except BaseException:  # noqa: BLE001
                pass
            return self._wire(np.zeros(6), g)
        finally:
            dt = time.perf_counter() - t0
            self.act_times.append(dt)
            self.ep_compute += dt

    def _act(self, obs: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(obs, dict):
            return self._wire(np.zeros(6), 1.0)
        ep, step = obs.get("episode_id"), obs.get("step", 0)
        key = (ep, step)
        if self._last is not None and self._last[0] == key:
            return self._last[1]
        if self.view is None:
            self.load()
        proprio = obs.get("proprio") if isinstance(obs.get("proprio"), dict) else {}
        if ep != self._ep or step == 0:
            self._ep = ep
            self.view.reset(proprio)
            self.state = None
            self.ctrl = None
            self._goals, self._ordered, self.plan_notes = None, False, []
            self.ep_compute, self.lean = 0.0, False
        else:
            self.view.update(proprio)
        dq, grip = np.zeros(6), self.view.grip_cmd if self.ctrl is not None else 1.0
        if self.ctrl is not None and self.ep_compute > EP_HOLD_S:     # out of compute: hold, keep the grip
            dq, grip = self.view.commit(dq, grip)
            action = self._wire(dq, grip)
            self._last = (key, action)
            return action
        if not self.lean and self.ep_compute > EP_LEAN_S:
            self.lean = True
            print(f"[teacher] episode compute {self.ep_compute:.1f} s: perception off for the rest", flush=True)
        try:
            if not (self.lean and self.state is not None):
                self.state = self._perception.estimate(obs, self.state)
            if GOAL_VIEWS and step == 0 and self.state is not None:
                self._goal_views(obs)
            if self.state is not None and not getattr(self.state, "goals", None):
                if self._goals is None:
                    self._plan(obs)
                self.state.goals, self.state.ordered = list(self._goals or []), self._ordered
            if self.ctrl is not None and self.state is not None and getattr(self.state, "goals", None) and \
                    not getattr(self.ctrl.teacher, "_goals_at_start", True):
                # the controller started on an empty plan (the teacher fixes its goal list on the first step and
                # would park forever): goals exist now, so start it again
                self.ctrl = None
            if self.ctrl is None and self._make_controller is not None and self.state is not None:
                self.ctrl = self._make_controller(self.view, self.state,
                                                  hint_fn=getattr(self._perception, "hint", None))
            if self.ctrl is not None:
                dq, grip = self.ctrl.step(self.state, self.view)
        except Exception:  # noqa: BLE001  a skill bug holds this step; the next step tries again
            self.errors += 1
            if DEBUG:
                traceback.print_exc()
            dq = np.zeros(6)
        dq, grip = self.view.commit(dq, grip)
        action = self._wire(dq, grip)
        self._last = (key, action)
        return action
