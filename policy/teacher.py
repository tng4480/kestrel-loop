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
# RC_TEACHER_RESTART=1: an exception inside the teacher ends its generator, and from then on the controller would only
# hold still (a silent miss at the step limit). With the flag the controller is built again from the current state
# (at most RESTART_MAX times an episode), so a skill bug costs steps, not the repetition.
RESTART = os.environ.get("RC_TEACHER_RESTART", "1") == "1"
RESTART_MAX = 12
# RC_GHOST_TRACE=1: compact stdout lines for the PUBLIC task ids only (a scene line, one roll-up line per
# TRACE_EVERY steps, every exception, an end line). Budget: <= ~16 lines and ~4 KiB per repetition.
TRACE = os.environ.get("RC_GHOST_TRACE", "0") == "1"
TRACE_TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture",
               *[t.strip() for t in os.environ.get("RC_GHOST_TRACE_TASKS", "").split(",") if t.strip()])
# RC_GHOST_TRACE_PHASES=1 (diagnostics): the END line also lists every phase with its step span, and the events
TRACE_PHASES = os.environ.get("RC_GHOST_TRACE_PHASES", "0") == "1"
TRACE_EVERY = 100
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
        self.restarts = 0               # this episode's controller restarts after a teacher exception
        self._tr: dict[str, Any] = {}   # RC_GHOST_TRACE state for this episode

    def _start_real(self, proprio: dict[str, Any]) -> bool:
        """Real arm (True) or simulator, from this episode's first joint reading; only used by the task-routes
        table's `real` entry. Anything unreadable counts as the simulator."""
        try:
            from ghost.kin import HOME_Q
            from policy import task_routes
            if not (task_routes.load(weights_dir()) or {}).get("real"):
                return False
            real = bool(task_routes.start_looks_real((proprio or {}).get("joint_pos"), HOME_Q))
            self._say(f"task routes: start reading says {'REAL arm' if real else 'simulator'}")
            return real
        except Exception:  # noqa: BLE001
            return False

    def _task_env(self, obs: dict[str, Any]) -> None:
        """Task-routes `env` section: this task's RC_* variables for the episode (the last episode's are put back)."""
        try:
            from policy import task_routes
            task_routes.load(weights_dir())
            task_routes.apply_env(obs.get("task_id"))
        except Exception:  # noqa: BLE001
            pass

    def _task_cfg(self, obs: dict[str, Any]):
        """TeacherConfig for this task from the task-routes table; None (the default config) without a table."""
        try:
            from ghost.fastener_teacher import TeacherConfig
            from policy import task_routes
            task_routes.load(weights_dir())
            return task_routes.cfg_for(obs.get("task_id"), TeacherConfig, real=bool(getattr(self, "_real", False)))
        except Exception:  # noqa: BLE001  a bad table never costs an episode
            return None

    # ------------------------------------------------------------ trace (public task ids only)
    def _say(self, text: str) -> None:
        try:
            print(("[ghost] " + text)[:900], flush=True)
        except BaseException:  # noqa: BLE001  a closed stdout must never cost a step
            pass

    def _trace_on(self, obs: dict[str, Any]) -> bool:
        extra = {t for t in os.environ.get("RC_GHOST_TRACE_TASKS", "").split(",") if t}
        tid = str(obs.get("task_id") or "")
        return TRACE and (tid in TRACE_TASKS or tid in extra)

    def _trace_exc(self, where: str, step: Any) -> None:
        tr = self._tr
        if not tr.get("on") or tr.get("exc", 0) >= 6:
            return
        tr["exc"] = tr.get("exc", 0) + 1
        et, ev, tb = sys.exc_info()
        frames = traceback.extract_tb(tb)[-3:] if tb is not None else []
        at = "<".join(f"{Path(f.filename).name}:{f.lineno}:{f.name}" for f in reversed(frames))
        phase = getattr(getattr(self.ctrl, "teacher", None), "phase", "-")
        self._say(f"ep={tr.get('ep')} step={step} EXC {where} {getattr(et, '__name__', et)}: {str(ev)[:160]} "
                  f"at {at} phase={phase} restarts={self.restarts}")

    def _trace_scene(self, obs: dict[str, Any], step: Any) -> None:
        st, tr = self.state, self._tr
        mm = lambda v: int(round(float(v) * 1000))      # noqa: E731
        parts = ";".join(f"{n}:{p.kit_id}:{p.cls()}:{mm(p.pos[0])},{mm(p.pos[1])}"
                         for n, p in list(st.parts.items())[:14])
        goals = ",".join(f"{g.part}>{g.seat or g.on}" for g in (st.goals or []))
        fx = st.fixture
        fix = f"{mm(fx.x)},{mm(fx.y)},{math.degrees(fx.yaw):.1f}deg" if fx is not None else "-"
        est = getattr(self._perception, "_EST", None)
        info = getattr(est, "fixture_info", None) or {}
        cams = []
        for n, (cp, cm) in sorted((getattr(est, "cams0", None) or {}).items()):
            try:                                    # camera position (mm) and the heading of its view axis
                cm = np.asarray(cm, float)
                cams.append(f"{n}:{mm(cp[0])},{mm(cp[1])},{mm(cp[2])},{math.degrees(math.atan2(cm[1, 2], cm[0, 2])):.1f}deg")
            except Exception:  # noqa: BLE001
                cams.append(f"{n}:?")
        cams = ";".join(cams)
        self._say(f"ep={tr.get('ep')} task={obs.get('task_id')} step={step} SCENE instr=\"{str(obs.get('instruction') or '')[:200]}\" "
                  f"ordered={int(bool(st.ordered))} goals={goals} fix={fix} conf={str(info.get('fixture_confidence', '-'))[:5]} "
                  f"cams={cams} parts={parts} notes={'|'.join(self.plan_notes)[:160]}")

    def _trace_step(self, obs: dict[str, Any], step: Any, force: bool = False) -> None:
        """One roll-up line per TRACE_EVERY steps: the phase changes and the teacher's events since the last line."""
        tr = self._tr
        if not tr.get("on"):
            return
        if not tr.get("scene") and self.state is not None and (getattr(self.state, "goals", None) or
                                                               (isinstance(step, int) and step >= 5)):
            tr["scene"] = True
            self._trace_scene(obs, step)
        t = getattr(self.ctrl, "teacher", None)
        if t is None or not isinstance(step, int):
            return
        tr["t"] = t
        tr["last"] = (step, getattr(t, "phase", "-"), len(getattr(t, "placed", {}) or {}),
                      bool(getattr(self.ctrl, "done", False)))
        ended = tr["last"][3] and not tr.get("done_said")
        if not (force or ended or step - tr.get("at", 0) >= TRACE_EVERY) or tr.get("lines", 0) >= 14:
            return
        ph, ev = t.trace.phases, t.trace.events
        if tr.get("tid") != id(t):                       # a new controller: its lists start again
            tr["tid"], tr["np"], tr["ne"] = id(t), 0, 0
        new_p, new_e = ph[tr["np"]:], ev[tr["ne"]:]
        if not (new_p or new_e or force or ended) and step - tr.get("said", 0) < 3 * TRACE_EVERY:
            tr["at"] = step                              # nothing new: no line (one every 3 windows at most)
            return
        if ended:
            tr["done_said"] = True
        tr["at"], tr["said"], tr["lines"] = step, step, tr.get("lines", 0) + 1
        tr["np"], tr["ne"] = len(ph), len(ev)
        ps = ",".join(f"{s}:{n}" for s, n in new_p[-14:])
        bad = [e for e in new_e if "error" in str(e)]    # a skill error caught inside the teacher: always shown
        es = "|".join(str(e)[:90] for e in (bad[-2:] + [e for e in new_e if e not in bad][-2:]))
        self._say(f"ep={tr.get('ep')} step={step} phase={t.phase} held={getattr(t, 'held', None)} "
                  f"placed={','.join(getattr(t, 'placed', {}) or {})} done={int(tr['last'][3])} err={self.errors - tr.get('err0', 0)} "
                  f"act_s={self.ep_compute:.1f} ph(+{len(new_p)})={ps} ev(+{len(new_e)})={es}")

    def _trace_end(self) -> None:
        tr = self._tr
        if tr.get("on") and tr.get("last"):
            step, phase, placed, done = tr["last"]
            self._say(f"ep={tr.get('ep')} END last_step={step} phase={phase} placed={placed} done={int(done)} "
                      f"err={self.errors - tr.get('err0', 0)} restarts={self.restarts} act_s={self.ep_compute:.1f}")
            t = tr.get("t")
            if TRACE_PHASES and t is not None:
                ph = list(t.trace.phases) + [(step, "END")]
                spans = ",".join(f"{a}:{n}+{b - a}" for (a, n), (b, _n) in zip(ph, ph[1:]))
                self._say(f"ep={tr.get('ep')} PHASES {spans[:6000]}")
                self._say(f"ep={tr.get('ep')} EVENTS {' | '.join(str(e)[:120] for e in t.trace.events)[:6000]}")

    def load(self) -> None:
        if TRACE:
            try:                        # a crash in native code (no Python exception) leaves its stack on stderr
                import faulthandler
                faulthandler.enable()
            except Exception:  # noqa: BLE001
                pass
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
            if TRACE:
                try:
                    self._trace_exc("outer", obs.get("step") if isinstance(obs, dict) else None)
                except BaseException:  # noqa: BLE001
                    pass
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
            self._task_env(obs)
            self._real = self._start_real(proprio)
            self.state = None
            self.ctrl = None
            self._goals, self._ordered, self.plan_notes = None, False, []
            if TRACE:
                self._trace_end()           # the previous episode's end line (no call marks an episode's end)
                self._tr = {"on": self._trace_on(obs), "ep": str(ep)[:48], "err0": self.errors}
            self.ep_compute, self.lean = 0.0, False
            self.restarts = 0
            try:        # a new estimator: nothing of the last repetition or the warm-up calls reaches this one
                fresh = getattr(getattr(self, "_perception", None), "new_episode", None)
                if fresh is not None:
                    fresh()
            except Exception:  # noqa: BLE001  the estimator's own step-0 reset still runs
                self.errors += 1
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
                self.ctrl = self._make_controller(self.view, self.state, self._task_cfg(obs),
                                                  hint_fn=getattr(self._perception, "hint", None))
            if self.ctrl is not None:
                dq, grip = self.ctrl.step(self.state, self.view)
        except Exception:  # noqa: BLE001  a skill bug holds this step; the next step tries again
            self.errors += 1
            if DEBUG:
                traceback.print_exc()
            if TRACE:
                self._trace_exc("act", step)
            dq = np.zeros(6)
            if RESTART and self.ctrl is not None and self.restarts < RESTART_MAX and \
                    not getattr(self.ctrl, "done", False) and getattr(self.ctrl.gen, "gi_frame", 1) is None:
                # the teacher's generator ended on this exception: build a new controller from the current state
                # on the next call (it plans again; the gripper command is kept for this step)
                self.restarts += 1
                self.ctrl = None
                grip = self.view.grip_cmd
        if TRACE:
            try:
                self._trace_step(obs, step)
            except Exception:  # noqa: BLE001  tracing never changes the action
                pass
        dq, grip = self.view.commit(dq, grip)
        action = self._wire(dq, grip)
        self._last = (key, action)
        return action
