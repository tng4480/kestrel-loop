# Vendored from rc/perception/fastener_source.py by tools/build_teacher_submission.py --sync. Do not edit here.
"""Cameras -> FastenerState for the teacher line (vendored into submission/teacher/ghost/perception).

    est = Estimator()                      # loads the hybrid perception (classical cameras + fixture, YOLO-pose parts)
    state = est.update(obs, step)          # obs = the /act request dict; returns the current FastenerState
    est.hint("hover", part_name, step)     # teacher events: the next update re-looks with the wrist camera

When it looks: step 0 (both tripods + wrist), the first update after a HOVER or GRASPED hint (wrist camera only,
refining that part), and every `refresh` steps (tripods, updating free parts; names stay stable by matching).
Every other update returns the cached state, so per-step cost is ~0.

Dependencies (vendored next to this file at judge time): `vlm_local.classical` (from submission/fastener_v3, hybrid
perception with a config-driven cell), the teacher's `fastener_state` dataclasses, and `rc.planner.fastener_planner`.

Conventions, checked against simulator truth by tools/test_fastener_source.py: positions are body origins in the
policy world frame; a bolt's R[:, 0] points tip -> head; a nut's flats face body +-x.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve()


def _imports():
    """(fastener_state module, planner module, vision module, detector module), judge-time or dev layout."""
    try:
        from ghost import fastener_state as FS  # type: ignore
    except ImportError:
        try:
            from rc.oracle import fastener_state as FS  # type: ignore
        except ImportError:                      # dev: the teacher branch checked out elsewhere
            d = os.environ.get("RC_FASTENER_STATE_DIR")
            if d and d not in sys.path:
                sys.path.insert(0, d)
            import fastener_state as FS  # type: ignore
    try:
        from ghost import planner as PL  # type: ignore
    except ImportError:
        from rc.planner import fastener_planner as PL
    vl = os.environ.get("RC_VLM_LOCAL")           # folder holding the vlm_local package (dev)
    if vl and vl not in sys.path:
        sys.path.insert(0, vl)
    from vlm_local.classical import detector as D  # type: ignore
    from vlm_local.classical import vision as V  # type: ignore
    return FS, PL, V, D


# Printed fixture v3 rev-3 (contestant pack engine/rc_engine/assets/fixture/fixture_v3.json), metres, fixture-local.
SEAT_SPEC = {
    "tray": dict(kind="tray", xy=(-0.0735, 0.0), floor_z=0.004, top_z=0.022, half=(0.0475, 0.111)),
    "bore_m24": dict(kind="hole_vertical", xy=(0.0072, 0.0860), floor_z=0.040, top_z=0.115, diameter=0.028, chamfer=0.008, intended="M24x70"),
    "bore_m16": dict(kind="hole_vertical", xy=(0.0072, 0.0035), floor_z=0.060, top_z=0.115, diameter=0.020, chamfer=0.008, intended="M16x50"),
    "bore_m30": dict(kind="hole_vertical", xy=(0.0072, -0.0825), floor_z=0.010, top_z=0.115, diameter=0.035, chamfer=0.008, intended="M30x100"),
    "hex_m30": dict(kind="hex_pocket", xy=(0.07735, 0.0775), floor_z=0.102, top_z=0.115, across_flats=0.051, chamfer=0.004, intended="M30 nut"),
    "hex_m36": dict(kind="hex_pocket", xy=(0.07735, -0.0050), floor_z=0.100, top_z=0.115, across_flats=0.060, chamfer=0.004, intended="M36 nut"),
    "hex_m24": dict(kind="hex_pocket", xy=(0.07735, -0.0825), floor_z=0.105, top_z=0.115, across_flats=0.041, chamfer=0.004, intended="M24 nut"),
}
BLOCK_TOP_Z, BLOCK_X, HALF_FOOTPRINT = 0.115, (-0.026, 0.125), (0.125, 0.115)
# (camera-right, camera-up) correction in metres added to wrist re-look positions, per shape (see _wrist_relook)
# Recalibrated 28 Nov 15:50 for the 157.5 deg tool mount (current engine, det_real_v3, 26 stand-ins x seeds 0-3):
# the old values (nut 3.9/2.4, washer 3.8/0 mm) were fitted to the unrotated wrist view and added 5-6 mm.
WRIST_BIAS_M = {"nut": (-0.0018, -0.0003), "washer": (-0.0009, -0.0042)}
# RC_WRIST_BIAS selects the table applied in _wrist_relook (read per call): "legacy" (default, the 15:50 det_real_v3
# fit above), "off" (no correction: the raw detector estimate), "refit" (WRIST_BIAS_REFIT_M, measured for the shipped
# det_alex_v1 by tools/wrist_bias_measure.py). RC_WRIST_BIAS_JSON='{"nut": [dx, dy], "washer": [dx, dy]}' (metres)
# overrides the refit table.
# Refit 29 Nov 01:10 (det_alex_v1, 2,707 looks at 0.12-0.22 m + 1,276 at grasp hover 0.03-0.10 m): per shape the
# residual is ~0 (washer +0.11/+0.22 mm, nut +0.04/-0.13 mm), so "refit" = "off" except the two largest flat parts at
# grasp hover (0.04-0.10 m: washer_m33 +1.88/+1.67 mm, nut_m36 +2.27/+1.29 mm; ~0 at 0.12-0.22 m). Keys: kit id first,
# then shape.
WRIST_BIAS_REFIT_M = {"washer_m33": (-0.0019, -0.0017), "nut_m36": (-0.0023, -0.0013)}


def wrist_bias_table() -> dict:
    mode = os.environ.get("RC_WRIST_BIAS", "legacy").strip().lower()  # sub15L: legacy (off/refit regress M16/M20 washers, matrix 7248676910); was refit (per-kit: washer_m33, nut_m36; 0 for the rest)
    if mode in ("off", "0", "none"):
        return {}
    if mode == "refit":
        raw = os.environ.get("RC_WRIST_BIAS_JSON", "").strip()
        if raw:
            try:
                return {k: (float(v[0]), float(v[1])) for k, v in json.loads(raw).items()}
            except (ValueError, TypeError, IndexError, AttributeError):
                pass
        return WRIST_BIAS_REFIT_M
    return WRIST_BIAS_M
# A wrist re-look moves a part only when it disagrees with the current estimate by more than this: since the step-0
# estimate (both tripods + the home wrist view, det_real_v3) is 1.4-6 mm and a single re-look is noisier (sd 3-8 mm),
# the re-look is a change detector (pushed parts, missed grasps), not a refinement. Orientation updates still apply.
RELOOK_MOVE_GATE_M = float(os.environ.get("RC_RELOOK_GATE_M", "0.0"))   # 0 (default) = every re-look moves the part
# Leaning bolts (engine tabletop.lean_pose): on the head against the block's -y face, tip rim on the face, tilted
# tip_over_angle + U(3, 8) deg from vertical. With the fixture known, only the position along the face is free.
TIP_OVER_DEG = {"bolt_m16x50": 26.66, "bolt_m24x70": 28.21, "bolt_m30x100": 25.99}
LEAN_EXTRA_DEG, LEAN_GAP, BLOCK_Y0 = 5.5, 0.0005, -0.115
BLOCK_Y = (-0.115, 0.115)


def lean_face(nominal_yaw: float) -> tuple[np.ndarray, float, tuple[float, float]]:
    """The block face a bolt can lean on: the one facing world -y at the cell's nominal fixture yaw (the engine's
    LEAN_FACE). Returns its outward normal in fixture-local xy, its distance from the origin along that normal and
    its extent along the face. Pack cell (yaw 0): the -y face at y = -0.115. Real cell (-90 deg): the +x face."""
    k = round((-math.pi / 2 - nominal_yaw) / (math.pi / 2)) % 4
    out = np.array([(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)][k])
    depth = (BLOCK_X[1], BLOCK_Y[1], -BLOCK_X[0], -BLOCK_Y[0])[k]
    span = BLOCK_Y if k % 2 == 0 else BLOCK_X
    return out, depth, span
LYING_BOLT_ALONG_BIAS = -0.077   # was 0.045 on the unrotated wrist view; residual there now -0.122 of the full length
# Per kit (fraction of the full length), from the same 26-stand-in run: the re-look's along-axis residual differs a
# lot by size (M16 -0.040, M24 -0.117, M30 -0.156 of the full length), so the pooled value mis-corrects both ends.
LYING_BOLT_ALONG_BIAS_KIT = {"bolt_m16x50": 0.005, "bolt_m24x70": -0.072, "bolt_m30x100": -0.111}
# Step-0 (tripod) along-axis bias of lying bolts, est - truth toward the head, metres (calib_norims.json,
# det_real_v3, seeds 0-19; Alex's audit): the estimate sits toward the tip, worst on the M30 (rim fails, lay-down loop).
STEP0_LYING_ALONG_M = {"bolt_m16x50": -0.0016, "bolt_m24x70": -0.0045, "bolt_m30x100": -0.0055}
BOLT_ALONG_FIX = os.environ.get("RC_BOLT_ALONG_FIX", "1") != "0"
# RC_LYING_ALONG_BIAS=legacy (default) | off: the per-kit re-look along-axis correction (LYING_BOLT_ALONG_BIAS_KIT;
# off = no shift). RC_STEP0_LYING_ALONG=legacy (default) | off: the step-0 correction (STEP0_LYING_ALONG_M).
# RC_LYING_ALONG_KEEP=legacy (default) | off | m30: keep the current along coordinate unless a re-look moves it more
# than LYING_ALONG_MOVE_M (legacy), take the re-look's (off), or keep only for the M30x100 (m30). All fitted for det_real_v3; read per call (tools/wrist_bias_measure.py --bolts measures them).


def _flag_off(name: str) -> bool:
    return os.environ.get(name, "legacy").strip().lower() in ("off", "0", "none")
# After a release, the detection at the release point (within this radius of the palm) is the released part, whatever
# its label (RC_RELEASE_CLAIM=0 turns it off); and re-looks at raised parts use raised planes (RC_RAISED_PLANES=0).
RELEASE_CLAIM = os.environ.get("RC_RELEASE_CLAIM", "1") != "0"
RELEASE_CLAIM_M = 0.03
RAISED_PLANES = os.environ.get("RC_RAISED_PLANES", "1") != "0"
LYING_ALONG_MOVE_M = 0.025
# Lying bolts rest on the table (issue #187; flag RC_LYING_REST, default off). On the eval profile the jittered tripods
# triangulate a lying bolt 35-50 mm too HIGH (and 10-25 mm off in xy along the camera rays): the grasp then closes on
# air above it, and the wrist re-look casts its keypoints onto that raised plane (RAISED_PLANES), so it never corrects
# itself: the same miss repeats until the episode ends (census, sweep stand-ins: lying-bolt grasps aimed > 8 mm high
# missed 79/83 on eval, 20/20 public; 9 eval episodes vs 1 public looped on it). With the flag, a bolt read as LYING
# away from the fixture footprint is put at its table rest height (axis at the head's half across-flats), and a part
# lowered by more than LYING_REST_FREE_M takes the wrist re-look's along-axis position too (its tripod xy is off along
# the ray), not only the across-axis one.
def _match_near_first() -> bool:   # RC_MATCH_GUARD (issue #187, default off): see Estimator._match
    return os.environ.get("RC_MATCH_GUARD", "1") == "1"  # sub15: default on (#187)


def _lying_rest_on() -> bool:      # read per call (eval harnesses flip it between arms in one process)
    return os.environ.get("RC_LYING_REST", "1") == "1"  # sub15: default on (#187)


LYING_REST_MIN_M = 0.008       # only a bolt this much above its rest is lowered
LYING_REST_FREE_M = 0.015      # lowered this much: the next wrist re-look also sets its along-axis position
LYING_REST_FOOT_M = 0.02       # margin around the fixture footprint (a bolt on the block or in the tray is left alone)
# Size re-measurement in the wrist look. Lying-bolt length (M30 measured 118.0 vs 118.7 mm) and, since 28 Nov
# afternoon, flat-nut across-flats from the outline with the calibration below. Uncalibrated (reading compared with
# the raw AF) it moved correctly-sized M30 nuts to hex_m24. Keypoint spacing echoes the detector's belief: unused.
# The detector's own class in the wrist view is NOT a size measurement: the wrist height varies, so apparent size
# doesn't fix the class (v12 called M30 nuts M24 in 18/29 close-ups; the organiser model's 29/30 is a public-task prior).
MEASURE_NUT_SIZE = True
# the outline edge reads small and not quite proportionally (tools/diag_nut_size.py, 136 wrist looks at 0.14/0.22 m,
# true centre: M24 0.914, M30 0.880, M36 0.875 of the across-flats, sd ~6%): reading = gain * AF + offset
NUT_AF_GAIN, NUT_AF_OFFSET = 0.80, 0.0040
MEASURE_WASHER_SIZE = False   # fraction of a lying bolt's full length its wrist estimate sits toward the head
# On-edge nuts (issue #74, flag off by default). The teacher tips an on-edge nut over by pushing its top edge along
# the nut's axis; the axis comes only from the tripods' silhouette search (30 deg steps, 2 views far away: median
# error ~85 deg on the coverage cells) and the wrist re-look never measured it, so most pushes went across the axis
# and rolled the nut instead of tipping it (axis error < 30 deg: 13/14 pushes tipped it; >= 60 deg: 1/22). With the
# flag, the wrist re-look fits the on-edge and the flat nut silhouettes (vision._part_pose_world, 3 deg yaw steps) to
# the foreground of the detection crop: the on-edge axis is the best on-edge fit's; the class follows the better
# fit only when it wins by a margin (below); a nut read on edge is never re-sized from the flat-hexagon
# across-flats reading; and the tripod refreshes keep the measured axis while the nut stays where it was measured.
ONEDGE_FIX = os.environ.get("RC_ONEDGE_FIX", "1") == "1"   # on since sub5 (#105)
ONEDGE_MIN_IOU = 0.45            # an on-edge fit below this says nothing about the axis
ONEDGE_FG_BRIGHTER = os.environ.get("RC_ONEDGE_FG_BRIGHTER", "1") != "0"   # foreground must be brighter than the table
# Re-class margins (IoU), from 166 wrist re-looks on coverage cells x train seeds 100-102: on edge when the on-edge
# fit wins by 0.10 (81% of true on-edge looks, 4% of flat ones), flat when the flat fit wins by 0.05 (28% of flat
# looks, 0% of on-edge ones). Axis error of the on-edge fit there: median 5.8 deg, p90 24 deg (94% under 30).
ONEDGE_TO_EDGE_MARGIN, ONEDGE_TO_FLAT_MARGIN = 0.10, 0.05


def _decode(img) -> np.ndarray | None:
    if img is None:
        return None
    if isinstance(img, np.ndarray):
        return img
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(img))).convert("RGB"))


_SC: Any = None


def _seatcheck_module():
    try:
        from . import seatcheck as SCM  # type: ignore  # judge time: vendored rc/seatcheck/model.py
    except ImportError:
        from rc.seatcheck import model as SCM  # dev / sim
    return SCM


def _seatchecker():
    """seatcheck_v1 model, loaded once from $RC_WEIGHTS_DIR/perception/seatcheck.pt (None when absent)."""
    global _SC
    if _SC is None:
        _SC = False
        try:
            path = Path(os.environ.get("RC_SEATCHECK_PATH") or Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")
                        / "perception" / "seatcheck.pt")
            if path.is_file():
                _SC = _seatcheck_module().SeatChecker.load(path)
        except Exception:  # noqa: BLE001
            _SC = False
    return _SC or None


class Estimator:
    def __init__(self, refresh: int = 60, match_radius: float = 0.07):
        self.FS, self.PL, self.V, self.D = _imports()
        self.refresh = refresh
        self.match_radius = match_radius
        self.state = None
        self.fixture_info: dict | None = None
        self.last_full = -10**9
        self.pending: list[tuple[str, str, int]] = []
        self.held: str | None = None
        self._last_wrist = None
        self._size_votes: dict[str, str] = {}
        self._edge_axis: dict[str, tuple[np.ndarray, np.ndarray]] = {}   # on-edge nut -> (fitted axis, xy) (#74)
        self._expect: dict[str, np.ndarray] = {}   # pushed nut -> xy (obs frame) where the teacher expects it (#121)
        self._open_claim = None   # part -> kit the last wrist measurement favoured (resize needs two)
        self.followup: tuple[str, int] | None = None
        self.followup_steps = 8
        self.stale_steps = 20
        self.log: list[dict] = []
        self._rest_free: set = set()     # id(pos) of lying bolts lowered by RC_LYING_REST (tripod xy off along the ray)
        self._approached: dict[str, int] = {}   # part -> HOVER hints this episode (RC_MATCH_GUARD)

    # ----------------------------------------------------------------- public
    def hint(self, event: str, part: str, step: int) -> None:
        if event.startswith("expect:"):
            # the teacher's predicted landing spot of a pushed nut (#121): the next wrist look at this part matches
            # near that spot, as a flat nut, instead of near its stale on-edge track
            try:
                x, y = (float(v) for v in event[7:].split(","))
                self._expect[part] = np.array([x, y], float)
            except ValueError:
                pass
            return
        self.pending.append((event, part, step))
        if event == "hover":
            self._approached[part] = self._approached.get(part, 0) + 1
        if event == "grasped":
            self.held = part
        elif event == "released" or (event == "hover" and part == self.held):
            self.held = None                     # re-approaching a part means the last grasp didn't hold it

    def update(self, obs: dict[str, Any], step: int):
        new_episode = self.state is None or step == 0 or step < getattr(self.state, "step", 0)
        if new_episode:
            self._rest_free = set()
            self._approached = {}
            self._size_votes = {}
            self._edge_axis = {}
            self._expect = {}
            self._open_claim = None
            self._full(obs, step, first=True)
        elif self.pending:
            ev, part, _ = self.pending.pop(0)
            self.pending.clear()
            if ev == "hover" and part in self.state.parts:
                if step - self.last_full > self.stale_steps:
                    self._full(obs, step, first=False)          # pushes and missed grasps move parts and flip them
                if not self._wrist_relook(obs, step, part):
                    self._full(obs, step, first=False)          # the part moved (a missed grasp knocks it): find it
                    self._wrist_relook(obs, step, part)
                # second look a few steps into the descent: the arm has re-aimed on the first correction, so the
                # part sits nearer the image centre and larger in it
                self.followup = (part, step + self.followup_steps)
            elif ev == "replan":
                # teacher ordered_look_first: a goal's part was not found at step 0 (plan_missing): look again with
                # every camera, then plan the instruction again on the parts known now
                self._full(obs, step, first=False)
                self._replan_missing(step)
            elif ev in ("verify", "verify_sc"):
                self._full(obs, step, first=False)              # re-classify (a seated bolt now stands in its hole)
                if part in self.state.parts and part != self.held:
                    self._wrist_relook(obs, step, part)
                if ev == "verify_sc":                           # teacher flag `seatcheck`: the learned verdict too
                    self._seatcheck(obs, step, part)
            elif ev == "released":
                self.last_full = -10**9          # tripods again next update: the part's pose class may have changed
                before = set(self.state.parts)
                anchor = self._palm_xy(obs)
                self._full(obs, step, first=False)
                if RELEASE_CLAIM and anchor is not None and part in self.state.parts:
                    self._claim_at_release(part, anchor, before, step)
            # "grasped": the teacher tracks the part in the hand; table-plane geometry would be wrong here
        elif self.followup is not None and step >= self.followup[1]:
            part, _ = self.followup
            self.followup = None
            if part in self.state.parts and part != self.held:
                self._wrist_relook(obs, step, part)
        elif step - self.last_full >= self.refresh and self.held is None:
            self._full(obs, step, first=False)
        oc = getattr(self, "_open_claim", None)
        if oc is not None and self.state is not None:
            nm, anc, s0, before0 = oc
            if step - s0 > 60 or nm not in self.state.parts or nm == self.held:
                self._open_claim = None
            elif self.last_full == step:          # a refresh just ran: does a new detection sit at the release point?
                self._claim_at_release(nm, anc, before0, step)
        if self.state is not None and self.state.step != step:
            self.state = replace(self.state, step=step)
        return self._out(self.state)

    def _seatcheck(self, obs: dict, step: int, part: str) -> None:
        """seatcheck_v1: classify the wrist view around `part`'s goal seat as seated / near-miss / empty (learned,
        rc/seatcheck) and record it as state.extra["seat_filled"][seat] = {"p": [p_seated, p_near, p_empty], "step",
        "part"}. Silent no-op without the weights ($RC_WEIGHTS_DIR/perception/seatcheck.pt) or the seat in view."""
        sc = _seatchecker()
        st = self.state
        if sc is None or st is None:
            return
        goal = next((g for g in st.goals if g.part == part and g.seat in st.seats), None)
        img = _decode((obs.get("images") or {}).get("wrist"))
        if goal is None or img is None:
            return
        seat = st.seats[goal.seat]
        shape = st.parts[part].shape if part in st.parts else ""
        try:
            SCM = _seatcheck_module()
            kind = SCM.seat_kind(seat.kind, shape, True)
            if kind not in sc.meta.get("kinds_trained", SCM.KINDS):
                return                                  # e.g. tray: not a kind this model was trained to judge
            h, w = img.shape[:2]
            cam = self.D.make_wrist_camera(proprio=obs.get("proprio") or {}, width=w, height=h)
            z = seat.floor_z if seat.kind == "tray" else seat.top_z
            p = sc.check(img, cam, np.array([seat.xy[0], seat.xy[1], z], float), kind)
        except Exception as exc:  # noqa: BLE001  never let the verifier break the episode
            self.log.append({"step": step, "kind": "seatcheck_error", "part": part, "error": repr(exc)})
            return
        if p is None:
            self.log.append({"step": step, "kind": "seatcheck_out_of_view", "part": part, "seat": goal.seat})
            return
        filled = dict((st.extra or {}).get("seat_filled", {}))
        filled[goal.seat] = {"p": [round(float(x), 4) for x in p], "step": int(step), "part": part}
        self.state = replace(st, extra={**(st.extra or {}), "seat_filled": filled})
        self.log.append({"step": step, "kind": "seatcheck", "part": part, "seat": goal.seat, "kind_seat": kind,
                         "p": filled[goal.seat]["p"]})

    def _out(self, st):
        """The state the teacher reads is in the OBSERVATION frame (the engine's robot-base frame on the real cell,
        table at z = -0.187; the teacher's fastener_geom.TABLE_Z). Perception works internally in the cell's world
        frame (table top z = 0), so shift everything by the cell's base offset on the way out. Identity on the
        contestant-pack engine, where the two frames coincide."""
        if st is None:
            return st
        b = self._base_world()
        if not np.any(b):
            return st
        bxy = b[:2]
        parts = {k: replace(v, pos=v.pos - b) for k, v in st.parts.items()}
        seats = {k: replace(s, xy=np.asarray(s.xy, float) - bxy, top_z=s.top_z - b[2], floor_z=s.floor_z - b[2])
                 for k, s in st.seats.items()}
        fx = st.fixture
        fixture = replace(fx, x=fx.x - b[0], y=fx.y - b[1], block_top_z=fx.block_top_z - b[2])
        return replace(st, parts=parts, seats=seats, fixture=fixture, table_z=st.table_z - b[2])

    def _rot(self, shape: str, axis, yaw: float = 0.0) -> np.ndarray:
        """FS.rotation_from_axis, never NaN: for a nut whose axis lies along +-x with yaw 0 the helper's in-plane
        fallback is the zero vector ('cannot convert float NaN to integer' was seen in testing). Retry with a turned yaw,
        then build the frame from world y."""
        with np.errstate(invalid="ignore", divide="ignore"):
            R = self.FS.rotation_from_axis(shape, axis, yaw)
            if np.all(np.isfinite(R)):
                return R
            R = self.FS.rotation_from_axis(shape, axis, yaw + math.pi / 2)
        if np.all(np.isfinite(R)):
            return R
        a = np.asarray(axis, float)
        a = a / (np.linalg.norm(a) or 1.0)
        y = np.array([0.0, 1.0, 0.0]) - a[1] * a
        y = y / (np.linalg.norm(y) or 1.0)
        x = np.cross(y, a)
        return np.column_stack([a, y, np.cross(a, y)]) if shape == "bolt" else np.column_stack([x, y, a])

    def _measure_kit(self, cur, cls, pts, det=None, wh=None) -> str | None:
        """Kit size from keypoint spacing in the wrist view (centre-to-flat = AF/2 for nuts, centre-to-rim = OD/2
        for washers, head-to-tip = full length for lying bolts). Returns a different kit only when the measurement
        clearly favours it (closer by a margin), else None."""
        FS = self.FS
        dims: dict[str, float] = {}
        if MEASURE_NUT_SIZE and cur.shape == "nut" and cls in (FS.FLAT, "") and pts[0] is not None and self._last_wrist is not None:
            # keypoint spacing follows the size the detector believes, so read the outline instead
            img, cam = self._last_wrist
            meas = self._nut_af(img, cam, pts[0], cur.kit.thickness + self.state.table_z)
            if meas is None:
                return None
            for kid, k in FS.KIT.items():
                if k.shape == "nut":
                    dims[kid] = NUT_AF_GAIN * k.across_flats + NUT_AF_OFFSET
        elif MEASURE_WASHER_SIZE and cur.shape == "washer" and cls in (FS.FLAT, "") and pts[0] is not None:
            rs = [float(np.linalg.norm(pts[k][:2] - pts[0][:2])) for k in (1, 2) if pts[k] is not None]
            if not rs:
                return None
            meas = 2.0 * float(np.mean(rs))
            for kid, k in FS.KIT.items():
                if k.shape == cur.shape:
                    dims[kid] = k.across_flats if k.shape == "nut" else k.outer_diameter
        elif cur.shape == "bolt" and cls == FS.LYING and pts[1] is not None and pts[2] is not None:
            if det is not None and wh is not None:
                x0, y0, x1, y1 = det.xyxy
                if x0 < 4 or y0 < 4 or x1 > wh[0] - 4 or y1 > wh[1] - 4:
                    return None          # cut by the image edge (close follow-up looks at a 119 mm bolt): reads short
            meas = float(np.linalg.norm(pts[1] - pts[2]))
            for kid, k in FS.KIT.items():
                if k.shape == "bolt":
                    dims[kid] = k.length + k.head_height
        else:
            return None
        best = min(dims, key=lambda k: abs(dims[k] - meas))
        self.log.append({"kind": "size_meas", "part": cur.name, "cur": cur.kit_id, "meas_mm": round(meas * 1000, 1),
                         "best": best})
        if best == cur.kit_id or cur.kit_id not in dims:
            return None
        e_cur, e_best = abs(dims[cur.kit_id] - meas), abs(dims[best] - meas)
        if e_cur > 1.6 * e_best + 0.003:
            # two looks in a row must agree before a part changes size (one bad look flipped M30 bolts to M24)
            if self._size_votes.get(cur.name) == best:
                return best
            self._size_votes[cur.name] = best
            return None
        self._size_votes.pop(cur.name, None)
        return None

    @staticmethod
    def _nut_af(img: np.ndarray, cam, centre, z_top: float) -> float | None:
        """Across-flats of a flat nut from its outline in the wrist view. Rays are sampled on the nut's top plane
        around the centre; along each of 72 directions the outer edge is the strongest bright-to-dark drop going
        outward (part -> table; the hole's edge goes dark-to-bright). A hexagon's mean edge radius is 0.5245 AF."""
        import cv2
        g = cv2.GaussianBlur(cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2GRAY).astype(np.float32), (3, 3), 0)
        h, w = g.shape
        rs = np.arange(0.010, 0.040, 0.0005)
        phis = np.linspace(0, 2 * math.pi, 72, endpoint=False)
        pts = np.stack([np.stack([centre[0] + rs * math.cos(p), centre[1] + rs * math.sin(p), np.full_like(rs, z_top)], 1)
                        for p in phis])                                     # (72, R, 3)
        u, v, depth = cam.project(pts.reshape(-1, 3))
        ok = (depth > 0) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
        if ok.mean() < 0.8:
            return None
        vals = cv2.remap(g, u.astype(np.float32).reshape(1, -1), v.astype(np.float32).reshape(1, -1),
                         cv2.INTER_LINEAR).reshape(len(phis), len(rs))
        d = np.diff(vals, axis=1)                                           # outward intensity change
        edge = []
        for i in range(len(phis)):
            j = int(np.argmin(d[i]))
            if d[i, j] < -8.0:                                              # a real drop, not texture
                edge.append(0.5 * (rs[j] + rs[j + 1]))
        if len(edge) < 36:
            return None
        return float(np.median(edge)) / 0.5245

    @staticmethod
    def _hex_yaw(img: np.ndarray, d, cam, z_top: float) -> float | None:
        """Flat-normal yaw (mod 60 deg) of a nut seen from above, from its outline: image gradients around the rim
        point along the six flat normals, so the circular mean of 6*theta gives the hexagon's phase. The image
        direction is mapped onto the nut's top plane through the wrist camera. None when the outline is weak."""
        import cv2
        h, w = img.shape[:2]
        x0, y0, x1, y1 = [int(round(v)) for v in d.xyxy]
        pad = int(0.15 * max(x1 - x0, y1 - y0))
        x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
        if x1 - x0 < 16 or y1 - y0 < 16:
            return None
        g = cv2.cvtColor(np.ascontiguousarray(img[y0:y1, x0:x1]), cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        cu = float(d.kpts_xy[0, 0]) - x0 if d.kpts_conf[0] > 0.3 else 0.5 * (x1 - x0)
        cv_ = float(d.kpts_xy[0, 1]) - y0 if d.kpts_conf[0] > 0.3 else 0.5 * (y1 - y0)
        r_out = 0.5 * min(d.xyxy[2] - d.xyxy[0], d.xyxy[3] - d.xyxy[1])
        yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]]
        rr = np.hypot(xx - cu, yy - cv_)
        wgt = mag * ((rr > 0.6 * r_out) & (rr < 1.15 * r_out))
        if wgt.sum() < 1e-6:
            return None
        th = np.arctan2(gy, gx)
        s = (wgt * np.exp(6j * th)).sum() / wgt.sum()
        if abs(s) < 0.12:
            return None
        phi = np.angle(s) / 6.0                                 # image direction of one flat normal (y down)
        u0, v0 = cu + x0, cv_ + y0
        o0, r0 = cam.unproject_ray(u0, v0)
        o1, r1 = cam.unproject_ray(u0 + 20.0 * math.cos(phi), v0 + 20.0 * math.sin(phi))
        o0, r0, o1, r1 = (np.asarray(v, float) for v in (o0, r0, o1, r1))
        if abs(r0[2]) < 1e-6 or abs(r1[2]) < 1e-6:
            return None
        p0 = o0 + (z_top - o0[2]) / r0[2] * r0
        p1 = o1 + (z_top - o1[2]) / r1[2] * r1
        return math.atan2(p1[1] - p0[1], p1[0] - p0[0])

    def _palm_xy(self, obs: dict) -> np.ndarray | None:
        """World xy of the palm (proprio ee_pos is in the base frame): where a part just let go lies."""
        p = (obs.get("proprio") or {}).get("ee_pos")
        try:
            return (np.asarray(p, float)[:3] + self._base_world())[:2]
        except (TypeError, ValueError):
            return None

    def _claim_at_release(self, name: str, anchor: np.ndarray, before: set, step: int) -> None:
        """A part just released is where the hand let it go. If its track wasn't re-seen there (a washer seated on the
        cyan block was read as an M30 nut, so the washer kept its old table position and a phantom nut appeared at
        the seat), the detection nearest the release point takes the released part's identity, and a phantom created
        by this refresh is dropped. Tracked parts of other identities are never taken."""
        parts = dict(self.state.parts)
        cur = parts[name]
        if float(np.linalg.norm(cur.pos[:2] - anchor)) < RELEASE_CLAIM_M:
            return
        cands = [(float(np.linalg.norm(p.pos[:2] - anchor)), k) for k, p in parts.items()
                 if k != name and k not in before and k != self.held]
        cands = [c for c in cands if c[0] < RELEASE_CLAIM_M + 0.005]
        if not cands:
            # not seen yet (the hand still hides the seat from the tripods): put the track where the hand let it go,
            # at the seat's height when that is over a seat, and keep the claim open for the next looks
            pos = np.array([anchor[0], anchor[1], cur.pos[2]])
            k = cur.kit
            for sid, st in self.state.seats.items():
                if sid != "tray" and float(np.linalg.norm(np.asarray(st.xy[:2]) - anchor)) < RELEASE_CLAIM_M:
                    if cur.shape == "washer":
                        pos[2] = st.top_z + 0.5 * k.thickness
                    elif cur.shape == "nut":
                        pos[2] = st.floor_z + 0.5 * k.thickness
                    break
            parts[name] = replace(cur, pos=pos, stamp=step)
            self.state = replace(self.state, parts=parts)
            self._open_claim = (name, anchor.copy(), step, set(before))
            self.log.append({"step": step, "kind": "release_unseen", "part": name,
                             "dist_m": round(float(np.linalg.norm(cur.pos[:2] - anchor)), 3)})
            return
        d, k = min(cands)
        c = parts.pop(k)
        same = c.shape == cur.shape
        parts[name] = replace(cur, pos=c.pos.copy(), R=c.R if same else cur.R,
                              pose_class=c.pose_class if same else cur.pose_class, stamp=step)
        self.state = replace(self.state, parts=parts)
        self._open_claim = None
        self.log.append({"step": step, "kind": "release_claim", "part": name, "took": k, "took_kit": c.kit_id,
                         "moved_m": round(float(np.linalg.norm(cur.pos[:2] - c.pos[:2])), 3)})

    def _nut_fit(self, img: np.ndarray, d, cam, xy, kit_id: str, z_table: float) -> dict | None:
        """Silhouette fit of a nut in the wrist view (#74). Foreground: the detection crop's pixels whose colour differs
        from the crop border's median by > 20 (as the detector's tripod silhouette search) and that are brighter than
        it. Models: the kit nut on edge (yaw 0-177 deg in 3 deg steps, then coordinate ascent in yaw and xy) and lying
        flat (yaw 0-57 deg), rasterised through the wrist camera (vision._rasterize_part_in_crop). Returns the best
        on-edge IoU, its axis (world, horizontal) and xy, and the best flat IoU; None when the crop is cut by the image
        edge or the model is unknown."""
        V = self.V
        part = getattr(V, "KIT_PARTS", {}).get(kit_id)
        if part is None or not hasattr(V, "_rasterize_part_in_crop"):
            return None
        h, w = img.shape[:2]
        bx0, by0, bx1, by1 = (float(v) for v in d.xyxy)
        if bx0 < 3 or by0 < 3 or bx1 > w - 3 or by1 > h - 3:
            return None
        x0, y0 = max(0, int(bx0) - 6), max(0, int(by0) - 6)
        x1, y1 = min(w, int(math.ceil(bx1)) + 6), min(h, int(math.ceil(by1)) + 6)
        if x1 - x0 < 14 or y1 - y0 < 14:
            return None
        patch = np.ascontiguousarray(img[y0:y1, x0:x1]).astype(np.float32)
        ring = np.ones(patch.shape[:2], dtype=bool)
        ring[4:-4, 4:-4] = False
        bg = np.median(patch[ring], axis=0)
        fg = np.zeros((h, w), dtype=bool)
        m = np.linalg.norm(patch - bg[None, None, :], axis=-1) > 20.0
        if ONEDGE_FG_BRIGHTER:
            # the part's own cast shadow and the darker wood grain also differ from the table's median colour; the
            # printed part is lighter than the table, so keep only pixels brighter than it
            m &= patch.mean(axis=-1) > float(bg.mean())
        fg[y0:y1, x0:x1] = m
        box = (x0, y0, x1, y1)

        def iou(ptype: str, x: float, y: float, yaw: float) -> float:
            p, R, _ = V._part_pose_world(part, ptype, x, y, yaw)
            rast = V._rasterize_part_in_crop(part, np.asarray(p, float) + np.array([0.0, 0.0, z_table]), R, cam, box,
                                             pad=2)
            if rast is None:
                return -1.0
            (rx0, ry0, rx1, ry1), pred, _hole = rast
            obs = fg[ry0:ry1, rx0:rx1]
            return float((pred & obs).sum()) / max(float((pred | obs).sum()), 1.0)

        x, y = float(xy[0]), float(xy[1])
        e_sc, e_yaw = max((iou("on_edge", x, y, math.radians(a)), math.radians(a)) for a in range(0, 180, 3))
        if e_sc < 0:
            return None
        for step_xy, step_yaw in ((0.002, math.radians(3.0)), (0.001, math.radians(1.5)),
                                  (0.0005, math.radians(0.75))):
            for _ in range(6):               # coordinate ascent until no move improves the fit
                moved = False
                for dx, dy, dyaw in ((step_xy, 0, 0), (-step_xy, 0, 0), (0, step_xy, 0), (0, -step_xy, 0),
                                     (0, 0, step_yaw), (0, 0, -step_yaw)):
                    sc = iou("on_edge", x + dx, y + dy, e_yaw + dyaw)
                    if sc > e_sc + 1e-6:
                        e_sc, x, y, e_yaw, moved = sc, x + dx, y + dy, e_yaw + dyaw, True
                if not moved:
                    break
        f_sc = max(iou("lying", float(xy[0]), float(xy[1]), math.radians(a)) for a in range(0, 60, 3))
        return {"edge_iou": e_sc, "axis": np.array([math.cos(e_yaw), math.sin(e_yaw), 0.0]), "xy": np.array([x, y]),
                "flat_iou": f_sc}

    def _base_world(self) -> np.ndarray:
        """Observations are in the robot base frame; the policy world adds the cell's base offset (0 on the pack engine)."""
        try:
            from vlm_local.classical import cell  # type: ignore
            return np.asarray(cell.BASE_WORLD, float)
        except Exception:  # noqa: BLE001
            return np.zeros(3)

    # ----------------------------------------------------------------- building blocks
    def _fixture(self, fx: float, fy: float, fyaw: float):
        FS = self.FS
        c, s = math.cos(fyaw), math.sin(fyaw)
        seats = {}
        for sid, d in SEAT_SPEC.items():
            lx, ly = d["xy"]
            xy = np.array([fx + c * lx - s * ly, fy + s * lx + c * ly])
            seats[sid] = FS.SeatState(sid, d["kind"], xy, d["top_z"], d["floor_z"], fyaw, d.get("diameter", 0.0),
                                      d.get("chamfer", 0.0), d.get("across_flats", 0.0),
                                      fyaw + math.pi / 2 if d["kind"] == "hex_pocket" else 0.0, tuple(d.get("half", (0.0, 0.0))),
                                      d.get("intended", ""))
        fix = FS.FixtureState(fx, fy, fyaw, BLOCK_TOP_Z, BLOCK_X, HALF_FOOTPRINT)
        return fix, seats

    def _part(self, raw: dict, name: str, step: int):
        FS = self.FS
        kit = str(raw.get("kind") or "")
        if kit not in FS.KIT:
            return None
        shape = FS.KIT[kit].shape
        pos = np.asarray(raw.get("position", [0, 0, 0]), float)
        if shape == "bolt":
            # vision reports a direction along the bolt; make it point tip -> head (body +x)
            h2t = raw.get("axis_head_to_tip")
            axis = -np.asarray(h2t, float) if h2t is not None else np.asarray(raw.get("axis", [1, 0, 0]), float)
        else:
            axis = np.asarray(raw.get("axis", [0, 0, 1]), float)
            pose = str(raw.get("pose", "lying"))
            if pose in ("lying", "flat") and abs(axis[2]) < 0.7:
                axis = np.array([0.0, 0.0, 1.0])
        if not np.all(np.isfinite(axis)) or np.linalg.norm(axis) < 1e-6:
            axis = np.array([1.0, 0, 0]) if shape == "bolt" else np.array([0, 0, 1.0])
        yaw = float(raw.get("yaw", 0.0))
        R = self._rot(shape, axis, yaw)
        pose = str(raw.get("pose", ""))
        cls = {"lying": FS.LYING if shape == "bolt" else FS.FLAT, "standing": FS.STANDING, "leaning": FS.TILTED,
               "on_edge": FS.ON_EDGE}.get(pose, "")
        sh_axis = bool((raw.get("sh") or {}).get("axis_ok"))   # statehead fused head / tip: no YOLO along-axis bias
        if (BOLT_ALONG_FIX and shape == "bolt" and cls == FS.LYING and kit in STEP0_LYING_ALONG_M and not sh_axis
                and not _flag_off("RC_STEP0_LYING_ALONG")):
            a = np.array([R[0, 0], R[1, 0], 0.0])
            if np.linalg.norm(a) > 0.5:
                pos = pos - STEP0_LYING_ALONG_M[kit] * a / np.linalg.norm(a)     # undo the toward-the-tip bias
        return FS.PartState(name, kit, pos, R, cls, float(raw.get("confidence", 0.5)), step,
                            str(raw.get("material") or ""))

    def _lean_face(self):
        return lean_face(float(getattr(getattr(self.V, "_cell", None), "FIXTURE_NOMINAL_YAW", 0.0)))

    def _lean_pose(self, kit, u: float, fixture) -> tuple[np.ndarray, np.ndarray]:
        """(origin, R) of a bolt leaning against the block's lean face at coordinate `u` along it (the engine's
        lean_pose; the -y face in the pack cell, the +x face in the real cell)."""
        yaw = fixture.yaw
        out, depth, _span = self._lean_face()
        c0, s0 = math.cos(yaw), math.sin(yaw)
        n = -np.array([c0 * out[0] - s0 * out[1], s0 * out[0] + c0 * out[1], 0.0])   # horizontal, into the face
        up = np.array([0.0, 0.0, 1.0])
        th = math.radians(TIP_OVER_DEG.get(kit.kit_id, 26.5) + LEAN_EXTRA_DEG)
        c, s = math.cos(th), math.sin(th)
        x = -c * up - s * n                                                # body +x (toward the head): down, away
        z = (n + s * x) / c
        full = kit.length + kit.head_height
        along = np.abs(out[::-1])
        fw = fixture.to_world(*(depth * out + u * along))
        face = np.array([fw[0], fw[1], self.state.table_z if self.state is not None else 0.0])
        out = s * full - c * 0.5 * (kit.across_flats - kit.diameter) + LEAN_GAP
        edge = face - out * n + LEAN_GAP * up
        return edge - 0.5 * full * x - 0.5 * kit.across_flats * z, np.column_stack([x, np.cross(z, x), z])

    def _snap_lean(self, p, fixture):
        """A tilted bolt next to the block's -y face is leaning on it: put it on the engine's lean model."""
        if p.shape != "bolt" or p.cls() != self.FS.TILTED or fixture is None:
            return p
        c, s = math.cos(fixture.yaw), math.sin(fixture.yaw)
        dx, dy = p.pos[0] - fixture.x, p.pos[1] - fixture.y
        loc = np.array([c * dx + s * dy, -s * dx + c * dy])               # fixture-local
        out, depth, span = self._lean_face()
        a, d = float(loc @ np.abs(out[::-1])), float(loc @ out) - depth    # along the face; outward distance
        if not (span[0] - 0.02 <= a <= span[1] + 0.02 and -0.01 <= d <= 0.10):
            return p
        u = float(np.clip(a, span[0], span[1]))
        pos, R = self._lean_pose(p.kit, u, fixture)
        return replace(p, pos=pos, R=R, pose_class=self.FS.TILTED)

    def _sh_lean_guard(self, r: dict, fix) -> dict:
        """statehead (RC_STATEHEAD) turned a classical bolt reading into 'leaning': keep that only where the engine's
        lean model applies (against the block's lean face). Anywhere else (a bolt mid-topple after a push, a bolt
        propped on another part) the classical reading stays: the teacher's skills handle a transient tilted read
        worse than the classical standing / lying one (A/B smoke, tr138)."""
        sh = r.get("sh") or {}
        if r.get("shape") != "bolt" or r.get("pose") != "leaning" or sh.get("c_pose") in (None, "leaning"):
            return r
        p = self._part(r, "tmp", 0)
        if p is None or fix is None or self._snap_lean(p, fix) is not p:
            return r
        self.log.append({"kind": "sh_lean_reverted", "to": sh.get("c_pose")})
        return dict(r, position=sh["c_pos"], axis=sh["c_axis_t2h"], axis_head_to_tip=sh["c_axis_h2t"],
                    yaw=sh["c_yaw"], pose=sh["c_pose"], sh=None)

    def _drop_single_view(self, raws: list) -> list:
        """A part seen by one camera only, within 7 cm of a more confident part of the same shape seen by two or more,
        is the same part read badly (public seed 5: the far wrist view called the M30 nut an on-edge M24, 3.8 cm
        off, and the planner picked it over the three-camera M30 that the height check had down-weighted)."""
        multi = [r for r in raws if len(r.get("views") or []) >= 2]
        out = []
        for r in raws:
            if len(r.get("views") or []) == 1 and r.get("position") is not None:
                xy = np.asarray(r["position"], float)[:2]
                twin = next((m for m in multi if m.get("shape") == r.get("shape") and m.get("position") is not None
                             and float(np.linalg.norm(np.asarray(m["position"], float)[:2] - xy)) < 0.07
                             and float(m.get("confidence", 0)) > float(r.get("confidence", 0))), None)
                if twin is not None:
                    self.log.append({"kind": "dedup_single_view", "kind_est": r.get("kind"), "twin": twin.get("kind"),
                                     "pos": [round(float(v), 3) for v in r["position"]]})
                    continue
            out.append(r)
        return out

    def _clean(self, parts: list) -> list:
        """Down-weight parts whose height is implausible for their pose (a bad triangulation was picked as 'the nut'),
        and merge same-kit detections closer than 4 cm (one bolt reported as lying and as standing), keeping the
        more confident."""
        z0 = self.state.table_z if self.state is not None else 0.0
        FS = self.FS
        scored = []
        for p in parts:
            k, c = p.kit, p.cls()
            if p.shape == "bolt":
                zexp = k.lying_radius if c == FS.LYING else 0.5 * (k.length + k.head_height) * (0.6 if c == FS.TILTED else 1.0)
            elif p.shape == "nut":
                zexp = 0.5 * k.across_flats if c == FS.ON_EDGE else 0.5 * k.thickness
            else:
                zexp = 0.5 * k.thickness
            dz = abs(float(p.pos[2]) - (z0 + zexp))
            # implausible heights (a bad triangulation) lose confidence instead of being deleted: real parts with a
            # poor z estimate stay, but lose to a plausible twin when the planner picks "the nut"
            scored.append(replace(p, confidence=float(p.confidence) * math.exp(-max(0.0, dz - 0.01) / 0.015)))
        parts = scored
        keep: list = []
        for p in sorted(parts, key=lambda q: -q.confidence):
            # same kit within 4 cm, or the same shape within 2.5 cm (one part that two cameras sized differently:
            # the reconstruction clusters detections by class, so an M24/M30 disagreement makes two parts). Parts
            # spawn at least ~4 cm apart centre to centre, so neither merge joins two real parts.
            if any((q.kit_id == p.kit_id and float(np.linalg.norm(q.pos[:2] - p.pos[:2])) < 0.04)
                   or (q.shape == p.shape and float(np.linalg.norm(q.pos[:2] - p.pos[:2])) < 0.025) for q in keep):
                self.log.append({"kind": "dedup", "kit": p.kit_id, "pos": [round(float(v), 3) for v in p.pos]})
                continue
            keep.append(p)
        return keep

    def _match(self, parts: list, old: dict) -> dict:
        """Give new estimates the names of old parts of the same kit (stable names across looks).

        Pass 1: nearest old part within match_radius. Pass 2: a tracked part that wasn't re-seen near its old spot
        takes an unclaimed detection of the same kit anywhere (a missed grasp knocks parts 10+ cm), so no ghost is
        left behind for the teacher to grasp at. Only leftovers become new names."""
        out, used, claimed = {}, set(), set()
        pairs = sorted(((float(np.linalg.norm(q.pos[:2] - p.pos[:2])), i, name) for i, p in enumerate(parts)
                        for name, q in old.items() if q.kit_id == p.kit_id and name != self.held), key=lambda x: x[0])
        for d, i, name in pairs:                                   # pass 1: near matches, globally nearest first
            if d < self.match_radius and i not in claimed and name not in used:
                out[name] = replace(parts[i], name=name)
                claimed.add(i)
                used.add(name)
        guard = _match_near_first()

        def pass2():                                               # pass 2: moved parts, any distance
            for d, i, name in pairs:
                if guard and d >= self.match_radius and self._approached.get(name, 0) < 2:
                    continue          # RC_MATCH_GUARD: the arm never came back to it after a first approach: not moved
                if i not in claimed and name not in used:
                    out[name] = replace(parts[i], name=name)
                    claimed.add(i)
                    used.add(name)
                    self.log.append({"kind": "rematched_moved", "part": name, "moved_m": round(d, 3)})

        def pass3():
            # pass 3: a part that flipped (on-edge nut pushed flat) can come back with another size label; same shape,
            # within 10 cm of its old spot, keeps its name and its original (multi-view) size
            for name, q in old.items():
                if name in used or name == self.held:
                    continue
                cands = [(float(np.linalg.norm(q.pos[:2] - p.pos[:2])), i) for i, p in enumerate(parts)
                         if i not in claimed and p.shape == q.shape]
                if cands:
                    d, i = min(cands)
                    if d < 0.10:
                        out[name] = replace(parts[i], name=name, kit_id=q.kit_id)
                        claimed.add(i)
                        used.add(name)
                        self.log.append({"kind": "rematched_shape", "part": name, "moved_m": round(d, 3)})
        if guard:
            # RC_MATCH_GUARD: (1) a detection next to a known part of the same shape is that part, even under another
            # size label, before a far part of that label may claim it as 'moved'; (2) a far 'moved' match only for a
            # part the arm has approached at least twice (a missed grasp or a push can knock it 10+ cm; nothing else
            # moves it). b&n s7007 eval on an A10 render: on the first hover refresh the leaning M16's track was
            # handed a spurious M16 detection 175 mm away; the hand came down there with an M16 pre-shape, blocked
            # for the 120-step descend cap (814 N), twice, and the bolt goal was lost.
            pass3()
            pass2()
        else:
            pass2()
            pass3()
        n_new = max([int(k[1:]) for k in old if k[1:].isdigit()] + [-1]) + 1
        for i, p in enumerate(parts):
            if i not in claimed:
                out[f"p{n_new}"] = replace(p, name=f"p{n_new}")
                n_new += 1
        return out

    def _rest_lying(self, parts: list, fix) -> list:
        """RC_LYING_REST: a bolt read as lying, outside the fixture footprint, rests on the table."""
        if not _lying_rest_on() or fix is None:
            return parts
        FS = self.FS
        z0 = self.state.table_z if self.state is not None else 0.0
        c, s_ = math.cos(fix.yaw), math.sin(fix.yaw)
        out = []
        for p in parts:
            if p.shape == "bolt" and p.cls() == FS.LYING:
                dx, dy = float(p.pos[0]) - fix.x, float(p.pos[1]) - fix.y
                lx, ly = c * dx + s_ * dy, -s_ * dx + c * dy
                inside = abs(lx) < fix.half_footprint[0] + LYING_REST_FOOT_M and \
                    abs(ly) < fix.half_footprint[1] + LYING_REST_FOOT_M
                rest = z0 + p.kit.lying_radius
                lift = float(p.pos[2]) - rest
                if not inside and lift > LYING_REST_MIN_M:
                    p = replace(p, pos=np.array([p.pos[0], p.pos[1], rest]))
                    if lift > LYING_REST_FREE_M:
                        self._rest_free.add(id(p.pos))
                    self.log.append({"kind": "lying_rest", "lift_mm": round(1000 * lift, 1)})
            out.append(p)
        return out

    def _full(self, obs: dict, step: int, first: bool) -> None:
        raw = self.V.estimate_scene(obs)
        if first:
            # the step-0 camera poses after self-calibration, for the policy's trace line only (a shifted tripod
            # shows as a pose away from the public one)
            self.cams0 = {k: (getattr(c, "pos", None), getattr(c, "mat", None))
                          for k, c in (raw.get("cameras") or {}).items()}
        self.last_full = step
        fx, fy, _ = raw.get("fixture_position", [0.66, 0.15, 0.0])
        fyaw = float(raw.get("fixture_yaw", 0.0))
        if first or self.fixture_info is None:
            self.fixture_info = {k: raw[k] for k in ("seats", "seat_meta", "fixture_position", "fixture_yaw",
                                                     "fixture_confidence") if k in raw}
            fix, seats = self._fixture(float(fx), float(fy), fyaw)
        else:
            fix, seats = self.state.fixture, self.state.seats
        raws = [self._sh_lean_guard(r, fix) for r in self._drop_single_view(raw.get("parts", []))]
        parts = [p for p in (self._part(r, f"n{i}", step) for i, r in enumerate(raws)) if p is not None]
        parts = self._clean(parts)
        parts = [self._snap_lean(p, fix) for p in parts]
        parts = self._rest_lying(parts, fix)
        if not first:
            parts = [p for p in parts if p.pos[2] < 0.25 + self.state.table_z]          # nothing floats
            if self.held is not None:
                # while holding, a part at the gripper is the held one: never let it become a table part. After a
                # release this must NOT apply, or the just-released part keeps its stale pre-grasp pose
                ee = np.asarray((obs.get("proprio") or {}).get("ee_pos") or [9, 9, 9], float) + self._base_world()
                parts = [p for p in parts if float(np.linalg.norm(p.pos - ee)) > 0.07]
        if first:
            named = {f"p{i}": replace(p, name=f"p{i}") for i, p in enumerate(parts)}
            goals, ordered = self._plan(obs, named, seats)
            self.state = self.FS.FastenerState(step, str(obs.get("task_id") or ""), named, seats, fix, goals, ordered)
            self.state.extra["order_cue"] = getattr(self, "_order_cue", "")   # teacher soft_then (#80)
            self.state.extra["plan_missing"] = int(getattr(self, "_plan_missing", 0))   # teacher ordered_look_first
            self.state.extra["plan_missing_kinds"] = list(getattr(self, "_plan_missing_kinds", []))
        else:
            named = self._match(parts, self.state.parts)
            keep = dict(self.state.parts)
            for k, v in named.items():
                if k != self.held:
                    if ONEDGE_FIX and k in self._edge_axis and v.shape == "nut" and v.cls() == self.FS.ON_EDGE:
                        ax, xy = self._edge_axis[k]
                        if float(np.linalg.norm(v.pos[:2] - xy)) < 0.02:
                            # still on edge where the wrist fit measured it: the tripods' 30-deg axis search
                            # must not undo the measured axis
                            v = replace(v, R=self._rot("nut", ax))
                    keep[k] = v
            self.state = replace(self.state, parts=keep, step=step)
        self.log.append({"step": step, "kind": "full", "n": len(parts)})

    def _plan(self, obs: dict, parts: dict, seats: dict):
        FS = self.FS
        names = list(parts)
        plist = [{"kit": parts[n].kit_id, "shape": parts[n].shape, "pos": tuple(parts[n].pos),
                  "material": parts[n].material or None, "confidence": parts[n].confidence, "pose": parts[n].cls()}
                 for n in names]
        sxyz = {k: (s.xy[0], s.xy[1], s.top_z) for k, s in seats.items()}
        p = self.PL.plan(str(obs.get("instruction") or ""), plist, sxyz)
        goals = []
        for g in p.goals:
            if g.dest.startswith("on:"):
                goals.append(FS.GoalState(names[g.part], "", names[int(g.dest.split(":")[1])]))
            elif g.dest.startswith("over:"):
                goals.append(FS.GoalState(names[g.part], g.dest.split(":", 1)[1]))
            elif g.dest.startswith("through:"):
                _, seat, w = g.dest.split(":")
                goals.append(FS.GoalState(names[g.part], seat, names[int(w)]))
            else:
                goals.append(FS.GoalState(names[g.part], g.dest, pose=getattr(g, "pose", "")))
        self.log.append({"step": 0, "kind": "plan", "goals": [(g.part, g.seat, g.on) for g in goals], "notes": p.notes})
        self._order_cue = getattr(p, "order_cue", "")
        # mentions the planner found no part (or destination) for: "no nut for '20 mm nut'" (ordered_look_first)
        kinds = [m.group(1) for m in (re.match(r"no (nut|bolt|washer) for '", n) for n in p.notes) if m]
        self._plan_missing, self._plan_missing_kinds = len(kinds), kinds
        self._plan_instr = str(obs.get("instruction") or "")
        return goals, bool(p.ordered)

    def _replan_missing(self, step: int) -> None:
        """Plan the instruction again on the parts known now (a part missed at step 0 may be seen by now). Only a
        plan that keeps every current goal's part and finds one for more mentions replaces the goals: the old goal
        objects stay (goal-view fixes), the new ones are added in the plan's order."""
        st = self.state
        miss0 = int(getattr(self, "_plan_missing", 0))
        kinds0 = list(getattr(self, "_plan_missing_kinds", []))
        if st is None or not miss0 or not getattr(self, "_plan_instr", ""):
            return
        parts = {k: v for k, v in st.parts.items() if k != self.held}
        goals, ordered = self._plan({"instruction": self._plan_instr}, parts, st.seats)
        miss1 = int(self._plan_missing)
        old = {g.part: g for g in st.goals}
        if miss1 < miss0 and len(goals) > len(old) and all(g.part in {n.part for n in goals} for g in st.goals):
            merged = [old.get(g.part, g) for g in goals]
            self.state = replace(st, goals=merged, ordered=ordered)
            self.state.extra["plan_missing"] = miss1
            self.state.extra["plan_missing_kinds"] = list(self._plan_missing_kinds)
            self.log.append({"step": step, "kind": "replan", "goals": [(g.part, g.seat, g.on) for g in merged],
                             "missing": [miss0, miss1]})
        else:
            self._plan_missing, self._plan_missing_kinds = miss0, kinds0
            self.log.append({"step": step, "kind": "replan_none", "missing": [miss0, miss1]})

    def _wrist_relook(self, obs: dict, step: int, name: str) -> bool:
        """Re-measure one part from the wrist camera alone. The detector's 2D keypoints are cast as rays from the
        wrist camera (pose from the joint readings) onto the plane each keypoint must lie in for the part's current
        pose class: the axis height of a lying bolt, the tip of a standing (head-down) bolt, the mid-plane of a flat
        nut or washer. Leaning bolts keep the multi-view estimate."""
        FS, D = self.FS, self.D
        images = obs.get("images") or {}
        img = _decode(images.get("wrist"))
        if img is None:
            return False
        det = D.get_detector()
        if det is None:
            return False
        h, w = img.shape[:2]
        try:
            dets = det.predict_views({"wrist": img}).get("wrist", [])
            cam = D.make_wrist_camera(proprio=obs.get("proprio") or {}, width=w, height=h)
        except Exception as exc:  # noqa: BLE001
            self.log.append({"step": step, "kind": "relook_error", "part": name, "error": repr(exc)})
            return False
        cur = self.state.parts[name]
        radius = 0.08
        exp = self._expect.pop(name, None)
        if exp is not None and cur.shape == "nut":
            # #121: look for the pushed nut where the teacher predicts it landed, lying flat (the track itself still
            # stands on edge at the pre-push spot); a tighter radius so a neighbour is not taken for it
            xy = exp + self._base_world()[:2]
            cur = replace(cur, pos=np.array([xy[0], xy[1], self.state.table_z + 0.5 * cur.kit.thickness]),
                          R=self._rot("nut", np.array([0.0, 0.0, 1.0]), 0.0), pose_class=FS.FLAT)
            self._edge_axis.pop(name, None)
            radius = 0.06
        kit, cls = cur.kit, cur.cls()
        self._last_wrist = (img, cam)
        # plane height of keypoints 0, 1, 2 for this pose class (world z, table top = 0)
        if cur.shape == "bolt" and cls == FS.LYING:
            zs = [kit.lying_radius] * 3
        elif cur.shape == "bolt" and cls == FS.TILTED:            # leaning: keypoint heights from the current tilt
            az = float(cur.R[2, 0])
            zs = [cur.pos[2] - 0.75 * kit.head_height * az, cur.pos[2] + kit.head_x * az, cur.pos[2] + kit.tip_x * az]
        elif cur.shape == "bolt":                                  # standing on its head: tip (kpt 2) on top
            full = kit.length + kit.head_height
            zs = [kit.head_height + 0.5 * kit.length, 0.0, full]
        elif cur.shape == "nut" and cls == FS.ON_EDGE:
            zs = [0.5 * kit.across_flats] * 3
        else:
            zs = [0.5 * kit.thickness] * 3
        if RAISED_PLANES and not (cur.shape == "bolt" and cls == FS.TILTED):
            # a part resting above the table (washer seated on the block, nut in a pocket, bolt standing in its bore):
            # cast the keypoints onto planes raised by its current height above its table rest (zs[0] is the plane of
            # the reference keypoint at rest on the table)
            rest = {(True, FS.LYING): kit.lying_radius, (True, FS.STANDING): 0.5 * (kit.length + kit.head_height)}
            z_rest = rest.get((cur.shape == "bolt", cls), 0.5 * (kit.across_flats if cls == FS.ON_EDGE else kit.thickness))
            elev = float(cur.pos[2]) - self.state.table_z - z_rest
            if elev > 0.02:
                zs = [z + elev for z in zs]
        zs = [z + self.state.table_z for z in zs]

        def hit(d, k):
            if not d.usable_kpt(k, w, h, 0.3):
                return None
            o, v = cam.unproject_ray(float(d.kpts_xy[k, 0]), float(d.kpts_xy[k, 1]))
            o, v = np.asarray(o, float), np.asarray(v, float)
            if abs(v[2]) < 1e-6:
                return None
            s = (zs[k] - o[2]) / v[2]
            return o + s * v if s > 0 else None

        best, best_rank = None, None
        for d in dets:
            if d.kind != cur.shape:
                continue
            pts = {k: hit(d, k) for k in (0, 1, 2)}
            anchor = pts[2] if (cur.shape == "bolt" and cls == FS.STANDING and pts[2] is not None) else pts[0]
            if anchor is None:
                anchor = next((p for p in pts.values() if p is not None), None)
            if anchor is None:
                continue
            dist = float(np.linalg.norm(anchor[:2] - cur.pos[:2]))
            cost = dist - (0.01 if d.class_name == cur.kit_id else 0.0)
            if not cost < radius:  # also rejects non-finite distances
                continue
            rank = (cost, -float(d.conf), float(anchor[0]), float(anchor[1]), d.class_name, tuple(d.xyxy))
            if best_rank is None or rank < best_rank:
                best, best_rank = (d, pts, anchor), rank
        if best is None:
            self.log.append({"step": step, "kind": "relook_nomatch", "part": name, "n_dets": len(dets),
                             **({"expected": [round(float(v), 4) for v in exp]} if exp is not None else {})})
            return False
        d, pts, anchor = best
        pos, R = cur.pos.copy(), cur.R.copy()
        fit, cls0 = None, cls
        if ONEDGE_FIX and cur.shape == "nut" and pts[0] is not None and cur.pos[2] < self.state.table_z + 0.05:
            fit = self._nut_fit(img, d, cam, pts[0][:2], cur.kit_id, self.state.table_z)
            if fit is not None:
                if fit["edge_iou"] > fit["flat_iou"] + ONEDGE_TO_EDGE_MARGIN and fit["edge_iou"] >= ONEDGE_MIN_IOU:
                    cls = FS.ON_EDGE
                elif fit["flat_iou"] > fit["edge_iou"] + ONEDGE_TO_FLAT_MARGIN:
                    cls = FS.FLAT
                if cls != cls0:          # cast the keypoints again onto the new class's mid-plane
                    dz = 0.5 * (kit.across_flats - kit.thickness) * (1.0 if cls == FS.ON_EDGE else -1.0)
                    zs = [z + dz for z in zs]
                    pts = {k: hit(d, k) for k in (0, 1, 2)}
        bolt_dbg = {}
        if cur.shape == "bolt" and cls == FS.LYING:
            H, T = pts[1], pts[2]
            ends = False
            if H is not None and T is not None and np.linalg.norm(H[:2] - T[:2]) > 0.3 * (kit.length + kit.head_height):
                ends = True
                a = np.array([H[0] - T[0], H[1] - T[1], 0.0])
                a /= np.linalg.norm(a)
                R = self._rot("bolt", a)
                # anchor on the midpoint of head-top and tip (body x = -head_height/4): end keypoints drift inward
                # by similar amounts, so the midpoint cancels it (tip-anchored was +8.3 mm toward the head)
                origin = 0.5 * (H + T) + 0.25 * kit.head_height * a
                # residual measured bias: ~4.5% of the full length toward the head (pooled seeds 20-59)
                frac = LYING_BOLT_ALONG_BIAS_KIT.get(cur.kit_id, LYING_BOLT_ALONG_BIAS) if BOLT_ALONG_FIX else LYING_BOLT_ALONG_BIAS
                if _flag_off("RC_LYING_ALONG_BIAS"):
                    frac = 0.0
                bolt_dbg = {"bolt_raw_xy": [round(float(origin[0]), 5), round(float(origin[1]), 5)], "bolt_frac": frac,
                            "bolt_cur_xy": [round(float(cur.pos[0]), 5), round(float(cur.pos[1]), 5)], "bolt_branch": "ht"}
                origin = origin - frac * (kit.length + kit.head_height) * a
                pos = np.array([origin[0], origin[1], cur.pos[2]])

            elif pts[0] is not None:
                k0 = -0.75 * kit.head_height                            # shank_axis_centre in body x
                pos = np.array([pts[0][0] - k0 * R[0, 0], pts[0][1] - k0 * R[1, 0], cur.pos[2]])
                bolt_dbg = {"bolt_raw_xy": [round(float(pos[0]), 5), round(float(pos[1]), 5)], "bolt_frac": 0.0,
                            "bolt_cur_xy": [round(float(cur.pos[0]), 5), round(float(cur.pos[1]), 5)], "bolt_branch": "shank"}
            # The along-axis coordinate of one close look is unreliable on the rotated wrist (M30 residual -17 to -20
            # mm, sd ~14 mm: at hover height the 119 mm bolt overflows the image, so an end keypoint is missing and the
            # shank anchor is used): keep the current (multi-view) along coordinate unless the look says the bolt moved
            # more than LYING_ALONG_MOVE_M along its axis. Across-axis position and the axis still update.
            # RC_LYING_ALONG_KEEP=off trusts the re-look's along coordinate (det_alex_v1, grasp hover: along p90 1.7 mm
            # M16, 4.2 mm M24, but 20 mm on the M30, which overflows the image); =m30 keeps it for the M30 only.
            keep = os.environ.get("RC_LYING_ALONG_KEEP", "legacy").strip().lower()
            if BOLT_ALONG_FIX and keep not in ("off", "0", "none") and (keep != "m30" or cur.kit_id == "bolt_m30x100"):
                ax = np.array([R[0, 0], R[1, 0]])
                if np.linalg.norm(ax) > 0.5:
                    ax = ax / np.linalg.norm(ax)
                    along = float((pos[:2] - cur.pos[:2]) @ ax)
                    wide = ends and _lying_rest_on() and id(cur.pos) in self._rest_free
                    self.relook_along = (step, name, round(along, 4), ends, wide, pos.copy())   # eval harness only
                    if abs(along) < LYING_ALONG_MOVE_M and not wide:
                        pos = np.array([pos[0] - along * ax[0], pos[1] - along * ax[1], pos[2]])
        elif cur.shape == "bolt" and cls == FS.TILTED and self._snap_lean(cur, self.state.fixture) is not cur:
            # leaning on the block: the wrist only has to say where along the face; tilt and height are the model's
            hits = [q for q in (pts[0], pts[1], pts[2]) if q is not None]
            pred = {0: cur.pos + (-0.75 * kit.head_height) * cur.R[:, 0], 1: cur.point(kit.head_x), 2: cur.point(kit.tip_x)}
            if hits:
                dxy = np.mean([pts[k][:2] - pred[k][:2] for k in (0, 1, 2) if pts[k] is not None], axis=0)
                moved = replace(cur, pos=np.array([cur.pos[0] + dxy[0], cur.pos[1] + dxy[1], cur.pos[2]]))
                snapped = self._snap_lean(moved, self.state.fixture)
                pos, R = snapped.pos, snapped.R
        elif cur.shape == "bolt" and cls == FS.TILTED:
            H, T = pts[1], pts[2]
            if H is not None and T is not None and np.linalg.norm(H - T) > 0.3 * (kit.length + kit.head_height):
                a3 = (H - T) / np.linalg.norm(H - T)
                R = self._rot("bolt", a3)
                pos = T + (-kit.tip_x) * a3
            else:
                hits = [q for q in (pts[0], H, T) if q is not None]
                if hits:
                    # shift by the mean keypoint offset from where the current pose predicts them
                    pred = {0: cur.pos + (-0.75 * kit.head_height) * cur.R[:, 0], 1: cur.point(kit.head_x),
                            2: cur.point(kit.tip_x)}
                    d = np.mean([pts[k][:2] - pred[k][:2] for k in (0, 1, 2) if pts[k] is not None], axis=0)
                    pos = np.array([cur.pos[0] + d[0], cur.pos[1] + d[1], cur.pos[2]])
        elif cur.shape == "bolt":                                       # standing on its head: average the keypoints
            hits = [q for q in (pts[1], pts[2], pts[0]) if q is not None]  # head on the table, tip on top, mid (3-5 mm each)
            xy = np.mean([q[:2] for q in hits], axis=0) if hits else anchor[:2]
            pos = np.array([xy[0], xy[1], cur.pos[2]])
        else:
            if pts[0] is not None:
                pos = np.array([pts[0][0], pts[0][1], cur.pos[2]])
            if fit is not None and cls == FS.ON_EDGE and fit["edge_iou"] >= ONEDGE_MIN_IOU and pts[0] is not None:
                pos = np.array([pts[0][0], pts[0][1], zs[0]])
                R = self._rot("nut", fit["axis"])
                self._edge_axis[name] = (R[:, 2].copy(), pos[:2].copy())
            elif cls != cls0 and pts[0] is not None:
                pos = np.array([pts[0][0], pts[0][1], zs[0]])
                R = self._rot("nut", np.array([0.0, 0.0, 1.0]), 0.0)
            if cur.shape == "nut" and cls != FS.ON_EDGE and pts[0] is not None:
                yaw = self._hex_yaw(img, d, cam, self.state.table_z + kit.thickness)
                if yaw is None:                                     # weak outline: fall back to the keypoints
                    k = next((pts[i] for i in (1, 2) if pts[i] is not None), None)
                    if k is not None:
                        v = k - pts[0]
                        yaw = math.atan2(v[1], v[0]) - (math.pi / 2 if k is pts[2] else 0.0)
                if yaw is not None:
                    R = self._rot("nut", np.array([0.0, 0.0, 1.0]), yaw)
        # Measured camera-frame bias of the detector's centre keypoint for flat nuts and washers (pack engine, wrist at
        # 0.14-0.22 m, random gripper yaw, tools/test_fastener_source.py --random-yaw): the estimate sits ~3.9 mm
        # toward image-left (and ~2.4 mm image-down for nuts). Undo it in the camera frame so it follows the gripper.
        tbl = wrist_bias_table()
        bias = tbl.get(cur.kit_id, tbl.get(cur.shape)) if cls in (FS.FLAT, "") else None
        raw_xy = [round(float(pos[0]), 5), round(float(pos[1]), 5)]
        if bias is not None:
            right, up = np.asarray(cam.mat, float)[:, 0].copy(), np.asarray(cam.mat, float)[:, 1].copy()
            right[2] = up[2] = 0.0
            if np.linalg.norm(right) > 1e-6 and np.linalg.norm(up) > 1e-6:
                pos = pos + bias[0] * right / np.linalg.norm(right) + bias[1] * up / np.linalg.norm(up)
        parts = dict(self.state.parts)
        new_kit = self._measure_kit(cur, cls, pts, d, (w, h)) or cur.kit_id
        if ONEDGE_FIX and cur.shape == "nut" and (cls == FS.ON_EDGE or fit is None or fit["edge_iou"] >= fit["flat_iou"]):
            new_kit = cur.kit_id          # the across-flats reading assumes a flat hexagon: not one that may be on edge
        if float(np.linalg.norm(pos[:2] - cur.pos[:2])) < RELOOK_MOVE_GATE_M:
            pos = cur.pos.copy()          # agrees with the current estimate: keep the (better) multi-view position
        parts[name] = replace(cur, pos=pos, R=R, kit_id=new_kit, stamp=step, confidence=max(cur.confidence, float(d.conf)))
        if cls != cls0:
            parts[name] = replace(parts[name], pose_class=cls)
            if cls != FS.ON_EDGE:
                self._edge_axis.pop(name, None)
            self.log.append({"step": step, "kind": "nut_reclass", "part": name, "from": cls0, "to": cls,
                             "edge_iou": round(fit["edge_iou"], 3), "flat_iou": round(fit["flat_iou"], 3)})
        goals = self.state.goals
        if new_kit != cur.kit_id:
            # a "matching" seat follows the measured size: bolt -> bore_mNN, nut -> hex_mNN
            size = new_kit.split("_m")[1].split("x")[0]
            prefix = {"bolt": "bore_m", "nut": "hex_m"}.get(cur.shape)
            goals = [replace(g, seat=f"{prefix}{size}") if (g.part == name and prefix and g.seat.startswith(prefix)
                                                            and f"{prefix}{size}" in self.state.seats) else g for g in goals]
            self.log.append({"step": step, "kind": "resized", "part": name, "from": cur.kit_id, "to": new_kit,
                             "goals": [(g.part, g.seat) for g in goals]})
        self.state = replace(self.state, parts=parts, goals=goals)
        self.log.append({"step": step, "kind": "relook", "part": name, "moved_m": round(float(np.linalg.norm(pos[:2] - cur.pos[:2])), 4),
                         "raw_xy": raw_xy, "kp0": pts[0] is not None, "cls": str(cls), **bolt_dbg,
                         "wrist_cls": d.class_name, "wrist_conf": round(float(d.conf), 3), "kit": cur.kit_id,
                         **({"fit": {"edge_iou": round(fit["edge_iou"], 3), "flat_iou": round(fit["flat_iou"], 3),
                                     "axis": [round(float(v), 3) for v in fit["axis"]]}} if fit is not None else {})})
        return True


# ------------------------------------------------------------------- simulator adapter (dev and evaluation only)
class CellPerceptionSource:
    """StateSource for the teacher's sim runner: builds the /act-style request from a TabletopCell each update.

    Names: the sim harness (collision checks) addresses parts by engine name, so at step 0 every perceived part is
    matched to the nearest engine part of the same kit (unique, within 8 cm) and reported under that name. Names are
    labels only: poses, sizes and goals all still come from perception. Hints are translated back."""

    def __init__(self, cell, refresh: int = 60, jpeg_quality: int = 90):
        try:            # sim only (dev/eval harness); guarded so the judge-time copy never needs the monorepo
            from rc.common.types import obs_to_envelope
        except ImportError as exc:
            raise RuntimeError("CellPerceptionSource needs the repo's rc.common (simulator harness only)") from exc
        self.cell = cell
        self.est = Estimator(refresh=refresh)
        self._env = obs_to_envelope
        self.q = jpeg_quality
        self._step = -1
        self._state = None
        self.to_engine: dict[str, str] = {}
        self.to_perc: dict[str, str] = {}

    def _names(self, st) -> None:
        e = self.cell.env
        truth = []
        for n, tp in e._parts.items():
            pos, _ = e.part_pose(n)
            if pos[2] > -0.1:
                truth.append((n, tp.part.part_id, np.asarray(pos, float)))
        used = set()
        pairs = sorted(((float(np.linalg.norm(p.pos[:2] - tpos[:2])), pn, tn) for pn, p in st.parts.items()
                        for tn, kit, tpos in truth if kit == p.kit_id), key=lambda x: x[0])
        for d, pn, tn in pairs:
            if d < 0.08 and pn not in self.to_engine and tn not in used:
                self.to_engine[pn], self.to_perc[tn] = tn, pn
                used.add(tn)

    def _rename(self, st):
        m = self.to_engine
        if not m:
            return st
        parts = {m.get(k, k): replace(v, name=m.get(k, k)) for k, v in st.parts.items()}
        goals = [replace(g, part=m.get(g.part, g.part), on=m.get(g.on, g.on) if g.on else g.on) for g in st.goals]
        extra = st.extra
        if extra and extra.get("seat_filled"):          # seatcheck verdicts name the part too
            extra = {**extra, "seat_filled": {k: {**v, "part": m.get(v.get("part"), v.get("part"))}
                                              for k, v in extra["seat_filled"].items()}}
        return replace(st, parts=parts, goals=goals, extra=extra)

    def observe(self, step: int):
        if step == self._step and self._state is not None:
            return self._state
        fu = self.est.followup
        need = (self._state is None or step == 0 or bool(self.est.pending) or step - self.est.last_full >= self.est.refresh
                or (fu is not None and step >= fu[1]))   # (verify/hover hints arrive through pending)
        if need:
            obs = self._env(self.cell.observe(), "cell", cameras=("wrist", "left", "right"), goal_camera="goal",
                            jpeg_quality=self.q)
            obs["step"] = step
            st = self.est.update(obs, step)
            if step == 0 or not self.to_engine:
                self.to_engine, self.to_perc = {}, {}
                self._names(st)
            self._state = self._rename(st)
        else:
            self._state = replace(self._state, step=step)
        self._step = step
        return self._state

    def hint(self, event: str, part: str, step: int) -> None:
        self.est.hint(event, self.to_perc.get(part, part), step)


# ------------------------------------------------------------------- judge-time module API (ghost.perception)
_EST: Estimator | None = None


def load(weights_dir: str | None = None) -> None:
    """Load the hybrid perception once (detector weights from weights_dir/perception) and warm it."""
    global _EST
    if weights_dir:
        os.environ.setdefault("RC_WEIGHTS_DIR", str(weights_dir))
    _EST = Estimator()
    try:
        _EST.D.warmup_detector()
    except Exception:  # noqa: BLE001  the classical pipeline still runs without the detector
        pass


def estimate(obs: dict[str, Any], prev_state: Any = None):
    """FastenerState for this request. Cheap except at step 0, after a hint, and every `refresh` steps."""
    global _EST
    if _EST is None:
        load()
    step = int(obs.get("step", 0) or 0)
    return _EST.update(obs, step)


def hint(event: str, part: str, step: int) -> None:
    """Teacher events (ghost.fastener_state.Hint): 'hover', 'grasped', 'released', 'place_pre'."""
    if _EST is not None:
        _EST.hint(event, part, step)
