# Vendored from rc/oracle/fastener_state.py by tools/build_teacher_submission.py --sync. Do not edit here.
"""The scene state the fastener teacher's skills read: the ONLY input besides proprioception.

Two sources fill it:
  * `TruthSource` (this file): true poses from the in-process engine (`TabletopCell`), every step.
  * a perception source: cameras -> the same dataclass, refreshed when it has a new estimate.
The skills re-read `source.observe(...)` every control step, so a refreshed estimate mid-approach (a wrist-camera
re-look at the hover pose, a re-look after a nudge or after a grasp) is used at once. `hint()` tells the source
when the arm is at a good vantage (see `Hint`), so it can schedule its re-looks.

No simulator imports here (judge-safe): numpy only. Frame: the engine's world frame (pack engine: table top z = 0,
robot base at the origin). Units: metres, radians.

What precision the skills need (teacher with truth, public tasks; see notes/TEACHER_PROGRESS.md):
  M16 bolt (to its hole), lying:   position across the shank +-8 mm (pre-shape is width + 22 mm), along the axis
                                   +-6 mm (pads 27 mm wide must miss the head), axis yaw +-3 deg (sets the tilt
                                   in the hand, which is the tilt at insertion: 2 mm radial clearance over 50 mm)
  bolt in the hand (after grasp):  axis offset across the pads ~0 (the squeeze centres it), along the axis +-4 mm
                                   (release height margin), in-pad-plane angle +-3 deg  -> re-look after grasp
  nut (to its pocket), flat:       centre along the pad width +-1.5 mm (pocket radial clearance 2.5 mm, ideal
                                   band 0.9 mm), across the pads ~0 (squeeze centres it), yaw mod 60 deg +-20 deg
                                   (the pads square the flats on closing; then the in-hand yaw is known from the
                                   wrist), height +-4 mm
  nut on edge:                     pose class right; position +-10 mm, axis yaw +-15 deg (it is pushed over)
  leaning bolt:                    axis direction +-5 deg, position normal to the fixture face +-4 mm
  washer / M30 bolt to the tray:   +-10 mm, yaw +-15 deg (tray is 95 x 222 mm)
  fixture (x, y, yaw):             seats +-1 mm, yaw +-0.5 deg (hole/pocket goals)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

BOLT, NUT, WASHER = "bolt", "nut", "washer"
# pose classes
LYING, STANDING, LEANING, TILTED, FLAT, ON_EDGE = "lying", "standing", "leaning", "tilted", "flat", "on_edge"
TRAY, HOLE, POCKET = "tray", "hole_vertical", "hex_pocket"


@dataclass(frozen=True)
class KitPart:
    """Kit geometry (metres), as in the engine's assets/fasteners/manifest.json."""
    kit_id: str
    shape: str
    across_flats: float = 0.0     # nut, or bolt head
    thickness: float = 0.0        # nut / washer
    hole: float = 0.0             # nut thread / washer bore
    outer_diameter: float = 0.0   # washer
    diameter: float = 0.0         # bolt shank
    length: float = 0.0           # bolt, under the head
    head_height: float = 0.0      # bolt

    @property
    def head_x(self) -> float:        # bolt head centre along body +x (body origin = mid-length incl. head)
        return 0.5 * self.length

    @property
    def under_head_x(self) -> float:  # bearing face along body +x
        return 0.5 * (self.length - self.head_height)

    @property
    def tip_x(self) -> float:         # shank end along body +x (negative)
        return -0.5 * (self.length + self.head_height)

    @property
    def width(self) -> float:
        """Grip width of the default grasp: bolt shank, nut across flats, washer outer diameter."""
        return {BOLT: self.diameter, NUT: self.across_flats, WASHER: self.outer_diameter}[self.shape]

    @property
    def lying_radius(self) -> float:
        return 0.5 * self.across_flats if self.shape == BOLT else 0.5 * self.thickness


KIT: dict[str, KitPart] = {
    "bolt_m16x50": KitPart("bolt_m16x50", BOLT, across_flats=0.0240, diameter=0.0160, length=0.0500, head_height=0.0100),
    "bolt_m24x70": KitPart("bolt_m24x70", BOLT, across_flats=0.0360, diameter=0.0240, length=0.0700, head_height=0.0150),
    "bolt_m30x100": KitPart("bolt_m30x100", BOLT, across_flats=0.0460, diameter=0.0300, length=0.1000,
                            head_height=0.0187),
    "nut_m12": KitPart("nut_m12", NUT, across_flats=0.0180, thickness=0.0108, hole=0.0120),
    "nut_m16": KitPart("nut_m16", NUT, across_flats=0.0240, thickness=0.0148, hole=0.0160),
    "nut_m20": KitPart("nut_m20", NUT, across_flats=0.0300, thickness=0.0180, hole=0.0200),
    "nut_m24": KitPart("nut_m24", NUT, across_flats=0.0360, thickness=0.0215, hole=0.0240),
    "nut_m30": KitPart("nut_m30", NUT, across_flats=0.0460, thickness=0.0256, hole=0.0300),
    "nut_m36": KitPart("nut_m36", NUT, across_flats=0.0550, thickness=0.0310, hole=0.0360),
    "washer_m12": KitPart("washer_m12", WASHER, thickness=0.0025, hole=0.0130, outer_diameter=0.0240),
    "washer_m16": KitPart("washer_m16", WASHER, thickness=0.0030, hole=0.0170, outer_diameter=0.0300),
    "washer_m20": KitPart("washer_m20", WASHER, thickness=0.0030, hole=0.0210, outer_diameter=0.0370),
    "washer_m33": KitPart("washer_m33", WASHER, thickness=0.0050, hole=0.0340, outer_diameter=0.0600),
}


@dataclass
class PartState:
    """One part on the table.

    `R` is the body rotation (columns = body axes in the world): a bolt's body +x is its axis pointing to the
    head; a nut's or washer's body +z is its axis, and a nut's flats face body +-x (flat normals at yaw + k*60).
    A source that only knows the axis (and, for a nut, the flat yaw) builds R with `rotation_from_axis`.
    """
    name: str                 # task part id ("small_bolt", "nut", "bolt", "clutter0", ...)
    kit_id: str               # KIT key
    pos: np.ndarray           # body origin, world (bolt: mid-point of head+shank; nut/washer: centre)
    R: np.ndarray             # 3x3
    pose_class: str = ""      # lying | standing | leaning | tilted | flat | on_edge ("" = derive from R)
    confidence: float = 1.0
    stamp: int = 0            # control step of the estimate
    material: str = ""

    @property
    def kit(self) -> KitPart:
        return KIT[self.kit_id]

    @property
    def shape(self) -> str:
        return self.kit.shape

    @property
    def axis(self) -> np.ndarray:
        return self.R[:, 0] if self.shape == BOLT else self.R[:, 2]

    @property
    def yaw(self) -> float:
        """Yaw of body +x (nut: a flat normal; bolt: head direction)."""
        return math.atan2(float(self.R[1, 0]), float(self.R[0, 0]))

    def point(self, body_x: float) -> np.ndarray:
        """World point on a bolt's axis at body x (`kit.tip_x`, `kit.under_head_x`, `kit.head_x`)."""
        return self.pos + body_x * self.R[:, 0]

    def cls(self) -> str:
        return self.pose_class or classify(self.shape, self.R)


@dataclass
class SeatState:
    seat_id: str
    kind: str                       # tray | hole_vertical | hex_pocket
    xy: np.ndarray
    top_z: float                    # hole/pocket: block top face; tray: wall top
    floor_z: float
    yaw: float                      # fixture yaw
    diameter: float = 0.0           # hole bore
    chamfer: float = 0.0            # hole mouth chamfer / pocket lead-in
    across_flats: float = 0.0       # pocket
    flat_normal_yaw: float = 0.0    # pocket: yaw of one flat's outward normal
    half: tuple[float, float] = (0.0, 0.0)   # tray inner half extents along the fixture's x and y
    intended: str = ""              # kit size it is made for ("M16x50", "M30 nut")

    @property
    def radius(self) -> float:
        return 0.5 * self.diameter

    def local(self, world_xy) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = float(world_xy[0]) - self.xy[0], float(world_xy[1]) - self.xy[1]
        return np.array([c * dx + s * dy, -s * dx + c * dy])

    def world(self, local_xy) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([self.xy[0] + c * local_xy[0] - s * local_xy[1], self.xy[1] + s * local_xy[0] + c * local_xy[1]])


@dataclass
class FixtureState:
    x: float
    y: float
    yaw: float
    block_top_z: float
    block_x: tuple[float, float]        # raised block extent along the fixture x (local, m)
    half_footprint: tuple[float, float]  # footprint half extents (local x, y)

    def to_world(self, lx: float, ly: float) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([self.x + c * lx - s * ly, self.y + s * lx + c * ly])


@dataclass
class GoalState:
    part: str            # PartState.name
    seat: str            # SeatState.seat_id ("" for a washer on a standing bolt)
    on: str = ""         # part it rests on: a washer on a standing bolt (seat ""), a bolt through a washer
    pose: str = ""       # tray goals: "standing" = bolt on its head in the tray


@dataclass
class FastenerState:
    step: int
    task_id: str
    parts: dict[str, PartState]
    seats: dict[str, SeatState]
    fixture: FixtureState
    goals: list[GoalState]
    ordered: bool = False
    table_z: float = 0.0
    extra: dict = field(default_factory=dict)


class Hint:
    """Events the teacher reports to its state source (a perception source may re-look on them)."""
    HOVER = "hover"            # site above the part, wrist camera looking down at it, before the final descent
    GRASPED = "grasped"        # gripper closed on the part, lifted a little: re-measure the part in the hand
    RELEASED = "released"      # part let go in/near its seat: check where it ended
    VERIFY = "verify"          # wrist camera ~22 cm above the seat, looking down, part just placed: re-measure it
    PLACE_PRE = "place_pre"    # held part over its seat, before the final insertion
    SIZE = "size"              # touch (pad gap) says the part in the hand is not the size its label claims; a
                               # source with `touch_size(part, kit_id, gap_m, step)` gets the measured kit too


class StateSource(Protocol):
    def observe(self, step: int) -> FastenerState: ...

    def hint(self, event: str, part: str, step: int) -> None: ...


# ---------------------------------------------------------------- helpers
def classify(shape: str, R: np.ndarray) -> str:
    """Pose class from a rotation (thresholds the teacher's skills assume)."""
    if shape == BOLT:
        az = float(R[2, 0])
        if abs(az) < math.sin(math.radians(20)):
            return LYING
        if az < -math.cos(math.radians(10)):
            return STANDING
        return TILTED          # leaning on the fixture, or any other tilt (head up or down)
    if shape == NUT:
        return FLAT if abs(float(R[2, 2])) > math.cos(math.radians(25)) else ON_EDGE
    return FLAT


def rotation_from_axis(shape: str, axis: np.ndarray, yaw: float = 0.0) -> np.ndarray:
    """Body rotation for a source that knows the axis (bolt: toward the head; nut/washer: either face) and, for
    a nut, the yaw of a flat normal. The roll of a bolt about its axis is irrelevant to the skills."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    if shape == BOLT:
        ref = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        y = np.cross(ref, a)
        y /= np.linalg.norm(y)
        return np.column_stack([a, y, np.cross(a, y)])
    x = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    x = x - (x @ a) * a
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0, 0]) - a[0] * a
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(a, x), a])


# ---------------------------------------------------------------- truth
class TruthSource:
    """Fills FastenerState from the in-process engine (a `TabletopCell` after `reset`). Every step, exact."""

    inhand_reliable = True     # it measures a held part exactly (a camera source does not: leave it unset)

    def __init__(self, cell, goals_from: str = "task"):
        """goals_from: "task" (the engine task's goals, exact) or "planner" (the instruction planner on the true
        part list, as the submission will run it)."""
        self.cell = cell
        self.env = cell.env
        self.hints: list[tuple[int, str, str]] = []
        env = self.env
        self._kit = {n: env._parts[n].part.part_id for n in env.part_body}
        spec = env.task.fixture_spec
        if spec is None:
            try:            # sim only (TruthSource); guarded so the judge-time copy never needs the engine
                from rc_engine.tasks.fixture import FIXTURE_SPEC as spec  # type: ignore
            except ImportError as exc:
                raise RuntimeError("TruthSource needs the simulator engine (rc_engine)") from exc
        mm = 0.001
        fp = env.fixture_pose
        # observation frame (robot base frame) like the judged request: world minus the base_link position
        try:
            self._base = np.asarray(env.data.xpos[env.model.body("base_link").id], float).copy()
        except (KeyError, AttributeError):
            self._base = np.zeros(3)
        b = self._base
        self._fixture_spec = spec
        self._fixture = FixtureState(fp.x - b[0], fp.y - b[1], fp.yaw, float(spec["block"]["top_z"]) * mm - b[2],
                                     (spec["block"]["x"][0] * mm, spec["block"]["x"][1] * mm),
                                     (0.5 * spec["footprint"][0] * mm, 0.5 * spec["footprint"][1] * mm))
        self._seats = {sid: SeatState(sid, s.kind, np.array(s.xy, float) - b[:2], float(s.top_z) - b[2], float(s.floor_z) - b[2],
                                      float(s.yaw), float(s.diameter), float(s.chamfer), float(s.across_flats),
                                      float(s.flat_normal_yaw), tuple(s.half), s.intended_part)
                       for sid, s in env.seats.items()}
        self._goals = [GoalState(g.part, g.seat or "", g.on or "", getattr(g, "pose", "") or "")
                       for g in env.task.goals]
        self._ordered = bool(env.task.ordered)
        self.plan_notes: list[str] = []
        if goals_from == "planner":
            self._goals, self._ordered = self._planner_goals()

    def _planner_goals(self) -> tuple[list[GoalState], bool]:
        try:            # sim only (TruthSource with goals_from="planner"); guarded for the judge-time copy
            from rc.planner.fastener_planner import plan
        except ImportError as exc:
            raise RuntimeError("TruthSource planner goals need the repo's rc.planner") from exc
        s = self.observe(0)
        names = list(s.parts)
        plist = [{"kit": s.parts[n].kit_id, "shape": s.parts[n].shape, "pos": tuple(s.parts[n].pos),
                  "material": s.parts[n].material or None, "pose": s.parts[n].cls()} for n in names]
        sxyz = {k: (st.xy[0], st.xy[1], st.top_z) for k, st in self._seats.items()}
        instr = getattr(self.env.episode, "instruction", "") or ""
        p = plan(instr, plist, sxyz)
        self.plan_notes = list(p.notes)
        goals = []
        for g in p.goals:
            if g.dest.startswith("on:"):
                goals.append(GoalState(names[g.part], "", names[int(g.dest.split(":")[1])]))
            elif g.dest.startswith("over:"):
                goals.append(GoalState(names[g.part], g.dest.split(":", 1)[1]))
            else:
                goals.append(GoalState(names[g.part], g.dest))
        # a bolt into a hole that a washer of this plan lies over rests on that washer
        over = {g.seat: g.part for g in goals if g.seat and s.parts[g.part].shape == WASHER}
        for g in goals:
            if g.seat in over and s.parts[g.part].shape == BOLT and not g.on:
                g.on = over[g.seat]
        return goals, bool(p.ordered)

    def observe(self, step: int) -> FastenerState:
        env = self.env
        parts = {}
        for n in env.part_body:
            p, R = env.part_pose(n)
            if p[2] < -0.1:           # parked clutter (world z), not in this episode
                continue
            kit = self._kit[n]
            parts[n] = PartState(n, kit, np.asarray(p, float) - self._base, np.asarray(R, float), classify(KIT[kit].shape, R),
                                 1.0, step, getattr(env, "materials", {}).get(n, ""))
        return FastenerState(step, env.task.task_id, parts, self._seats, self._fixture, self._goals,
                             getattr(self, "_ordered", bool(env.task.ordered)),
                             table_z=-float(self._base[2]))      # world table top is z = 0 in both engines

    def hint(self, event: str, part: str, step: int) -> None:
        self.hints.append((step, event, part))
