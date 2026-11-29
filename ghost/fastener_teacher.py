# Vendored from rc/oracle/fastener_teacher.py by tools/build_teacher_submission.py --sync. Do not edit here.
"""Privileged-state teacher for the fastener tasks (work item B).

A scripted expert that reads the true part, seat and fixture poses from the in-process engine every step and
drives the arm with joint deltas through the official step boundary. It can never be submitted (the judge sends
no true poses). Uses:

1. demonstration data for learned policies (record with `tools/teacher_fastener.py record`),
2. diagnosis: what the teacher solves, a camera policy's failures are perception; what it can't, are skills,
3. coverage of every part x seat combination of the parts package (hidden tasks).

    from rc.sim.tabletop_env import TabletopCell
    from rc.oracle.fastener_teacher import run_episode
    res = run_episode(TabletopCell(render=False), "bolt_and_nut_to_fixture", seed=3, nudge=True)
    res["success"], res["score"], res["steps"]

Skills (all closed-loop on true state, re-planned from the live state after every attempt):
  bolt lying     -> top-down shank grasp near the head
  bolt standing  -> top-down coaxial grasp of the shank (tray goals) or side grasp (hole goals)
  bolt leaning   -> side grasp from the open side of the fixture face
  nut flat       -> top-down grasp across a pair of flats (high on the nut for pockets)
  nut on edge    -> tip it flat with a push, then as flat
  washer         -> top-down grasp across the outer diameter
  place          -> move the *part* (measured in the hand) to its seated pose: tray (lying along the tray, or
                    standing), hole (head up, released with the pads clear of the block top), pocket (flats
                    aligned mod 60 deg, released on the floor)
Engine specifics live in `fastener_engine.py`.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from dataclasses import replace as _dc_replace
from typing import Any, Callable, Iterator

import numpy as np

from .fastener_geom import STEP_SAFE, exp_rot, frame, rot_err, rot_z
from .fastener_safety import contact_excess, govern, path_safe, servo_filter_step, snap_speed, violation
from .fastener_state import HOLE, KIT, POCKET, TRAY, WASHER, FastenerState, Hint, StateSource

DOWN = np.array([0.0, 0.0, -1.0])
# Size by touch. Pad gap (m, from the gripper reading through the engine's free-motion calibration) while squeezing
# each kit at a full close, per grasp kind; sim engine, `tools/teacher_touch_cal.py` (repeatable to 0.1 mm). The
# 2F-140 linkage gives under load, so the gap reads well under the true width; the M12 nut reads like an empty close.
TOUCH_GAP: dict[tuple[str, str], float] = {
    ("bolt_m16x50", "shank"): 0.00281, ("bolt_m24x70", "shank"): 0.01378, ("bolt_m30x100", "shank"): 0.02021,
    ("bolt_m16x50", "head"): 0.01427, ("bolt_m24x70", "head"): 0.03150, ("bolt_m30x100", "head"): 0.04580,
    ("nut_m12", ""): -0.00023, ("nut_m16", ""): 0.00870, ("nut_m20", ""): 0.01793, ("nut_m24", ""): 0.02541,
    ("nut_m30", ""): 0.03622, ("nut_m36", ""): 0.04605,
    ("washer_m12", ""): 0.00405, ("washer_m16", ""): 0.01350, ("washer_m20", ""): 0.02185, ("washer_m33", ""): 0.04981,
}
SIM_EMPTY_READING = 0.073       # gripper reading at a full close on nothing (engine; the real 2F-140 reads ~0.01)
# The real UR12e cell's gripper stops ~0.05 lower on the same part (w3joe/reality-check-dataset v3.0, full closes:
# M30 nut 0.308 vs sim 0.358, M30 shank 0.203 vs 0.255, M33 washer ~0.40 vs 0.446; notes/REAL_DATA_CHECK.md)
REAL_READING_OFFSET = -0.05
UP = np.array([0.0, 0.0, 1.0])

Action = tuple[np.ndarray, float]


QUICK_GRASP_PARTS = ("bolt_m24x70", "bolt_m30x100", "nut_m24", "nut_m30", "nut_m36")


class Dropped(Exception):
    """The held part left the hand during a carry (the pads closed on nothing)."""


class GraspMemory:
    """(grasp_memory) The grasp cells that failed on ONE part: a cell is the estimate xy quantised to `cell_xy` plus
    the grasp variant (approach yaw index, offset steps along the pads' width, hover index). A failed cell blocks the
    same variant within `nbr` cells of it. `pick` returns the first variant of VARIANTS that is neither blocked nor
    invalid. Pure data, no robot: the teacher records into it and asks it what to try next."""

    # variants in the order they are tried: (yaw index, offset steps, hover index). Index 0 is the plain grasp. The
    # yaw index is a turn about the approach axis (a nut: the next pair of flats, a bolt: the pads swapped, a washer:
    # a quarter turn); offsets slide the grasp along the rotated pads' width (both axes once yaw turns).
    VARIANTS = ((0, 0, 0), (0, 1, 0), (0, -1, 0), (1, 0, 0), (1, 1, 0), (1, -1, 0), (2, 0, 0), (2, 1, 0),
                (2, -1, 0), (0, 2, 1), (0, -2, 1), (1, 2, 1), (1, -2, 1))
    BASE = (0, 0, 0)

    def __init__(self, cell_xy: float = 0.01, nbr: int = 0):
        self.cell_xy, self.nbr = float(cell_xy), int(nbr)
        self.failed: list[tuple[int, int, str, tuple]] = []
        self.n_fail = 0
        self.levels = 0                     # wide wrist re-looks made (picks the viewpoint of the next)
        self.dead = 0                       # grasps refused because no variant was left at the spot

    def cell(self, xy) -> tuple[int, int]:
        return int(round(float(xy[0]) / self.cell_xy)), int(round(float(xy[1]) / self.cell_xy))

    def blocked(self, xy, variant: tuple, mode: str = "") -> bool:
        cx, cy = self.cell(xy)
        return any(m == mode and v == tuple(variant) and abs(cx - fx) <= self.nbr and abs(cy - fy) <= self.nbr
                   for fx, fy, m, v in self.failed)

    def add(self, xy, variant: tuple, mode: str = "") -> None:
        cx, cy = self.cell(xy)
        self.failed.append((cx, cy, str(mode), tuple(variant)))
        self.n_fail += 1

    def variants(self, n_yaw: int = 3) -> list[tuple]:
        return [v for v in self.VARIANTS if v[0] < n_yaw]

    def pick(self, xy, n_yaw: int = 3, valid: Callable[[tuple], bool] | None = None,
             mode: str = "") -> tuple | None:
        """First variant, in order, that is not blocked at `xy` and that `valid` accepts; None: every one is spent."""
        for v in self.variants(n_yaw):
            if not self.blocked(xy, v, mode) and (valid is None or valid(v)):
                return v
        return None

    def step_kind(self, step: int | None = None) -> str:
        """What the next miss escalates to: a wider wrist re-look, then a different cell, then a different strategy,
        and round again (the kind for escalation step `step`, default n_fail)."""
        k = self.n_fail if step is None else int(step)
        return ("relook", "cell", "strategy")[(max(k, 1) - 1) % 3]


def _mf_on(part: str) -> bool:
    """RC_MULTI_FAST=1 with `part` not listed in RC_MF_OFF."""
    if os.environ.get("RC_MULTI_FAST", "1").strip() != "1":
        return False
    return part not in [t.strip() for t in os.environ.get("RC_MF_OFF", "orient").split(",")]   # final: probe part only


@dataclass
class TeacherConfig:
    v_fast: float = 0.55        # m/s free-space site speed
    w_fast: float = 2.5         # rad/s free-space rotation
    v_near: float = 0.30        # approach speed within a few cm
    v_fine: float = 0.06        # final descent / insertion
    carry_frac: float = 1.0     # joint-space carry speed, fraction of the per-step limits
    carry_frac_bolt: float = 1.0    # same with a bolt in the hand (heavy brass bolts slip)
    release_wait: int = 2       # steps holding still after opening, before backing off
    transit_z: float = 0.30     # site height above the table for carrying parts over the scene
    hover: float = 0.05         # pre-grasp height above the grasp pose
    pad_table_clear: float = 0.003   # pad tips this far above the table when grasping
    preshape_margin: float = 0.022   # pre-grasp pad gap: part width + this
    release_margin: float = 0.012    # release gap: part width + this
    max_attempts: int = 6
    head_grasp: bool = True     # lying bolt to a hole: grasp the hex head (release closer to the seat)
    head_grasp_low: bool = True      # head grasp with the pads' lower edge at the bearing face ...
    head_grasp_low_max_len: float = 0.055   # ... for short (light) bolts only: the M24 slips on the head strip
    head_grasp_low_gap: float = 0.001
    head_grasp_max_len: float = 0.08 # ... only for bolts up to this length (m)
    # (flag, default off) release height of the M30x100 into its 35 mm bore: held by the shank (45 mm below the head)
    # the pads must stay above the block, so the bolt is let go ~61 mm above its rest and moves 2-3 mm in xy while it
    # falls through the bore (sub13 camera: Q 0.45-0.49, 85% of reps under 0.95). Grasp it by the head like the
    # shorter bolts (no low-pad variant: tested, no better): let go ~30 mm above its rest. With the flag off
    # head_grasp_max_len stays the limit.
    head_grasp_long: bool = True  # sub16: on (#226, M30 bolt-in-bore +2.38 [+0.30,+4.43])
    head_grasp_long_len: float = 0.105   # m: bolts up to this length (the M30x100) when the flag is on
    look_steps: int = 0
    # speed port (flags, default off = unchanged). hover_look_n > 0: camera sources hold the grasp-hover look this many
    # steps instead of 12 (the source's first wrist look lands on the next update; its follow-up look, 8 steps later,
    # is dropped so it cannot fire with the fingers over the part). The descent re-reads the estimate anyway.
    hover_look_n: int = 0  # speed-port: off (bolts-only 3 steps: b&n -8 steps but 2 tray/wide first-grasp miss loops)
    hover_look_first_only: bool = False   # hover_look_n only on a part's first attempt with no failed grasp
    hover_look_shapes: str = "bolt"   # speed-port: bolts only; comma list of part shapes hover_look_n applies to ("" = every shape)
    # carry_blend: carry_to rises only carry_blend_rise above the grasp and comes down to carry_blend_drop over the
    # approach pose (instead of up to transit_z and back down at v_near), when the straight joint line between those
    # two poses is clear (held part over table / fixture, robot vs scene, safety box); else the plain carry.
    carry_blend: bool = False
    carry_blend_rise: float = 0.10
    carry_blend_drop: float = 0.08
    # approach_blend: go_high (empty hand to the next grasp hover) the same way: rise approach_blend_rise, one joint
    # line to approach_blend_drop over the hover pose when it is clear; else the plain rise / across.
    approach_blend: bool = False
    approach_blend_rise: float = 0.08
    approach_blend_drop: float = 0.06
    # pocket_probe3: centre a nut in its hex pocket from THREE wall contacts (flat normals 120 deg apart) instead of
    # four (two axes both ways): a_k . d = h_k - r' for k = 1..3 has the unknown wall distance r' (clearance minus
    # the contact lag) as a third unknown, exact for flat walls.
    pocket_probe3: bool = True  # speed-port: on
    # orient_time_w > 0: orient_part also prices the carry TIME, this much per rad of the largest joint change (the
    # joint-space carry is as long as its largest joint move: a pi turn of wrist 3 alone is ~68 steps at the step
    # limit, and the plain cost weighs wrist 3 at 0.2 x 0.15 per rad). Only re-ranks within the site-z window.
    orient_time_w: float = field(default_factory=lambda: 0.6 if _mf_on("orient") else 0.0)   # RC_MULTI_FAST: 0.6
    # release_open_clear > 0: release() stops waiting on the opening pads once their gap is the part's width + this
    # (clear of it on both sides) instead of until the fingers stop moving (up to 15 steps), then holds n_wait as before
    release_open_clear: float = 0.0
    # insert_two_phase > 0: a bolt going into a hole is aligned with its tip 30 mm above the top face, then descends
    # at v_fine (3 mm a step) all the way. With this: v_near down to the tip this far above the top face (settled),
    # then the watched v_fine descent as before (first try only; rim retries unchanged).
    insert_two_phase: float = 0.0
    insert_pre_h: float = 0.030   # bolt to a hole: tip this far above the top face for the align and the watched descent
    # descend_settle: the grasp descent waits for the live joints within this of the command (rad; 0.002 before)
    descend_settle: float = 0.002
    # bore_probe_skip_kits: comma list of bolt kit ids whose (v1) bore probe is skipped when the bolt goes straight into a
    # bore (no washer under it). b&n camera A/B: the M16 probe costs ~50 steps for no quality (bore_probe=0 there:
    # -53 steps, +0.0 pts), but all-bolt bore_probe=0 lost points on the multi-goal pack.
    bore_probe_skip_kits: str = "bolt_m16x50"  # speed-port: on
    # post_place_hold_last: the 6-step hold after a placement (the engine ends a rep 6 steps after its goals are met)
    # only when no other goal is still open; with other goals left it buys nothing
    post_place_hold_last: bool = True  # speed-port: on
    # verify_skip_clean: no verify look after a bolt-in-hole / nut-in-pocket placement whose insertion went in on the
    # first try (no stall, no search) while other goals are still open (a missed seat still gets the watchdog's
    # re-look once the rest is done)
    verify_skip_clean: bool = False
    # step_safe > 0: per-joint step cap (rad) for the teacher's own moves and the governor, instead of STEP_SAFE
    # (0.92 x 0.05). The engine clamps at 0.05; e.g. 0.049 makes every joint-limited move (wrist turns) ~6% shorter.
    step_safe: float = 0.0  # speed-port: off (old_ss A/B: -0.14 pts, 3 new washer-on-bolt failures)
    # approach_line: go_high with an empty hand that is already high (>= 0.15 m over the table): one straight Cartesian
    # line to approach_line_drop above the next hover pose instead of rise / across at transit_z / down, when IK
    # along it (8 samples) is clear of the table / fixture and inside the safety box
    approach_line: bool = False
    approach_line_drop: float = 0.04
    phantom_bolt_reach: bool = True   # sub7b-build: on. camera: a released-in-bore bolt seen further than its length + 2 cm
                                      # from the seat is a phantom (trust the placement, no re-grasp)
    comply_gain: float = 0.5    # insertion descents follow sideways deflection of the wrist (0 = off)
    pocket_comply: float = 0.5  # the same for a nut going into its pocket
    align_tol_hole: float = 0.0004    # in-hand servo over a hole: stop within this (m)
    align_tol_pocket: float = 0.0004  # ... over a pocket
    align_steps_pocket: int = 20
    flat_align_steps: int = 10        # washer over a hole: servo steps at the release height
    verify_steps: int = 6       # camera sources: wrist above the seat after a release, hint("verify"), wait
    # seatcheck_v1 (camera sources, default off): the VERIFY look also asks perception for its learned seated /
    # near-miss / empty verdict on the wrist view (hint "verify_sc"; state.extra["seat_filled"][seat]). p_seated above
    # seatcheck_accept = placed, no re-attempt; below seatcheck_retry = not placed, whatever the estimate says
    seatcheck: bool = True  # sub11n: on (#172);
    seatcheck_accept: float = 0.9
    seatcheck_retry: float = 0.03   # PR #104 had 0.1: false rejects at p 0.06-0.09 on sub10
    # seatcheck_through=False: no verdict on a seat that a bolt-through-washer goal uses (the washer over the bore and
    # the bolt through it): that layout was held out of seatcheck_v1's training families and reads as empty
    seatcheck_through: bool = False
    # seatcheck_mouth=False: a washer over a bore that it barely covers (outer diameter <= bore + both chamfers + 4 mm,
    # e.g. M20 over the M16 bore) looks like the open bore when seated: its 'not seated' verdicts are ignored
    seatcheck_mouth: bool = False
    tilted_to_hole: str = "side"    # a leaning bolt going to a hole: "push" it over first (then the lying head
                                    # grasp), or "side" (side grasp, turned head-up in the air)
    push_nut_depth: float = 0.004   # on-edge nut: pad tips this far below its top edge while pushing
    push_nut_fwd: float = 0.02      # push this far past the nut's centre plane (+ half its thickness)
    stand_grasp_frac: float = 0.45
    relook_push: bool = True    # camera sources: wrist re-look at a part before pushing it over (a far estimate)
    relook_h: float = 0.14      # site height above the part for that look (m)
    onedge_reacquire: bool = True     # camera sources (#121): after an on-edge nut push, wrist-look at the predicted
                                      # landing spot (pivot + (t + af) / 2 along the push), then further along the push;
                                      # not found at either: skip the goal this round (no grasps at the stale spot)
    onedge_reacq_far: float = 0.03    # second look this far past the predicted landing spot, along the push (m)
    # topple port (#7): each off by default, on only after its paired A/B
    # push_fold_look: after an on-edge nut push, no separate wrist look(s) at the landing spot: the 'expect' hint
    # (predicted landing xy) rides on the next grasp's own hover look, which then matches the nut near that spot
    push_fold_look: bool = False   # off: on top of push_quick +0.03 [-0.03, +0.10] (n=864), null
    # push_quick: pushes close the fingers on the way to the start pose (not standing still), start 18 mm (not 30)
    # short of the part, lift 6 cm (not 8) and hold 4 steps (not 10) after the push
    push_quick: bool = True   # on: census 27 families x 2 profiles x 16 seeds, two fresh seed sets, n=1728 paired:
                              # +0.47 [+0.22, +0.73] (90% boot), -4.7 steps, successes 1690 -> 1697, no stops
    # topple_prepass: multi-goal tasks: every push (on-edge nut, standing bolt to a hole) before the first placement
    topple_prepass: bool = False   # off: +0.08 [-0.13, +0.32] (n=864), null
    # laydown_spots: lay_down's landing spot from a fixed candidate list: 9 / 6 / 12 cm from the part, at 0, +-30 ..
    # +-120 deg off the free direction, >= 7 cm from the other parts, >= 4 cm from the fixture footprint, inside
    # x 0.35..0.85 / y -0.48..0.35; none: toward (0.62, -0.28) at 8..20 cm; none again: the old 7 cm free direction
    laydown_spots: bool = False    # off: -0.03 [-0.20, +0.10] (n=864), 1 success lost, null
    centre_nut: int = 0  # speed-port: 0 (was 2: the pocket probe centres the nut by touch anyway; b&n -70 steps)
                            # camera sources, nut to a pocket: extra squeezes, wrist turned 60 deg each (each
                                # halves the in-hand error along the pad width, which one squeeze leaves unknown)
    centre_washer: int = 1      # washer over a hole / onto a bolt: one extra squeeze at 90 deg (exact)
    centre_drag_nut: float = 0.00075    # in-hand offset the last squeeze leaves along the pads, per turn sign
    centre_drag_washer: float = 0.00055
    centre_open: float = 0.022          # pad gap over the part width while turning between squeezes
    touch_check: bool = True    # size check by touch: the closed pad gap must match the goal part's size (sim
                                # platform only; on the real gripper it logs, see grip_selftest)
    touch_tol: float = 0.0035   # |gap - expected| beyond this, and nearer another kit's reading: wrong part
    # issue #77: TOUCH_GAP is measured at a FULL close, but small parts (M12 nut, M12/M16/M20 washers) are closed
    # soft (#43): the pads stop at the commanded gap, so the reading is the soft target, not the kit's squeeze gap
    # (sim, correct part: M12 nut 12.4 mm vs table -0.2; M12 washer 16.5 vs 4.1; M16 washer 22.5 vs 13.5). Every
    # M12 nut / M12 / M16 washer grasp was then 'put back' as a bigger kit and the goal skipped (0 pts on camera).
    touch_soft_model: bool = True    # under a soft close expect max(soft target + touch_soft_offset, TOUCH_GAP)
    touch_soft_offset: float = 0.0005   # reading above the soft target gap (sim: +0.38..+0.57 mm)
    soft_hold_check: bool = True     # engine gripper, soft-closed small part: held = the reading stops above the soft
                                     # target (sim: held +0.38..+0.57 mm, empty +0.00 exactly); the full-close band
                                     # passes an empty soft close as held, so misses and carry drops went unseen
    soft_hold_min: float = 0.00005   # reading above the soft target that counts as a part between the pads (m). Empty
                                     # reads +0.00 exactly; a SMALLER part than the label (M12 washer under an M16
                                     # target) reads only +0.10 mm, which 0.15 mm called a miss (camera loops, #77)
    # eval-profile census (issue #116): a nut read flat but really on edge is closed across its thickness or across its
    # face, so its reading looks like a smaller or a bigger nut ("touch reads nut_m36 (44.9 mm), not nut_m30: put
    # back ... goal skipped"). With touch_onedge, a reject that a wanted nut held on edge explains (and no part of the
    # measured size is in the scene) puts it down and pushes it over along the axis the pads give, then grasps again.
    touch_onedge: bool = False       # sub8-build: off, superseded by touch_v2
    touch_onedge_max: int = 2        # such pushes per part before the plain reject applies
    touch_onedge_tol: float = 0.003  # around the on-edge readings (thickness hold; face hold up to across corners)
    # census #116 (v4_01 tray M24, both seeds 0 pts): the only bolt in the scene, read 31.5 mm on a shank grasp = its own
    # HEAD reading, is rejected as an M30 shank and the goal skipped. With touch_head_keep, a bolt reject for a tray
    # goal that the wanted kit's other hold (head vs shank) explains within touch_tol, with no other bolt perceived,
    # keeps the part (a lone bolt cannot be a decoy bolt).
    touch_head_keep: bool = False
    # touch_v2 (hc-touch, engine sweep on true state, tools/teacher_touch_cal.py-style logs, 2 cases left after #86):
    #  1. a nut held on edge / tilted reads across its thickness or corners (M30 15.6 mm 'M20', M24 10.7 'M16', M20
    #     5.9 'M16', M30 44.9 'M36'): the right nut was put back and the goal skipped. Those reads fall BETWEEN the
    #     kits' own readings (>1 mm off any), a flat decoy reads its own to ~0.2 mm. Such a first read now puts it back, pushes it at on-edge height along the pad axis (tips it if on edge, passes over a flat
    #     one) and grasps again; only a second disagreeing read rules it out.
    #  2. under a soft close every part at least as big as the target reads the target, so a bigger decoy passed
    #     (M20 for the M16 washer: 'decoy washer_m20 in tray'): the right part reads target +0.24..+0.58 mm on true
    #     state (up to +0.93 on camera re-grasps), the M20 under the M16 target +1.32..+1.44 (pads squeezed further
    #     past first contact). Over touch_soft_big: the next bigger kit. (M33 under the M20 target, +0.80..+1.00,
    #     overlaps the right part's camera range: not caught.)
    #  3. a reject with no other candidate on a one-goal task keeps the part (skipping scores 0 there anyway).
    touch_v2: bool = True            # sub8-build: on
    touch_soft_big: float = 0.0011   # soft-close reading above the soft target that means a bigger part (m; camera
                                     # re-grasps of the right M20 washer read up to +0.93 mm, so not 0.7)
    touch_exact: float = 0.001       # a first disagreeing read this close to another kit's own reading is that kit
                                     # (a flat decoy reads its table value to ~0.2 mm): no re-grasp, reject at once
    # on-edge nut recovery (sweep b1: on-edge goal nuts ~45% of the points lost; 10/39 succeed). Camera sources only.
    # onedge_abort: the wrist look at the grasp hover re-classifies a nut that step 0 read FLAT as ON EDGE
    # (ONEDGE_FIX outline fit), but the flat-nut grasp carried on and closed on it: the pads roll the hex onto its
    # flats, touch reads the right size, and the nut is carried on edge to its pocket (stalls on the lead-in to the
    # step limit: v4_16 / v4_17 s31004, v4_32). Abort that grasp at the hover and push the nut over first (at most
    # onedge_abort_max times per part; a nut already pushed flat by force_flat is grasped as is).
    onedge_abort: bool = True        # sub9-build: on (#146)
    onedge_abort_max: int = 1
    # onedge_tray_keep: a touch reject that the wanted nut held ON EDGE explains (touch_onedge_axis) for a TRAY goal:
    # it is the right nut and any orientation counts in the tray, so carry it (lowered by the on-edge height) instead
    # of putting it down, pushing it over and grasping it again (~150 steps; the push can send it out of view).
    onedge_tray_keep: bool = False
    # onedge_grasp (#168): a small nut (across flats <= onedge_grasp_max_af: M12, M16, M20) read ON EDGE with a TRAY
    # goal is grasped on edge, the pads across its thickness (closing along its axis, no 60 deg turns), instead of
    # being pushed over (any orientation counts in the tray). The M12 never tips (two pushes, ~150 steps), then the
    # flat-nut grasp 'as is' closes 60 deg off its axis and its soft-close target (AF - 6 mm = 12 mm) is wider than
    # the 10.8 mm thickness: misses at the right spot and carry drops (loss audit, nut grasp-miss loops).
    # At most onedge_grasp_max such grasps per part, then the push path as before.
    onedge_grasp: bool = True  # sub12n: on (#175);
    onedge_grasp_max_af: float = 0.0305
    onedge_grasp_max: int = 2
    touch_keep_only: bool = False    # a touch reject with no other candidate of that kit keeps the part (best
                                     # size match) instead of skipping the goal. Off: a decoy in a seat zeroes the
                                     # whole rep, a skipped goal loses only that goal
    ordered_retry: bool = True       # sub7-build: on. (#78) ordered tasks: a blocking goal whose part touch or a suspect estimate
                                     # ruled out is retried next round with those verdicts cleared (and a touch
                                     # reject with no other candidate kept on that retry), not parked on
    grip_selftest: bool = True  # camera sources: close once in the air during the first transit (empty reading,
                                # closing time -> sim or real gripper)
    lock_kit: bool = True       # camera sources: a part keeps the kit size of its first confident reading
    rim_tries_cam: int = 5      # camera sources: bore-rim offsets before laying the bolt down for a re-grasp
    # issue #48, camera sources: a bolt that cannot be inserted is laid down and re-grasped with no bound (the M30x100
    # repeats it to step 1200). laydown_cap > 0: after that many lay-downs of one part, place_hole first tries (a) a
    # release up to laydown_lift_max higher when the down-pose check fails, (b) a bore-rim search out to rim_wide_cam;
    # if the bolt still has to be laid down, the other goals go first (the part is retried once per later round).
    laydown_cap: int = 2        # 0 = off (unbounded lay-downs, the previous behaviour); sub4-build: on (2)
    laydown_lift_max: float = 0.016
    rim_wide_cam: float = 0.006
    through_top_from_seat: bool = True    # sub4-build: on. bolt through a washer over a hole: the washer's top from the seat (block
                                          # top + thickness), not its camera z (a table-height z -> no insert pose)
    lying_rest_tilt: bool = True    # camera sources: a lying bolt rests tilted head-up on its wider head (M16 4.6,
                                    # M24 4.9, M30 4.6 deg), not level at the head's radius: aim and fix the hand
                                    # frame on that pose (off: level axis, the hand frame is ~4.7 deg off; #69)
    lean_deg: float = 33.0      # camera sources: a 'standing' bolt next to a block face leans this far on it
    lean_face_reach: float = 0.045  # ... centre at most this far out from the face
    plan_soft_s: float = 0.6    # orient_part search: keep the best pose found once past this (s, per call)
    plan_hard_s: float = 2.0    # ... and stop searching past this, found or not
    plan_step_s: float = 0.0    # all orient_part searches of ONE control step (one /act) share this much wall clock
                                # (several calls in one step each had their own plan_hard_s: 3.8-4.2 s single /act
                                # calls on the official runner); 0 = per-call bounds only (the previous behaviour)
    plan_min_s: float = 0.25    # ... but every call still gets this much, so it can find a checked pose
    # End-game release (regression hunt sub2 -> sub4): a part still in the hand when the episode's step budget runs
    # out scores 0 (not at rest), while the same part let go on the rim of its seat earns its doneness point. When the
    # next insertion retry could not finish before the budget, let go where it is instead.
    endgame_release: bool = True
    step_budget: int = 1200     # the judged control-step budget per repetition
    endgame_steps: int = 170    # one stalled retry (~130 steps) + the release (~25) + margin
    endgame_hold_steps: int = 15    # ... and in any phase: a part still held this close to the end is let go
    pocket_probe: bool = True   # (sub4 candidate) camera sources: centre the nut in its pocket by touching three walls (probe_pocket)
    probe_v: float = 0.02       # probe slide speed (m/s)
    probe_lag: float = 0.003    # live wrist this far behind the command along the probe = wall contact (m)
    probe_stall_frac: float = 0.3   # ... or its per-step advance under this fraction of the commanded, twice
    probe_overrun: float = 0.002    # command may run this far past `reach` while waiting for the stall (m)
    probe_reach_extra: float = 0.004  # probe travel beyond the nominal clearance (m)
    probe_lift: float = 0.001   # part lifted this far while probing (m)
    probe_debug: bool = False   # log every probe's (command, live) travel in the trace
    stale_push: bool = False    # camera sources: after a nut push, a look that still puts it at the pre-push spot is
                                # stale: no second push; the nut is grasped flat where the first push lands it (b&n:
                                # a second push at the empty spot moved the aim another 36 mm: 4 of 11 failures)
    trust_probed: bool = False  # camera sources: a part the bore / pocket probe found between its seat's walls and that
                                # was let go right after is placed; a later look that puts it elsewhere is a phantom
                                # (b&n: the verify look moves a seated M16 away, the teacher re-grasps a phantom,
                                # and the ordered latch never starts the nut: 6 of 11 failures in 48 camera reps)
    # issue #127 (placement precision, camera census on sub6): the probe finds the seat centre in LIVE wrist
    # coordinates (the contacts), but then moves the COMMAND by that offset; the joint servo holds the live wrist
    # ~0.6 mm off its command at rest (gravity + the held part's contact), so the part is let go ~0.6-0.9 mm off the
    # centre the walls gave (truth path too). live_servo_*: after the probe's move, servo the live wrist onto the
    # probed centre (live0 + d) before letting go. Bore = bolts in holes, pocket = nuts in hex pockets.
    live_servo_bore: bool = False
    live_servo_pocket: bool = True     # sub8-build: on
    live_servo_tol: float = 0.00015   # stop within this of the probed centre (m, xy)
    live_servo_steps: int = 8         # at most this many control steps
    live_servo_gain: float = 0.8
    bore_probe: bool = True     # (sub4 candidate) camera sources: centre a bolt in its bore by touch before letting go
    # bore_probe_v2 (#150, Devin 2; default off): the bore probe above is gated on tip_z < top - 0.02, which a bolt never
    # reaches (the bores are shallower than 20 mm), so it never runs. v2: any in-bore depth, every state source, and
    # probe rounds repeated (max 5) until the correction is < 0.5 mm, stopping when a correction grows (oscillation).
    bore_probe_v2: bool = True  # sub16: on, narrow (M16 through-washer only; Opus +2.74 [+1.70,+4.05])
    bore_probe_v2_kits: str = "bolt_m16x50"  # sub16       # comma list of bolt kit ids v2 applies to ("" = every bolt); others keep v1
    bore_probe_v2_rounds: int = 5      # probe rounds at most (each ~20-30 steps)
    bore_probe_v2_through_only: bool = True  # sub16   # v2 only for a bolt going through a washer laid over its bore
    fixture_corr: bool = True   # ... and shift every later seat by the fixture offset that reveals
    fixture_corr_max: float = 0.012   # larger offsets are not believed (m)
    goal_step_cap: int = 450      # (flag, default off; steps, e.g. 450) a goal whose first two attempts took longer than
                                # this returns once, so the other goals are tried before its later attempts
    lean_topdown: bool = True   # (flag, default off) a leaning bolt whose side-grasp pose the arm cannot reach is gripped
                                # from straight above instead (then laid down / carried as any side-held bolt)
    probe_gate: float = 0.0  # sub16: off (LOO +0.43 [+0.03,+0.82]; audit #1 stale-seat gate)    # (flag, default off; m, e.g. 0.005) camera sources: a bolt whose bore probe finds no wall,
                                # or a bore centre further than this from the camera's, is not in its bore (64+16 b&n
                                # reps: every seated bolt probed <= 2.8 mm; the two beside the bore: no wall, 11.2 mm):
                                # not let go there and counted as placed, but laid down and grasped again from a fresh look
    # audit #1 (flag, default off): the gate measured the probed axis against the seat captured at do_goal time minus
    # the fixture offset learned since, so an offset learned by this very insertion was counted twice (a 4.5 mm camera
    # error read as 9 mm: a seated bolt laid down). On: gate against the seat read fresh from the state (the learned
    # offset applied once), at probe_gate_learned when this insertion just learned the offset, and a rejected attempt
    # aims the next one at the probed bore centre instead of the identical aim.
    probe_gate_fresh: bool = False
    probe_gate_learned: float = 0.010   # m: the gate with probe_gate_fresh when this insertion learned the offset
    # issue #183 (flag, default off): substitute() may only try a part labelled the measured kit or the wanted one
    # (the label-swap cases); never the nearest same-shape size. That fallback seated the washer_m16 decoy for 'the
    # largest washer' when the washer_m20 grasp stalled (s6_11 s9710421: decoy in the tray zeroes the rep).
    sub_size_guard: bool = True  # sub14: on (#184, no harm, removes the nearest-size decoy fallback)
    revisit_goals: bool = True  # after the first pass, come back to unmet goals while steps remain
    # issue #80, camera sources: a plan ordered only by weak sequencing ("A, then B"; planner order_cue == "weak") is a
    # SOFT order: goals still go in the stated order, but a goal that comes back unmet (stuck: misses, lay-downs, touch
    # skip, budget) no longer blocks the later goals; the next round returns to it. Strong cues keep the hard order.
    soft_then: bool = True       # sub8-build: on
    # loss audit #8b (flag, default off), camera sources, 2-goal ORDERED task. (1) A part the step-0 look missed drops its
    # goal from the plan (planner note "no nut for ..."), so the goal that is left goes first (8 of 31 order violations in
    # 291 sweep reps; 18 more reps lost the dropped goal outright): before any goal, full re-detection and a re-plan
    # (the source's "replan" hint), at most ordered_look_max looks. (2) Under a soft order the later goal used to go
    # first whenever the first goal came back unmet, also when its part had not moved from its step-0 spot: full
    # re-detection, verdicts cleared and the first goal again, at most ordered_look_max times per goal.
    ordered_look_first: bool = True  # sub13: on (#176);
    ordered_look_max: int = 2
    ordered_look_unmoved: float = 0.02   # the part counts as unmoved within this of its step-0 xy (m)
    ordered_look_h: float = 0.22         # wrist height over the table for the survey looks (m)
    ordered_survey_max: int = 4          # at most this many wrist looks for a missing goal part, after the tripod look
    # blindspot_survey (flag, default off): the same missing-goal survey for UNORDERED plans too, with the step-0 blind
    # spot as the first fixed look after same-kind candidates. Step-0 census (b4/b5, det_op_v1): 12 goal parts with ZERO
    # visible pixels in every camera, all wide-profile, all in x 0.84-0.91, y -0.30..-0.50 (out of every frame, or the
    # left one's view blocked).
    blindspot_survey: bool = True  # stack-15: on (12 unseen-part scenes 1/12 -> 11/12, others bit-identical)
    blindspot_xy: tuple = (0.875, -0.40)
    # audit #3 (flag, default off), camera sources, UNORDERED plan with a mention the step-0 look found no part for
    # (plan_missing > 0): the re-plan above ran only for ordered plans, so a nut hidden at step 0 and seen later was
    # never planned. On: after each goal attempt, the source's "replan" hint (a full re-detection and a re-plan, no arm
    # motion), at most replan_unordered_max times; goals it adds join this round. Survey looks stay ordered-only.
    replan_unordered: bool = False
    replan_unordered_max: int = 3
    push_max_unchanged: int = 2 # pushes that leave a part's reported state unchanged before grasping it as is
    # grasp-miss loops (hc-loop; camera sources; all off = the previous behaviour)
    miss_refutes_push_pred: bool = True   # sub7b-build: on. a grasp that missed while aimed at a pushed nut's predicted landing spot
                                          # refutes that prediction: aim at the camera's estimate from then on
    suspect_unseen_rescan: bool = False   # two misses at one spot and the wrist re-look there sees nothing new (the
                                          # estimate's stamp did not move: the miss knocked the part out of view):
                                          # one full re-detection from the start pose (#103's rescan) before 'suspect'
    ordered_skip_stuck: int = 0           # ordered task: after this many rounds in a row that left a goal's part
                                          # 'suspect' at the same spot (the identical plan failing again), do the
                                          # later goals too instead of parking (0 = off: never skip ahead)
    head_catch_shank: bool = True     # a head grasp that closed on the shank is kept (as a shank grasp)
    head_miss_fallback: bool = True   # after a missed head grasp, grasp that bolt by the shank (wider band)  # lying bolt to stand in the tray: pad centre this far from tip to bearing face
    # real-arm safety box (contestants/SAFETY.md, fastener_safety.py): every step is governed before it is sent
    safety: bool = True         # off: the behaviour before the safety box (protective stops on the new engine)
    flange_vmax: float = 0.50   # m/s predicted flange speed cap (the engine stops at 0.6; servo tracks within ~3 %)
    box_margin: float = 0.01    # m, joint origins kept this far inside the safety-box planes
    joint_margin_deg: float = 2.0   # J1 / J3 kept this far inside their ranges
    snap_tol: float = 0.05      # rad a joint may trail the command beyond the servo lag (contact) before the
                                # command backs off toward the live pose (0 = off); a release would snap the flange
    snap_v: float = 0.30        # m/s the stored servo error would add to the flange speed on release (fastener_safety.
                                # snap_speed) before the same back-off; the cap also drops to 0.55 - that (0 = off)
    soft_steps: int = 10        # ... and the next steps run at soft_vmax
    soft_vmax: float = 0.15
    servo_guard: bool = True    # #137: model the engine's servo setpoint filter (fastener_safety.servo_speed) and keep
                                # the flange speed the servo will drive (feed-forward + setpoint error / tau, i.e. a
                                # contact-held error released) under servo_vmax while nothing is held (a held part
                                # pressed into a contact stays with snap_tol / snap_v). False = the governor before #137
    servo_vmax: float = 0.65    # m/s of that first-order model, which reads ~1.3-1.6x the engine's peak (no inertia):
                                # the three #137 stops read 0.81-1.14 one step before, free motion at 0.5 m/s 0.46-0.51
    servo_floor: float = 0.0    # m/s: the servo-model guard never slows a step under this commanded flange speed
    small_grasp_min_gap: float = 0.003  # washers and nuts under 20 mm across: any reading above this is a hold
    soft_close_depth: float = 0.008  # thin washers: close to a gap this far under the OD (a full squeeze flips
                                     # it onto its edge between the pads); 0 = close fully. #166: 0.002 holds the
                                     # ring across its diameter instead of on its edge (fewer carry slips; camera
                                     # A/B on sub10 in the PR); 0.001 squeezes it out, 0.003-0.004 still pinch the edge
    soft_final_depth: float = 0.002  # sub12n: on (#167); (flag, default 0 = off; m, e.g. 0.002) a thin washer caught by the soft close
                                    # and passed by the touch-size check (both at the calibrated soft_close_depth
                                    # readings): re-grip to this far under the OD for the lift and the carry, across
                                    # the diameter instead of on the edge (the 8 mm pinch slips out in the carry)
    soft_final_centre: bool = False  # ... first centre it with one 90-deg squeeze (on the table)
    soft_final_open: float = 0.003   # ... pad gap over the OD the pads open to before the re-close (m)
    # issue #193 (flag, default off): after the re-close, test-lift 6 mm and re-check the hold (a slipping re-grip shows the pads closing in). A bad re-grip slips
    # at once; caught here the ring falls back flat, and the part is never re-gripped again (the calibrated pinch is
    # carried instead). Uncaught, the first drop happens mid-carry and poisons the scene (truth sweep: v4_42 s7002
    # and b1_010 s7002 loop to the step limit).
    soft_final_test_lift: bool = True
    soft_close_nut: float = 0.006     # nuts under 20 mm across (M12): the same partial close; a full close
                                      # squeezes the M12 nut out of the pads (sim: gap reads 0, 0/6 grasps)
    thin_washer_lift: float = 0.0068  # how far a thin washer rides up the pads when they close (in-hand frame)
    carry_frac_small: float = 0.45  # carry speed for thin washers (< 4 mm) and nuts under 20 mm across: a light
                                    # part pinched on its edge is flung out of the pads at full speed
    # self-correction (camera sources; all off = the previous behaviour). See notes/TEACHER_CORRECTIONS.md.
    ladder: bool = True         # sub7-build: on. never park while goals are unmet and steps remain: full re-look, then other grasps
    ladder_min_left: int = 90   # ... stop escalating with fewer steps than this left (park for the success hold)
    order_skip_left: int = 320  # ordered task, an earlier goal still unmet with fewer steps left: do the later goals
                                # anyway (an order violation costs only the completion that is out of reach by then;
                                # each later goal placed adds its progress point, score.py incomplete_score)
    hold_check: bool = True     # sub7-build: on. carry: the pads closing past the part's width (it slipped out) stop the carry at once
    hold_check_margin: float = 0.03   # gripper-reading units below the grasp's own reading that count as a slip
    insert_search: bool = True  # sub7-build: on. rim / lead-in stall: coarse rings spaced at the seat's capture radius (bore chamfer
                                # 8 mm, pocket lead-in 4 mm) out to ~12 mm before giving up, and the seat offset a
                                # successful search reveals shifts every later seat (camera fixture error)
    search_line: bool = False   # ... bolts held from the side: first along the one line a pivot in the pads can move
                                # the tip (the approach direction), 6 / 12 / 18 mm each way
    search_learn: bool = True   # ... that last part (off: search only; the offset can include a hand-frame error)
    # (flag, default off) release precision, washer over a hole (the largest low-Q washer cell, M33 over the bores).
    # Let go from the full opening (washer width + release_margin, 6 mm a side) the ring is still ~4 mm (truth) to
    # ~10 mm (camera, stale wrist bias) above the block, lands tilted and slides, and the engine's success hold starts
    # on the first sample inside the 2 mm height tolerance, mid-settle: sub13 camera, bias off, 33 of 48 M33 placements
    # are height-limited. Crack the pads open to the ring's outer diameter + release_guide_gap first: it drops flat
    # between them, centred on the hand, and they keep it there for release_guide_wait steps while it settles; then
    # the normal full opening and back-off (so a washer that is not the last goal still gets its retreat).
    # staged_release (crack, rise 1 cm, then open; measured -3.7) is a different thing: the pads never rise here.
    # Camera A/B: notes in the PR. Only the hole path of _place_flat (a washer over a standing bolt is #169's).
    release_guided: bool = True  # sub16: on (#224, washer over bore +2.26 legacy bias)
    release_guide_gap: float = 0.0015    # m of pad gap over the ring's outer diameter in the first opening
                                         # (truth lab: 1.25-2 mm best, 0.7 mm and less pinches it, 2.5 mm and more loses it)
    release_guide_wait: int = 3          # steps held there before the full opening
    # (flag, default off) M20 over the M16 bore: the pads come down on the block with the ring still ~13 mm above it
    # and the hand stalls with its command up to 31 mm below the live wrist (sweep: 45 of 60 low-Q M20 cases, truth
    # state too). Opening the pads releases that stored error: the hand drops onto the ring and shoves it (position
    # 2-4 mm, tilt 3 deg). Pull the command back to the live pose (no preload), pads still closed, then open.
    release_unload: bool = True  # sub16: on (#225, +0.64 on top of #224)
    release_unload_min: float = 0.003    # m: only when the live wrist is this far from its command
    staged_release: bool = False    # washers and nuts under 20 mm: crack the pads open, rise 1 cm, then open fully
    staged_crack: float = 0.003     # ... pad gap over the part width for the first opening (m)
    # tray_quick (botanical's ledger: 3-step release + no retreat on a tray goal that is not the last, 5 cm pick
    # lift before the cruise): one flag, default off
    tray_quick: bool = True
    tq_open_wait: int = 3           # release hold steps on the quick tray release (the plain value is 6)
    tq_retreat: float = 0.0         # m: back-off after the quick release (0 = none, the next pick lifts from here)
    tq_lift_h: float = 0.05         # m: pick lift before cruising toward the tray (the plain path rises to transit_z)
    # washer forms on a camera source (issue #155; all off = the code path is unchanged)
    wob_tip_look: bool = False  # stack-11: off (SUB28 hidden 3 65.67 vs SUB23 70.02 with it off).  was on: on: the step-0 side-camera depth of a standing bolt can be ~3 cm off (cov3 s2214002 truth: 28 mm); the close look finds it within 2 mm  # washer onto a standing bolt, camera: an empty-hand wrist look at the standing bolt
                                # before the washer pick (with the washer held it hides the tip); the placement aims at
                                # that look's axis while later estimates stay within wob_look_keep of it, and skips the
                                # in-hand look over the tip
    wob_look_keep: float = 0.10    # accept the empty-hand look's axis while later estimates stay within this (was 12 mm; truth: step-0 depth errors of 28 and 56 mm, the look within 2 mm; a base moved > 3 cm cannot score anyway)
    wob_press: bool = True  # sub13b: on (#169, gated by wob_max_bolt_len);     # washer onto a standing bolt: after the release, the pads (closed to the shank + 6 mm)
                                # straddle the shank and press the washer down to the bearing face (PR #84 port: a washer
                                # let go tilted binds part-way down the shank). A rep ends 6 steps after its goals are
                                # met, so this only acts when the washer did NOT reach the face
    # (flag) washer onto a standing bolt: the descent and release per shank length (truth replay, cov3 s2214001 with
    # wob_tip_look: aligned 0.6 mm over the tip, the descent's sideways admittance (comply_gain, up to 6 mm) walked the
    # washer 5 mm off the axis before the tip, it landed on the tip, knocked the bolt 17 deg and jammed 20 mm up the
    # shank at 28 deg). On: no admittance over a shank (a standing bolt deflects instead of guiding), and let go
    # wob_rel_short above the bearing face on a short shank (sliding the whole shank held lands it against one side)
    # or with the washer wob_rel_thread onto a long one (carried further it rubs and drags the bolt). False = unchanged.
    wob_rel_port: bool = True
    wob_rel_comply: float = 0.0      # admittance gain over the shank with wob_rel_port (comply_gain is the off value)
    wob_rel_short: float = 0.015     # m: washer centre this far above (bearing face + half thickness); < 0 = as before
                                     # (+2 mm). Camera A/B (M16, 96 paired reps): 0.008 +7.8, 0.015 +10.5, 0.022 +9.5,
                                     # 0.030 +7.8 over the 045688c base; admittance kept on (0.5) erases it (-1.2)
    wob_rel_thread: float = -1.0     # m: long shank, washer centre this far below the tip; < 0 = as before (carried
                                     # down the shank). Camera A/B 29 Nov (det_op_v1, 3300000-19): 0.004 lost 22-30
                                     # points on M33-over-M30 (the camera tip height is not good to 4 mm); 0.015 -5.6,
                                     # 0.030 / 0.060 null
    wob_rel_long: float = 0.075      # m: shanks longer than this are "long"
    wob_rel_guided: bool = False     # ... and let go through the guided crack (release_guided) over the shank too
    wob_rel_unload: bool = False     # ... and pull the command back to the live wrist first (release_unload)
    wob_rel_pady: float = 0.0        # m: the descent over the shank shifts the site this far along -tool Y (sim pads
                                     # are asymmetric: a gripped part sits ~0.68 mm along tool +Y of the grasp pose)
    # rr-team ports from FHL-08/reality_check_brain datagen/expert.py (their 95.66 scripted build), all default off:
    # wob_tip_drop (RC_WOB_TIP_DROP, m, < 0 = off): let the washer go with its centre this far above the shank tip and
    # let it slide down the shank (their _washer_onto_bolt, 0.008), instead of the v_fine descent over the shank.
    wob_tip_drop: float = field(default_factory=lambda: float(os.environ.get("RC_WOB_TIP_DROP", "-1") or -1))
    # wash_ring_close (RC_WASH_RING_CLOSE, m, 0 = off): washers 4 mm and thicker also close to (OD - this), not fully
    # shut (theirs: 0.003, "a full close lets the pads ride up and over the rim"). Thin ones keep soft_close_depth.
    wash_ring_close: float = field(default_factory=lambda: float(os.environ.get("RC_WASH_RING_CLOSE", "0") or 0))
    # tray_no_settle (RC_TRAY_NO_SETTLE=1): no wait for the joints to settle at the bottom of a tray placement before
    # the pads open (their RC_TRAY_PLACE_SETTLE=0, part of the tray fast set: 148.6 -> 128.4 steps on their side).
    tray_no_settle: bool = field(default_factory=lambda: os.environ.get("RC_TRAY_NO_SETTLE", "1").strip() == "1")
    # quick_grasp_settle (RC_QUICK_GRASP_SETTLE, steps, 0 = off): heavy parts (their QUICK_GRASP_PARTS: M24 / M30 bolts,
    # M24+ nuts) wait at most this many steps for the joints to settle at the bottom of the grasp descent (their
    # RC_TRAY_PICK_SETTLE=4 instead of 25; light parts keep the full wait: "knocked or dropped by a faster descent").
    quick_grasp_settle: int = field(default_factory=lambda: int(os.environ.get("RC_QUICK_GRASP_SETTLE", "0") or 0))
    wob_low_release: bool = False   # washer onto a standing bolt, camera: aim the descent lower by the washer's in-hand
                                    # height bias (census 28 Nov: the held washer sits 7-10 mm above the in-hand model, so
                                    # it was let go 10-15 mm above the bearing face and landed cocked on the head); a
                                    # washer that bottoms out early stalls and is let go there (the stall rule)
    wob_low_dz_thin: float = 0.006
    wob_low_dz_thick: float = 0.008
    wob_skip_inhand_look: bool = True  # sub13b: on (#169, gated by wob_max_bolt_len);  # washer onto a standing bolt, camera: no wrist look at the bolt with the washer
                                        # held over it (the washer hides the tip; that look can move the aim by cm)
    wob_max_bolt_len: float = 0.055     # wob_skip_inhand_look / wob_press act only on standing bolts this short or shorter
                                        # (M16x50: the held washer hides its tip and the look moved the aim 17 mm; on the
                                        # tall M24x70 / M30x100 the look helps and a press can topple the bolt: hl1
                                        # M33-on-M30 reps stalled; 0 = no gate)
    wob_settle_steps: int = 12      # ... with the in-hand look skipped (this flag or wob_tip_look): hold still this many
                                    # steps over the tip instead (the held washer stops swinging), then settle the joints
    # wob_quick (RC_WOB_QUICK=1, default OFF = bit-identical): washer onto a standing bolt, step trim. With the in-hand
    # look skipped, hold wob_quick_settle steps over the tip instead of wob_settle_steps and align wob_quick_align
    # steps instead of 10; let go with a ramp (pads cracked wob_quick_crack past the ring for wob_quick_ramp steps,
    # then the full opening) and wait wob_quick_wait steps instead of release_wait before the back-off.
    wob_quick: bool = field(default_factory=lambda: os.environ.get("RC_WOB_QUICK", "1").strip() == "1")
    wob_quick_settle: int = 2
    wob_quick_align: int = 3
    wob_quick_crack: float = 0.003
    wob_quick_ramp: int = 3
    wob_quick_wait: int = 2
    press_seat: bool = False    # after a bolt is let go in its bore: closed pads press its head press_depth down
    press_depth: float = 0.0015
    # (flag, default off) loss audit #6, camera sources: the same press, only where it can seat the bolt: the head
    # sinks into the bore's chamfer (small heads: the seat's mouth is wider than the head's corners) or rests on a
    # washer. A large head resting on the flat face is never pressed. Slow (press_chamfer_v) over the last few mm,
    # and not after press_chamfer_max_step. Measured NOT positive (282 pairs, 0 stops): it improves the bolt's position
    # (public b&n 0.49 -> 0.25 mm, Q .982 -> .999) but the wrist has to turn from the side hold to straight down and
    # back (+35 steps per b&n rep): b&n -0.52 [-0.74, -0.29]. A bolt that is the LAST goal never gets the press (the
    # episode ends 6 steps after the release), and M30 heads rest on the flat face (sink 0): the audit's M30 case is
    # untouched. Stays off.
    press_chamfer: bool = False
    press_chamfer_v: float = 0.015          # m/s over the press stroke
    press_chamfer_depth: float = 0.0015     # past the expected head top (m)
    press_chamfer_min_sink: float = 0.0005  # the head sinks at least this far into the chamfer (m)
    press_chamfer_max_step: int = 850       # no press later in the episode than this step
    # head_press (seat-port a, default off): a head-gripped bolt going straight into its bore (no washer) is let go
    # with the pads' lowest corner head_press_clear above where the seated head's top will be (it drops about a
    # head height), then, with no back-off and no sideways move, the pads close to head_press_close and press the
    # head head_press_depth past its seated top within the engine's 6-step success hold (a part touching the robot
    # is not 'released', so the hold restarts after the press): the head's corners settle on the chamfer and the
    # bolt stands plumb and centred. Kits in head_press_kits only; a multi-goal task only when this bolt is the
    # last goal in execution order and every goal is a bolt into a hole; never with a bigger bolt within
    # head_press_bigger_r of the seat.
    # Camera A/B (seat-port, s3500000-15 x public + eval profile, 12 bore families): M24 -0.01 [-0.26, +0.24]
    # (n 384), M24 + M16 -0.03 [-0.27, +0.21] (n 432): null, kept off. Truth traces: the closing pads catch the
    # falling head or drag it off-axis; a later press lands after the 6-step hold has latched.
    head_press: bool = False
    head_press_kits: str = "bolt_m24x70"   # comma or '+' separated kit ids
    head_press_clear: float = 0.004     # m: pads' lowest corner over the seated head top at release (2 mm: the closing pads drag the head)
    head_press_open: float = 0.008      # m: release gap over the head's across-flats
    head_press_rel_steps: int = 2       # steps of pad opening (the head drops clear) before the pads close
    head_press_close: float = 0.010     # m: pad gap for the press
    head_press_over: float = 0.0        # m: optional first stage, pads this far over the seated head top (0 = none)
    head_press_v: float = 0.10          # m/s press stroke: the touch must come before the 6th settled step
    head_press_depth: float = 0.003     # m: press stroke past the seated head top
    head_press_hold: int = 4
    head_press_bigger_r: float = 0.06   # m: no press with a bigger bolt this close to the seat
    # btw_inhand_z (seat-port b): M30x100 gripped by its head going through a washer: shift the camera-frozen
    # held-part offset this far along the site z (approach) axis once per grasp (0 = off). Camera, paired,
    # deterministic, cov_bolt_through_washer s3500000-63 public + eval profile: +1.3 mm +0.83 [-0.03, +1.67] (n 128,
    # public +1.43 [+0.22, +2.61]), 0 new failures, 0 stops; -1.3 mm -1.86, +2.0 mm -1.34, +2.6 mm -4.14 (n 64 each).
    btw_inhand_z: float = 0.0013
    # m30_lone_low (seat-port #3, flag): the M30x100 into its bore, when it is the only bolt among the plan's goals
    # and goes straight in (no washer): head grasp with the pads' lower edge head_grasp_low_gap over the bearing face
    # (the head_grasp_low pose, otherwise short bolts only), let go with the pads m30_low_clear over the block top,
    # a gentle release (open to the head's corners + m30_low_rel_gap, back off m30_low_retreat straight up, then
    # open over m30_low_open_steps steps).
    # Camera A/B (paired, deterministic, s4100000-31 x public + eval profile, cov_bolt_m30_hole / v4_15 /
    # cov_bolt_nut_washer): the rival's low grasp + 2 mm release -1.47 [-2.73, -0.16] (n 272), the release style
    # alone -0.28 (the 6-step hold latches before the back-off matters). Releasing HIGHER with our head grasp wins:
    # pads 9 mm over the block (was 4) +4.62 [+3.21, +6.14] (s4100400-31, n 192) and on fresh seeds s4100500-31
    # +4.74 [+3.47, +6.12] (n 192, 0 new failures, 4 rescues, 0 stops); 2 mm -1.60, 0.5 mm -2.94, 6 mm +3.14,
    # 12 mm +3.32, 15 mm +2.87. Shipped: m30_lone_low with m30_low_grasp off and m30_lone_clear 9 mm.
    m30_lone_low: bool = True
    m30_low_grasp: bool = False     # parts of m30_lone_low (A/B components): the low head grasp ...
    m30_low_gentle: bool = True     # ... and the gentle release (m30_low_clear applies with the low grasp)
    m30_lone_clear: float = 0.009   # m30_lone_low without the low grasp: pads this far over the block (0 = 4 mm)
    m30_low_clear: float = 0.002
    m30_low_rel_gap: float = 0.006
    m30_low_retreat: float = 0.03
    m30_low_open_steps: int = 4
    # shank_inhand_y (flag, 0 = off): M30x100 held by the shank into a bore: held-part offset this far along site y.
    # Camera A/B s4100000-31 (n 192): +0.68 mm +0.44 [-0.27, +1.37], -0.68 mm -0.01: null, off.
    shank_inhand_y: float = 0.0
    verify_seat: bool = True    # sub7-build: on. an insertion that never dropped in is not 'placed' on the hand's estimate alone: the
                                # cameras must see it in the seat, else the goal is re-opened
    # audit #13 (flag, default off): a lay-down for a re-grasp let go through release(), which recorded it in `placed`;
    # do_goal then spent the verify look on it, _verify_seat (on a stale _insert_stalled) set the lay-down pose aside
    # in _reopened, and the next grasp miss restored it as 'placed' (_misread): the goal counted done with the bolt
    # on the table. On: a lay-down is not recorded in `placed`, do_goal skips the hold / verify look / seat check
    # after it (and undoes a seat offset this insertion learned, as _verify_seat's re-open did), and
    # _insert_stalled is reset at the start of every placement.
    laydown_not_placed: bool = True  # sub19: on (audit #13 A/B +0.55 [-0.17,+1.68], rescues a b&n eval stall)
    # watchdog (issue #46): the engine ends a repetition HOLD_STEPS (6) steps after every goal is met, so a teacher
    # still being stepped some steps after it parked knows that some goal is NOT met. Instead of idling to the step
    # limit: wrist re-look at every goal's seat, re-open the goals the fresh look does not confirm (own placement no
    # longer trusted; if every goal looks fine, re-place the tightest one: a near miss), retry with a changed strategy,
    # each goal on a soft step budget, then park and check again
    watchdog: bool = True        # sub8-build: on
    wd_hold: int = 10           # steps parked before concluding the episode is still running (> HOLD_STEPS)
    wd_step_limit: int = 1200   # the engine's step limit (MAX_STEPS)
    wd_min_left: int = 150      # no new pass with fewer steps left (a cut-short re-place can knock a part out)
    wd_passes: int = 6
    wd_goal_budget: int = 450   # steps on one goal before moving on to the next (at an attempt boundary, hand empty)
    wd_budget_main: bool = False    # the same budget in the first rounds (before any park)
    wd_search: float = 0.03     # m: re-look viewpoint offset for a part whose grasps missed (0 = off)
    wd_sanity: bool = True      # camera sources: drop part estimates below the table (keep the last plausible one)
    # speed lane (loss audit #4): looping episodes spend ~27% of steps re-measuring unchanged scenes. look_cap > 0:
    # at most this many full perception looks per goal part per round (the grasp-hover tracking look, a pre-push
    # relook, a seat verify, a watchdog search look, the washer-base look); past the cap the teacher acts on the
    # estimate it already has instead of paying 6-12 held steps (plus the approach motion) for the same picture.
    look_cap: int = 3  # sub14: on (#181, +0.7 [0.0,+1.6]);           # 0 = off (unbounded, the previous behaviour)
    # wd_replace_max > 0: a forced near-miss re-place of a part whose residual is unchanged (< wd_replace_tol) from
    # when it was last picked counts as futile; after this many futile picks the part is left as-is, and with no
    # candidate left the watchdog parks for good (s6_11 s9710421: the same part re-placed every 16 steps at a
    # constant 112.6 mm residual to the step limit).
    wd_replace_max: int = 0     # 0 = off (unbounded re-places, the previous behaviour)
    wd_replace_tol: float = 0.005   # residual change under this counts as unchanged (m; above re-look noise)
    # non-Markov grasp memory with diversified retries (hc-grasp-memory; flag, default off, camera sources only).
    # Deterministic loops: the grasp misses, the estimate is marked suspect at the same spot, and the same failing
    # grasp repeats to step 1200. On: each part remembers the grasp CELLS that failed (estimate xy quantised to
    # gm_cell_xy, the approach yaw bin and side, the grasp offset along the pads' width, the hover height; a failed
    # cell masks gm_nbr cells around it, as in non-Markov bin picking). A miss (closed empty, dropped on the lift or
    # in the carry) escalates in this order: (1) a wrist re-look from a viewpoint gm_relook_r away (a wider search
    # than wd_search), (2) a DIFFERENT cell: the next unblocked variant of the grasp (offset, another yaw or side),
    # (3) a different strategy: nudge the part and look again, or lay a standing bolt down / swap head and shank for
    # a lying one; then (1)-(3) again. A cell that failed is never executed again (a grasp that has no unblocked
    # variant left is not made); the memory is cleared when the goal is met. Nothing changes until the first miss.
    grasp_memory: bool = True  # sub19: on (PR #249, +0.50 [-0.08,+1.20], 3 rescues / 0 losses, zero-miss reps bit-identical)
    # (flag) washer pick next to the fixture (truth diag 29 Nov, M33 onto a standing M30, seeds 3300200-223: every
    # first-pick miss of a correctly located flat M33 had its centre 31-52 mm outside the fixture footprint, i.e. the
    # rim 1-22 mm from the 115 mm block face, with the pads closing along the face normal: the outer pad lands on the
    # block. Grasp memory turned the yaw only after 3-4 offset misses, and a parallel close then grasped it). On: a
    # washer whose centre is within its radius + wash_wall_clear outside a footprint edge closes along that edge.
    # Only for a washer going onto a standing bolt (fresh A/B 4200000+, CPU: on every washer pick it rescued one
    # tray rep and lost one bolt-through-washer rep; on the washer-on-bolt picks 1 rescue, 0 new failures).
    wash_wall_yaw: bool = True
    wash_wall_clear: float = 0.035
    gm_shadow: bool = False         # measurement only: record the failed cells and count grasps that land in one,
                                    # change nothing (the base arm of an A/B, to count the repeats grasp_memory removes)
    gm_cell_xy: float = 0.01        # m, quantisation of the estimate xy
    gm_nbr: int = 0                 # extra neighbouring cells masked around a failed cell (0 = exact 1 cm cell)
    gm_offset: float = 0.008        # m, grasp offset along the pads' width per variant step (bolts: <= 12% of the length)
    gm_relook_r: float = 0.05       # m, viewpoint offset on wider follow-up wrist re-looks
    gm_relook_h: float = 0.04       # m, extra height on the first inflated wrist re-look (wider camera footprint)
    gm_relook_radius: float = 0.18  # m, inflated wrist search radius sent to perception after a miss
    gm_nudge: float = 0.02          # m, how far a nudge pushes the part
    # optional action noise (recording recovery data): std of joint-delta noise in rad, probability per step
    noise_std: float = 0.0
    noise_prob: float = 0.0
    noise_burst: int = 6
    # wrist3_short (default off): wrist joint 3 (q[5]) is the per-step limit on a long turn. A bolt is symmetric
    # under 180 deg and a hex nut under 60 deg, so several grasp and place headings hold the part the same way.
    # On: among those headings, take the one whose IK moves q[5] the least, and keep wrist3_margin (rad) to the
    # joint limits. Off: the heading nearest the current wrist orientation (the previous cost).
    wrist3_short: bool = True
    wrist3_margin: float = 0.6
    # relook_no_home (default off): a retry that still cannot see the part returns to the start pose (HOME) and
    # looks with every camera. On: look from relook_no_home_h metres above the part and do not return home.
    relook_no_home: bool = False
    relook_no_home_h: float = 0.19
    # speed-cuts (steps per successful rep; each default OFF = bit-identical; env RC_SPEED_*=1 turns one on):
    #   speed_probe  touch probes (bore / pocket): settle at most 3 steps before each slide (was 10)
    #   speed_centre centre squeeze of a NUT: no 2-step hold after each close, re-open waits at most 8 steps (was 20)
    #   speed_carry  carry_to: rise to transit and come down over the seat at v_fast (not v_near) unless the part
    #                is small or held at its tip
    #   speed_waits  after a bolt / nut placement: hold 2 steps (was 6) before the lift (washers keep 6)
    #   speed_probe_v probe slides at 2x probe_v (2 mm/step); the contact lag / stall tests are unchanged
    #   speed_centre1 one centre squeeze for a nut to a pocket (was centre_nut = 2; the pocket probe centres it after)
    #   speed_look   camera hover look before a grasp: 6 steps (was 12)
    #   speed_verify no verify look after a placement whose touch probe found the seat's walls in this placement
    #                (the part is between them; the probe already set its fixture offset)
    speed_probe: bool = os.environ.get("RC_SPEED_PROBE", "1") == "1"
    speed_centre: bool = os.environ.get("RC_SPEED_CENTRE", "1") == "1"
    speed_carry: bool = os.environ.get("RC_SPEED_CARRY", "0") == "1"
    speed_waits: bool = os.environ.get("RC_SPEED_WAITS", "1") == "1"
    speed_probe_v: bool = os.environ.get("RC_SPEED_PROBE_V", "1") == "1"
    speed_look: bool = os.environ.get("RC_SPEED_LOOK", "0") == "1"
    speed_verify: bool = os.environ.get("RC_SPEED_VERIFY", "0") == "1"
    speed_centre1: bool = os.environ.get("RC_SPEED_CENTRE1", "0") == "1"
    # (flag, default off; env RC_MG_SKIP_VERIFY=1) multi-goal: no verify look after a bolt that dropped into its bore
    # or a nut that seated in its pocket without a stall, while another goal is still unmet, when the hand's own
    # estimate already counts it as placed. Saves the 40-80 step rise to 22 cm over the seat on every non-last goal
    # (sort/multi reps spend 300-480 steps per bolt and run out at 1200); the rounds and the watchdog still re-check.
    # RC_MULTI_FAST (default off; multi-step tasks: washer onto a bolt, bolt through a washer, multi-goal sort).
    # Parts, each switched off by name in RC_MF_OFF (comma list) for ablation:
    #   orient  orient_time_w 0.6: the carry's free roll about the part axis also priced by the largest joint change
    #   probe   the touch bore probe (v2) also for the M30x100 going through a washer, not the M16 only (trace
    #           29 Nov: cov_bolt_through_washer quality 0.19-0.25, limit 'bolt_m30x100 position', no probe ran).
    #           Official-runner pairs vs f59cda0: +4.3 (n 4), +3.2 (n 6), with orient +6.3 (n 6), Q 0.49 -> 0.85,
    #           +55 steps. RC_MF_PROBE_ALL=1 = every bolt (M24 through a washer: 2 pairs, +5.9 and -15.2: open)
    #   order   (also needs RC_MF_ORDER=1) unordered goals of one rank (hole / pocket / tray) in the order of least
    #           hand travel. Not on with the flag: cov2_sort_three_bolts -2.0 / -2.8 (n 4, no step gain) in round 1
    mf_probe: bool = field(default_factory=lambda: _mf_on("probe"))
    mf_probe_all: bool = field(default_factory=lambda: _mf_on("probe")
                               and os.environ.get("RC_MF_PROBE_ALL", "0").strip() == "1")
    mf_order: bool = field(default_factory=lambda: _mf_on("order")
                           and os.environ.get("RC_MF_ORDER", "0").strip() == "1")
    mg_skip_verify: bool = field(default_factory=lambda: os.environ.get("RC_MG_SKIP_VERIFY", "1").strip() == "1")
    # ... only when short of steps: fewer than this many steps left per other unmet goal (0 = always skip). The
    # unconditional skip (0) cut 9 steps/pair but lost quality (the verify look also refreshes the fixture / seat
    # estimates the next goals insert against): 48 multi pairs -0.41 [-0.94,+0.12]
    mg_verify_budget: int = field(default_factory=lambda: int(os.environ.get("RC_MG_VERIFY_BUDGET", "450") or 0))
    # no_stall (RC_NO_STALL=1, default OFF = bit-identical): a free-space move() whose governed command has been ~0
    # for no_stall_n steps while it is still outside its tolerance returns (the same exit as its step cap, earlier).
    # b&n eval s9310000: the elbow sat on the governor's J3 margin (-2.7576 rad), the IK step asked for J3 only, the
    # governor zeroed it: 323 of 869 steps were zero commands waiting for two 200-step caps (go_high, carry_to).
    no_stall: bool = field(default_factory=lambda: os.environ.get("RC_NO_STALL", "1").strip() == "1")
    no_stall_n: int = 4
    no_stall_dq: float = 2e-4     # rad: the largest joint command under this counts as no motion
    # (flag, default off; env RC_TRUST_SEATED=1) camera sources: a bolt in its bore / a nut in its pocket that went in
    # without a stall, was probed between that seat's walls and was let go right after IS seated: one later look that
    # disagrees (the verify look reading a seated bolt as lying; b&n seed 9109: 230 steps of re-grasps at a seated
    # bolt, judged 0.2 mm in its seat) does not re-open the goal. Re-opened only on strong contrary evidence: the
    # seat check says the seat is empty AND a fresh confident estimate puts the part off it, or two off-seat looks at
    # least trust_seated_gap steps apart that agree on where it is (within 3 cm) with no seat check leaning seated
    # (p >= 0.5). A bolt whose kit skips the bore probe counts when let go upright, tip >= 15 mm down its bore.
    trust_seated: bool = field(default_factory=lambda: os.environ.get("RC_TRUST_SEATED", "1").strip() == "1")
    trust_seated_gap: int = 25
    # (flag, default off; env RC_TRUST_SEATED_GEOM=1) a bolt whose confident estimate is not lying, within 10 mm of
    # its bore's axis, with its tip 8 mm or more below the seat top (and its under-head no more than 45 mm below it)
    # is in the bore: done, whatever the look says about its tilt and whether or not this hand put it there. Looser
    # than seat_ok (10 deg, radius + 2 mm), which a noisy estimate of a seated bolt fails.
    trust_seated_geom: bool = field(default_factory=lambda: os.environ.get("RC_TRUST_SEATED_GEOM", "0").strip() == "1")
    # (flag, default off; env RC_PRECISION=1) camera source: per-class corrective offsets of the held part's frame in
    # the site (tool) frame, applied once per grasp when the placement starts, from the truth census of 29 Nov
    # (tools/precision_hooks.py, SUB27 f8985f8, true minus estimated pose at the release, base-z corrected). The pad
    # asymmetry along tool Y is already in pad_mid_y (residual +0.06..+0.13 mm on flat parts), so it is not added.
    # Values in m, "x,y,z" in the site frame; the part is believed this much further along each axis.
    precision: bool = field(default_factory=lambda: os.environ.get("RC_PRECISION", "1").strip() == "1")
    prec_washer_m33: str = ""   # measured in-hand tool x -0.40 +-0.31 mm (n=48), but "-0.0004,0,0" was flat over a hole and
                                # -4.1 on cov_washer_on_bolt (80-pair official A/B 29 Nov): off
    prec_washer_m16: str = "-0.0007,0,0"   # in-hand tool x -0.77 +-0.34 mm (n=4); the shank play is 0.5 mm
    prec_nut_pocket: str = "0.0003,0.0004,0"  # final nut-in-pocket centre, tool frame (+0.27, +0.38) mm (M24 + M30, n=20)
    prec_nut_kits: str = "nut_m24,nut_m30"   # measured kits only (M36 and others unmeasured: unchanged)
    prec_btw_m30: str = "0,0,-0.0008"   # M30 head-gripped through a washer: final tool z -1.10 +-0.70 mm (n=9), measured WITH
                                        # btw_inhand_z +1.3 mm on (the residual after it, not a second correction); y not systematic
    # tray_spread (RC_TRAY_SPREAD=1, default OFF = bit-identical): with two or more tray goals, each part goes to its
    # own slot along the tray's long side (the fixture's y), slot = its index among the tray goals, the layout the
    # goal image shows. Off: every part is lowered at the tray centre, the 2nd / 3rd one onto the first.
    tray_spread: bool = field(default_factory=lambda: os.environ.get("RC_TRAY_SPREAD", "1").strip() == "1")
    tray_spread_frac: float = 0.8     # fraction of the engine's slot offset (keeps parts off the end walls)
    tray_spread_wall: float = 0.004   # m kept between the part's end and the tray wall


def head_grasp_len_limit(cfg: TeacherConfig) -> float:
    """Longest bolt (m) taken by the head. RC_M30_BORE_SHANK=1 (default off) keeps the 80 mm cap.

    An M30x100 held by the head pivots in the pads while the carry turns it upright. v4_15, 5 cm,
    seed 2214000: at the insert the hand frame was vertical and the bolt was 57 deg off it, the tip
    105 mm from the bore. The release left it 167 mm away and the re-grasps missed out the episode.
    """
    if os.environ.get("RC_M30_BORE_SHANK", "0") == "1":
        return float(cfg.head_grasp_max_len)
    if cfg.head_grasp_long:
        return float(cfg.head_grasp_long_len)
    return float(cfg.head_grasp_max_len)


@dataclass
class Trace:
    phases: list[tuple[int, str]] = field(default_factory=list)
    attempts: dict[str, int] = field(default_factory=dict)
    events: list[str] = field(default_factory=list)


class Teacher:
    """One episode's controller. `actions()` is a generator of (joint_delta[6], gripper) for every step."""

    def __init__(self, source: StateSource, robot: "RobotIO", cfg: TeacherConfig | None = None,
                 rng: np.random.Generator | None = None):
        self.src = source
        self.r = robot
        self.cfg = cfg or TeacherConfig()
        self.rng = rng or np.random.default_rng(0)
        self.arm = robot.arm
        try:
            self.arm.step_safe = float(self.cfg.step_safe)     # 0 = STEP_SAFE (reset: the arm may be shared)
        except AttributeError:
            pass
        self.q = robot.q_cmd()
        self._kit0: dict[str, str] = {}
        self._fix_corr = np.zeros(2)          # fixture offset learned by touch (camera sources)
        self._probed_at: dict[str, tuple[int, str | None]] = {}   # part -> (step, seat) of its last successful probe
        self.s: FastenerState = self._observe(0)
        self.grip = 1.0
        self._soft_close: float | None = None
        self._soft_gap: float | None = None
        self.step = 0
        self.trace = Trace()
        self.phase = "start"
        self.held: str | None = None
        self.T_sp: tuple[np.ndarray, np.ndarray] | None = None   # part pose in the site frame (p, R)
        self._noise_left = 0
        self._noise_vec = np.zeros(6)
        self._soft_left = 0
        self._dq_sent = np.zeros((4, 6))      # the last steps sent (servo lag for the governor's contact check)
        self._qf = np.asarray(self.q, float).copy()   # the engine's servo setpoint (servo_guard, #137)
        self.placed: dict[str, tuple[int, np.ndarray, np.ndarray]] = {}
        self.pushed: dict[str, tuple[np.ndarray, np.ndarray]] = {}   # part -> (pose before the push, predicted xy)
        self._pred_refuted: set[str] = set()  # pushed parts whose predicted landing spot a missed grasp refuted
        self._q0 = self.q.copy()                # start pose: the step-0 views (rescan looks from here)
        self._rescanned: set[str] = set()       # parts given their one suspect_unseen_rescan
        self._suspect_step: dict[str, int] = {} # part -> step it was last marked suspect
        self._stuck: dict[str, tuple[int, np.ndarray]] = {}  # goal part -> (rounds in a row suspect, spot)
        self._push_dir: dict[str, np.ndarray] = {}   # part -> horizontal push direction (stale_push)
        self._fold_pend: set[str] = set()   # push_fold_look: pushed nuts no wrist look has seen since the push
        self.force_flat: set[str] = set()     # nuts read on edge after pushes that should have laid them flat
        self._touch_edge: dict[str, int] = {}  # touch_onedge pushes per part
        self._edge_abort: dict[str, int] = {}  # onedge_abort: aborted flat grasps per part
        self._base_look: dict[str, np.ndarray] = {}   # wob_tip_look: standing-bolt axis xy from the empty-hand look
        self._pressed: set[str] = set()               # wob_press: washers already pressed once
        self._grasp_abort: str | None = None   # part whose grasp _grasp_at aborted at the hover (onedge_abort)
        self._held_onedge: str | None = None   # onedge_tray_keep: the held nut is on edge between the pads
        self._oe_grasps: dict[str, int] = {}   # onedge_grasp: on-edge grasps per part
        self._oe_now: str | None = None        # onedge_grasp: the part the current grasp holds on edge
        self._held_onedge_h: float | None = None   # ... site height above the table when it was grasped
        self._lying_ax: dict[str, np.ndarray] = {}    # bolt -> last horizontal head direction seen lying
        self.head_missed: set[str] = set()      # bolts whose head grasp missed once: shank grasp from then on
        self.want_kit: dict[str, str] = {}
        self.touch_kit: dict[str, str] = {}     # part -> kit measured by touch (overrides the source's label)
        self.alias: dict[str, str] = {}         # goal part -> the part that touch says really is it
        self.touch_log: list[tuple[int, str, str, str, float]] = []   # (step, part, kit, grasp kind, gap)
        self.platform = "sim" if self.inhand_reliable else ""   # "sim" | "real" | "" (not measured yet)
        self.empty_reading = SIM_EMPTY_READING
        self._cal_reads: list[float] | None = None
        self.pushes: dict[str, list[str]] = {}  # part -> reported state before each push
        self.miss_spots: dict[str, list[np.ndarray]] = {}   # part -> estimated xy at each missed grasp
        self.suspect: dict[str, np.ndarray] = {}            # part -> xy where its estimate is not trusted
        self._hold_read: float | None = None                # gripper reading right after the lift (hold_check)
        self._insert_stalled: dict[str, bool] = {}          # part -> its last insertion stalled at least once
        self._order_bailed: set[str] = set()                # ordered goals left for the later ones (ladder)
        self._reopened: dict = {}                           # part -> placement verify_seat set aside (one grasp)
        self._misread: set[str] = set()                     # parts whose off-seat look proved a misread
        self._search_resume: dict = {}                      # seat -> pocket search index to resume at (insert_search)
        self._gm: dict[str, GraspMemory] = {}               # grasp_memory: part -> its failed grasp cells
        self._gm_last: tuple | None = None                  # (part, xy, variant, mode) of the grasp that last closed
        self._gm_exhausted: str | None = None               # part whose grasp was refused: every variant had failed
        self._gm_hover_relook: set[str] = set()             # parts whose next hover runs the lvl-0 inflated re-look
        self.gm_stats: dict[str, int] = {"fails": 0, "grasps": 0, "repeats": 0, "variants": 0, "relooks": 0,
                                         "strategies": 0, "exhausted": 0}

    # ================================================================ low level
    @property
    def transit_z(self) -> float:
        """Absolute carry height: every height the skills use is relative to the state's table (kick-off engine:
        base-frame observations with the table at z = -0.187)."""
        return self.s.table_z + self.cfg.transit_z

    def _set_phase(self, name: str) -> None:
        self.phase = name
        self.trace.phases.append((self.step, name))

    def _emit(self, dq: np.ndarray, grip: float) -> Iterator[Action]:
        cfg = self.cfg
        self.last_clean = np.asarray(dq, float).copy()
        fine = self.phase.startswith(("descend", "close", "insert", "release", "lower"))
        if cfg.noise_std > 0 and not fine:      # perturb free-space motion only (recovery data, no jammed parts)
            if self._noise_left <= 0 and self.rng.random() < cfg.noise_prob:
                self._noise_left = cfg.noise_burst
                self._noise_vec = self.rng.normal(0, cfg.noise_std, 6)
            if self._noise_left > 0:
                dq = dq + self._noise_vec
                self._noise_left -= 1
        if cfg.safety:
            q_live, prev = self.r.joint_pos(), np.max(np.abs(self._dq_sent), axis=0)
            excess = contact_excess(self.q, q_live, prev) if cfg.snap_tol > 0 else 0.0
            vsnap = snap_speed(self.q, q_live, prev) if cfg.snap_v > 0 else 0.0
            k = 1.0 if self._soft_left <= 0 else 0.5         # hysteresis: stay soft until well clear
            if excess > k * cfg.snap_tol or vsnap > k * cfg.snap_v:
                self._soft_left = cfg.soft_steps     # held back by a contact: slow down until well clear of it
            vmax = cfg.flange_vmax if self._soft_left <= 0 else min(cfg.flange_vmax, cfg.soft_vmax)
            self._soft_left -= 1
            dq = govern(self.q, dq, vmax, cfg.box_margin, cfg.joint_margin_deg, cfg.step_safe or STEP_SAFE,
                        q_live=q_live, dq_prev=prev, snap_tol=cfg.snap_tol, snap_v=cfg.snap_v,
                        q_filt=self._qf if cfg.servo_guard and self.held is None else None,
                        servo_vmax=cfg.servo_vmax, servo_floor=cfg.servo_floor)
            self._dq_sent = np.vstack([self._dq_sent[1:], np.asarray(dq, float)])
        if cfg.endgame_release and self.held is not None and self._ep_left() <= cfg.endgame_hold_steps:
            # the budget ends in a few steps with a part still in the hand (mid-carry, a retry, a ladder attempt):
            # a held part scores nothing, one let go wherever it is keeps its progress. Stop and open.
            if not getattr(self, "_endgame_open", False):
                self._endgame_open = True
                self.trace.events.append(f"{self.step}: {self.held} still held {self._ep_left()} steps before the end: let go")
            dq, grip = np.zeros(6), 1.0
        if grip <= 0.0 and self._soft_close is not None:
            grip = self._soft_close       # a thin washer: squeeze to a gap under its width, not fully shut
        self.grip = float(grip)
        yield np.asarray(dq, float), float(grip)
        self.q = self.r.q_cmd()      # the commanded target after the (clamped, scaled) step
        self._qf = servo_filter_step(self._qf, self.q)
        if float(np.max(np.abs(self._qf - self.q))) > 0.5:     # the command was resynced: restart the model
            self._qf = np.asarray(self.q, float).copy()
        self.step += 1
        if self._cal_reads is not None:
            self._cal_reads.append(self._reading())
        self.s = self._observe(self.step)
        if self.touch_kit:
            self._apply_touch_kits()
        if cfg.hold_check and self.held is not None and self.phase.startswith("carry"):
            self._check_slip()

    def _apply_touch_kits(self) -> None:
        from dataclasses import replace as _replace
        parts = None
        for n, k in self.touch_kit.items():
            p = self.s.parts.get(n)
            if p is not None and p.kit_id != k and KIT[k].shape == p.shape:
                if parts is None:
                    parts = dict(self.s.parts)       # never edit the source's own state
                parts[n] = _replace(p, kit_id=k)
        if parts is not None:
            self.s = _replace(self.s, parts=parts)

    # ---------------------------------------------------------------- size by touch
    def _reading(self) -> float:
        f = getattr(self.r, "gripper_obs", None)
        return float(f()) if callable(f) else float(self.r.grip_for_gap(self.r.gap()))

    @staticmethod
    def touch_expected(kit_id: str, kind: str) -> float:
        """Sim pad gap while squeezing this kit (TOUCH_GAP), grasp kind "head" or anything else (shank)."""
        k = KIT[kit_id]
        key = (kit_id, ("head" if kind == "head" else "shank") if k.shape == "bolt" else "")
        if key in TOUCH_GAP:
            return TOUCH_GAP[key]
        w = k.across_flats * 2 / math.sqrt(3) if kind == "head" else k.width
        return 1.25 * w - 0.02

    def expected_reading(self, kit_id: str, kind: str) -> float:
        """Gripper reading expected when squeezing this kit on this platform."""
        r = float(self.r.grip_for_gap(self.touch_expected(kit_id, kind)))   # free motion: reading == command
        if self.touch_expected(kit_id, kind) <= 0.0:
            r = self.empty_reading if self.platform == "real" else SIM_EMPTY_READING
        return r + (REAL_READING_OFFSET if self.platform == "real" else 0.0)

    def grip_selftest(self, travel: Callable[[], Iterator[Action]]) -> Iterator[Action]:
        """Run `travel` (a move generator) with the gripper commanded shut, recording the readings; finish the close
        in place if the move was too short. Sets `empty_reading` and `platform`: the engine's gripper reads 0.073
        closed and shuts in ~4 steps, the real 2F-140 reads ~0.01 and takes 13-16 steps (real dataset)."""
        self._cal_reads = [self._reading()]
        try:
            yield from travel()
            reads = self._cal_reads
            if len(reads) < 4 or abs(reads[-1] - reads[-2]) > 0.002 or reads[-1] > 0.2:
                yield from self.gripper(0.0, max_steps=30)
            reads = list(self._cal_reads)
        finally:
            self._cal_reads = None
        r0 = float(np.min(reads[-3:]))
        start = next((i for i in range(1, len(reads)) if reads[i] < reads[0] - 0.01), 0)
        stop = next((i for i in range(start + 1, len(reads)) if abs(reads[i] - reads[i - 1]) < 0.002), len(reads))
        dur = stop - start
        self.empty_reading = r0
        self.platform = "real" if (r0 < 0.045 or dur >= 12) else "sim"
        self.trace.events.append(f"{self.step}: gripper self-test: closed reading {r0:.3f}, {dur} steps -> {self.platform}")

    def touch_expected_now(self, kit_id: str, kind: str) -> float:
        """`touch_expected` for the close just made: under a soft close (small parts, #43) the pads stop at the
        commanded gap unless the part holds them wider, so every kit squeezing under that target reads the target."""
        base = self.touch_expected(kit_id, kind)
        soft = getattr(self, "_soft_gap", None)
        if self.cfg.touch_soft_model and soft is not None and getattr(self, "_soft_close", None) is not None:
            return max(soft + self.cfg.touch_soft_offset, base)
        return base

    def touch_classify(self, name: str, gap: float) -> tuple[str, float, float]:
        """(best kit of this part's shape for the gap, its residual, the current label's residual); sim gaps."""
        cur = self.s.parts[name].kit_id
        kind = getattr(self, "grasp_kind", "") if KIT[cur].shape == "bolt" else ""
        res = {kid: abs(gap - self.touch_expected_now(kid, kind)) for kid, k in KIT.items()
               if k.shape == KIT[cur].shape}
        best = min(res, key=res.get)
        return best, res[best], res[cur]

    def touch_mismatch(self, name: str, want: str) -> str | None:
        """After a successful close: the kit touch says this is, if it is clearly not `want`; else None. Acts on the
        engine's gripper only (the table is the engine's); with the real gripper it only logs."""
        gap = float(self.r.gap())
        kind = getattr(self, "grasp_kind", "")
        self.touch_log.append((self.step, name, self.s.parts[name].kit_id, kind, gap))
        if not self.cfg.touch_check or self.platform != "sim":
            return None
        best, r_best, _ = self.touch_classify(name, gap)
        r_want = abs(gap - self.touch_expected_now(want, kind if KIT[want].shape == "bolt" else ""))
        if self.touch_expected_now(want, kind) < 0.0015 and gap < 0.0015:
            return None                  # too small to tell from an empty close (M12 nut)
        if best != want and r_want > self.cfg.touch_tol and r_best < r_want - 0.002:
            return best
        soft = getattr(self, "_soft_gap", None)
        if self.cfg.touch_v2 and self.cfg.touch_soft_model and soft is not None and \
                getattr(self, "_soft_close", None) is not None and gap - soft > self.cfg.touch_soft_big:
            bigger = [kid for kid, k in KIT.items() if k.shape == KIT[want].shape and k.width > KIT[want].width + 1e-6]
            if bigger:               # squeezed well past first contact: a part bigger than the one wanted
                return min(bigger, key=lambda kid: KIT[kid].width)
        if best == want:
            self.touch_kit[name] = want
        return None

    def _ordered_unblock(self, goal) -> bool:
        """(ordered_retry) Clear what makes do_goal return at once for this goal (touch ruled its part out, a
        suspect estimate, a substitute alias), so the next round tries it again. True if anything was cleared."""
        want = self.want_kit.get(goal.part) or (self.s.parts[goal.part].kit_id if goal.part in self.s.parts else "")
        if not want:
            return False
        shape = KIT[want].shape
        cleared = False
        for n in list(self.touch_kit):
            if self.touch_kit[n] != want and n in self.s.parts and self.s.parts[n].shape == shape:
                del self.touch_kit[n]
                cleared = True
        for n in (goal.part, self.alias.get(goal.part)):
            if n is not None and n in self.suspect:
                del self.suspect[n]
                cleared = True
        if goal.part in self.alias:
            del self.alias[goal.part]
            cleared = True
        if cleared:
            # this goal blocks every later one: on the retry a touch reject with no other candidate keeps the part
            # (the rep scores ~0 parked anyway; a decoy in the seat costs the same)
            self._ordered_keep = getattr(self, "_ordered_keep", set()) | {want}
            self.trace.events.append(f"{self.step}: ordered: {goal.part} verdicts cleared for a retry")
        return cleared

    def touch_onedge_axis(self, name: str, want: str, measured: str) -> np.ndarray | None:
        """A touch reject of nut `want`: the nut's horizontal axis if the reading is what `want` reads held ON EDGE
        (pads across its thickness: axis along the closing direction; across its face, from the across-flats
        reading up to across corners: axis across it), and no other part in the scene is labelled `measured`
        (then a label swap explains it better); else None. Sim gaps (TOUCH_GAP), as touch_mismatch."""
        k = KIT[want]
        if k.shape != "nut" or self.platform != "sim":
            return None
        if any(n != name and p.kit_id == measured for n, p in self.s.parts.items()):
            return None
        gap, tol = float(self.r.gap()), self.cfg.touch_onedge_tol
        off = k.across_flats - self.touch_expected(want, "")       # squeeze offset of this kit (sim pads)
        _p, Rs = self.r.site_live()
        c = np.array([Rs[0, 1], Rs[1, 1], 0.0])                   # pad closing direction (site y)
        if float(np.linalg.norm(c)) < 0.5:
            return None
        c /= np.linalg.norm(c)
        if abs(gap - (k.thickness - off)) < tol:
            return c
        corners = k.across_flats * 2.0 / math.sqrt(3.0)
        if k.across_flats - off + tol < gap < corners - off + 2 * tol:    # sim: M30 corners read ~1.6 mm wide
            return np.array([-c[1], c[0], 0.0])
        return None

    def touch_other_hold(self, name: str, want: str) -> bool:
        """Bolt `want` read on the other hold (head for a shank grasp or shank for a head grasp) within touch_tol, and
        no other bolt in the scene (sim gaps)."""
        if KIT[want].shape != "bolt" or self.platform != "sim":
            return False
        if any(n != name and p.shape == "bolt" for n, p in self.s.parts.items()):
            return False
        other = "" if getattr(self, "grasp_kind", "") == "head" else "head"
        return abs(float(self.r.gap()) - self.touch_expected(want, other)) < self.cfg.touch_tol

    def push_edge_nut(self, name: str, xy: np.ndarray, ax: np.ndarray) -> Iterator[Action]:
        """push_over_nut for a nut touch found on edge at `xy` (pad centre) with horizontal axis `ax`."""
        g = self.s.parts[name].kit
        p = np.array([float(xy[0]), float(xy[1]), self.s.table_z + 0.5 * g.across_flats])
        d = self._free_dir(name, 0.03, [ax, -ax])
        self.pushed[name] = (p.copy(), np.array(p[:2] + 0.5 * (g.thickness + g.across_flats) * d[:2]))
        self.force_flat.add(name)
        top = float(p[2]) + 0.5 * g.across_flats
        yield from self._push(name, p, d, top - self.cfg.push_nut_depth, 0.5 * g.thickness + 0.03,
                              0.5 * g.thickness + self.cfg.push_nut_fwd)

    def substitute(self, goal_part: str, wrong: str, want: str, measured: str) -> str | None:
        """Another part to try for a goal whose aimed-at part measured as `measured` instead of `want`: first the
        part labelled `measured` (two labels swapped), then any other part labelled `want`, then the same-shape
        part nearest in size; never one touch already ruled out or one already in a seat."""
        shape = KIT[want].shape
        cands = []
        for n, p in self.s.parts.items():
            if n == wrong or p.shape != shape or n == goal_part and n == wrong:
                continue
            tk = self.touch_kit.get(n)
            if tk is not None and tk != want:
                continue
            if n in self.placed:
                continue
            rank = 0 if p.kit_id == measured else (1 if p.kit_id == want else 2)
            if rank == 2 and self.cfg.sub_size_guard:
                continue                # a size neither measured nor wanted: the instruction never asked for it
            size = abs(KIT[p.kit_id].width - KIT[want].width)
            cands.append((rank, size, n))
        return min(cands)[2] if cands else None

    def _observe(self, step: int) -> FastenerState:
        """The source's state; with a camera source each part keeps the kit size of its first confident reading
        (seed 107: a pushed M30 nut re-read as an M36 mid-episode, so every grasp of it was judged missed)."""
        s = self.src.observe(step)
        s = self._apply_fix_corr(s)
        if s is None or not self.cfg.lock_kit or bool(getattr(self.src, "inhand_reliable", False)):
            return s
        parts = None
        for n, p in s.parts.items():
            k0 = self._kit0.get(n)
            if k0 is None:
                if p.confidence >= 0.5:
                    self._kit0[n] = p.kit_id
            elif k0 != p.kit_id and KIT[k0].shape == p.shape:
                if parts is None:
                    parts = dict(s.parts)
                parts[n] = _dc_replace(p, kit_id=k0)
        return _dc_replace(s, parts=parts) if parts is not None else s

    def _apply_fix_corr(self, s: FastenerState | None) -> FastenerState | None:
        """Shift the state's seats and fixture by the fixture offset learned by touch (`learn_fixture_offset`)."""
        corr = getattr(self, "_fix_corr", None)
        if s is None or corr is None or not self.cfg.fixture_corr or not float(np.linalg.norm(corr)) > 0:
            return s
        seats = {k: _dc_replace(v, xy=np.asarray(v.xy, float) + corr) for k, v in s.seats.items()}
        fx = s.fixture
        if fx is not None:
            fx = _dc_replace(fx, x=float(fx.x + corr[0]), y=float(fx.y + corr[1]))
        return _dc_replace(s, seats=seats, fixture=fx)

    def hold(self, n: int, grip: float | None = None) -> Iterator[Action]:
        g = self.grip if grip is None else grip
        for _ in range(n):
            yield from self._emit(np.zeros(6), g)

    def gripper(self, g: float, max_steps: int = 25, min_steps: int = 3) -> Iterator[Action]:
        """Command the gripper and wait until the fingers stop moving."""
        last = None
        for i in range(max_steps):
            yield from self._emit(np.zeros(6), g)
            gap = self.r.gap()
            if i >= min_steps and last is not None and abs(gap - last) < 3e-4:
                break
            last = gap

    def site_cmd(self) -> tuple[np.ndarray, np.ndarray]:
        return self.arm.fk(self.q)

    def move(self, target: Callable[[], tuple[np.ndarray, np.ndarray]] | tuple[np.ndarray, np.ndarray],
             v: float, w: float | None = None, grip: float | None = None, tol_p: float = 0.002,
             tol_r: float = 0.02, max_steps: int = 200, settle: float | None = None,
             stop: Callable[[], bool] | None = None) -> Iterator[Action]:
        """Drive the commanded site pose to `target` (a pose, or a callable re-evaluated every step).
        `settle`: also wait until the live joints are within this (rad) of the command."""
        w = self.cfg.w_fast if w is None else w
        g = self.grip if grip is None else grip
        # no_stall: free-space moves only (a contact phase may hold a zero command on purpose), not a timed hold
        # (tol 0: a camera look) and not the end-game hold
        no_stall = self.cfg.no_stall and stop is None and (tol_p > 0 or tol_r > 0) and \
            not getattr(self, "_endgame_open", False) and not self.phase.startswith(
                ("descend", "close", "insert", "release", "lower", "probe", "push", "press", "centre"))
        # no_stall descend arm (same flag): the command reaches the grasp target but the live wrist stays held
        # short (governor zeroing commands, sagging or pinned joints); without this the settle wait spins to
        # max_steps and then closes blind at the wrong height — a certain miss. Bail so the grasp reads as a miss
        # and the existing miss path (suspect / re-look / re-aim) runs instead of burning the cap and closing bad.
        descend_stall = self.cfg.no_stall and stop is None and settle is not None and \
            self.phase.startswith("descend")
        idle = 0
        idle_d = 0
        qerr_best = math.inf
        for _ in range(max_steps):
            p, R = target() if callable(target) else target
            dq, ep, er = self.arm.step_toward(self.q, p, R, v, w)
            if ep < tol_p and er < tol_r:
                if settle is None:
                    return
                qerr = float(np.max(np.abs(self.r.joint_pos() - self.q)))
                still = float(np.max(np.abs(self.r.joint_vel()))) < 0.01
                if qerr < settle or (still and qerr < 5 * settle):   # settled, or stopped against contact/sag
                    return
                held_short = qerr > 2 * settle
            else:
                held_short = False
            if stop is not None and stop():
                return
            yield from self._emit(dq, g)
            sent = self._dq_sent[-1] if self.cfg.safety else dq
            zero_cmd = float(np.max(np.abs(sent))) < self.cfg.no_stall_dq
            if no_stall:
                far = ep > max(tol_p, 0.003) or er > max(tol_r, 0.01)
                idle = idle + 1 if far and zero_cmd else 0
                if idle >= self.cfg.no_stall_n:
                    self.trace.events.append(f"{self.step}: no_stall: move held at {1e3 * ep:.1f} mm / {er:.3f} rad "
                                             f"from its target with a zero command ({self.phase}): move on")
                    return
            if descend_stall:
                # stuck = held short with a zero command AND making no progress toward the command;
                # a healthy settle wait converges every step, so this only fires when genuinely pinned
                if held_short and zero_cmd:
                    if qerr < qerr_best - 1e-4:
                        qerr_best = qerr
                        idle_d = 0
                    else:
                        idle_d += 1
                else:
                    idle_d = 0
                if idle_d >= self.cfg.no_stall_n:
                    self._move_stalled = True
                    self.trace.events.append(
                        f"{self.step}: no_stall: descend commanded at the target but the wrist is held "
                        f"{qerr:.3f} rad short with a zero command ({self.phase}): abort the grasp as a miss")
                    return

    def move_path(self, waypoints: list[tuple[np.ndarray, np.ndarray, float]], grip: float | None = None,
                  tol_p: float = 0.01, tol_r: float = 0.08) -> Iterator[Action]:
        for p, R, v in waypoints[:-1]:
            yield from self.move((p, R), v, grip=grip, tol_p=tol_p, tol_r=tol_r)
        p, R, v = waypoints[-1]
        yield from self.move((p, R), v, grip=grip)

    # ---------------------------------------------------------------- held-part frame
    @property
    def inhand_reliable(self) -> bool:
        """Does the state source measure a held part well (truth)? Perception does not: it may lose or re-assign a
        part hidden in the hand, so the held-part frame is fixed at the grasp from geometry."""
        return bool(getattr(self.src, "inhand_reliable", False))

    def measure_hold(self, name: str) -> None:
        """Fix the held part's pose in the site frame. From the state on the first call after a grasp (snapped to
        the grasp geometry: centred between the pads, a nut or washer axis along the site z, a bolt axis across the
        closing direction, a nut's flats square to the pads); later calls re-measure only if `inhand_reliable`."""
        if self.held == name and self.T_sp is not None and not self.inhand_reliable:
            return
        ps, Rs = self.r.site_live()
        sp = self.s.parts[name]
        pp, Rp = self.pose(name)
        ge = getattr(self, "_grasp_est", None)
        if not self.inhand_reliable and ge is not None and ge[0] == name:
            pp, Rp = ge[1], ge[2]          # aimed-at estimate (later looks are occluded by the fingers)
            self._grasp_est = None
        tp, tR = Rs.T @ (pp - ps), Rs.T @ Rp
        if not self.inhand_reliable:
            tp = tp.copy()
            mid = getattr(self.r, "pad_mid_y", None)       # the squeeze centres the part between the pads
            tp[1] = float(mid(self.r.gap())) if mid is not None else 0.0
            if getattr(self, "_centred", False) and sp.shape != "bolt":
                midx = getattr(self.r, "pad_mid_x", None)    # centring squeezes: centred along the pads too
                tp[0] = float(midx(self.r.gap())) if midx is not None else 0.0
                # the last close drags the part a little along the wrist's turn (sim: 0.75 mm nut, 0.55 washer)
                tp[0] += getattr(self, "_centre_sgn", 0.0) * (self.cfg.centre_drag_nut if sp.shape == "nut"
                                                               else self.cfg.centre_drag_washer)
            if sp.shape == "washer" and sp.kit.thickness < 0.004 and abs(float(tR[2, 2])) > 0.8:
                # a thin washer rides ~7 mm up the closing pads (sim: M12, M16, M20 alike): the hand holds it higher
                # than where it lay; the site z points down
                tp[2] -= self.cfg.thin_washer_lift
            if sp.shape == "bolt" and getattr(self, "_picked_state", "") == "lying" and abs(float(tR[2, 0])) > 0.7 \
                    and name in self._lying_ax:
                # aimed-at estimate was upright (flicker): a top-down lying grasp holds the axis along the pads
                pp = np.array([pp[0], pp[1], self.s.table_z + sp.kit.lying_radius])
                if self.cfg.lying_rest_tilt:
                    pp, Rw = self.lying_rest_pose(sp.kit, pp, self._lying_ax[name])
                tp = Rs.T @ (pp - ps)
                tp[1] = float(mid(self.r.gap())) if mid is not None else 0.0
                if self.cfg.lying_rest_tilt:
                    tR = Rs.T @ Rw
                else:
                    tR = frame(x=Rs.T @ self._lying_ax[name], z=np.array([0.0, 0.0, 1.0]))
                self.trace.events.append(f"{self.step}: {name} hand frame from the lying axis (estimate upright)")
            if sp.shape == "bolt":
                a = tR[:, 0].copy()
                a[1] = 0.0                                 # axis lies in the pad plane
                tR = frame(x=a / np.linalg.norm(a), y=np.array([0.0, 1.0, 0.0]))
            elif abs(float(tR[2, 2])) > 0.8:               # flat part held top-down: axis along the site z
                zsign = 1.0 if tR[2, 2] > 0 else -1.0
                x = tR[:, 0].copy()
                x[2] = 0.0
                if sp.shape == "nut":                      # a flat normal along the closing axis (site y)
                    yaw = math.atan2(x[1], x[0])
                    k = round((yaw - math.pi / 2) / (math.pi / 3))
                    yaw = math.pi / 2 + k * math.pi / 3
                    x = np.array([math.cos(yaw), math.sin(yaw), 0.0])
                tR = frame(z=np.array([0.0, 0.0, zsign]), x=x)
        self.T_sp = (tp, tR)
        self.held = name

    def prec_offset(self, name: str, kind: str, on: str = "") -> np.ndarray | None:
        """RC_PRECISION: the site-frame correction (m) for this held part and placement kind ("washer", "pocket",
        "hole"), or None. Pure lookup (no state), so it can be unit-tested."""
        if not self.cfg.precision or self.inhand_reliable or name not in self.s.parts:
            return None
        k = self.s.parts[name].kit
        txt = ""
        if kind == "washer" and k.shape == "washer":
            txt = {"washer_m33": self.cfg.prec_washer_m33, "washer_m16": self.cfg.prec_washer_m16}.get(k.kit_id, "")
        elif kind == "pocket" and k.shape == "nut" and k.kit_id in self.cfg.prec_nut_kits.split(","):
            txt = self.cfg.prec_nut_pocket
        elif kind == "hole" and on and k.kit_id == "bolt_m30x100" and getattr(self, "grasp_kind", "") == "head":
            txt = self.cfg.prec_btw_m30
        if not txt:
            return None
        v = np.array([float(x) for x in txt.split(",")], float)
        return v if v.shape == (3,) and np.any(v) else None

    def apply_prec(self, name: str, kind: str, on: str = "") -> None:
        """RC_PRECISION: shift the held part's site-frame position by `prec_offset`, once per grasp."""
        v = self.prec_offset(name, kind, on)
        if v is None or self.T_sp is None or self.held != name or getattr(self, "_prec_tsp", None) is self.T_sp:
            return
        old = self.T_sp
        tp, tR = old
        self.T_sp = (np.asarray(tp, float) + v, tR)
        self._prec_tsp = self.T_sp
        if getattr(self, "_btwz_tsp", None) is old:     # btw_inhand_z already shifted this grasp: keep it once
            self._btwz_tsp = self.T_sp
        self.trace.events.append(f"{self.step}: {name} precision offset {np.round(1000 * v, 2).tolist()} mm ({kind})")

    def site_for_part(self, p_part: np.ndarray, R_part: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Site pose that puts the held part at (p_part, R_part)."""
        tp, tR = self.T_sp
        Rs = R_part @ tR.T
        return p_part - Rs @ tp, Rs

    def part_from_site(self, ps: np.ndarray, Rs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tp, tR = self.T_sp
        return ps + Rs @ tp, Rs @ tR

    # ---------------------------------------------------------------- orientation choice
    def orient_part(self, axis_body: np.ndarray, axis_world_options: list[np.ndarray],
                    site_z_pref: list[np.ndarray] | Callable[[np.ndarray], float], p_part: np.ndarray,
                    check_ik: bool = True, n_roll: int = 24,
                    check_down: float | Callable[[np.ndarray, np.ndarray], float] = 0.0
                    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Choose a part rotation whose body axis `axis_body` points along one of `axis_world_options`, the free
        roll about that axis chosen for (a) the site z preference (a list of preferred directions, or a cost
        function of the site z), (b) a reachable, collision-free arm pose near the current one (cheap joint
        motion, elbow away from its limit). Returns (R_part, R_site); the arm pose is kept in `self.plan_q`."""
        _tp, tR = self.T_sp
        Rp_now = self.pose(self.held)[1]
        if callable(site_z_pref):
            zcost = site_z_pref
        else:
            prefs = list(site_z_pref)
            zcost = lambda zs: min((1.0 - float(zs @ pr)) + 0.3 * i for i, pr in enumerate(prefs))  # noqa: E731
        cands = []
        for ai, a_star in enumerate(axis_world_options):
            a_now = Rp_now @ axis_body
            v = np.cross(a_now, a_star)
            s, c = float(np.linalg.norm(v)), float(a_now @ a_star)
            if s > 1e-9:
                R0 = exp_rot(v / s * math.atan2(s, c))
            elif c > 0:
                R0 = np.eye(3)
            else:
                perp = np.cross(a_now, [1.0, 0, 0] if abs(a_now[0]) < 0.9 else [0, 1.0, 0])
                R0 = exp_rot(perp / np.linalg.norm(perp) * math.pi)
            for k in range(n_roll):
                Rp = exp_rot(a_star * (2 * math.pi * k / n_roll)) @ R0 @ Rp_now
                Rs = Rp @ tR.T
                cands.append((zcost(Rs[:, 2]) + 0.05 * ai, Rp, Rs))
        cands.sort(key=lambda t: t[0])
        if not check_ik:
            self.plan_q = None
            if self.cfg.safety:     # unchecked for collisions, but never a pose outside the safety box
                for _zc, Rp, Rs in cands[:24]:
                    q, ok = self.arm.solve(self.q, self.site_for_part(p_part, Rp)[0], Rs, iters=100)
                    if ok and self._box_ok(q):
                        return Rp, Rs
            return cands[0][1], cands[0][2]
        w = np.array([1.0, 1.0, 1.0, 0.4, 0.4, 0.2])
        q_cur = self.q
        seeds = [q_cur, q_cur + np.array([0, 0, 0, 0, 0, math.pi]), q_cur + np.array([0, 0, 0, 0, 0, -math.pi])]
        # wall-clock bound: this runs inside one /act call (up to 4 s seen on a laptop). Past plan_soft_s keep the
        # best found so far; past plan_hard_s stop searching whatever was found. With plan_step_s, the searches of
        # one control step share one budget, and the clock is also checked between IK seeds of a candidate.
        t0 = time.perf_counter()
        soft_s, hard_s = self.cfg.plan_soft_s, self.cfg.plan_hard_s
        if self.cfg.plan_step_s > 0:
            if getattr(self, "_orient_step", None) != self.step:
                self._orient_step, self._orient_spent = self.step, 0.0
            left = max(self.cfg.plan_min_s, self.cfg.plan_step_s - self._orient_spent)
            hard_s = min(hard_s, left)
            soft_s = min(soft_s, hard_s)
        try:
            return self._orient_search(cands, seeds, w, q_cur, p_part, check_down, t0, soft_s, hard_s)
        finally:
            if self.cfg.plan_step_s > 0:
                self._orient_spent += time.perf_counter() - t0

    def _orient_search(self, cands, seeds, w, q_cur, p_part, check_down, t0, soft_s, hard_s):
        best, best_cost = None, 1e9
        out_of_time = False
        inner = self.cfg.plan_step_s > 0
        first = cands if self.cfg.orient_time_w > 0 else cands[:12]     # orient_time_w: every roll in the z window
        for limit, window in ((0.35, first), (2.0, cands[12:]), (9.0, cands)):
            for zc, Rp, Rs in window:
                if zc > cands[0][0] + limit:
                    break
                el = time.perf_counter() - t0
                if (best is not None and el > soft_s) or el > hard_s:
                    out_of_time = True
                    self.trace.events.append(f"{self.step}: orient search stopped at {el:.2f} s "
                                             f"({'kept best' if best is not None else 'nothing found'})")
                    break
                ps, _ = self.site_for_part(p_part, Rp)
                for sd in seeds:
                    if inner and sd is not seeds[0] and time.perf_counter() - t0 > hard_s:
                        break
                    q, ok = self.arm.solve(sd, ps, Rs, iters=150)
                    if not ok:
                        continue
                    cost = 3.0 * zc + 0.15 * float(np.sum(w * np.abs(q - q_cur))) + 2.0 * max(0.0, abs(q[2]) - 2.4)
                    if self.cfg.orient_time_w > 0:
                        cost += self.cfg.orient_time_w * float(np.max(np.abs(q - q_cur)))
                    if cost >= best_cost:
                        continue
                    if not self._box_ok(q) or self.r.collisions(q, self.held):
                        continue
                    q_up, ok_up = self.arm.solve(q, ps + np.array([0, 0, 0.05]), Rs, iters=80)
                    if ok_up and (not self._box_ok(q_up) or self.r.collisions(q_up, self.held)):
                        continue
                    dn = check_down(ps, Rs) if callable(check_down) else check_down
                    if dn > 0:      # the pose it is let go at (wrist and camera clear of the block)
                        q_dn, ok_dn = self.arm.solve(q, ps - np.array([0, 0, dn]), Rs, iters=80)
                        if not ok_dn or not self._box_ok(q_dn) or self.r.collisions(q_dn, self.held):
                            continue
                    best, best_cost = (Rp, Rs, q), cost
            if best is not None or out_of_time:
                break
        if best is None:
            return None
        self.plan_q = best[2]
        return best[0], best[1]

    def _box_ok(self, q: np.ndarray) -> bool:
        """Arm pose q inside the safety box and the J1 / J3 ranges with the governor's margins."""
        return not self.cfg.safety or violation(q, self.cfg.box_margin, math.radians(self.cfg.joint_margin_deg)) is None

    def move_joint(self, q_goal: np.ndarray, frac: float = 0.6, grip: float | None = None,
                   max_steps: int = 200) -> Iterator[Action]:
        """Straight line in joint space at `frac` of the step limits (all joints arrive together)."""
        g = self.grip if grip is None else grip
        for _ in range(max_steps):
            dq = q_goal - self.q
            k = float(np.max(np.abs(dq) / (frac * (self.cfg.step_safe or STEP_SAFE))))
            if k < 1e-3:
                return
            if k > 1.0:
                dq = dq / k
            yield from self._emit(dq, g)

    def joint_path_clear(self, q0: np.ndarray, q1: np.ndarray, n: int = 10) -> bool:
        """No robot-vs-scene contact, and the held part clear of the table and the fixture, at n poses along the
        straight joint line q0 -> q1 (end points excluded)."""
        for t in np.linspace(0.0, 1.0, n + 2)[1:-1]:
            q = q0 + t * (q1 - q0)
            if not self._held_clear(q) or self.r.collisions(q, self.held):
                return False
        return not self.cfg.safety or path_safe(q0, q1, n, self.cfg.box_margin, self.cfg.joint_margin_deg)

    def _held_clear(self, q: np.ndarray, margin: float = 0.01) -> bool:
        """The held part (from the grasp frame) at arm pose q: above the table, and above the fixture's block (or
        its tray walls) wherever it is over the fixture footprint."""
        if self.held is None or self.T_sp is None or self.held not in self.s.parts:
            return True
        k = self.s.parts[self.held].kit
        ps, Rs = self.arm.fk(q)
        pp, Rp = self.part_from_site(ps, Rs)
        if k.shape == "bolt":
            pts = [pp + x * Rp[:, 0] for x in (k.tip_x, 0.5 * k.tip_x, 0.0, k.head_x)]
            rad = 0.5 * k.across_flats
        else:
            pts, rad = [pp], 0.5 * k.width
        fx = self.s.fixture
        c, sn = math.cos(fx.yaw), math.sin(fx.yaw)
        trays = [st.top_z for st in self.s.seats.values() if st.kind == TRAY]
        wall = max(trays) if trays else fx.block_top_z
        for pt in pts:
            if pt[2] - rad < self.s.table_z + margin:
                return False
            dx, dy = pt[0] - fx.x, pt[1] - fx.y
            lx, ly = c * dx + sn * dy, -sn * dx + c * dy
            if abs(lx) < fx.half_footprint[0] + rad and abs(ly) < fx.half_footprint[1] + rad:
                top = fx.block_top_z if fx.block_x[0] - rad < lx < fx.block_x[1] + rad else wall
                if pt[2] - rad < top + margin:
                    return False
        return True

    # ================================================================ skills: grasping
    def preshape(self, width: float) -> float:
        return self.r.grip_for_gap(width + self.cfg.preshape_margin)

    def _grasp_at(self, name: str, ps: np.ndarray, Rs: np.ndarray, width: float, approach: np.ndarray,
                  hover: float | None = None, track: Callable[[], tuple[np.ndarray, np.ndarray]] | None = None,
                  gm_yaw: tuple | None = None) -> Iterator[Action]:
        """Pre-shape, go to hover (back off along -approach), descend, close, verify."""
        cfg = self.cfg
        hv = cfg.hover if hover is None else hover
        g_open = self.preshape(width)
        self._set_phase(f"approach:{name}")
        tgt = track if track is not None else (lambda: (ps, Rs))
        gm = None
        if self._gm_active() and name in self.s.parts:
            # grasp_memory (or its shadow): the grasp is the plain one until a cell has failed on this part, then the
            # first variant (offset / yaw / side / hover) that no failed cell blocks; hover_pose and tgt read it live.
            # After a single miss (n_fail == 1), let the plain hover look run first: if it moves xy to a new cell,
            # BASE runs with zero overhead; if xy stays in the failed cell, _gm_commit switches before descending.
            gm = self._gm_setup(name, gm_yaw, Rs)
            tgt0 = tgt
            tgt = lambda: self._gm_apply(tgt0(), gm)  # noqa: E731
            mem0 = self._gm.get(name)
            if self._gm_on() and mem0 is not None and mem0.n_fail >= 2:
                gm["var"] = self._gm_pick(name, tgt0, gm, approach, hv)
                if gm["var"] is None:
                    self._gm_exhausted = name
                    self.gm_stats["exhausted"] += 1
                    self.trace.events.append(f"{self.step}: gm: {name} every grasp variant at this spot has failed: "
                                             f"no grasp")
                    return

        def hover_pose():
            p, R = tgt()
            return p - (hv if gm is None or not gm["var"][2] else 1.6 * hv) * approach, R

        if not self.platform and self.cfg.grip_selftest:
            yield from self.grip_selftest(lambda: self.go_high(0.0, hover_pose()[0], hover_pose()[1]))
        else:
            if not self.platform:
                self.platform = "sim"
            yield from self.go_high(g_open, hover_pose()[0], hover_pose()[1])
        yield from self.move(hover_pose, cfg.v_fast, grip=g_open, tol_p=0.004, tol_r=0.03)
        if self._look_open(name):
            self._spend_look(name)
            self.src.hint(Hint.HOVER, name, self.step)
            look = cfg.look_steps if self.inhand_reliable else max(cfg.look_steps, 12)
            short = cfg.hover_look_n > 0 and not self.inhand_reliable and (
                not cfg.hover_look_shapes or self.s.parts[name].shape in cfg.hover_look_shapes.replace("+", ",").split(","))
            if short and cfg.hover_look_first_only:
                mem_h = self._gm.get(name)      # failure-gated: after a miss / a re-try, the full look again
                short = (mem_h is None or mem_h.n_fail == 0) and self.trace.attempts.get(name, 0) <= 1 and \
                    name not in self.suspect
            if short:
                look = int(cfg.hover_look_n)
            if look:        # a camera source re-looks (twice) from here: track its estimate while hovering
                yield from self.move(hover_pose, cfg.v_near, grip=g_open, tol_p=0.0, tol_r=0.0, max_steps=look)
            if short:
                self._drop_followup(name)
            getattr(self, "_fold_pend", set()).discard(name)   # push_fold_look: this look has seen it: the state again
        if self._onedge_abort_now(name):
            self._grasp_abort = name
            self._edge_abort[name] = self._edge_abort.get(name, 0) + 1
            self.trace.events.append(f"{self.step}: {name} hover look reads it on edge: push it over first")
            return
        if gm is not None and self._gm_on() and name in self._gm:
            # keep _topdown_R locked to approach's symmetry multiple so descend never flips another turn on top of ang
            cache = getattr(self, "_td_cache", None)
            if isinstance(cache, dict):
                for (ph, n), ref in list(cache.items()):
                    if ph == f"approach:{name}":
                        cache[(f"descend:{name}", n)] = ref
        self._set_phase(f"descend:{name}")
        if gm is not None:
            ok = yield from self._gm_commit(name, gm, tgt0, approach, hv, hover_pose, g_open)
            if not ok:
                return
        if not self.inhand_reliable:     # fingers occlude the part on the way down: commit to the hover estimate
            frozen = tgt()
            tgt = lambda: frozen  # noqa: E731
            self._grasp_est = (name, *self.pose(name))   # the estimate the grasp was aimed at
        if cfg.quick_grasp_settle > 0 and self.s.parts[name].kit_id in QUICK_GRASP_PARTS:
            yield from self.move(tgt, cfg.v_near, grip=g_open, tol_p=0.001, tol_r=0.01, max_steps=120)
            yield from self.move(tgt, cfg.v_near, grip=g_open, tol_p=0.001, tol_r=0.01, settle=cfg.descend_settle,
                                 max_steps=cfg.quick_grasp_settle)
        else:
            yield from self.move(tgt, cfg.v_near, grip=g_open, tol_p=0.001, tol_r=0.01, settle=cfg.descend_settle,
                                 max_steps=120)
        if getattr(self, "_move_stalled", False):
            # no_stall descend arm: the wrist never got there — closing would be a blind miss at the wrong height.
            # Leave the pads open and return: grasped() is false, so the caller's miss path (re-look / re-aim) runs.
            self._move_stalled = False
            self.miss_spots.setdefault(name, []).append(tuple(np.round(self.pose(name)[0][:2], 3)))
            return
        self._set_phase(f"close:{name}")
        k = self.s.parts[name].kit
        self._soft_gap = (max(0.0, width - cfg.soft_close_depth)
                          if cfg.soft_close_depth > 0 and k.shape == "washer" and k.thickness < 0.004 else
                          max(0.0, width - cfg.wash_ring_close)
                          if cfg.wash_ring_close > 0 and k.shape == "washer" else
                          max(0.0, width - cfg.soft_close_nut)
                          if cfg.soft_close_nut > 0 and k.shape == "nut" and k.across_flats < 0.02 else None)
        self._soft_close = self.r.grip_for_gap(self._soft_gap) if self._soft_gap is not None else None
        yield from self.gripper(0.0, max_steps=30)
        yield from self.hold(2, 0.0)
        self._centred = False
        n_sq, step_deg = getattr(self, "_centre_plan", (0, 0.0))
        self._centre_plan = (0, 0.0)
        if n_sq and not self.inhand_reliable and self.grasped(name):
            yield from self.centre_squeeze(name, g_open, n_sq, step_deg)

    # ---------------------------------------------------------------- grasp memory (grasp_memory, gm_shadow)
    # turns about the approach axis per yaw index (GraspMemory.VARIANTS): a nut's next pair of flats, a bolt's pads
    # swapped (the other approach side), a washer's quarter and eighth turn
    _GM_YAW = {"nut": (0.0, math.pi / 3, -math.pi / 3), "bolt": (0.0, math.pi),
               "washer": (0.0, math.pi / 2, math.pi / 4)}

    def _gm_on(self) -> bool:
        """grasp_memory acts (camera sources only: a truth source has no look to be wrong)."""
        return bool(self.cfg.grasp_memory) and not self.inhand_reliable

    def _gm_active(self) -> bool:
        """The memory records (grasp_memory, or gm_shadow: record and count only, change nothing)."""
        return (bool(self.cfg.grasp_memory) or bool(self.cfg.gm_shadow)) and not self.inhand_reliable

    def _gm_setup(self, name: str, gm_yaw: tuple | None = None, Rs0: np.ndarray | None = None) -> dict:
        k = self.s.parts[name].kit
        yaws = tuple(gm_yaw) if gm_yaw else self._GM_YAW.get(k.shape, self._GM_YAW["washer"])
        if k.shape == "bolt":
            off = min(float(self.cfg.gm_offset), 0.12 * float(k.length))
        elif k.shape == "washer":
            w = float(getattr(k, "outer_diameter", 0.03))
            off = max(min(float(self.cfg.gm_offset), 0.28 * w), min(0.012, 0.2 * w))
        else:
            w = float(getattr(k, "across_flats", 0.03))
            off = min(float(self.cfg.gm_offset), 0.3 * w)
        mode = f"{getattr(self, '_picked_state', '')}:{getattr(self, 'grasp_kind', '')}"
        free_yaw = k.shape == "washer" or getattr(self, "grasp_kind", "") == "coaxial"
        return {"var": GraspMemory.BASE, "yaws": yaws, "off": off, "mode": mode, "free_yaw": free_yaw,
                "R0": (np.array(Rs0, float) if Rs0 is not None else None)}

    @staticmethod
    def _gm_apply(pr: tuple, gm: dict, var: tuple | None = None) -> tuple:
        """The grasp pose of variant `var` (default: the grasp's current one): turned about the approach axis by the
        yaw index (relative to the fixed initial wrist yaw for free-yaw grasps so Rn is never chased), then slid along
        the rotated pads' width by the offset steps. The plain variant returns `pr` itself."""
        var = gm["var"] if var is None else var
        ps, Rs = pr
        if var == GraspMemory.BASE:
            return ps, Rs
        yi, oi, _hi = var
        ang = gm["yaws"][yi]
        R_base = (frame(z=Rs[:, 2], y=gm["R0"][:, 1])
                  if ang and gm.get("free_yaw") and gm.get("R0") is not None else Rs)
        R2 = R_base @ rot_z(ang) if ang else R_base
        return (ps + (oi * gm["off"]) * R2[:, 0] if oi else ps), R2

    def _gm_xy(self, name: str) -> np.ndarray:
        return np.asarray(self.pose(name)[0][:2], float)

    def _gm_valid(self, tgt0, gm: dict, var: tuple, approach: np.ndarray, hv: float) -> bool:
        """A variant the arm can reach (the hover pose and the grasp pose) without the pads going lower than the plain
        grasp's or twisting the last wrist joint into its limit."""
        p0, R0 = tgt0()
        p2, R2 = self._gm_apply((p0, R0), gm, var)
        if float(p2[2]) < float(p0[2]) - 0.003:
            return False
        if var[0] != 0 and abs(float(approach[2]) + 1.0) < 0.1 and getattr(self, "arm", None) is not None:
            if self._wrist_margin(R2, p2) < 0.25:
                return False
        return self._pose_reachable(p2, R2, (1.6 * hv) if var[2] else hv)

    def _gm_pick(self, name: str, tgt0, gm: dict, approach: np.ndarray, hv: float) -> tuple | None:
        """First variant of this part's grasp that no failed cell blocks at its estimate (None: every one is spent)."""
        mem = self._gm[name]
        return mem.pick(self._gm_xy(name), n_yaw=len(gm["yaws"]),
                        valid=lambda v: v == GraspMemory.BASE or self._gm_valid(tgt0, gm, v, approach, hv),
                        mode=gm.get("mode", ""))

    def _gm_commit(self, name: str, gm: dict, tgt0, approach: np.ndarray, hv: float, hover_pose, g_open: float
                   ) -> Iterator[Action]:
        """At the end of the hover, the estimate the grasp is about to be aimed at: a cell that failed before is not
        executed again (grasp_memory: the next variant, hovered over again; gm_shadow: counted). Returns False when
        no variant is left, and the grasp is not made. Records the cell that closes (_gm_last) for a later failure."""
        xy = self._gm_xy(name)
        mode = gm.get("mode", "")
        mem = self._gm.get(name)
        if mem is not None and mem.blocked(xy, gm["var"], mode):
            if not self._gm_on():
                self.gm_stats["repeats"] += 1
            else:
                nv = self._gm_pick(name, tgt0, gm, approach, hv)
                if nv is None:
                    self._gm_exhausted = name
                    self.gm_stats["exhausted"] += 1
                    self.trace.events.append(f"{self.step}: gm: {name} every grasp variant at this spot has failed: "
                                             f"no grasp")
                    return False
                gm["var"] = nv
                self.gm_stats["variants"] += 1
                self.trace.events.append(f"{self.step}: gm: {name} the look put the grasp on a failed cell: variant "
                                         f"{nv} (yaw, offset, hover)")
                yield from self.move(hover_pose, self.cfg.v_fast, grip=g_open, tol_p=0.004, tol_r=0.03)
                xy = self._gm_xy(name)
                if mem.blocked(xy, gm["var"], mode):
                    nv = self._gm_pick(name, tgt0, gm, approach, hv)
                    if nv is None:
                        self._gm_exhausted = name
                        self.gm_stats["exhausted"] += 1
                        self.trace.events.append(f"{self.step}: gm: {name} estimate shifted onto a failed cell: "
                                                 f"no grasp")
                        return False
                    gm["var"] = nv
                    self.gm_stats["variants"] += 1
                    yield from self.move(hover_pose, self.cfg.v_fast, grip=g_open, tol_p=0.004, tol_r=0.03)
                    xy = self._gm_xy(name)
                    if mem.blocked(xy, gm["var"], mode):
                        self._gm_exhausted = name
                        self.gm_stats["exhausted"] += 1
                        return False
        self._gm_last = (name, xy, gm["var"], mode)
        self.gm_stats["grasps"] += 1
        return True

    def _gm_fail(self, name: str, why: str) -> None:
        """The grasp that closed last on `name` failed (closed empty, dropped on the lift or in the carry): its cell
        joins the memory. Counted once per grasp."""
        if not self._gm_active():
            return
        last = self._gm_last
        if last is None or last[0] != name:
            return
        self._gm_last = None
        mem = self._gm.get(name)
        if mem is None:
            mem = self._gm[name] = GraspMemory(self.cfg.gm_cell_xy, self.cfg.gm_nbr)
        mode = last[3] if len(last) > 3 else ""
        mem.add(last[1], last[2], mode)
        self.gm_stats["fails"] += 1
        if self._gm_on():
            self.trace.events.append(f"{self.step}: gm: {name} {why}: cell {mem.cell(last[1])} variant {last[2]} "
                                     f"remembered ({mem.n_fail} failed)")

    def _gm_forget(self, goal) -> None:
        """The goal is met: its part's failed cells are cleared (grasp_memory only)."""
        if not self._gm_on() or not getattr(self, "_gm", None):
            return
        name = self.alias.get(goal.part, goal.part)
        if name in self._gm and self._goal_done(goal):
            del self._gm[name]
            self.trace.events.append(f"{self.step}: gm: {name} placed, grasp memory cleared")

    def _gm_after_miss(self, name: str, g, goal) -> Iterator[Action]:
        """Escalation after a miss (the failure is already in the memory): the hand is opened and lifted, then by the
        failure count a wider wrist re-look, a plain re-look (the next grasp takes a different cell), or a different
        strategy. Returns False when the memory has nothing left for this spot (the older rules take over)."""
        mem = self._gm.get(name)
        if mem is None:
            return False
        if getattr(self, "_gm_exhausted", None) == name:
            self._gm_exhausted = None
            mem.dead += 1
            if mem.dead > 2:
                self.trace.events.append(f"{self.step}: gm: {name} out of variants and strategies: older rules")
                return False
            kind = "strategy"
        elif mem.n_fail < 2:
            # single transient miss: cell is already recorded (so _gm_commit blocks any repeat if the hover look
            # stays put), let the normal fast lift + attempt-2 hover look run without extra detour steps
            return False
        else:
            kind = mem.step_kind(mem.n_fail - 1)
        self.trace.events.append(f"{self.step}: gm: {name} escalation {mem.n_fail}: {kind}")
        yield from self.gripper(self.preshape(g.width), max_steps=16)
        yield from self.lift(0.08)
        self.__dict__.setdefault("_look_n", {}).pop((getattr(self, "_round", 0), self.alias.get(name, name)), None)
        if kind == "relook":
            self.gm_stats["relooks"] += 1
            lvl = mem.levels
            mem.levels += 1
            a = 0.5 * math.pi * lvl
            r = float(self.cfg.gm_relook_r) * (1.0 if lvl == 0 else 2.0)
            eh = float(self.cfg.gm_relook_h) + (0.0 if lvl == 0 else 0.04)
            rad = max(float(self.cfg.gm_relook_radius), 0.25 if lvl > 0 else 0.0)
            stamp0 = self.s.parts[name].stamp if name in self.s.parts else -1
            if rad > 0.08:
                self.src.hint(f"radius:{rad:.3f}", name, self.step)
            yield from self._look_from(name, np.array([r * math.cos(a), r * math.sin(a), 0.0]), extra_h=eh)
            if name in self.s.parts and self.s.parts[name].stamp <= stamp0:
                self.trace.events.append(f"{self.step}: gm: {name} unseen at wide re-look: rescan")
                yield from self.rescan(name)
        elif kind == "cell":
            pass                    # _look_n was cleared above: _grasp_at goes straight to the next cell and looks
        else:
            self.gm_stats["strategies"] += 1
            yield from self._gm_strategy(name, goal)
            if self.cfg.gm_relook_radius > 0.08:
                self.src.hint(f"radius:{float(self.cfg.gm_relook_radius):.3f}", name, self.step)
            yield from self.relook(name, force=True)
        return True

    def _gm_strategy(self, name: str, goal=None) -> Iterator[Action]:
        """A different primitive: a standing or leaning bolt is laid down (pushed over); a lying bolt going into a
        hole swaps head and shank once (when head_grasp applies); otherwise nudge the part to a new spot."""
        k = self.s.parts[name].kit
        st = self.state_of(name)
        if k.shape == "bolt":
            if st in ("standing", "tilted"):
                self.trace.events.append(f"{self.step}: gm: {name} {st}: lay it down")
                yield from self.push_over_bolt(name)
                return
            seat = self.s.seats[goal.seat] if (goal is not None and goal.seat and goal.seat in self.s.seats) else None
            can_head = (self.cfg.head_grasp and self.cfg.head_miss_fallback and seat is not None and seat.kind == HOLE
                        and k.length <= head_grasp_len_limit(self.cfg) + 1e-6)
            swapped = self.__dict__.setdefault("_gm_swapped", set())
            if can_head and name not in swapped:
                swapped.add(name)
                if name in self.head_missed:
                    self.head_missed.discard(name)
                else:
                    self.head_missed.add(name)
                self.trace.events.append(f"{self.step}: gm: {name} other grasp (head or shank)")
                return
        yield from self._gm_nudge(name)

    def _gm_nudge(self, name: str) -> Iterator[Action]:
        """Closed pads sweep through a flat nut, washer or lying bolt's side at mid-height and move it ~gm_nudge along
        the direction with the clearest landing (a new spot and a new pad-to-part contact for the next grasp)."""
        g = self.s.parts[name].kit
        p, _R = self.pose(name)
        n = float(self.cfg.gm_nudge)
        d = self._free_dir(name, n + 0.02)
        if g.shape == "bolt":
            rest = float(self.s.table_z) + max(float(self.cfg.pad_table_clear), 0.5 * float(g.diameter))
            half = 0.5 * float(g.length)
        else:
            rest = float(self.s.table_z) + max(0.0008 if g.shape == "washer" else float(self.cfg.pad_table_clear),
                                               0.5 * float(g.thickness))
            half = 0.5 * float(getattr(g, "width", 0.03))
        self.trace.events.append(f"{self.step}: gm: {name} nudged {1000 * n:.0f} mm toward "
                                 f"{np.round(d[:2], 2).tolist()}")
        yield from self._push(name, np.array(p, float), d, rest, half + 0.03, half + n)
        land = np.array(p[:2], float) + n * d[:2]
        self.src.hint(f"expect:{land[0]:.4f},{land[1]:.4f}", name, self.step)

    def _onedge_abort_now(self, name: str) -> bool:
        """(onedge_abort) A flat-nut grasp of `name` whose hover look now reads the nut on edge, within the cap."""
        if not self.cfg.onedge_abort or self.inhand_reliable or name not in self.s.parts:
            return False
        ps = self.s.parts[name]
        return (ps.shape == "nut" and getattr(self, "_picked_state", "") == "flat" and ps.cls() == "on_edge"
                and name not in self.force_flat and self._edge_abort.get(name, 0) < self.cfg.onedge_abort_max)

    def centre_squeeze(self, name: str, g_open: float, n: int, step_deg: float) -> Iterator[Action]:
        """A flat part squeezed between the pads is centred across them (site y) but not along the pad width (site
        x): that offset is the look's error. Open, turn the wrist about the site z, squeeze again: a 90 deg turn
        centres a round part exactly, a nut is turned 60 deg (flats onto the pads again) and each squeeze halves
        the residual. The part stays on the table throughout."""
        self._set_phase(f"centre:{name}")
        p, R = self.site_cmd()
        best = None
        for sgn in (1.0, -1.0):          # the turn that keeps the last wrist joint furthest from its limits
            R_end = R @ rot_z(sgn * math.radians(step_deg) * n)
            m = self._wrist_margin(R_end, p)
            if best is None or m > best[0]:
                best = (m, sgn)
        sgn = best[1]
        self._centre_sgn = sgn
        g_turn = self.r.grip_for_gap(self.s.parts[name].kit.width + self.cfg.centre_open)
        fast = self.cfg.speed_centre and self.s.parts[name].shape == "nut"   # washers: re-grip needs the full waits
        for i in range(n):
            yield from self.gripper(g_turn, max_steps=8 if fast else 20)
            R = R @ rot_z(sgn * math.radians(step_deg))
            yield from self.move((p, R), self.cfg.v_near, w=self.cfg.w_fast, grip=g_turn, tol_p=0.001, tol_r=0.01,
                                 max_steps=60)
            yield from self.gripper(0.0, max_steps=30)
            if not fast:
                yield from self.hold(2, 0.0)
            if not self.grasped(name):
                return
        self._centred = True
        self.trace.events.append(f"{self.step}: {name} centred by {n} squeeze(s)")

    def _drop_followup(self, name: str) -> None:
        """hover_look_n: cancel the camera source's pending follow-up wrist look at `name` (it would land during the
        descent / close, with the fingers over the part)."""
        for src in (self.src, getattr(self.src, "est", None), getattr(getattr(self.src, "src", None), "est", None)):
            fu = getattr(src, "followup", None) if src is not None else None
            if isinstance(fu, tuple) and len(fu) == 2:
                try:
                    src.followup = None
                except Exception:  # noqa: BLE001
                    pass

    def _blend_path(self, p0: np.ndarray, R0: np.ndarray, p1: np.ndarray, R1: np.ndarray, rise: float,
                    drop: float, grip: float, frac: float) -> Iterator[Action]:
        """carry_blend / approach_blend: up `rise` from p0, one straight joint line to `drop` above p1, when that line
        is clear; sets self._blend_ok. Ends at (p1 + drop z, R1); the caller does the last approach."""
        self._blend_ok = False
        lo = np.array([p0[0], p0[1], min(float(p0[2]) + rise, self.transit_z)])
        hi = np.array([p1[0], p1[1], min(float(p1[2]) + drop, max(self.transit_z, float(p1[2])))])
        if float(hi[2]) < float(lo[2]) - 0.15:
            return
        q_lo, ok_lo = self.arm.solve(self.q, lo, R0, iters=150)
        if not ok_lo:
            return
        seed = self.plan_q if getattr(self, "plan_q", None) is not None else q_lo
        q_hi, ok_hi = self.arm.solve(seed, hi, R1, iters=200)
        if not ok_hi or not self._box_ok(q_hi) or not self.joint_path_clear(q_lo, q_hi, n=16):
            return
        self._blend_ok = True
        self.trace.events.append(f"{self.step}: blend path rise {rise:.2f} drop {drop:.2f}")
        yield from self.move((lo, R0), self.cfg.v_near if self.held is not None else self.cfg.v_fast, grip=grip,
                             tol_p=0.01, tol_r=0.2)
        yield from self.move_joint(q_hi, frac=frac, grip=grip)
        yield from self.move((hi, R1), self.cfg.v_fast, w=self.cfg.w_fast, grip=grip, tol_p=0.005, tol_r=0.03,
                             max_steps=150)

    def go_high(self, grip: float, p_next: np.ndarray | None = None, R_next: np.ndarray | None = None
                ) -> Iterator[Action]:
        """Rise to transit height (if low) and travel above the next pose."""
        cfg = self.cfg
        p, R = self.site_cmd()
        far = p_next is not None and float(np.linalg.norm(p_next[:2] - p[:2])) > 0.08
        if far and cfg.approach_line and self.held is None and R_next is not None and \
                float(p[2]) >= self.s.table_z + 0.15:
            hi = np.array([p_next[0], p_next[1], float(p_next[2]) + cfg.approach_line_drop])
            q, ok = self.q.copy(), True
            for t in np.linspace(0.125, 1.0, 8):
                q, ok_t = self.arm.solve(q, p + t * (hi - p), R_next if t > 0.99 else R, iters=80)
                if not ok_t or not self._box_ok(q) or self.r.collisions(q, None):
                    ok = False
                    break
            if ok:
                yield from self.move((hi, R_next), cfg.v_fast, grip=grip, tol_p=0.02, tol_r=0.15)
                return
        if far and cfg.approach_blend and self.held is None and R_next is not None:
            yield from self._blend_path(p, R, p_next, R_next, cfg.approach_blend_rise, cfg.approach_blend_drop,
                                        grip, cfg.carry_frac)
            if self._blend_ok:
                return
            p, R = self.site_cmd()
        if far and p[2] < self.transit_z - 0.02:
            yield from self.move((np.array([p[0], p[1], self.transit_z]), R), cfg.v_fast, grip=grip,
                                 tol_p=0.02, tol_r=0.2)
        if p_next is not None and far:
            z = max(self.transit_z, float(p_next[2]))
            yield from self.move((np.array([p_next[0], p_next[1], z]), R_next), cfg.v_fast, grip=grip,
                                 tol_p=0.02, tol_r=0.15)

    def lift(self, dz: float = 0.10, v: float | None = None, back: np.ndarray | None = None) -> Iterator[Action]:
        p, R = self.site_cmd()
        tgt = p + np.array([0, 0, dz]) + (back if back is not None else 0.0)
        yield from self.move((tgt, R), v or self.cfg.v_near, grip=self.grip, tol_p=0.005, tol_r=0.05)

    def _report_empty_washer_close(self, name: str) -> None:
        """Give the camera source support evidence only after a failed washer close."""
        soft = (self.platform == "sim" and self.cfg.soft_hold_check
                and self._soft_gap is not None and self._soft_close is not None)
        empty = self.empty_reading if self.platform == "real" else SIM_EMPTY_READING
        if soft or self._reading() <= empty + 0.02:
            self.src.hint("empty_washer_close", name, self.step)

    def grasped(self, name: str) -> bool:
        """Holding from proprio only, in gripper-reading units so it holds on the engine and on the real 2F-140: the
        fingers stopped clearly above an empty close and not far above this part's expected squeeze reading. A part
        too thin to tell from an empty close (the M12 nut) counts as held (the next look checks it)."""
        k = self.s.parts[name].kit
        kit_id = self.s.parts[name].kit_id
        soft = getattr(self, "_soft_gap", None)
        if self.cfg.soft_hold_check and soft is not None and getattr(self, "_soft_close", None) is not None and \
                self.platform == "sim":
            return float(self.r.gap()) - soft > self.cfg.soft_hold_min
        head = getattr(self, "grasp_kind", "") == "head"
        kind = "head" if head else "shank"
        r = self._reading()
        empty = self.empty_reading if self.platform == "real" else SIM_EMPTY_READING
        exp = self.expected_reading(kit_id, kind)
        tiny = exp < empty + 0.02
        upper = float(self.r.grip_for_gap((k.across_flats * 2 / math.sqrt(3) if head else k.width) + 0.008))
        if (r > empty + 0.02 or tiny) and r < max(upper, exp + 0.06):
            if head and self.cfg.head_catch_shank and k.shape == "bolt":
                e_sh = self.expected_reading(kit_id, "shank")
                if abs(r - e_sh) + 0.01 < abs(r - exp):
                    # aimed at the head, closed on the shank next to it (the estimate was off along the axis):
                    # still held, as a shank grasp from here on. Unless the reading is also another bolt's head
                    # (an M16 head reads like an M24 shank): then re-grasp by the shank, where sizes are distinct
                    gap = float(self.r.gap())
                    if self.cfg.touch_check and self.platform == "sim" and any(
                            abs(gap - TOUCH_GAP[(kid, "head")]) < self.cfg.touch_tol
                            for kid, kk in KIT.items() if kk.shape == "bolt" and kid != kit_id):
                        self.trace.events.append(f"{self.step}: {name} head-or-shank reading ambiguous: re-grasp")
                        return False
                    self.grasp_kind = ""
                    self.trace.events.append(f"{self.step}: {name} head grasp caught the shank")
            return True
        return False

    def pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Part pose: from the state, except a held part (unless the source is reliable in the hand), which is
        where the live wrist pose and the grasp frame put it."""
        if name == self.held and self.T_sp is not None and not self.inhand_reliable:
            return self.part_from_site(*self.r.site_live())
        ps = self.s.parts[name]
        if self._stale_after_push(name):
            # the look has not moved since the push: the nut lies flat where the push put it, flats facing the push
            _before, pred = self.pushed[name]
            return (np.array([pred[0], pred[1], self.s.table_z + 0.5 * ps.kit.thickness]),
                    frame(z=UP, x=self._push_dir[name]))
        if not self.inhand_reliable:     # a resting part's height is known from the kit: drop the camera's z
            cls = ps.cls()
            rest = None
            if cls == "flat" or (cls == "lying" and ps.shape == "bolt"):
                rest = self.s.table_z + ps.kit.lying_radius
            elif cls == "on_edge":
                rest = self.s.table_z + 0.5 * ps.kit.across_flats
            pos = ps.pos
            if name in self.force_flat and ps.shape == "nut":
                if cls == "flat":
                    self.force_flat.discard(name)
                else:     # seed 120: pushed flat, still read on edge (9 mm high): aim at it lying flat there
                    ax = ps.R[:, 2].copy()
                    ax[2] = 0.0
                    x = ax / np.linalg.norm(ax) if float(np.linalg.norm(ax)) > 0.3 else np.array([1.0, 0.0, 0.0])
                    return np.array([pos[0], pos[1], self.s.table_z + 0.5 * ps.kit.thickness]), frame(z=UP, x=x)
            if name in self.pushed and cls == "flat" and name not in self._pred_refuted:
                before, pred = self.pushed[name]
                if float(np.linalg.norm(pos[:2] - before[:2])) < 0.01:   # estimate still at the pre-push spot
                    pos = np.array([pred[0], pred[1], pos[2]])
            if rest is not None and abs(float(pos[2]) - rest) < 0.03 and float(pos[2]) < self.s.table_z + 0.06:
                if self.cfg.lying_rest_tilt and cls == "lying" and ps.shape == "bolt":
                    return self.lying_rest_pose(ps.kit, pos, ps.R[:, 0])
                return np.array([pos[0], pos[1], rest]), ps.R
            if cls == "standing" and ps.shape == "bolt" and self.cfg.lean_deg > 0:
                nrm = self._lean_face(ps)
                if nrm is not None:     # read as standing next to a block face: it leans on it, head out and down
                    th = math.radians(self.cfg.lean_deg)
                    a = -math.cos(th) * UP + math.sin(th) * nrm
                    return ps.pos, frame(x=a, y=np.cross(UP, nrm))
        return ps.pos, ps.R

    def lying_rest_pose(self, kit, p: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Resting pose of a lying bolt at the estimate's xy and horizontal heading: the shank end and the head's
        bearing edge both touch the table, so the axis rises toward the head by atan((af/2 - d/2) / length) and the
        body origin sits at d/2 cos + |tip_x| sin above the table. Truth (practice engine, settled): M16 4.56 deg /
        10.29 mm, M24 4.88 / 15.51, M30 4.57 / 19.60; this model: 4.57 / 10.36, 4.90 / 15.57, 4.57 / 19.68."""
        a = np.array([float(axis[0]), float(axis[1]), 0.0])
        n = float(np.linalg.norm(a))
        a = a / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])
        th = math.atan2(0.5 * (kit.across_flats - kit.diameter), kit.length)
        ax = math.cos(th) * a + math.sin(th) * UP
        z = self.s.table_z + 0.5 * kit.diameter * math.cos(th) - kit.tip_x * math.sin(th)
        return np.array([float(p[0]), float(p[1]), z]), frame(x=ax, y=np.cross(UP, a))

    def _wrist_margin(self, R_target: np.ndarray, p_target: np.ndarray | None = None) -> float:
        """Room (rad) the last wrist joint keeps to its nearest limit after turning the site to R_target in place
        (IK from the commanded pose, which is where the Cartesian moves take it)."""
        p = self.site_cmd()[0] if p_target is None else p_target
        q, _ok = self.arm.solve(self.q, p, R_target, iters=100)
        q6 = float(q[5])
        return min(q6 - float(self.arm.lo[5]), float(self.arm.hi[5]) - q6)

    def _wrist3_cost(self, q5: float, q_now: float) -> float:
        """|Δq[5]| plus a penalty when the solved wrist joint is inside wrist3_margin of a limit."""
        dq = abs(float(q5) - float(q_now))
        m = min(float(q5) - float(self.arm.lo[5]), float(self.arm.hi[5]) - float(q5))
        margin = float(self.cfg.wrist3_margin)
        if m < margin:
            dq += 2.0 * (margin - m) + (10.0 if m < 0.15 else 0.0)
        return dq

    def _topdown_wrist3(self, c: np.ndarray, n: int, p: np.ndarray | None) -> np.ndarray:
        """Symmetry heading (180 deg bolt, 60 deg hex) with the least wrist-3 travel and the limit margin."""
        q_now = float(self.q[5])
        pt = self.site_cmd()[0] if p is None else p
        best = None
        for k in range(n):
            a = k * 2 * math.pi / n
            ck = np.array([math.cos(a) * c[0] - math.sin(a) * c[1], math.sin(a) * c[0] + math.cos(a) * c[1], 0.0])
            R = frame(z=DOWN, y=ck)
            q, ok = self.arm.solve(self.q, pt, R, iters=100)
            cost = self._wrist3_cost(float(q[5]), q_now) if ok else 1e3
            if best is None or cost < best[0]:
                best = (cost, R)
        return best[1]

    def _topdown_R(self, closing: np.ndarray, sym: float = math.pi, p: np.ndarray | None = None) -> np.ndarray:
        """Site rotation pointing down with pads closing along the horizontal `closing` (or any turn of it by a
        multiple of `sym`, the part's symmetry): the one nearest the current wrist roll that keeps the last
        wrist joint clear of its limit. wrist3_short: the symmetry turn that moves wrist joint 3 the least."""
        c = np.array([closing[0], closing[1], 0.0])
        c /= np.linalg.norm(c)
        _p, Rn = self.site_cmd()
        best = None
        n = max(2, int(round(2 * math.pi / sym)))
        key = (self.phase, n)
        cache = getattr(self, "_td_cache", {})
        if key in cache:            # chosen once per phase (the IK checks are not free): keep the same turn
            ref = cache[key]
            cands = []
            for k in range(n):
                a = k * 2 * math.pi / n
                ck = np.array([math.cos(a) * c[0] - math.sin(a) * c[1], math.sin(a) * c[0] + math.cos(a) * c[1], 0.0])
                cands.append((-float(ck @ ref), ck))
            return frame(z=DOWN, y=min(cands, key=lambda t: t[0])[1])
        if self.cfg.wrist3_short:
            chosen = self._topdown_wrist3(c, n, p)
            self._td_cache = {key: chosen[:, 1].copy()}
            return chosen
        for k in range(n):
            a = k * 2 * math.pi / n
            ck = np.array([math.cos(a) * c[0] - math.sin(a) * c[1], math.sin(a) * c[0] + math.cos(a) * c[1], 0.0])
            R = frame(z=DOWN, y=ck)
            cost = float(np.linalg.norm(rot_err(R, Rn)))
            m = self._wrist_margin(R, p)
            if m < 0.6:          # the site's travel turns the wrist further (base yaw): keep a margin
                cost += 2.0 * (0.6 - m) + (10.0 if m < 0.15 else 0.0)
            if best is None or cost < best[0]:
                best = (cost, R)
        self._td_cache = {key: best[1][:, 1].copy()}
        return best[1]

    def _site_for_pad_tip(self, contact: np.ndarray, Rs: np.ndarray, width: float, tip_z: float) -> np.ndarray:
        """Site position: pads straddle `contact` (xy), pad tips at height tip_z (site z pointing down)."""
        reach = self.r.reach_for_gap(width) + float(self.r.pad_half[1])
        return np.array([contact[0], contact[1], tip_z + reach])

    def pick_lying_bolt(self, name: str, near_tip: bool = False, on_head: bool = False) -> Iterator[Action]:
        """on_head: pads on the hex head (pad top edge level with the head's end), so a bolt going into a hole is
        let go only ~1.5 cm above its seat."""
        g = self.s.parts[name].kit
        cfg = self.cfg
        width = g.across_flats if on_head else g.diameter

        lax = self._lying_ax

        def pose():
            p, R = self.pose(name)
            a = R[:, 0].copy()
            a[2] = 0
            if float(np.linalg.norm(a)) < 0.6:
                # the estimate flipped to upright (cameras flicker lying <-> standing on a bolt that was pushed):
                # keep the last lying axis and the lying height rather than aim along a vertical axis
                ax = lax.get(name, np.array([1.0, 0.0, 0.0]))
                p = np.array([p[0], p[1], self.s.table_z + g.lying_radius])
                R = frame(x=ax, z=UP)
                if cfg.lying_rest_tilt and not self.inhand_reliable:
                    p, R = self.lying_rest_pose(g, p, ax)
                a = ax.copy()
            else:
                a /= np.linalg.norm(a)
                lax[name] = a.copy() if float(R[0, 0] * a[0] + R[1, 0] * a[1]) > 0 else -a
            # pad centre ~ 40% of the way from the bearing face to the tip (toward the head: COM is there)
            s = g.under_head_x - 0.45 * g.length
            if near_tip:            # to stand it on its head later: hand high above the head
                s = g.tip_x + 0.016
                if self.cfg.stand_grasp_frac > 0:    # nearer the centre of mass: a light bolt pivots less
                    s = max(s, g.tip_x + self.cfg.stand_grasp_frac * (g.under_head_x - g.tip_x))
            if on_head:
                s = g.head_x + 0.5 * g.head_height - float(self.r.pad_half[0]) - 0.001
                if (self.cfg.head_grasp_low and g.length <= self.cfg.head_grasp_low_max_len + 1e-6) or \
                        (getattr(self, "_m30_low", False) and self.cfg.m30_low_grasp):
                    # pad bottom edge just above the bearing face (the pads overhang the head's end): let go ~5 mm
                    # above its rest, still vertical, instead of ~35 mm (it lands leaning in the bore)
                    s = g.under_head_x + float(self.r.pad_half[0]) + self.cfg.head_grasp_low_gap
            c = p + s * R[:, 0]
            Rs = self._topdown_R(np.array([-a[1], a[0], 0.0]), p=c)
            tip_z = max(self.s.table_z + cfg.pad_table_clear, float(c[2]) - 0.5 * width - 0.004)
            return self._site_for_pad_tip(c, Rs, width, tip_z), Rs

        yield from self._grasp_at(name, *pose(), width=width, approach=DOWN, track=pose)

    def pick_flat_nut(self, name: str, tip_above_bottom: float) -> Iterator[Action]:
        g = self.s.parts[name].kit
        cfg = self.cfg

        def pose():
            p, R = self.pose(name)
            yaw = math.atan2(R[1, 0], R[0, 0])
            # pads across a pair of flats: any of the six turns by 60 deg (nearest the wrist, clear of its limit)
            Rs = self._topdown_R(np.array([math.cos(yaw), math.sin(yaw), 0.0]), sym=math.pi / 3, p=p)
            bottom = float(p[2]) - 0.5 * g.thickness
            tip_z = max(self.s.table_z + cfg.pad_table_clear, bottom + tip_above_bottom)
            return self._site_for_pad_tip(p, Rs, g.across_flats, tip_z), Rs

        yield from self._grasp_at(name, *pose(), width=g.across_flats, approach=DOWN, track=pose)

    def _onedge_grasp_ok(self, name: str, g, seat, st: str) -> bool:
        """(onedge_grasp) grasp this nut on edge: small, read on edge, tray goal, its axis known, within the cap."""
        cfg = self.cfg
        if not cfg.onedge_grasp or g.shape != "nut" or st != "on_edge" or seat is None or seat.kind != TRAY:
            return False
        if g.across_flats > cfg.onedge_grasp_max_af + 1e-9 or self._oe_grasps.get(name, 0) >= cfg.onedge_grasp_max:
            return False
        ax = np.array(self.s.parts[name].R[:, 2], float)
        return float(np.linalg.norm(ax[:2])) > 0.5

    def pick_onedge_nut(self, name: str) -> Iterator[Action]:
        """(onedge_grasp) A nut on one of its side flats, top-down: pads on its two end faces (closing along its
        horizontal axis, either way round), pad tips just above the table."""
        g = self.s.parts[name].kit
        cfg = self.cfg
        lax: dict[str, np.ndarray] = {}

        def pose():
            p, R = self.pose(name)
            ax = np.array(R[:, 2], float)
            ax[2] = 0.0
            if float(np.linalg.norm(ax)) < 0.5:          # the estimate flickered to flat: keep the last axis
                ax = lax.get("a", np.array([1.0, 0.0, 0.0]))
            else:
                ax = ax / np.linalg.norm(ax)
                lax["a"] = ax
            p = np.array([p[0], p[1], self.s.table_z + 0.5 * g.across_flats])
            Rs = self._topdown_R(ax, sym=math.pi, p=p)
            return self._site_for_pad_tip(p, Rs, g.thickness, self.s.table_z + cfg.pad_table_clear), Rs

        yield from self._grasp_at(name, *pose(), width=g.thickness, approach=DOWN, track=pose,
                                  gm_yaw=(0.0, math.pi))     # pads on the end faces: only the other side is the same grasp

    def pick_washer(self, name: str, wall: bool = False) -> Iterator[Action]:
        g = self.s.parts[name].kit
        cfg = self.cfg

        def pose():
            p, R = self.pose(name)
            _p, Rn = self.site_cmd()
            closing = Rn[:, 1]
            if cfg.wash_wall_yaw and wall:
                along = self._wall_edge_dir(p[:2], 0.5 * g.outer_diameter + cfg.wash_wall_clear)
                if along is not None:
                    closing = along
            Rs = self._topdown_R(closing)
            bottom = float(p[2]) - 0.5 * g.thickness
            return self._site_for_pad_tip(p, Rs, g.outer_diameter, max(self.s.table_z + 0.0008, bottom + 0.0008)), Rs

        yield from self._grasp_at(name, *pose(), width=g.outer_diameter, approach=DOWN, track=pose)

    def _wall_edge_dir(self, xy: np.ndarray, clear: float) -> np.ndarray | None:
        """`wash_wall_yaw`: world direction of the fixture footprint edge that xy lies within `clear` outside of (the
        nearest such edge), or None (inside the footprint, or clear of every edge)."""
        fx = getattr(self.s, "fixture", None)
        if fx is None:
            return None
        c, sn = math.cos(fx.yaw), math.sin(fx.yaw)
        dx, dy = float(xy[0]) - fx.x, float(xy[1]) - fx.y
        lx, ly = c * dx + sn * dy, -sn * dx + c * dy
        hx, hy = fx.half_footprint
        ox, oy = abs(lx) - hx, abs(ly) - hy        # > 0: outside that pair of edges
        if ox <= 0 and oy <= 0:
            return None
        best = None
        if 0 < ox < clear and oy < clear:          # off an x end: the edge runs along the local y
            best = (ox, np.array([-sn, c, 0.0]))
        if 0 < oy < clear and ox < clear and (best is None or oy < best[0]):
            best = (oy, np.array([c, sn, 0.0]))
        return None if best is None else best[1]

    def pick_standing_bolt_coaxial(self, name: str) -> Iterator[Action]:
        """Bolt on its head, shank up: pads around the top of the shank, site pointing down the axis."""
        g = self.s.parts[name].kit

        def pose():
            p, R = self.pose(name)
            tip = p + g.tip_x * R[:, 0]
            axis_down = R[:, 0]               # head direction (down for a bolt on its head)
            _p, Rn = self.site_cmd()
            Rs = frame(z=axis_down, y=Rn[:, 1])
            reach = self.r.reach_for_gap(g.diameter) + float(self.r.pad_half[1])
            grip_len = min(0.045, 0.6 * g.length)
            ps = tip - Rs[:, 2] * (reach - grip_len)
            return ps, Rs

        yield from self._grasp_at(name, *pose(), width=g.diameter, approach=pose()[1][:, 2], track=pose,
                                  gm_yaw=(0.0, 0.5 * math.pi))    # round shank: a quarter turn of the pads

    def pick_side_bolt(self, name: str) -> Iterator[Action]:
        """Tilted bolt (leaning on the fixture, or standing): pads straddle the shank from the open side, site z
        across the shank, pads near their tips."""
        g = self.s.parts[name].kit
        fx = self.s.fixture
        p0, R0 = self.pose(name)
        # approach from the side facing away from the fixture block (toward the robot's side for a standing bolt)
        to_fix = np.array([fx.x - p0[0], fx.y - p0[1], 0.0])
        to_fix /= max(1e-9, float(np.linalg.norm(to_fix)))

        def pose():
            p, R = self.pose(name)
            a = R[:, 0]
            z = to_fix - (to_fix @ a) * a
            if np.linalg.norm(z) < 0.2:
                z = DOWN - (DOWN @ a) * a
            z /= np.linalg.norm(z)
            Rs = frame(z=z, x=a)
            reach_tip = self.r.reach_for_gap(g.diameter) + float(self.r.pad_half[1])
            depth = 0.012                      # bolt axis this far in from the pad tips
            best = None
            for s in np.linspace(g.tip_x + 0.012, g.under_head_x - 0.016, 15):
                c = p + s * a
                ps = c - (reach_tip - depth) * z
                low = self.pad_low_z_free(ps, Rs, g.diameter)
                if low < self.s.table_z + 0.004:
                    continue
                cost = abs(s - 0.0)
                if best is None or cost < best[0]:
                    best = (cost, ps)
            if best is None:
                c = p + (g.under_head_x - 0.016) * a
                best = (0, c - (reach_tip - depth) * z)
            return best[1], Rs

        ps, Rs = pose()
        if self.cfg.lean_topdown and not self._pose_reachable(ps, Rs, 0.08):
            # the side pose (hand beyond the bolt, reaching back at the block) is out of the arm's reach: the moves
            # toward it run to their step caps (public b&n seed 7002: 412 steps of approach, the close 12 mm short).
            # Grip the shank from straight above instead, pads either side of the lean plane
            def pose_top():
                p, R = self.pose(name)
                a = R[:, 0]
                h = np.array([a[0], a[1], 0.0])
                if float(np.linalg.norm(h)) < 0.05:
                    h = np.array([to_fix[1], -to_fix[0], 0.0])
                h /= float(np.linalg.norm(h))
                Rt = frame(z=DOWN, x=h)
                reach_tip = self.r.reach_for_gap(g.diameter) + float(self.r.pad_half[1])
                best = None
                for s in np.linspace(g.tip_x + 0.010, g.under_head_x - 0.010, 15):
                    c = p + s * a
                    pt = c - (reach_tip - 0.012) * DOWN
                    if self.pad_low_z_free(pt, Rt, g.diameter) < self.s.table_z + 0.004:
                        continue
                    cost = float(to_fix @ (c - p))        # the shank point furthest from the block the pads can take
                    if best is None or cost < best[0]:
                        best = (cost, pt)
                if best is None:
                    best = (0, p + 0.5 * g.tip_x * a - (reach_tip - 0.012) * DOWN)
                return best[1], Rt

            pt, Rt = pose_top()
            if self._pose_reachable(pt, Rt, 0.08):
                self.trace.events.append(f"{self.step}: {name} side grasp out of reach: from above")
                self._lean_top = name
                yield from self._grasp_at(name, pt, Rt, width=g.diameter, approach=Rt[:, 2], hover=0.08, track=pose_top)
                return
        yield from self._grasp_at(name, ps, Rs, width=g.diameter, approach=Rs[:, 2], hover=0.08, track=pose)

    def _pose_reachable(self, ps: np.ndarray, Rs: np.ndarray, hover: float) -> bool:
        """Does the arm's IK reach the grasp pose and its hover pose (backed off along the site z)?"""
        q, ok = self.arm.solve(self.q, ps - hover * Rs[:, 2], Rs, iters=150)
        if not ok or not self._box_ok(q):     # inside the safety box too: the governor holds a command at its planes
            return False
        q, ok = self.arm.solve(q, ps, Rs, iters=80)
        return bool(ok and self._box_ok(q))

    def pad_low_z_free(self, ps: np.ndarray, Rs: np.ndarray, width: float) -> float:
        """Lowest pad corner for a site pose with the pads closed on a part of `width` (from the calibration)."""
        reach = self.r.reach_for_gap(width)
        hx, hz, hy = self.r.pad_half
        low = 1e9
        for side in (-1, 1):
            cy = side * (0.5 * width + hy)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        c = np.array([sx * hx, cy + sy * hy, reach + sz * hz])
                        low = min(low, float((ps + Rs @ c)[2]))
        return low

    def _free_dir(self, name: str, reach: float, candidates: list[np.ndarray] | None = None) -> np.ndarray:
        """Horizontal unit direction from part `name` whose landing point `reach` away is farthest from the
        fixture footprint and the other parts, and stays on the spawn side of the table."""
        p = self.s.parts[name].pos
        fx = self.s.fixture
        if candidates is None:
            candidates = [np.array([math.cos(a), math.sin(a), 0.0]) for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)]
        best, best_cost = candidates[0], -1e9
        for d in candidates:
            land = p[:2] + reach * d[:2]
            # distance to the fixture footprint rectangle
            c, sn = math.cos(fx.yaw), math.sin(fx.yaw)
            dx, dy = land[0] - fx.x, land[1] - fx.y
            lx, ly = c * dx + sn * dy, -sn * dx + c * dy
            dfix = math.hypot(max(abs(lx) - fx.half_footprint[0], 0), max(abs(ly) - fx.half_footprint[1], 0))
            doth = min((float(np.linalg.norm(land - o.pos[:2])) for n, o in self.s.parts.items() if n != name),
                       default=1.0)
            r = math.hypot(*land)
            inside = 0.42 < r < 0.95 and land[0] > 0.35
            cost = min(dfix, 0.12) + min(doth, 0.10) + (0.0 if inside else -1.0)
            if cost > best_cost:
                best, best_cost = d, cost
        return best

    def _look_open(self, name: str) -> bool:
        """look_cap: may another full perception look be spent on this part this round? Truth sources and an off
        cap always pass. A denied look is logged once per part per round."""
        if self.cfg.look_cap <= 0 or self.inhand_reliable:
            return True
        key = (getattr(self, "_round", 0), self.alias.get(name, name))
        if getattr(self, "_look_n", {}).get(key, 0) < self.cfg.look_cap:
            return True
        denied = getattr(self, "_look_denied", None)
        if denied is None:
            self._look_denied = denied = set()
        if key not in denied:
            denied.add(key)
            self.trace.events.append(f"{self.step}: {name} look cap {self.cfg.look_cap} reached this round: "
                                     f"acting on the existing estimate")
        return False

    def _spend_look(self, name: str) -> None:
        if self.cfg.look_cap <= 0 or self.inhand_reliable:
            return
        key = (getattr(self, "_round", 0), self.alias.get(name, name))
        d = getattr(self, "_look_n", None)
        if d is None:
            self._look_n = d = {}
        d[key] = d.get(key, 0) + 1

    def relook(self, name: str, force: bool = False, at: np.ndarray | None = None) -> Iterator[Action]:
        """Camera sources: bring the wrist camera above the part's estimate (or above the point `at`) and hint
        HOVER, so the source re-looks at it from close before a skill that has no grasp hover of its own (a push)."""
        if self.inhand_reliable or not (self.cfg.relook_push or force) or name not in self.s.parts:
            return
        if not self._look_open(name):
            return
        self._spend_look(name)
        self._set_phase(f"relook:{name}")
        p, _R = self.pose(name)
        k = self.s.parts[name].kit
        if at is not None:
            p = np.array([float(at[0]), float(at[1]), float(at[2])])
        _p, Rn = self.site_cmd()
        Rs = self._topdown_R(Rn[:, 1])
        # the pad tips stay well above the part's top (an open hand over a standing bolt would close around it)
        top = float(p[2]) + (0.5 * (k.length + k.head_height) if k.shape == "bolt" else 0.5 * max(k.width, k.thickness))
        reach = self.r.reach_for_gap(max(0.0, self.r.gap())) + float(self.r.pad_half[1])
        above = np.array([p[0], p[1], max(float(p[2]) + self.cfg.relook_h, top + reach + 0.05)])
        yield from self.go_high(self.grip, above, Rs)
        yield from self.move((above, Rs), self.cfg.v_fast, tol_p=0.006, tol_r=0.05, max_steps=80)
        self.src.hint(Hint.HOVER, name, self.step)
        yield from self.hold(max(self.cfg.look_steps, 12))

    def _stale_after_push(self, name: str) -> bool:
        """stale_push: a nut was pushed and the state still puts it within 1 cm of where it was before the push."""
        folded = name in getattr(self, "_fold_pend", ())
        if not (self.cfg.stale_push or folded) or self.inhand_reliable or name not in self.pushed \
                or name not in self._push_dir:
            return False
        if name in getattr(self, "_pred_refuted", ()):     # a grasp there missed (#132): believe the camera
            return False
        ps = self.s.parts.get(name)
        if ps is None or ps.shape != "nut":
            return False
        if folded:
            # push_fold_look: no wrist look since the push (the tripods' track can move a little and still read it
            # on edge): the nut lies flat where the push put it, until the grasp's hover look has seen it
            return True
        return float(np.linalg.norm(ps.pos[:2] - self.pushed[name][0][:2])) < 0.01

    def push_over_nut(self, name: str, fallback: bool = False) -> Iterator[Action]:
        """A nut on one of its side flats: push its top edge along its axis so it falls onto a face."""
        g = self.s.parts[name].kit
        yield from self.relook(name)
        if not fallback and self._stale_after_push(name):
            self.trace.events.append(f"{self.step}: {name} look unchanged since the push (stale): grasp it flat at "
                                     f"{np.round(self.pushed[name][1], 3).tolist()}")
            return
        if not fallback and self.s.parts[name].cls() == "flat" and name not in self.pushed:
            return                       # the close look shows it flat already: the next attempt grasps it
        p, R = self.pose(name)
        ax = R[:, 2].copy()
        ax[2] = 0
        hint = self.__dict__.get("_edge_hint", {}).pop(name, None)
        if float(np.linalg.norm(ax)) < 0.3 and hint is not None:
            # reported flat, but a grasp read it across its thickness: the pads closed along its axis
            p = np.array([p[0], p[1], self.s.table_z + 0.5 * g.across_flats])
            d = self._free_dir(name, 0.03, [hint, -hint])
        elif float(np.linalg.norm(ax)) < 0.3:      # reported flat (a fallback push): its axis is unknown
            p = np.array([p[0], p[1], self.s.table_z + 0.5 * g.across_flats])
            d = self._free_dir(name, 0.03)
        else:
            ax /= np.linalg.norm(ax)
            d = self._free_dir(name, 0.03, [ax, -ax])
        # where it should land: tipping about its far bottom edge moves the centre (t + af) / 2 along d
        self.pushed[name] = (np.array(p, float), np.array(p[:2] + 0.5 * (g.thickness + g.across_flats) * d[:2]))
        self._pred_refuted.discard(name)
        self._push_dir[name] = np.array([float(d[0]), float(d[1]), 0.0]) / max(float(np.linalg.norm(d[:2])), 1e-9)
        top = float(p[2]) + 0.5 * g.across_flats
        yield from self._push(name, p, d, top - self.cfg.push_nut_depth, 0.5 * g.thickness + 0.03,
                              0.5 * g.thickness + self.cfg.push_nut_fwd)
        if self.cfg.onedge_reacquire and not self.inhand_reliable:
            yield from self._reacquire_pushed(name, np.array(p, float), d)

    def _reacquire_pushed(self, name: str, p: np.ndarray, d: np.ndarray) -> Iterator[Action]:
        """After an on-edge nut push (#121): the cameras' track of it still sits where it stood (the tripods often
        lose a nut that just fell flat, and an unseen part keeps its last pose), so the next grasps go to the stale
        spot. Look with the wrist where it should have landed (tipping about its far bottom edge moves the centre
        (t + af) / 2 along the push), then further along the push (it slides), telling the source to match the nut
        near that spot. Found (the source re-stamped it): carry on. Not found at either: the goal is skipped this
        round (self._reacq_lost), instead of grasping at the stale spot."""
        g = self.s.parts[name].kit
        shift = 0.5 * (g.thickness + g.across_flats)
        z = self.s.table_z + 0.5 * g.thickness
        looks = [p[:2] + shift * d[:2], p[:2] + (shift + self.cfg.onedge_reacq_far) * d[:2]]
        if self.cfg.push_fold_look:
            # no look of its own: the next grasp's hover look (the source keeps the hint until it looks at this part)
            self.src.hint(f"expect:{looks[0][0]:.4f},{looks[0][1]:.4f}", name, self.step)
            self.__dict__.setdefault("_fold_pend", set()).add(name)
            self.trace.events.append(f"{self.step}: {name} pushed: landing spot left to the grasp's hover look")
            return
        for i, xy in enumerate(looks):
            if name not in self.s.parts:
                return
            s0 = self.step
            self.src.hint(f"expect:{xy[0]:.4f},{xy[1]:.4f}", name, self.step)
            yield from self.relook(name, force=True, at=np.array([xy[0], xy[1], z]))
            ps = self.s.parts.get(name)
            if ps is not None and int(ps.stamp) > s0:
                # the measured spot replaces the predicted one in pose(): a push that passed above a nut already
                # lying flat leaves it at the pre-push spot, where the look now finds it
                self.pushed[name] = (self.pushed[name][0], np.array(ps.pos[:2], float))
                off = 1000 * float(np.linalg.norm(ps.pos[:2] - looks[0]))
                self.trace.events.append(f"{self.step}: {name} found after the push (look {i + 1}, "
                                         f"{off:.0f} mm from the predicted spot, {ps.cls()})")
                return
        self._reacq_lost = name
        self.trace.events.append(f"{self.step}: {name} not found after the push (2 looks)")

    def push_over_bolt(self, name: str) -> Iterator[Action]:
        """A bolt standing on its head: push the top of the shank so it falls over (then grasp it lying)."""
        g = self.s.parts[name].kit
        yield from self.relook(name)
        b = self.s.parts[name]
        if b.cls() == "lying":
            return                       # the close look shows it lying already: the next attempt grasps it
        tip = b.point(g.tip_x)
        d = self._free_dir(name, 0.5 * (g.length + g.head_height))
        yield from self._push(name, tip, d, float(tip[2]) - 0.012, 0.5 * g.diameter + 0.03, 0.5 * g.diameter + 0.035)

    def _push(self, name: str, p: np.ndarray, d: np.ndarray, z_tip: float, back: float, fwd: float
              ) -> Iterator[Action]:
        self._set_phase(f"push:{name}")
        reach = self.r.reach_for_gap(0.0) + float(self.r.pad_half[1])
        if self.cfg.push_quick:
            back = back - 0.012           # closed fingers 18 mm (not 30) short of the part's near face
        start = p - back * d
        end = p + fwd * d
        Rs = self._topdown_R(np.array([-d[1], d[0], 0.0]),       # pads side by side across the push line
                             p=np.array([end[0], end[1], z_tip + reach]))
        if self.cfg.push_quick:
            # the fingers close on the way to the start (the wait after is only what is left of the close)
            yield from self.go_high(0.0, np.array([start[0], start[1], z_tip + reach + 0.06]), Rs)
            yield from self.move((np.array([start[0], start[1], z_tip + reach + 0.05]), Rs), self.cfg.v_fast, grip=0.0)
            yield from self.gripper(0.0, max_steps=20)
        else:
            yield from self.gripper(0.0, max_steps=20)      # real 2F-140 close: 13-16 steps, p90 19 (REAL_DATA_CHECK)
            yield from self.go_high(0.0, np.array([start[0], start[1], z_tip + reach + 0.06]), Rs)
            yield from self.move((np.array([start[0], start[1], z_tip + reach + 0.05]), Rs), self.cfg.v_fast, grip=0.0)
        yield from self.move((np.array([start[0], start[1], z_tip + reach]), Rs), self.cfg.v_near, grip=0.0)
        yield from self.move((np.array([end[0], end[1], z_tip + reach]), Rs), 0.10, grip=0.0)
        yield from self.lift(0.06 if self.cfg.push_quick else 0.08)
        yield from self.hold(4 if self.cfg.push_quick else 10)

    # ================================================================ skills: placing
    def release(self, width: float, back: np.ndarray, n_wait: int = 6, guided: bool = False) -> Iterator[Action]:
        g = self.r.grip_for_gap(width + self.cfg.release_margin)
        self._set_phase(f"release:{self.held}")
        staged = None
        if guided and self.cfg.release_guided and self.held in self.s.parts:
            # release_guided: let it settle between the barely open pads before they spring wide
            staged = self.part_from_site(*self.r.site_live())
            gg = self.r.grip_for_gap(width + self.cfg.release_guide_gap)
            yield from self.gripper(gg, max_steps=16)
            yield from self.hold(self.cfg.release_guide_wait, gg)
        if self.cfg.staged_release and self.held in self.s.parts and (
                self.s.parts[self.held].shape == "washer" or self._small(self.held)):
            # a light part flicks off a pad that springs fully open: crack the pads just past it, rise 1 cm slowly
            # (it stays on its seat), then open fully
            staged = self.part_from_site(*self.r.site_live())
            yield from self.gripper(self.r.grip_for_gap(width + self.cfg.staged_crack), max_steps=16)
            p0, R0 = self.site_cmd()
            yield from self.move((p0 + np.array([0.0, 0.0, 0.01]), R0), self.cfg.v_fine, tol_p=0.001, tol_r=0.02,
                                 max_steps=20)
        if self.cfg.release_open_clear > 0:
            for i in range(15):
                yield from self._emit(np.zeros(6), g)
                if i >= 1 and self.r.gap() >= width + self.cfg.release_open_clear:
                    break
        else:
            yield from self.gripper(g, max_steps=15)
        yield from self.hold(n_wait, g)
        p, R = self.site_cmd()
        if self.held:      # where the hand let it go (the teacher's own estimate, used if perception goes stale)
            pp, Rp = staged if staged is not None else self.part_from_site(*self.r.site_live())
            self.placed[self.held] = (self.step, pp, Rp)
        self.src.hint(Hint.RELEASED, self.held or "", self.step)
        self.held, self.T_sp = None, None
        self._hold_read = None
        self._held_onedge = None
        if self.cfg.safety and not self._pose_path_safe(p + back, R):
            # the back-off would take a joint origin out of the safety box (a side-grasped bolt released into a
            # hole near the left edge: wrist 2 at y = 0.45): back off straight up instead
            back = np.array([0.0, 0.0, float(np.linalg.norm(back))])
        self._soft_close = None
        yield from self.move((p + back, R), self.cfg.v_near, grip=g, tol_p=0.005, tol_r=0.05)

    def _pose_path_safe(self, p: np.ndarray, R: np.ndarray) -> bool:
        """The IK solution for site pose (p, R) from the commanded target, and the joint line to it, stay inside the
        safety box and the J1 / J3 ranges (an unsolved pose counts as safe: the per-step governor still holds)."""
        q1, ok = self.arm.solve(self.q, p, R)
        return not ok or path_safe(self.q, q1, 10, self.cfg.box_margin, self.cfg.joint_margin_deg)

    def _head_carry_slow(self) -> bool:
        """RC_HEAD_CARRY_SLOW (default off). An M30 held by the head slips out when a blocked carry rises 0.24 m:
        the lift reading is a head hold (0.405) and the fingers are empty two steps later (cov_bolt_nut_washer
        eval s2214000 and 5 cm s2214003, step ~145). Slowing that rise still drops it. The flag lays the bolt
        down instead and the next attempt grasps the shank."""
        if os.environ.get("RC_HEAD_CARRY_SLOW", "0") != "1":
            return False
        if getattr(self, "grasp_kind", "") != "head" or self.held not in getattr(self.s, "parts", {}):
            return False
        part = self.s.parts[self.held]
        return part.shape == "bolt" and part.kit.length > self.cfg.head_grasp_max_len + 1e-9

    def carry_to(self, p_part: np.ndarray, Rp: np.ndarray, Rs: np.ndarray, approach_up: float,
                 low_cruise: bool = False) -> Iterator[Action]:
        """Lift, move in joint space to above the part's target (on the planned IK branch), come down to
        `approach_up` above it. With tray_quick + low_cruise the lift is only tq_lift_h and the cruise runs
        at that height, but only when the joint lines stay collision-clear; otherwise the transit-high path."""
        cfg = self.cfg
        ps, _ = self.site_for_part(p_part, Rp)
        above = ps + np.array([0, 0, approach_up])
        p, R = self.site_cmd()
        gentle = getattr(self, "grasp_kind", "") == "coaxial"     # a long bolt held at its tip swings
        heavy_bolt = self.held is not None and self.s.parts[self.held].shape == "bolt"
        small = self.held is not None and self._small(self.held)
        if cfg.carry_blend and not gentle and not small and float(np.linalg.norm(above[:2] - p[:2])) > 0.08:
            yield from self._blend_path(p, R, above, Rs, cfg.carry_blend_rise, cfg.carry_blend_drop, 0.0,
                                        cfg.carry_frac_bolt if heavy_bolt else cfg.carry_frac)
            if self._blend_ok:
                yield from self.move((above, Rs), cfg.v_near, grip=0.0, tol_p=0.003, tol_r=0.02)
                self.measure_hold(self.held)
                return
            p, R = self.site_cmd()
        v_sc = cfg.v_fast if cfg.speed_carry and not (gentle or small) else cfg.v_near   # speed_carry
        cruise_z = self.transit_z
        if p[2] < self.transit_z - 0.02:
            if cfg.tray_quick and low_cruise and not gentle:
                z_try = min(self.transit_z, max(float(p[2]) + cfg.tq_lift_h, float(above[2]) + 0.05))
                seed0 = self.plan_q if getattr(self, "plan_q", None) is not None else self.q
                q_up, ok_up = self.arm.solve(seed0, np.array([p[0], p[1], z_try]), R)
                q_low, ok_low = self.arm.solve(seed0, np.array([above[0], above[1], z_try]), Rs, iters=200)
                if ok_up and ok_low and self.joint_path_clear(self.q, q_up) \
                        and self.joint_path_clear(q_up, q_low):
                    cruise_z = z_try
            yield from self.move((np.array([p[0], p[1], cruise_z]), R), v_sc, grip=0.0, tol_p=0.01,
                                 tol_r=0.3)
        mid = np.array([above[0], above[1], max(cruise_z, above[2])])
        seed = self.plan_q if getattr(self, "plan_q", None) is not None else self.q
        q_mid, ok = self.arm.solve(seed, mid, Rs, iters=200)
        if ok and not self.joint_path_clear(self.q, q_mid) and self._head_carry_slow():
            # the high detour that clears the fixture swings an M30 out of a head grasp (reading 0.405 at the
            # lift, empty two steps later). Put it down and come back by the shank, which does not lever out.
            self.head_missed.add(self.held)
            self.trace.events.append(f"{self.step}: {self.held} head carry would swing over the scene: "
                                     f"lay down, re-grasp by the shank")
            name = self.held
            yield from self.lay_down(name)
            raise Dropped(name)
        if ok and not self.joint_path_clear(self.q, q_mid):
            # the straight joint line sweeps the hand through the scene (a big turn near the fixture): turn higher up
            p, R = self.site_cmd()
            for extra in (0.08, 0.16, 0.24):
                q_hi, ok_hi = self.arm.solve(self.q, np.array([p[0], p[1], self.transit_z + extra]), R, iters=150)
                if ok_hi and not (self._box_ok(q_hi) and (not self.cfg.safety or path_safe(
                        self.q, q_hi, 10, self.cfg.box_margin, self.cfg.joint_margin_deg))):
                    continue        # that detour leaves the safety box: try higher, or carry straight
                if ok_hi and (self.joint_path_clear(q_hi, q_mid, n=8) or extra >= 0.24):
                    self.trace.events.append(f"{self.step}: carry path blocked, turning {extra:.2f} m higher")
                    yield from self.move_joint(q_hi, frac=self.cfg.carry_frac, grip=0.0)
                    break
        if ok:
            yield from self.move_joint(q_mid, frac=0.3 if gentle else cfg.carry_frac_small if small else (
                self.cfg.carry_frac_bolt if heavy_bolt else self.cfg.carry_frac), grip=0.0)
        yield from self.move((mid, Rs), cfg.v_near if gentle or small else cfg.v_fast, w=cfg.w_fast, grip=0.0,
                             tol_p=0.005, tol_r=0.03, max_steps=150)
        if gentle:
            yield from self.hold(4, 0.0)
        yield from self.move((above, Rs), v_sc, grip=0.0, tol_p=0.003, tol_r=0.02)
        if small and not self.grasped(self.held):
            raise Dropped(self.held)          # the pads closed on nothing: do not "place" an empty hand
        # the part may have slipped or swung in the hand during the carry: re-measure, the final moves use it
        self.measure_hold(self.held)

    def _small(self, name: str) -> bool:
        k = self.s.parts[name].kit
        return (k.shape == "washer" and k.thickness < 0.004) or (k.shape == "nut" and k.across_flats < 0.02)

    def tray_slot_xy(self, name: str, seat, pose: str = "") -> np.ndarray:
        """`tray_spread`: where in the tray this part goes. One tray goal (or the flag off): the tray centre. More:
        the part's slot along the tray's local y, clamped so the part's end stays `tray_spread_wall` off the wall."""
        xy0 = np.array([float(seat.xy[0]), float(seat.xy[1])])
        cfg = self.cfg
        half_y = float(seat.half[1]) if len(tuple(getattr(seat, "half", ()) or ())) > 1 else 0.0
        if not cfg.tray_spread or half_y <= 0.0:
            return xy0
        goals = [g2 for g2 in (getattr(self.s, "goals", ()) or ())
                 if g2.seat and g2.seat in self.s.seats and self.s.seats[g2.seat].kind == TRAY]
        alias = getattr(self, "alias", {}) or {}
        idx = [i for i, g2 in enumerate(goals) if name in (g2.part, alias.get(g2.part, g2.part))]
        if len(goals) < 2 or not idx:
            return xy0
        g = self.s.parts[name].kit
        if g.shape == "bolt" and pose != "standing":
            ext = 0.5 * (float(g.length) + float(g.head_height))        # lying along the tray's y
        elif g.shape == "bolt":
            ext = 0.5 * float(g.across_flats) / math.cos(math.pi / 6)   # standing on its head: the head's corners
        else:
            ext = 0.5 * float(getattr(g, "width", 0.03))
        room = max(0.0, half_y - ext - cfg.tray_spread_wall)
        v = cfg.tray_spread_frac * (-half_y + (idx[0] + 0.5) * 2.0 * half_y / len(goals))
        v = float(np.clip(v, -room, room))
        if abs(v) < 1e-9:
            return xy0
        self.trace.events.append(f"{self.step}: {name} tray slot {idx[0] + 1}/{len(goals)}: {1000 * v:+.0f} mm along "
                                 f"the tray")
        return np.asarray(seat.world((0.0, v)), float)

    def place_tray(self, name: str, seat, pose: str = "", last: bool = True) -> Iterator[Action]:
        g = self.s.parts[name].kit
        self.measure_hold(name)
        txy = self.tray_slot_xy(name, seat, pose)
        fy = np.array([-math.sin(seat.yaw), math.cos(seat.yaw), 0.0])
        Rp_now = self.pose(name)[1]
        self._set_phase(f"carry:{name}")
        zpref = [DOWN]
        if g.shape == "bolt":
            standing = float(Rp_now[2, 0]) < -0.8 or pose == "standing"
            if pose == "standing":
                zpref = lambda zs: min(1.0 - float(zs @ DOWN), 0.2 + abs(float(zs[2])))  # noqa: E731
            if standing:
                axis_opts, z = [np.array([0, 0, -1.0])], seat.floor_z + 0.5 * (g.length + g.head_height) + 0.004
            else:
                axis_opts, z = [fy, -fy], seat.floor_z + 0.5 * g.across_flats + 0.006
            body_axis = np.array([1.0, 0, 0])
        else:
            axis_opts, z = [UP, -UP], seat.floor_z + 0.5 * g.thickness + 0.005
            body_axis = np.array([0, 0, 1.0])
            if g.shape == "nut" and self._held_onedge == name and self._held_onedge_h is not None:
                # held on edge (onedge_tray_keep): keep the wrist as it is (the hand frame may model it flat or on
                # edge, the pads hold it on edge either way) and lower the site to its grasp height over the floor
                ps_now, Rs_now = self.r.site_live()
                pp_now, Rp_now2 = self.part_from_site(ps_now, Rs_now)
                c2 = np.array([txy[0], txy[1],
                               seat.floor_z + self._held_onedge_h + 0.006 + float(pp_now[2] - ps_now[2])])
                yield from self.carry_to(c2, Rp_now2, Rs_now, approach_up=0.06)
                self._set_phase(f"lower:{name}")
                yield from self.move(lambda: self.site_for_part(c2, Rp_now2), self.cfg.v_near, grip=0.0,
                                     tol_p=0.002, tol_r=0.02, settle=0.01, max_steps=80)
                yield from self.release(g.width, back=-0.08 * Rs_now[:, 2])
                return
        centre = np.array([txy[0], txy[1], z])
        ch = self.orient_part(body_axis, axis_opts, zpref, centre, n_roll=36)
        if ch is None and g.shape == "bolt" and getattr(self, "_picked_state", "") == "tilted":
            # side-held (it was leaning): lay it down clear of the fixture, the next attempt grasps it lying
            yield from self.lay_down(name)
            return
        if ch is None:
            self.trace.events.append(f"{self.step}: no collision-free tray pose, unchecked")
            ch = self.orient_part(body_axis, axis_opts, zpref, centre, check_ik=False)
        Rp, Rs = ch
        quick = self.cfg.tray_quick and not last
        yield from self.carry_to(centre, Rp, Rs, approach_up=0.06, low_cruise=quick)
        if pose == "standing" and float(np.linalg.norm(rot_err(self.site_for_part(centre, Rp)[1], Rs))) > math.radians(2):
            ch2 = self.orient_part(body_axis, axis_opts, zpref, centre, n_roll=36)
            if ch2 is not None:
                Rp, Rs = ch2
                yield from self.move(lambda: (self.site_for_part(centre, Rp)[0] + np.array([0, 0, 0.06]), Rs),
                                     self.cfg.v_near, grip=0.0, tol_p=0.003, tol_r=0.02)
        self._set_phase(f"lower:{name}")
        yield from self.move(lambda: self.site_for_part(centre, Rp), self.cfg.v_near, grip=0.0, tol_p=0.002,
                             tol_r=0.02, settle=None if self.cfg.tray_no_settle else 0.01, max_steps=80)
        if quick:
            # tray_quick, goal not the last: a 3-step release with no retreat (the next pick lifts from here)
            back = np.array([0.0, 0.0, float(self.cfg.tq_retreat)])
            yield from self.release(g.width, back=back, n_wait=self.cfg.tq_open_wait)
        else:
            yield from self.release(g.width, back=-0.08 * Rs[:, 2])

    def place_hole(self, name: str, seat, on: str = "") -> Iterator[Action]:
        g = self.s.parts[name].kit
        self.measure_hold(name)
        fx = self.s.fixture
        top = seat.top_z
        sink = float(np.clip(seat.radius + seat.chamfer - g.across_flats / math.sqrt(3.0), 0.0, seat.chamfer))
        rest_uh = top - sink
        if on and on in self.s.parts:          # through a washer lying over the hole: the head rests on it
            w = self.s.parts[on]
            top = float(w.pos[2]) + 0.5 * w.kit.thickness
            if self.cfg.through_top_from_seat and not self.inhand_reliable:
                top = max(top, seat.top_z + w.kit.thickness)
            rest_uh = top
            if self.cfg.btw_inhand_z and g.kit_id == "bolt_m30x100" and w.kit.shape == WASHER \
                    and getattr(self, "grasp_kind", "") == "head" and self.T_sp is not None \
                    and getattr(self, "_btwz_tsp", None) is not self.T_sp:
                tp_, tR_ = self.T_sp
                tp_ = np.asarray(tp_, float).copy()
                tp_[2] += float(self.cfg.btw_inhand_z)
                self.T_sp = (tp_, tR_)
                self._btwz_tsp = self.T_sp      # once per grasp (a new grasp makes a new T_sp)
                self.trace.events.append(f"{self.step}: {name} held offset {1000 * self.cfg.btw_inhand_z:+.1f} mm "
                                         f"along the site z (through-washer head grip)")
            self.apply_prec(name, "hole", on)
        press = self._head_press_ok(name, seat, on)
        m30_low = bool(getattr(self, "_m30_low", False) and getattr(self, "grasp_kind", "") == "head" and not on)
        if self.cfg.shank_inhand_y and g.kit_id == "bolt_m30x100" and not on \
                and getattr(self, "grasp_kind", "") not in ("head", "coaxial") and self.T_sp is not None \
                and getattr(self, "_shy_tsp", None) is not self.T_sp:
            tp_, tR_ = self.T_sp
            tp_ = np.asarray(tp_, float).copy()
            tp_[1] += float(self.cfg.shank_inhand_y)
            self.T_sp = (tp_, tR_)
            self._shy_tsp = self.T_sp
        # headings for the (horizontal) site z: away from the robot along the fixture x first
        hx = np.array([math.cos(fx.yaw), math.sin(fx.yaw), 0.0])
        hy = np.array([-math.sin(fx.yaw), math.cos(fx.yaw), 0.0])
        rad = np.array([seat.xy[0], seat.xy[1], 0.0])
        rad /= np.linalg.norm(rad)
        prefs = [hx, rad, (hx - hy) / math.sqrt(2), (hx + hy) / math.sqrt(2), -hy]
        c_xy = np.array(seat.xy)
        if self.cfg.probe_gate_fresh:
            retry = getattr(self, "_gate_retry_xy", {}).pop(seat.seat_id, None)
            if retry is not None:       # the last attempt here was gated out: aim at the bore centre it probed
                self.trace.events.append(f"{self.step}: {name} aims at the probed bore centre "
                                         f"{np.round(1000 * (retry - c_xy), 1).tolist()} mm from the seat estimate")
                c_xy = np.asarray(retry, float).copy()

        def centre_for(uh_z):
            return np.array([c_xy[0], c_xy[1], uh_z - g.under_head_x])

        pre = centre_for(top + (-g.tip_x + g.under_head_x) + self.cfg.insert_pre_h)   # tip 30 mm above the top face
        self._set_phase(f"carry:{name}")
        horiz = lambda zs: abs(float(zs[2]))  # noqa: E731
        # also collision-check the hand at the bottom of the insertion (a side-held bolt: wrist plate vs the table)
        full = float(pre[2] - centre_for(rest_uh)[2])
        wid = g.across_flats if self.grasp_kind == "head" else g.diameter
        down = lambda ps_, Rs_: min(full, self.pad_low_z_free(ps_, Rs_, wid) - top - 0.004)  # noqa: E731
        ch = self.orient_part(np.array([1.0, 0, 0]), [UP], horiz, pre, n_roll=36, check_down=down)
        capped = self._laydown_capped(name)
        release_lift = 0.0
        if ch is None and capped and self.grasp_kind != "head" and getattr(self, "_picked_state", "") == "lying":
            # laid down `laydown_cap` times already: accept a release a little higher (the down-pose check is what
            # fails when the hand frame is a few mm off along the shank) rather than another identical re-grasp
            for lift in np.linspace(0.008, self.cfg.laydown_lift_max, 2):
                ch = self.orient_part(np.array([1.0, 0, 0]), [UP], horiz, pre, n_roll=36,
                                      check_down=lambda ps_, Rs_, _l=float(lift): down(ps_, Rs_) - _l)
                if ch is not None:
                    release_lift = float(lift)
                    self.trace.events.append(f"{self.step}: {name} insert pose with the release {lift * 1000:.0f} mm higher")
                    break
        if ch is None and self.grasp_kind != "head":
            # side-held (it was leaning): no hand pose reaches the release depth clear of the table. Lay it down
            # lying, clear of the fixture; the next attempt grasps it by the head.
            yield from self.lay_down(name)
            return
        if ch is None:
            ch = self.orient_part(np.array([1.0, 0, 0]), [UP], horiz, pre, n_roll=36)
        if ch is None and not self.inhand_reliable:
            # with a camera source this means the hand frame is wrong (a bad aimed-at estimate): put it down and
            # grasp it again from a fresh look instead of forcing an unreachable insert
            self.trace.events.append(f"{self.step}: no IK for hole insert, laying it down")
            yield from self.lay_down(name)
            return
        if ch is None:
            self.trace.events.append(f"{self.step}: no IK for hole insert, unchecked")
            ch = self.orient_part(np.array([1.0, 0, 0]), [UP], horiz, pre, check_ik=False)
        Rp, Rs = ch
        yield from self.carry_to(pre, Rp, Rs, approach_up=0.05)
        # carry_to re-measured the bolt in the hand; if it turned, re-plan the (collision-checked) heading
        if float(np.linalg.norm(rot_err(self.site_for_part(pre, Rp)[1], Rs))) > math.radians(2):
            ch2 = self.orient_part(np.array([1.0, 0, 0]), [UP], horiz, pre, n_roll=36, check_down=down) or \
                self.orient_part(np.array([1.0, 0, 0]), [UP], horiz, pre, n_roll=36)
            if ch2 is not None:
                self.trace.events.append(f"{self.step}: bolt turned in the hand, re-planned the heading")
                Rp, Rs = ch2
                yield from self.move(lambda: (self.site_for_part(pre, Rp)[0] + np.array([0, 0, 0.05]), Rs),
                                     self.cfg.v_near, grip=0.0, tol_p=0.003, tol_r=0.02)
        yield from self.move(lambda: self.site_for_part(pre, Rp), self.cfg.v_near, grip=0.0, tol_p=0.0015,
                             tol_r=0.015, settle=0.01, max_steps=60)
        # fine xy alignment of the measured part over the hole (corrects sag / grasp slip)
        self.src.hint(Hint.PLACE_PRE, name, self.step)
        yield from self.align_part_xy(name, c_xy, pre[2], Rp, steps=30, tol=self.cfg.align_tol_hole)
        self._set_phase(f"insert:{name}")
        # lowest bearing-face height with the pads clear of the top face
        _ps, _ = self.site_for_part(pre, Rp)
        clear = self.pad_low_z_free(_ps, Rs, g.across_flats if self.grasp_kind == "head" else g.diameter) - top - \
            (self.cfg.m30_low_clear if m30_low and self.cfg.m30_low_grasp else
             self.cfg.m30_lone_clear if m30_low and self.cfg.m30_lone_clear > 0 else 0.004)
        uh_release = max(rest_uh + 0.001, (pre[2] + g.under_head_x) - clear + release_lift)
        if press:
            # pads' lowest corner head_press_clear over the seated head's top: after the drop the closing pads pass
            # over the head and press it from straight above
            pad_low_pre = clear + top + 0.004
            uh_press = (pre[2] + g.under_head_x) - (pad_low_pre - (rest_uh + g.head_height + self.cfg.head_press_clear))
            uh_release = max(uh_release, uh_press)
        tgt = centre_for(uh_release)
        # descend watching progress (proprio: the live site stops while the command goes on); on a stall the tip is
        # on the bore's rim or wall: back up 3 mm and try small offsets around the axis
        offsets = [(0.0, 0.0)] + [(r * math.cos(a), r * math.sin(a)) for r in (0.0012, 0.0024)
                                  for a in np.linspace(0, 2 * math.pi, 6, endpoint=False)]
        n_rim = self.cfg.rim_tries_cam
        line: list = []
        if self.cfg.insert_search and not self.inhand_reliable:
            # the 45 deg mouth chamfer (8 mm) self-centres a tip that lands on it: rings 4 mm apart cover a camera
            # fixture error out to ~12 mm; the narrow ring first (a tilted hold), the last entry is never tried
            u = np.array([Rs[0, 2], Rs[1, 2]])
            if self.cfg.search_line and float(np.linalg.norm(u)) > 0.5:
                # side-held upright: the bolt can only pivot about the pad axis (site y), so a tilted hold puts the
                # tip off along the approach direction (site z, horizontal) and nowhere else. Camera path M30: the
                # grasp lands ~11 mm along the shank from the plan and the bolt hangs 18-30 deg off the hand frame.
                u = u / float(np.linalg.norm(u))
                line = [(float(sg * r * u[0]), float(sg * r * u[1])) for r in (0.006, 0.012, 0.018) for sg in (1.0, -1.0)]
            offsets = (offsets[:1] + line + offsets[1:4] + [(r * math.cos(a), r * math.sin(a)) for r in (0.0045, 0.0085)
                                                         for a in np.linspace(0, 2 * math.pi, 6, endpoint=False)]
                       + [(0.0, 0.0)])
            n_rim = len(offsets) - 1
        elif capped and self.cfg.rim_wide_cam > 0.0024:
            # the narrow search failed `laydown_cap` times: search wider rings (8 directions each) before laying it down
            rings = np.linspace(0.0036, self.cfg.rim_wide_cam, max(1, int(round((self.cfg.rim_wide_cam - 0.0024) / 0.0012))))
            wide = [(r * math.cos(a), r * math.sin(a)) for r in rings for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
            offsets = offsets[:n_rim] + wide + [(0.0, 0.0)]     # the last entry is never tried: lay down first
            n_rim = len(offsets) - 1
        if self.cfg.insert_two_phase > 0:
            zf = centre_for(top + (-g.tip_x + g.under_head_x) + self.cfg.insert_two_phase)
            if float(zf[2]) > float(tgt[2]) + 0.002:
                yield from self.move(lambda: self.site_for_part(self._corrected(zf), Rp), self.cfg.v_near, grip=0.0,
                                     tol_p=0.001, tol_r=0.015, settle=0.003, max_steps=30)
        for k, (ox, oy) in enumerate(offsets):
            off = np.array([ox, oy, 0.0])
            yield from self.descend_watch(lambda: (self.site_for_part(self._corrected(tgt) + off, Rp)[0],
                                                   self.site_for_part(self._corrected(tgt) + off, Rp)[1]),
                                          self.cfg.v_fine)
            if self.last_descend or k == len(offsets) - 1:
                break
            tip_z = float((self.pose(name)[0] + g.tip_x * self.pose(name)[1][:, 0])[2])
            # in the bore: let go, gravity and the bore finish it. With a camera source the hand frame can be a few
            # mm off and a bolt jammed shallow tips over when let go, so keep searching until it is 2 cm in.
            if tip_z < top - (0.003 if self.inhand_reliable else 0.02):
                break
            self.trace.events.append(f"{self.step}: {name} stalled on the bore rim, offset {k + 1}")
            if self.out_of_time():
                self.trace.events.append(f"{self.step}: {name} out of steps: let go on the bore")
                break
            if not self.inhand_reliable and k + 1 >= n_rim:
                # the hand frame is off by more than the search covers: lay it down, re-grasp from a fresh look
                yield from self.lift(0.04, v=self.cfg.v_fine)
                yield from self.lay_down(name)
                return
            p_now, R_now = self.site_cmd()
            live_z = float(self.r.site_live()[0][2])
            yield from self.move((np.array([p_now[0], p_now[1], live_z + 0.003]), R_now), self.cfg.v_fine, grip=0.0,
                                 tol_p=0.001, tol_r=0.02, max_steps=20)
        tip_z = float((self.pose(name)[0] + g.tip_x * self.pose(name)[1][:, 0])[2])
        self._insert_stalled[name] = bool(k > 0 or not self.last_descend)
        learned_now = False
        if self.cfg.insert_search and k > 0 and not self.inhand_reliable and tip_z < top - 0.02 \
                and float(np.hypot(*offsets[k])) > 0.003 and offsets[k] not in line:
            fc0 = np.array(self._fix_corr, float).copy()
            self._learn_seat_offset(name, seat)          # (a line offset is the hand's tilt, not the fixture)
            learned_now = not np.array_equal(fc0, self._fix_corr)
        v2 = self.cfg.bore_probe_v2 and (not self.cfg.bore_probe_v2_kits or self.cfg.mf_probe_all
                                         or (self.cfg.mf_probe and g.kit_id == "bolt_m30x100")
                                         or g.kit_id in self.cfg.bore_probe_v2_kits.split(",")) \
            and (not self.cfg.bore_probe_v2_through_only
                 or (bool(on) and on in self.s.parts and self.s.parts[on].kit.shape == WASHER))
        through_w = v2 and bool(on) and on in self.s.parts and self.s.parts[on].kit.shape == WASHER
        skip_kit = (not on and not v2 and bool(self.cfg.bore_probe_skip_kits)
                    and g.kit_id in self.cfg.bore_probe_skip_kits.split(","))
        if self.cfg.bore_probe and not skip_kit and (not on or through_w) and ((v2 and tip_z < top - 0.002) or
                                               (not v2 and not self.inhand_reliable and tip_z < top - 0.02)):
            # the bore's xy is the camera fixture estimate: centre the shank in the bore by touch, and learn the
            # fixture's offset from it for the seats that come later. Contact lag makes one round noisy (~1.5 mm
            # residual), so iterate until the correction is under 0.5 mm (max 3 rounds).
            reach = max(seat.radius - 0.5 * g.diameter, 0.0) + self.cfg.probe_reach_extra
            if through_w:
                # don't shove the seated washer: lateral reach capped by its hole clearance (#150)
                reach = min(reach, max(0.5 * (self.s.parts[on].kit.hole - g.diameter) - 0.0005, 0.0))
            self._probe_seat = seat.seat_id
            last = None
            for _round in range(max(1, self.cfg.bore_probe_v2_rounds) if v2 else 1):
                yield from self.probe_centre(name, [np.array([1.0, 0.0]), np.array([0.0, 1.0])], reach,
                                             live_servo=self.cfg.live_servo_bore)
                if not v2 or self._probe_moved is None or float(np.linalg.norm(self._probe_moved)) < 0.0005:
                    break
                # oscillation guard: a correction larger than the previous round never converges
                if last is not None and float(np.linalg.norm(self._probe_moved)) > last:
                    break
                last = float(np.linalg.norm(self._probe_moved))
            if self.cfg.probe_gate > 0 and not self.out_of_time():
                why = "no wall" if self._probe_moved is None else ""
                if not why:
                    pp_, Rp_ = self.pose(name)
                    ax_ = 0.5 * (pp_[:2] + (pp_ + g.tip_x * Rp_[:, 0])[:2])
                    off_, lim_ = self._probe_gate_offset(seat, ax_, learned_now)
                    if off_ > lim_:
                        why = f"bore centre {1000 * off_:.1f} mm from the camera's"
                if why:
                    self.trace.events.append(f"{self.step}: {name} probe gate ({why}): not in {seat.seat_id}, "
                                             f"laid down for a re-grasp")
                    self._probed_at.pop(name, None)
                    if self.cfg.probe_gate_fresh:
                        if not why.startswith("no wall"):
                            self._gate_retry_xy = {**getattr(self, "_gate_retry_xy", {}),
                                                   seat.seat_id: self._gate_retry_aim(seat, ax_)}
                    yield from self.lift(0.06, v=self.cfg.v_fine)
                    yield from self.lay_down(name)
                    return
            if self._probe_moved is not None:
                self.learn_fixture_offset(name, seat)
        else:
            yield from self.align_part_xy(name, c_xy, tgt[2], Rp, steps=4)
        # Back off along the approach (release() turns it straight up when that would leave the safety box: wrist 2
        # past y = 0.45 on b&n seeds 301 / 313). A shank grasp opens wider than the head's corners first: opened
        # only to the shank (M30: 44 mm vs 53 mm corners) the pads catch the head on the way up and pull the bolt
        # back out of its bore.
        rel_w = g.across_flats if self.grasp_kind == "head" else max(g.diameter, g.across_flats * 2 / math.sqrt(3) + 0.002)
        if press and tip_z < top - 0.01:
            yield from self.release_press(name, rest_uh + g.head_height)
            return
        if m30_low:
            self.trace.events.append(f"{self.step}: {name} m30 lone release (low grasp {self.cfg.m30_low_grasp}, "
                                     f"gentle {self.cfg.m30_low_gentle})")
        if m30_low and self.cfg.m30_low_gentle:
            # gentle: unclamp just past the head's corners, lift the pads off straight up, then open (a full open
            # swings the pads on their arc and nudges the head off-centre)
            corners = g.across_flats * 2.0 / math.sqrt(3.0)
            yield from self.release(corners + self.cfg.m30_low_rel_gap - self.cfg.release_margin,
                                    back=np.array([0.0, 0.0, self.cfg.m30_low_retreat]), n_wait=self.cfg.release_wait)
            g0, g1 = self.r.grip_for_gap(corners + self.cfg.m30_low_rel_gap), self.r.grip_for_gap(corners + 0.02)
            n = max(1, self.cfg.m30_low_open_steps)
            for i in range(1, n + 1):
                yield from self._emit(np.zeros(6), g0 + (g1 - g0) * i / n)
            return
        yield from self.release(rel_w, back=-0.06 * Rs[:, 2], n_wait=self.cfg.release_wait + 2)
        if self.cfg.press_seat and not self.inhand_reliable and tip_z < top - 0.02:
            yield from self.press_head(name, np.asarray(self._corrected(tgt)[:2], float), rest_uh + g.head_height)
        elif self.cfg.press_chamfer and not self.inhand_reliable and tip_z < top - 0.02:
            now = self.cfg.step_budget - self._ep_left()
            if not (on or sink >= self.cfg.press_chamfer_min_sink):
                self.trace.events.append(f"{self.step}: {name} head rests on the flat face (sink {1000 * sink:.1f} mm): "
                                         f"no press")
            elif now > self.cfg.press_chamfer_max_step:
                self.trace.events.append(f"{self.step}: {name} no press (step {now} past {self.cfg.press_chamfer_max_step})")
            else:
                self.trace.events.append(f"{self.step}: {name} press {1000 * self.cfg.press_chamfer_depth:.1f} mm at "
                                         f"{self.cfg.press_chamfer_v} m/s (sink {1000 * sink:.1f} mm{', on a washer' if on else ''})")
                yield from self.press_head(name, np.asarray(self._corrected(tgt)[:2], float),
                                           rest_uh + g.head_height, v=self.cfg.press_chamfer_v,
                                           depth=self.cfg.press_chamfer_depth, slow_from=0.004)

    def _lone_bolt_plan(self) -> bool:
        """m30_lone_low: exactly one of the plan's goals moves a bolt."""
        alias = getattr(self, "alias", {})
        n = 0
        for x in self.s.goals:
            p = self.s.parts.get(alias.get(x.part, x.part))
            if p is not None and p.shape == "bolt":
                n += 1
        return n == 1

    def _head_press_ok(self, name: str, seat, on: str = "") -> bool:
        """head_press gate: a head grasp of a listed kit into a hole, no washer; a single goal, or the last goal in
        execution order of a task whose goals are all bolts into holes; no bigger bolt near the seat."""
        cfg = self.cfg
        if not cfg.head_press or on or seat is None or getattr(seat, "kind", "") != HOLE \
                or getattr(self, "grasp_kind", "") != "head" or name not in self.s.parts:
            return False
        g = self.s.parts[name].kit
        if g.shape != "bolt" or g.kit_id not in [k for k in cfg.head_press_kits.replace("+", ",").split(",") if k]:
            return False
        goals = list(self.s.goals)
        if len(goals) > 1:
            alias = getattr(self, "alias", {})
            order = getattr(self, "_order_parts", None) or [x.part for x in goals]
            if alias.get(order[-1], order[-1]) != name:
                return False
            for x in goals:
                st = self.s.seats.get(x.seat) if x.seat else None
                p = self.s.parts.get(alias.get(x.part, x.part))
                if x.on or st is None or st.kind != HOLE or p is None or p.shape != "bolt":
                    return False
        c = np.asarray(seat.xy, float)[:2]
        for n, p in self.s.parts.items():
            if n != name and p.shape == "bolt" and p.kit.diameter > g.diameter + 1e-4 \
                    and float(np.linalg.norm(np.asarray(p.pos, float)[:2] - c)) < cfg.head_press_bigger_r:
                self.trace.events.append(f"{self.step}: {name} no head press ({n} is bigger and near the seat)")
                return False
        return True

    def release_press(self, name: str, head_top: float) -> Iterator[Action]:
        """head_press: open just clear of the head's flats for head_press_rel_steps (no wait, no back-off), then
        close the pads to head_press_close over the dropped head and press head_press_depth past its seated top
        (`head_top`) with the pads' level lower edges, hold, lift 2 cm and open. The touch lands inside the
        success hold, so the episode cannot end on a bolt leaning in its chamfer."""
        cfg = self.cfg
        g = self.s.parts[name].kit
        self._set_phase(f"release:{self.held}")
        gw = self.r.grip_for_gap(g.across_flats + cfg.head_press_open)
        for _ in range(max(1, cfg.head_press_rel_steps)):
            yield from self._emit(np.zeros(6), gw)
        if self.held:
            pp, Rp = self.part_from_site(*self.r.site_live())
            self.placed[self.held] = (self.step, pp, Rp)
        self.src.hint(Hint.RELEASED, self.held or "", self.step)
        self.held, self.T_sp = None, None
        self._hold_read = None
        self._held_onedge = None
        self._soft_close = None
        self._set_phase(f"press:{name}")
        p0, R0 = self.site_cmd()
        x = np.array([0.0, 0.0, 1.0 if R0[2, 0] >= 0 else -1.0])      # site x along the (vertical) bolt axis
        zh = np.array([R0[0, 2], R0[1, 2], 0.0])
        if float(np.linalg.norm(zh)) > 0.5:
            z = zh / float(np.linalg.norm(zh))
            R1 = np.column_stack([x, np.cross(z, x), z])                 # same heading, pads' long edges level
        else:
            R1 = R0
        gc = self.r.grip_for_gap(cfg.head_press_close)
        low0 = self.pad_low_z_free(p0, R1, cfg.head_press_close)
        def at(zl):  # noqa: E306
            return (np.array([p0[0], p0[1], p0[2] + zl - low0]), R1)
        if cfg.head_press_over > 0:
            yield from self.move(at(head_top + cfg.head_press_over), 0.03, grip=gc, tol_p=0.0005, tol_r=0.01,
                                 max_steps=2)
        yield from self.move(at(head_top - cfg.head_press_depth), cfg.head_press_v, grip=gc, tol_p=0.0005, tol_r=0.01,
                             max_steps=4)
        yield from self.hold(max(0, cfg.head_press_hold), gc)
        # lift with the pads still nearly closed (they cannot grip the head), then open: opening on the head's top
        # face would drag it sideways
        yield from self.move(at(head_top + 0.02), cfg.v_near, grip=gc, tol_p=0.002, tol_r=0.03, max_steps=6)
        go = self.r.grip_for_gap(g.across_flats + cfg.release_margin)
        yield from self.gripper(go, max_steps=6)
        yield from self.move(at(head_top + 0.05), cfg.v_near, grip=go, tol_p=0.005, tol_r=0.05, max_steps=20)
        self.trace.events.append(f"{self.step}: {name} head press done")

    def _probe_gate_offset(self, seat, ax_xy: np.ndarray, learned_now: bool = False) -> tuple[float, float]:
        """(distance of the probed bore axis from the seat estimate, the gate it is held to). probe_gate_fresh off:
        the seat captured at do_goal time minus the current fixture offset (counts an offset learned since twice).
        On: the seat as the state reports it now (the offset applied once), and the wider probe_gate_learned when
        this insertion just learned the offset (the search found the bore there: the gate would only re-test it)."""
        ax_xy = np.asarray(ax_xy, float)[:2]
        if not self.cfg.probe_gate_fresh:
            return float(np.linalg.norm(ax_xy - (np.asarray(seat.xy, float) - self._fix_corr))), self.cfg.probe_gate
        aim = self._fresh_seat_xy(seat)
        lim = max(self.cfg.probe_gate, self.cfg.probe_gate_learned) if learned_now else self.cfg.probe_gate
        return float(np.linalg.norm(ax_xy - aim)), lim

    def _fresh_seat_xy(self, seat) -> np.ndarray:
        """The seat's xy read from the current state (with the learned fixture offset, applied exactly once)."""
        cur = (getattr(self.s, "seats", None) or {}).get(seat.seat_id)
        if cur is None:                 # not in the state any more: the captured seat, re-based on the offset now
            return np.asarray(seat.xy, float)[:2].copy()
        xy = np.asarray(cur.xy, float)[:2].copy()
        if not self.cfg.fixture_corr:   # _apply_fix_corr did not apply it: apply it here
            xy = xy + np.asarray(self._fix_corr, float)
        return xy

    def _gate_retry_aim(self, seat, ax_xy: np.ndarray) -> np.ndarray:
        """Where the next attempt at `seat` aims after a probe-gate reject: the probed bore centre, at most
        fixture_corr_max from the fresh seat estimate (never the identical aim that was just rejected)."""
        aim = self._fresh_seat_xy(seat)
        d = np.asarray(ax_xy, float)[:2] - aim
        n = float(np.linalg.norm(d))
        cap = float(self.cfg.fixture_corr_max)
        return aim + (d * (cap / n) if n > cap else d)

    def press_head(self, name: str, xy: np.ndarray, head_top: float, v: float | None = None,
                   depth: float | None = None, slow_from: float = 0.03) -> Iterator[Action]:
        """press_seat: a bolt let go in its bore can rest a little high on the chamfer. Close the pads, come straight
        down over the head and drive `depth` past its expected top at speed `v`: the descent stops on contact
        (proprio lag, descend_watch), so the push stays gentle (the governor's contact check backs a held-back
        command off). Then lift clear. `slow_from`: the height over the head's expected top where the slow stroke
        starts (the approach to it is at v_near)."""
        self._set_phase(f"press:{name}")
        v = self.cfg.v_fine * 0.5 if v is None else v
        depth = self.cfg.press_depth if depth is None else depth
        yield from self.gripper(0.0, max_steps=20)
        reach = self.r.reach_for_gap(max(0.0, self.r.gap())) + float(self.r.pad_half[1])
        _p, Rn = self.site_cmd()
        Rs = self._topdown_R(Rn[:, 1], p=np.array([xy[0], xy[1], head_top + reach]))
        above = np.array([xy[0], xy[1], head_top + reach + 0.03])
        yield from self.go_high(0.0, above, Rs)
        yield from self.move((above, Rs), self.cfg.v_near, grip=0.0, tol_p=0.002, tol_r=0.03, max_steps=80)
        if slow_from < 0.03:
            pre = (np.array([xy[0], xy[1], head_top + reach + slow_from]), Rs)
            yield from self.move(pre, self.cfg.v_fine, grip=0.0, tol_p=0.001, tol_r=0.03, max_steps=60)
        tgt = (np.array([xy[0], xy[1], head_top + reach - depth]), Rs)
        yield from self.descend_watch(lambda: tgt, v, max_steps=60, comply_gain=0.0)
        yield from self.hold(3, 0.0)
        yield from self.lift(0.05)

    def lay_down(self, name: str) -> Iterator[Action]:
        """Put a held bolt down lying on the table (axis horizontal, site z down), away from the fixture."""
        g = self.s.parts[name].kit
        self._set_phase(f"laydown:{name}")
        self.trace.events.append(f"{self.step}: {name} laid down for a re-grasp")
        if not hasattr(self, "_laydowns"):
            self._laydowns: dict[str, int] = {}
        if self._laydown_capped(name):         # the fallbacks were tried too: the other goals go first
            self._gave_up = {**getattr(self, "_gave_up", {}), name: getattr(self, "_round", 0)}
        self._laydowns[name] = self._laydowns.get(name, 0) + 1
        d = self._free_dir(name, 0.07)
        p0 = self.s.parts[name].pos
        land = np.array([p0[0] + 0.07 * d[0], p0[1] + 0.07 * d[1], self.s.table_z + g.lying_radius + 0.002])
        if self.cfg.laydown_spots:
            xy = self._laydown_spot(name, d)
            if xy is not None:
                land = np.array([xy[0], xy[1], land[2]])
        a_now = self.pose(name)[1][:, 0]
        h = np.array([a_now[0], a_now[1], 0.0])
        h = h / np.linalg.norm(h) if np.linalg.norm(h) > 0.2 else np.array([1.0, 0, 0])
        opts = [h, -h, np.array([-h[1], h[0], 0.0]), np.array([h[1], -h[0], 0.0])]
        ch = self.orient_part(np.array([1.0, 0, 0]), opts, [DOWN], land + np.array([0, 0, 0.03]), n_roll=36)
        if ch is None:
            ch = self.orient_part(np.array([1.0, 0, 0]), opts, [DOWN], land, check_ik=False)
        Rp, Rs = ch
        ps, _ = self.site_for_part(land, Rp)
        lift = max(0.0, self.s.table_z + 0.003 - self.pad_low_z_free(ps, Rs, g.diameter))
        land = land + np.array([0, 0, lift])
        yield from self.carry_to(land, Rp, Rs, approach_up=0.05)
        yield from self.move(lambda: self.site_for_part(land, Rp), self.cfg.v_near, grip=0.0, tol_p=0.002,
                             tol_r=0.03, settle=0.01, max_steps=60)
        yield from self.release(g.diameter, back=np.array([0, 0, 0.06]), n_wait=self.cfg.release_wait)
        if self.cfg.laydown_not_placed:
            self.placed.pop(name, None)        # audit #13: let go on the table for a re-grasp, not placed
            self._laid_down = name             # do_goal: no verify look on a lay-down

    def descend_watch(self, target: Callable[[], tuple[np.ndarray, np.ndarray]], v: float,
                      max_steps: int = 120, comply_gain: float | None = None) -> Iterator[Action]:
        """Drive the command to `target`; afterwards `self.last_descend` is True if the live site followed (within
        the sag it had before the descent + 2 mm), False if it stalled (contact). Proprio only."""
        live0, cmd0 = self.r.site_live()[0], self.site_cmd()[0]
        sag0 = float(live0[2]) - float(cmd0[2])
        bias_xy = (live0 - cmd0)[:2]
        comply = np.zeros(3)
        reached_at = None
        self.last_descend = False
        for i in range(max_steps):
            ps_t, Rs_t = target()
            gain = self.cfg.comply_gain if comply_gain is None else comply_gain
            if gain > 0:
                # a chamfer pushing the part toward the seat axis shows as the live wrist drifting sideways from the
                # command: follow it (admittance), so the chamfer can guide the part in
                dev = (self.r.site_live()[0] - self.site_cmd()[0])[:2] - bias_xy
                if float(np.linalg.norm(dev)) > 0.0007:
                    comply[:2] = np.clip(comply[:2] + gain * dev, -0.006, 0.006)
                ps_t = ps_t + comply
            dq, ep, er = self.arm.step_toward(self.q, ps_t, Rs_t, v, 0.5)
            yield from self._emit(dq, 0.0)
            lag = float(self.r.site_live()[0][2]) - float(self.site_cmd()[0][2])
            if ep < 0.001 and reached_at is None:
                reached_at = i
            if reached_at is not None:
                if lag - sag0 < 0.002:
                    self.last_descend = True
                    return
                if i - reached_at >= 10:
                    return

    def _laydown_spot(self, name: str, d0: np.ndarray) -> np.ndarray | None:
        """(laydown_spots) The first clear landing xy for a lay-down of `name` (see TeacherConfig.laydown_spots)."""
        p0 = np.asarray(self.s.parts[name].pos[:2], float)
        fx = self.s.fixture
        c, sn = math.cos(fx.yaw), math.sin(fx.yaw)
        others = [np.asarray(o.pos[:2], float) for n, o in self.s.parts.items() if n != name]

        def clear(xy: np.ndarray) -> bool:
            if not (0.35 <= xy[0] <= 0.85 and -0.48 <= xy[1] <= 0.35):
                return False
            dx, dy = xy[0] - fx.x, xy[1] - fx.y
            lx, ly = c * dx + sn * dy, -sn * dx + c * dy
            if math.hypot(max(abs(lx) - fx.half_footprint[0], 0), max(abs(ly) - fx.half_footprint[1], 0)) < 0.04:
                return False
            return all(float(np.linalg.norm(xy - o)) >= 0.07 for o in others)

        a0 = math.atan2(float(d0[1]), float(d0[0]))
        for r in (0.09, 0.06, 0.12):
            for da in (0, 30, -30, 60, -60, 90, -90, 120, -120):
                a = a0 + math.radians(da)
                xy = p0 + r * np.array([math.cos(a), math.sin(a)])
                if clear(xy):
                    return xy
        home = np.array([0.62, -0.28])
        u = home - p0
        if float(np.linalg.norm(u)) > 1e-6:
            u = u / float(np.linalg.norm(u))
            for r in (0.08, 0.12, 0.16, 0.20):
                xy = p0 + r * u
                if clear(xy):
                    return xy
        return None

    def _laydown_capped(self, name: str) -> bool:
        """Camera sources, laydown_cap on: this part has been laid down for a re-grasp `laydown_cap` times."""
        return (self.cfg.laydown_cap > 0 and not self.inhand_reliable
                and getattr(self, "_laydowns", {}).get(name, 0) >= self.cfg.laydown_cap)

    def _corrected(self, p: np.ndarray) -> np.ndarray:
        return p + getattr(self, "_xy_corr", np.zeros(3))

    def align_part_xy(self, name: str, c_xy: np.ndarray, z: float, Rp: np.ndarray, steps: int,
                      tol: float = 0.0012, min_steps: int = 2) -> Iterator[Action]:
        """Servo the held part onto (c_xy, z) from its measured pose, integrating the residual (sag, slip, a
        held bolt's tilt: its tip is what must be over the hole) into a site offset `_xy_corr`."""
        corr = getattr(self, "_xy_corr", np.zeros(3))
        ps_ = self.s.parts[name]
        for i in range(steps):
            pp, _R = self.pose(name)
            ref = pp
            off = np.zeros(3)
            if ps_.shape == "bolt":
                tip = pp + ps_.kit.tip_x * _R[:, 0]
                off = pp - tip
                ref = tip
            e = np.array([c_xy[0] - ref[0], c_xy[1] - ref[1], z - pp[2]])
            if i >= min_steps and np.linalg.norm(e[:2]) < tol and abs(e[2]) < 2 * tol:
                break
            corr = np.clip(corr + 0.5 * e, -0.03, 0.03)
            self._xy_corr = corr
            tgt = np.array([c_xy[0] + off[0] * 0, c_xy[1] + off[1] * 0, z]) + corr
            ps, Rs = self.site_for_part(tgt, Rp)
            dq, _ep, _er = self.arm.step_toward(self.q, ps, Rs, 0.05, 0.5)
            yield from self._emit(dq, 0.0)

    def place_washer_over_hole(self, name: str, seat) -> Iterator[Action]:
        """Washer flat on the block top, centred on the hole axis (WASHER_CENTRE_TOL 5 mm)."""
        g = self.s.parts[name].kit
        self.measure_hold(name)
        self.apply_prec(name, "washer")
        c = np.array([seat.xy[0], seat.xy[1], seat.top_z + 0.5 * g.thickness + 0.0015])
        yield from self._place_flat(name, c, release_up=0.06)

    def place_washer_on_bolt(self, name: str, base: str) -> Iterator[Action]:
        """Washer over the shank of a bolt standing on its head, down onto the head's bearing face."""
        g = self.s.parts[name].kit
        self.measure_hold(name)
        self.apply_prec(name, "washer")
        b = self.s.parts[base]
        bk = b.kit
        under = b.point(bk.under_head_x)
        tip = b.point(bk.tip_x)
        c = np.array([under[0], under[1], float(under[2]) + 0.5 * g.thickness + 0.002])
        pre_z = float(tip[2]) + 0.5 * g.thickness + 0.015
        if self.cfg.wob_rel_port:
            if bk.length <= self.cfg.wob_rel_long + 1e-6:
                if self.cfg.wob_rel_short >= 0:
                    c[2] = float(under[2]) + 0.5 * g.thickness + self.cfg.wob_rel_short
            elif self.cfg.wob_rel_thread >= 0:
                c[2] = float(tip[2]) - self.cfg.wob_rel_thread
        if self.cfg.wob_low_release and not self.inhand_reliable:
            c[2] -= self.cfg.wob_low_dz_thin if g.thickness < 0.004 else self.cfg.wob_low_dz_thick
        if self.cfg.wob_tip_drop >= 0:
            c[2] = float(tip[2]) + 0.5 * g.thickness + self.cfg.wob_tip_drop
            pre_z = max(pre_z, float(c[2]) + 0.005)

        def axis_xy():
            bb = self.s.parts[base]
            xy = bb.point(bk.tip_x)[:2] * 0.5 + bb.point(bk.under_head_x)[:2] * 0.5
            seen = self._base_look.get(base) if self.cfg.wob_tip_look else None
            if seen is not None and float(np.linalg.norm(seen - xy)) < self.cfg.wob_look_keep:
                return seen.copy()
            return xy
        yield from self._place_flat(name, c, pre_z=pre_z, release_up=0.05, base=base, track_xy=axis_xy)
        if self.cfg.wob_press and not self.inhand_reliable and self._wob_short(base) and name not in self._pressed:
            self._pressed.add(name)          # once per washer: a second press on a moved bolt can knock it over
            yield from self.press_washer_down(name, base, axis_xy())

    def _wob_short(self, base: str) -> bool:
        """`wob_max_bolt_len`: the standing bolt is short enough for wob_skip_inhand_look / wob_press."""
        lim = self.cfg.wob_max_bolt_len
        return base in self.s.parts and (lim <= 0 or self.s.parts[base].kit.length <= lim + 1e-6)

    def look_at_base(self, base: str) -> Iterator[Action]:
        """`wob_tip_look`: before picking the washer, a close wrist look at the standing bolt with an empty hand; the
        teacher keeps that axis xy for the placement (a later tripod refresh may move the estimate again)."""
        if base not in self.s.parts or self.inhand_reliable or base in self._base_look:
            return
        b = self.s.parts[base]
        if b.shape != "bolt" or b.cls() != "standing":
            return
        yield from self.relook(base, force=True)
        b = self.s.parts.get(base)
        if b is not None and b.cls() == "standing":
            k = b.kit
            self._base_look[base] = 0.5 * (b.point(k.under_head_x)[:2] + b.point(k.tip_x)[:2])
            self.trace.events.append(f"{self.step}: {base} empty-hand look: axis "
                                     f"{np.round(self._base_look[base], 4).tolist()}")


    def press_washer_down(self, name: str, base: str, xy: np.ndarray) -> Iterator[Action]:
        """`wob_press`: pads closed to the shank + 6 mm (they straddle it, their tips over the washer's ring), down
        from above the tip until the tips reach the seated washer's top face (or stall on a washer bound higher up
        the shank, pushing it down), then back up. Heights from the kit (head on the table)."""
        if name not in self.s.parts or base not in self.s.parts:
            return
        cfg = self.cfg
        kw, kb = self.s.parts[name].kit, self.s.parts[base].kit
        gap = kb.diameter + 0.006
        if gap > kw.outer_diameter - 0.004:
            return
        uz = self.s.table_z + kb.head_height
        tz = uz + kb.length
        _p, R = self.site_cmd()
        Rs = self._topdown_R(R[:, 1])
        g = self.r.grip_for_gap(gap)
        self._set_phase(f"press:{name}")
        above = self._site_for_pad_tip(xy, Rs, gap, tz + 0.012)
        yield from self.move((above + np.array([0, 0, 0.02]), Rs), cfg.v_near, grip=g, tol_p=0.003, tol_r=0.03,
                             max_steps=60)
        yield from self.move((above, Rs), cfg.v_near, grip=g, tol_p=0.0015, tol_r=0.02, max_steps=40)
        yield from self.gripper(g, max_steps=10)
        low = self._site_for_pad_tip(xy, Rs, gap, uz + kw.thickness - 0.001)
        yield from self.move((low, Rs), cfg.v_fine, grip=g, tol_p=0.001, tol_r=0.02, max_steps=90)
        yield from self.hold(4, g)
        lag = float(self.r.site_live()[0][2]) - float(low[2])
        self.trace.events.append(f"{self.step}: {name} pressed down the shank (live {1000 * lag:.1f} mm above)")
        p_now, R_now = self.site_cmd()
        yield from self.move((np.array([p_now[0], p_now[1], max(float(p_now[2]), float(above[2])) + 0.03]), R_now),
                             cfg.v_near, grip=g, tol_p=0.004, tol_r=0.05, max_steps=60)

    def _place_flat(self, name: str, c: np.ndarray, pre_z: float | None = None, release_up: float = 0.06,
                    track_xy: Callable[[], np.ndarray] | None = None, base: str = "") -> Iterator[Action]:
        """Carry a flat-held part (axis along the site z) to centre c, lowering straight down from pre_z."""
        g = self.s.parts[name].kit
        Rp_now = self.pose(name)[1]
        flip = float(Rp_now[2, 2]) < 0
        yaw_now = math.atan2(Rp_now[1, 0], Rp_now[0, 0])
        pre = np.array([c[0], c[1], pre_z if pre_z is not None else c[2] + 0.03])
        if self.cfg.wrist3_short:
            yaw_now = self._yaw_least_wrist3(yaw_now, pre, flip, math.pi / 3 if g.shape == "nut" else math.pi)
        Rp = rot_z(yaw_now) @ (np.diag([1.0, -1.0, -1.0]) if flip else np.eye(3))
        Rs = Rp @ self.T_sp[1].T
        self._set_phase(f"carry:{name}")
        yield from self.carry_to(pre, Rp, Rs, approach_up=0.04)
        yield from self.move(lambda: self.site_for_part(pre, Rp), self.cfg.v_near, grip=0.0, tol_p=0.0015,
                             tol_r=0.01, settle=0.01, max_steps=60)
        self._xy_corr = np.zeros(3)
        xy = (lambda: track_xy()) if track_xy is not None else (lambda: c[:2])
        skip_look = base and not self.inhand_reliable and (
            (self.cfg.wob_skip_inhand_look and self._wob_short(base))
            or (self.cfg.wob_tip_look and base in self._base_look))
        quick = bool(self.cfg.wob_quick and base and track_xy is not None)
        if skip_look and self.cfg.wob_settle_steps:
            # the held washer stops swinging before the descent (the in-hand look's hold, without its look)
            yield from self.hold(self.cfg.wob_quick_settle if quick else self.cfg.wob_settle_steps, 0.0)
            pre = np.array([*xy(), pre[2]])
            yield from self.move(lambda: self.site_for_part(pre, Rp), self.cfg.v_near, grip=0.0, tol_p=0.0015,
                                 tol_r=0.01, settle=0.01, max_steps=40)
        if base and not self.inhand_reliable and not skip_look and self._look_open(base):
            # the base part has had no close look yet: look at it now
            self._spend_look(base)
            self.src.hint(Hint.HOVER, base, self.step)
            yield from self.hold(12, 0.0)
            pre = np.array([*xy(), pre[2]])
            yield from self.move(lambda: self.site_for_part(pre, Rp), self.cfg.v_near, grip=0.0, tol_p=0.0015,
                                 tol_r=0.01, settle=0.01, max_steps=40)
        yield from self.align_part_xy(name, xy(), pre[2], Rp, steps=self.cfg.wob_quick_align if (quick and skip_look) else 10)
        self.src.hint(Hint.PLACE_PRE, name, self.step)
        self._set_phase(f"insert:{name}")

        if track_xy is None:
            def tgt():
                cc = np.array([*xy(), c[2]])
                return self.site_for_part(self._corrected(cc), Rp)

            yield from self.move(tgt, self.cfg.v_fine, grip=0.0, tol_p=0.001, tol_r=0.01, settle=0.01, max_steps=120)
            # the live wrist lags / sags behind the command at the bottom: servo the measured part onto the centre
            yield from self.align_part_xy(name, xy(), c[2], Rp, steps=self.cfg.flat_align_steps,
                                          tol=self.cfg.align_tol_hole)
        else:
            # over a shank (2 mm play): watch for a stall on the shank tip, then back up and try offsets around it
            tries = [(0.0, 0.0)] + [(r * math.cos(a), r * math.sin(a)) for r in (0.0015, 0.003)
                                    for a in np.linspace(0, 2 * math.pi, 6, endpoint=False)]
            if self.cfg.wob_rel_port and self.cfg.wob_rel_pady:
                ys = (Rp @ self.T_sp[1].T)[:, 1]
                tries = [(ox - self.cfg.wob_rel_pady * float(ys[0]), oy - self.cfg.wob_rel_pady * float(ys[1]))
                         for ox, oy in tries]
            for k, (ox, oy) in enumerate(tries):
                dxy = np.array([ox, oy, 0.0])
                if k:
                    yield from self.move(lambda: self.site_for_part(self._corrected(pre) + dxy, Rp), self.cfg.v_near,
                                         grip=0.0, tol_p=0.0015, tol_r=0.01, max_steps=40)
                yield from self.descend_watch(
                    lambda: self.site_for_part(self._corrected(np.array([*xy(), c[2]])) + dxy, Rp), self.cfg.v_fine,
                    comply_gain=self.cfg.wob_rel_comply if (self.cfg.wob_rel_port and base) else None)
                if self.last_descend:
                    break
                if float(self.pose(name)[0][2]) < pre[2] - 0.02:   # past the shank tip: it is on, let go
                    break
                self.trace.events.append(f"{self.step}: {name} stalled on the shank, try {k + 1}")
                if self.out_of_time():
                    self.trace.events.append(f"{self.step}: {name} out of steps: let go on the shank")
                    break
        wob = bool(self.cfg.wob_rel_port and base)
        if self.cfg.release_unload and ((track_xy is None and not base) or (wob and self.cfg.wob_rel_unload)):
            yield from self._unload()
        if quick and self.cfg.wob_quick_ramp:
            yield from self.hold(self.cfg.wob_quick_ramp, self.r.grip_for_gap(g.width + self.cfg.wob_quick_crack))
        yield from self.release(g.width, back=np.array([0, 0, release_up]),
                                n_wait=self.cfg.wob_quick_wait if quick else self.cfg.release_wait,
                                guided=(track_xy is None and not base) or (wob and self.cfg.wob_rel_guided))

    def _unload(self) -> Iterator[Action]:
        """(release_unload) The commanded site pose is held far from the live wrist by a contact (the pads on the block):
        move the command back to the live pose, pads still closed, so opening them stores no error to snap out."""
        p_cmd, R_cmd = self.site_cmd()
        p_live = np.asarray(self.r.site_live()[0], float)
        gap = float(np.linalg.norm(p_live - p_cmd))
        if gap < self.cfg.release_unload_min:
            return
        self.trace.events.append(f"{self.step}: {self.held} unload {1000 * gap:.1f} mm of contact error before the release")
        for _ in range(12):
            p_live = np.asarray(self.r.site_live()[0], float)
            dq, ep, _er = self.arm.step_toward(self.q, p_live, R_cmd, self.cfg.v_fine, 0.5)
            if ep < 0.0005:
                break
            yield from self._emit(dq, 0.0)

    def out_of_time(self) -> bool:
        """True when another insertion retry would not finish inside the step budget (`endgame_release`)."""
        return bool(self.cfg.endgame_release) and self._ep_left() <= self.cfg.endgame_steps

    def place_pocket(self, name: str, seat) -> Iterator[Action]:
        g = self.s.parts[name].kit
        self.measure_hold(name)
        self.apply_prec(name, "pocket")
        Rp_now = self.pose(name)[1]
        yaw_now = math.atan2(Rp_now[1, 0], Rp_now[0, 0])
        k = round((seat.flat_normal_yaw - yaw_now) / (math.pi / 3))
        yaw_t = seat.flat_normal_yaw - k * math.pi / 3
        c = np.array([seat.xy[0], seat.xy[1], seat.floor_z + 0.5 * g.thickness + 0.0008])
        pre = c + np.array([0, 0, seat.top_z - seat.floor_z + 0.012])
        # nut axis up or down (as held), yaw onto the pocket flats
        flip = float(Rp_now[2, 2]) < 0
        if self.cfg.wrist3_short:
            yaw_t = self._yaw_least_wrist3(yaw_t, pre, flip, math.pi / 3)
        Rp = rot_z(yaw_t) @ (np.diag([1.0, -1.0, -1.0]) if flip else np.eye(3))
        Rs = Rp @ self.T_sp[1].T
        self._set_phase(f"carry:{name}")
        yield from self.carry_to(pre, Rp, Rs, approach_up=0.04)
        yield from self.move(lambda: self.site_for_part(pre, Rp), self.cfg.v_near, grip=0.0, tol_p=0.0015,
                             tol_r=0.01, settle=0.01, max_steps=60)
        self._xy_corr = np.zeros(3)
        self.src.hint(Hint.PLACE_PRE, name, self.step)
        yield from self.align_part_xy(name, c[:2], pre[2], Rp, steps=self.cfg.align_steps_pocket,
                                      tol=self.cfg.align_tol_pocket)
        self._set_phase(f"insert:{name}")
        # Lower to just above the top face, then down to the floor; if the nut stalls on the lead-in (live site
        # held above the command: proprio only), lift a little, turn it +-12/24 deg about its axis and try again.
        top_c = c + np.array([0, 0, seat.top_z - seat.floor_z + 0.0015])
        yield from self.move(lambda: self.site_for_part(self._corrected(top_c), Rp), self.cfg.v_near, grip=0.0,
                             tol_p=0.0015, tol_r=0.01, settle=0.01, max_steps=60)
        yield from self.align_part_xy(name, c[:2], top_c[2], Rp, steps=max(6, self.cfg.align_steps_pocket // 2),
                                      tol=self.cfg.align_tol_pocket)
        seated = False
        # tries: as planned, then the hand frame is off sideways (2 / 4 mm rings), then the flats are off (yaw)
        tries = [(0.0, 0.0, 0.0)]
        tries += [(r * math.cos(a), r * math.sin(a), 0.0) for r in (0.002, 0.004)
                  for a in np.linspace(0, 2 * math.pi, 6, endpoint=False)]
        if self.cfg.insert_search and not self.inhand_reliable:
            # past the 4 mm lead-in: coarse rings out to 10 mm (a camera fixture error)
            # (6 directions at 7 mm, 12 at 10 mm: neighbours ~5 mm apart, inside the lead-in's reach)
            tries += [(r * math.cos(a), r * math.sin(a), 0.0) for r, n in ((0.007, 6), (0.010, 12))
                      for a in np.linspace(math.pi / 6, 2 * math.pi + math.pi / 6, n, endpoint=False)]
        tries += [(0.0, 0.0, 12.0), (0.0, 0.0, -12.0), (0.0, 0.0, 24.0), (0.0, 0.0, -24.0)]
        Rq = Rp
        search, guided, endgame = self.cfg.insert_search and not self.inhand_reliable, False, False
        seat_key = getattr(seat, "name", None) or tuple(np.round(np.asarray(seat.xy, float), 3))
        resume = self._search_resume.get(seat_key, 0) if search else 0
        if 0 < resume < len(tries) - 1:
            # an earlier insertion here already stalled through the inner tries: carry on from where it stopped
            tries = tries[:1] + tries[resume:]
            self.trace.events.append(f"{self.step}: {name} search resumes at try {resume + 1}")
        for k, (ox, oy, off) in enumerate(tries):
            Rq = rot_z(math.radians(off)) @ Rp
            dxy = np.array([ox, oy, 0.0])
            if k:
                yield from self.move(lambda: self.site_for_part(self._corrected(top_c + dxy + np.array([0, 0, 0.002])), Rq),
                                     self.cfg.v_near, grip=0.0, tol_p=0.0015, tol_r=0.01, max_steps=40)
            yield from self.descend_watch(lambda: self.site_for_part(self._corrected(c) + dxy, Rq), self.cfg.v_fine, 90,
                                          comply_gain=self.cfg.pocket_comply)
            seated = self.last_descend
            if seated:
                break
            low = float(self.pose(name)[0][2]) - 0.5 * g.thickness < seat.floor_z + 0.003
            r_off = float(math.hypot(ox, oy))
            if low and search and r_off > 0.001 and not guided and not self.cfg.pocket_probe:
                # (with pocket_probe the low stall is handled by the wall probe, which centres a nut that is in)
                # insert_search: low but stalled at a search offset = the nut tipped into the lead-in on that side:
                # the pocket lies further out that way. Step out along it instead of letting a tilted nut go.
                guided = True
                u = np.array([ox, oy]) / r_off
                tries[k + 1:k + 1] = [(float(u[0] * r), float(u[1] * r), 0.0) for r in (r_off + 0.003, r_off + 0.006)
                                      if r <= 0.0125]
                self.trace.events.append(f"{self.step}: {name} tipped into the lead-in at "
                                         f"{np.round(1000 * np.array([ox, oy]), 1).tolist()} mm: searching further that way")
                continue
            if low:
                seated = self.cfg.pocket_probe   # down on the floor already (the last mm stalled): let go
                break
            self.trace.events.append(f"{self.step}: {name} stalled on the pocket, try {k + 1}")
            if self.out_of_time():
                self.trace.events.append(f"{self.step}: {name} out of steps: let go on the pocket")
                seated, endgame = True, True
                break
            if k >= 10 and self.inhand_reliable:
                break
        self._insert_stalled[name] = not (k == 0 and seated)
        if search:
            self._search_resume[seat_key] = 0 if seated else (resume + k if resume else k + 1)
        if self.cfg.insert_search and seated and not endgame and k > 0 and not self.inhand_reliable and \
                float(np.hypot(tries[k][0], tries[k][1])) > 0.003:
            self._learn_seat_offset(name, seat)
        if seated and self.cfg.pocket_probe and not self.inhand_reliable:
            # the pocket's xy comes from the camera fixture estimate (often 5-7 mm off): find its centre by touch,
            # along two flat normals of the pocket
            n1 = seat.flat_normal_yaw
            axes = [np.array([math.cos(n1), math.sin(n1)]), np.array([math.cos(n1 + math.pi / 3), math.sin(n1 + math.pi / 3)])]
            reach = 0.5 * max(seat.across_flats - g.across_flats, 0.0) + self.cfg.probe_reach_extra
            self._probe_seat = seat.seat_id
            if self.cfg.pocket_probe3:
                dirs = [np.array([math.cos(n1 + j * 2 * math.pi / 3), math.sin(n1 + j * 2 * math.pi / 3)])
                        for j in range(3)]
                yield from self.probe_centre3(name, dirs, reach, live_servo=self.cfg.live_servo_pocket)
            else:
                yield from self.probe_centre(name, axes, reach, live_servo=self.cfg.live_servo_pocket)
        elif seated:
            yield from self.align_part_xy(name, c[:2], c[2], Rq, steps=4)
        yield from self.release(g.across_flats, back=np.array([0, 0, 0.07]), n_wait=self.cfg.release_wait)

    def _settle(self, max_steps: int = 10, tol: float = 0.0002) -> Iterator[Action]:
        """Hold until the live wrist stops moving (two successive live readings within tol)."""
        prev = self.r.site_live()[0].copy()
        for _ in range(max_steps):
            yield from self.hold(1, 0.0)
            now = self.r.site_live()[0].copy()
            if float(np.linalg.norm(now - prev)) < tol:
                return
            prev = now

    def _probe_dir(self, cmd0: np.ndarray, live0: np.ndarray, R0: np.ndarray, n: np.ndarray, reach: float
                   ) -> Iterator[Action]:
        """Slide the held part from cmd0 along n until it meets a wall: the live wrist falls `probe_lag` behind the
        command, both measured from this probe's own settled start (proprio only). Sets `self._probe_hit` to the
        live position along n at contact, relative to live0 (None: no wall within `reach`), then returns to cmd0."""
        cfg = self.cfg
        dt = 0.05
        self._probe_hit = None
        yield from self._settle(3) if cfg.speed_probe else self._settle()
        live_s = self.r.site_live()[0].copy()
        cmd_s = self.site_cmd()[0].copy()
        start = float((cmd_s - cmd0) @ n)
        log = []
        pv = cfg.probe_v * (2.0 if cfg.speed_probe_v else 1.0)
        step_len = pv * dt
        prev_live, slow = 0.0, 0
        for i in range(int((reach - start) / step_len) + 6):
            d = min(start + (i + 1) * step_len, reach + cfg.probe_overrun)
            dq, _ep, _er = self.arm.step_toward(self.q, cmd0 + d * n, R0, pv * 2, 0.5)
            yield from self._emit(dq, 0.0)
            moved_cmd = float((self.site_cmd()[0] - cmd_s) @ n)
            moved_live = float((self.r.site_live()[0] - live_s) @ n)
            log.append((round(1000 * moved_cmd, 2), round(1000 * moved_live, 2)))
            inc = moved_live - prev_live
            prev_live = moved_live
            # a wall: the live wrist stops (its per-step advance falls well under the commanded one) while the
            # command runs on; free-motion tracking lag alone keeps the live advancing
            slow = slow + 1 if (i >= 1 and inc < cfg.probe_stall_frac * step_len) else 0
            if slow >= 2 or moved_cmd - moved_live > cfg.probe_lag:
                self._probe_hit = float((self.r.site_live()[0] - live0) @ n)
                break
        if cfg.probe_debug:
            self.trace.events.append(f"{self.step}: probe dir {np.round(n[:2], 2).tolist()} log {log}")
        yield from self.move((cmd0, R0), cfg.v_fine, grip=0.0, tol_p=0.0003, tol_r=0.01, max_steps=12)

    def probe_centre3(self, name: str, dirs: list[np.ndarray], reach: float, live_servo: bool = False
                      ) -> Iterator[Action]:
        """pocket_probe3: probe_centre from three wall contacts along flat normals n_k 120 deg apart. Contact k at
        h_k (live, along n_k, from live0) satisfies h_k = r' - n_k . c (c: the part's offset from the pocket centre,
        r': clearance minus the contact lag, the same for every flat wall), so the three solve for (c, r') exactly;
        the move is d = -c. Same bookkeeping as probe_centre (`_probe_moved`, `_probed_at`, live servo)."""
        cfg = self.cfg
        self._set_phase(f"probe:{name}")
        self._probe_moved = None
        p0, R0 = self.site_cmd()
        cmd0 = p0 + np.array([0.0, 0.0, cfg.probe_lift])
        yield from self.move((cmd0, R0), cfg.v_fine, grip=0.0, tol_p=0.0004, tol_r=0.01, max_steps=6)
        yield from self._settle()
        live0 = self.r.site_live()[0].copy()
        cmd0 = self.site_cmd()[0].copy()
        hits = []
        for a in dirs:
            n = np.array([float(a[0]), float(a[1]), 0.0])
            yield from self._probe_dir(cmd0, live0, R0, n, reach)
            if self._probe_hit is None:
                self.trace.events.append(f"{self.step}: {name} probe: no wall within {1000 * reach:.1f} mm")
                return
            hits.append(float(self._probe_hit))
        A = np.array([[-float(a[0]), -float(a[1]), 1.0] for a in dirs])
        try:
            c0, c1, _r = np.linalg.solve(A, np.array(hits))
        except np.linalg.LinAlgError:
            return
        d = -np.array([c0, c1])
        if float(np.linalg.norm(d)) > reach:
            self.trace.events.append(f"{self.step}: {name} probe offset {np.round(1000 * d, 2).tolist()} mm implausible")
            return
        self._probe_moved = d
        self._probed_at[name] = (self.step, getattr(self, "_probe_seat", None))
        self.trace.events.append(f"{self.step}: {name} probe3 hits {[round(1000 * h, 2) for h in hits]} mm, moved "
                                 f"{np.round(1000 * d, 2).tolist()} mm")
        tgt = cmd0 + np.array([d[0], d[1], -cfg.probe_lift])
        yield from self.move((tgt, R0), cfg.v_fine, grip=0.0, tol_p=0.0003, tol_r=0.01, max_steps=15)
        yield from self.hold(2, 0.0)
        if live_servo:
            yield from self.servo_live_xy(live0[:2] + d, tgt, R0, name)

    def probe_centre(self, name: str, axes: list[np.ndarray], reach: float, live_servo: bool = False
                     ) -> Iterator[Action]:
        """Centre the held part in the seat it is down in, by touch: along each of two axes a_k slide it both ways
        to the walls; the midpoint of the two contacts is where it is centred along a_k (exact for a round bore,
        and for a hex pocket when a_k are flat normals; the contact lag cancels). The displacement d solving
        a_k . d = m_k then moves the site there. The walls locate the seat, free of the camera's fixture estimate
        and of the hand frame. `self._probe_moved` = d (xy, m), or None if a probe found no wall."""
        cfg = self.cfg
        self._set_phase(f"probe:{name}")
        self._probe_moved = None
        p0, R0 = self.site_cmd()
        cmd0 = p0 + np.array([0.0, 0.0, cfg.probe_lift])
        yield from self.move((cmd0, R0), cfg.v_fine, grip=0.0, tol_p=0.0004, tol_r=0.01, max_steps=6)
        yield from self._settle(3) if cfg.speed_probe else self._settle()
        live0 = self.r.site_live()[0].copy()
        cmd0 = self.site_cmd()[0].copy()
        mids = []
        for a in axes:
            a = np.array([float(a[0]), float(a[1]), 0.0])
            hits = []
            for sgn in (1.0, -1.0):
                yield from self._probe_dir(cmd0, live0, R0, sgn * a, reach)
                if self._probe_hit is None:
                    self.trace.events.append(f"{self.step}: {name} probe: no wall within {1000 * reach:.1f} mm")
                    return
                hits.append(sgn * self._probe_hit)
            mids.append(0.5 * (hits[0] + hits[1]))
        A = np.array([[a[0], a[1]] for a in axes])
        d = np.linalg.solve(A, np.array(mids))
        if float(np.linalg.norm(d)) > reach:
            self.trace.events.append(f"{self.step}: {name} probe offset {np.round(1000 * d, 2).tolist()} mm implausible")
            return
        self._probe_moved = d
        self._probed_at[name] = (self.step, getattr(self, "_probe_seat", None))
        self.trace.events.append(f"{self.step}: {name} probe mids {[round(1000 * m, 2) for m in mids]} mm, moved "
                                 f"{np.round(1000 * d, 2).tolist()} mm")
        tgt = cmd0 + np.array([d[0], d[1], -cfg.probe_lift])
        yield from self.move((tgt, R0), cfg.v_fine, grip=0.0, tol_p=0.0003, tol_r=0.01, max_steps=15)
        yield from self.hold(2, 0.0)
        if live_servo:
            yield from self.servo_live_xy(live0[:2] + d, tgt, R0, name)

    def servo_live_xy(self, live_xy: np.ndarray, cmd: np.ndarray, R: np.ndarray, name: str = "") -> Iterator[Action]:
        """Hold the command's height and rotation, and shift its xy until the LIVE wrist is within live_servo_tol of
        `live_xy` (proprio only; the servo's steady offset is what is cancelled). At most live_servo_steps steps."""
        cfg = self.cfg
        cmd = np.asarray(cmd, float).copy()
        e0 = None
        for i in range(cfg.live_servo_steps):
            e = np.asarray(live_xy, float) - self.r.site_live()[0][:2]
            if e0 is None:
                e0 = e.copy()
            if float(np.linalg.norm(e)) < cfg.live_servo_tol:
                break
            cmd[:2] += cfg.live_servo_gain * np.clip(e, -0.002, 0.002)
            dq, _ep, _er = self.arm.step_toward(self.q, cmd, R, cfg.v_fine, 0.5)
            yield from self._emit(dq, 0.0)
        e = np.asarray(live_xy, float) - self.r.site_live()[0][:2]
        self.trace.events.append(f"{self.step}: {name} live servo {np.round(1000 * (e0 if e0 is not None else e), 2).tolist()}"
                                 f" -> {np.round(1000 * e, 2).tolist()} mm")

    def learn_fixture_offset(self, name: str, seat) -> None:
        """After a bolt was centred in its bore by touch: the bore's true centre is the held bolt's axis (the pads
        centre the shank across them, and the in-hand depth is known from the grasp geometry), so the camera
        fixture estimate is off by that minus the bore estimate. Every later seat is shifted by it (`_observe`)."""
        pp, Rp = self.pose(name)
        tip = pp + self.s.parts[name].kit.tip_x * Rp[:, 0]
        axis_xy = 0.5 * (pp[:2] + tip[:2])
        corr = axis_xy - (np.asarray(seat.xy, float) - self._fix_corr)
        if float(np.linalg.norm(corr)) <= self.cfg.fixture_corr_max:
            self._fix_corr = corr
            self.trace.events.append(f"{self.step}: fixture offset from {seat.name if hasattr(seat, 'name') else 'bore'}"
                                     f": {np.round(1000 * corr, 2).tolist()} mm")

    # ================================================================ goal logic
    def state_of(self, name: str) -> str:
        ps = self.s.parts[name]
        cls = ps.cls()
        if self._stale_after_push(name):
            return "flat"
        if cls == "standing" and not self.inhand_reliable and ps.shape == "bolt" and self._lean_face(ps) is not None:
            # cameras read a bolt leaning on a face of the raised block (head on the table, tip against the face)
            # as standing: treat it as leaning (side grasp; pose() gives it the lean)
            return "tilted"
        return cls

    def _lean_face(self, ps) -> np.ndarray | None:
        """Outward (world, horizontal) normal of the raised block's face a 'standing' bolt estimate sits just
        outside of, or None. The engine spawns the M16 leaning ~33 deg on the block's +x face (centre ~23 mm out);
        the old engine leaned it on the -y face. Not the -x side (tray walls there)."""
        fx = self.s.fixture
        c, sn = math.cos(fx.yaw), math.sin(fx.yaw)
        dx, dy = ps.pos[0] - fx.x, ps.pos[1] - fx.y
        lx, ly = c * dx + sn * dy, -sn * dx + c * dy
        hy = fx.half_footprint[1]
        reach = self.cfg.lean_face_reach
        n = None
        if fx.block_x[1] < lx < fx.block_x[1] + reach and abs(ly) < hy - 0.005:
            n = (1.0, 0.0)
        elif fx.block_x[0] - 0.01 < lx < fx.block_x[1] + 0.01 and -hy - reach < ly < -hy:
            n = (0.0, -1.0)
        elif fx.block_x[0] - 0.01 < lx < fx.block_x[1] + 0.01 and hy < ly < hy + reach:
            n = (0.0, 1.0)
        if n is None:
            return None
        return np.array([c * n[0] - sn * n[1], sn * n[0] + c * n[1], 0.0])

    def verify_look(self, name: str, seat) -> Iterator[Action]:
        """Point the wrist camera down at the seat from ~22 cm above it and tell the source (Hint.VERIFY), so a
        camera source can check the part in its seat before the teacher decides to retry."""
        if not self._look_open(name):
            return
        self._spend_look(name)
        self._set_phase(f"verify:{name}")
        p, R = self.site_cmd()
        Rs = self._topdown_R(R[:, 1])
        above = np.array([seat.xy[0], seat.xy[1], seat.top_z + 0.22])
        yield from self.move((above, Rs), self.cfg.v_fast, tol_p=0.01, tol_r=0.05, max_steps=60)
        self.src.hint("verify_sc" if self.cfg.seatcheck else Hint.VERIFY, name, self.step)
        yield from self.hold(self.cfg.verify_steps)

    def trust_own_placement(self, goal) -> bool:
        """With a camera source: after a completed placement, believe the hand's estimate of where the part was
        let go unless a fresh estimate (newer than the release, confident) puts it clearly out of its seat."""
        if not self.inhand_reliable and self._ts_bolt_in_bore(goal):
            return True          # trust_seated_geom: the estimate itself has the bolt down its bore
        if self.inhand_reliable or goal.part not in self.placed:
            return False
        if goal.part in self._misread:
            return True          # verify_seat: a grasp at the look that put it off its seat found nothing
        if self._ts_clean_seated(goal) and not self._ts_contrary(goal):
            return True          # trust_seated: clean insert + probe + release, no strong evidence against it
        step, pp, Rp = self.placed[goal.part]
        if self.cfg.trust_probed and goal.seat:
            pr = self._probed_at.get(goal.part)
            seat_p = self.s.seats.get(goal.seat)
            if pr is not None and seat_p is not None and pr[1] == seat_p.seat_id and 0 <= step - pr[0] <= 60:
                # the probe touched this seat's walls on both sides with the part in it, then the hand let go:
                # it is in the seat, whatever a later look says
                return True
        cur = self.s.parts.get(goal.part)
        seat0 = self.s.seats.get(goal.seat) if goal.seat else None
        far = 0.15 if cur is not None and cur.shape == "bolt" else 0.06
        if self.cfg.phantom_bolt_reach and cur is not None and cur.shape == "bolt":
            # a bolt let go in its bore that then falls over lands within about its own length of the seat; a
            # confident estimate further out is a phantom (the verify look put a seated M16 13 cm away, conf 0.88)
            far = min(far, cur.kit.length + cur.kit.head_height + 0.02)
        if seat0 is not None and self._released_at_seat(goal, pp) and (
                self._seat_seen_filled(goal, seat0, step) or (cur is not None and float(
                    np.linalg.norm(cur.pos[:2] - seat0.xy)) > far)):
            # the hand let it go at the seat and the look sees a part of this size there, or the contrary estimate
            # is further than a dropped part can go (a phantom / re-assigned detection): it is placed
            return True
        if cur is not None and cur.stamp > step + 2 and cur.confidence >= 0.5:
            # fresh look: believe it only if it puts the part clearly away from its seat (fell, bounced out)
            seat = self.s.seats.get(goal.seat) if goal.seat else None
            if seat is None:
                return False
            d = float(np.linalg.norm(cur.pos[:2] - seat.xy))
            cls = cur.cls()
            if cls in ("lying", "on_edge") or d > 0.03:
                return False                 # the look shows it fell over or out
            if d < 0.008 and cls in ("standing", "tilted", "flat"):
                return True                  # the look shows it at the seat (the strict test is too tight for it)
        saved = self.s.parts.get(goal.part)
        if saved is None:
            return False
        seat = self.s.seats.get(goal.seat) if goal.seat else None
        if seat is not None and seat.kind == HOLE and saved.shape == "bolt":
            # let go vertical with its tip inside the bore: it drops onto its seat
            k = saved.kit
            tip = pp + k.tip_x * Rp[:, 0]
            return (float(Rp[2, 0]) > math.cos(math.radians(10)) and float(tip[2]) < seat.top_z - 0.005
                    and float(np.linalg.norm(tip[:2] - seat.xy)) < seat.radius)
        from dataclasses import replace as _replace
        self.s.parts[goal.part] = _replace(saved, pos=pp, R=Rp)
        try:
            return self.seat_ok(goal)
        finally:
            self.s.parts[goal.part] = saved

    def _ts_bolt_in_bore(self, goal) -> bool:
        """trust_seated_geom: the confident estimate of this bolt is not lying and has its shank down its bore."""
        if not self.cfg.trust_seated_geom or not goal.seat or getattr(goal, "on", ""):
            return False
        seat, ps = self.s.seats.get(goal.seat), self.s.parts.get(goal.part)
        if seat is None or ps is None or seat.kind != HOLE or ps.shape != "bolt" or ps.confidence < 0.5:
            return False
        if self.held == goal.part or ps.cls() in ("lying", "on_edge"):
            return False
        k = ps.kit
        tip, uh = ps.point(k.tip_x), ps.point(k.under_head_x)
        mid = 0.5 * (tip + uh)
        ok = (float(np.linalg.norm(mid[:2] - seat.xy)) < 0.010 and float(tip[2]) < seat.top_z - 0.008
              and seat.top_z - 0.045 < float(uh[2]) < seat.top_z + 0.010 and float(tip[2]) < float(uh[2]))
        if ok and goal.part not in self.__dict__.setdefault("_ts_geom_logged", set()):
            self._ts_geom_logged.add(goal.part)
            self.trace.events.append(f"{self.step}: {goal.part} trust_seated_geom: estimate has it down {goal.seat} "
                                     f"(tip {1000 * (seat.top_z - float(tip[2])):.0f} mm below the top, {ps.cls()})")
        return ok

    def _ts_clean_seated(self, goal) -> bool:
        """trust_seated: the hand let this part go at its seat, and either it went in without a stall and a probe
        within the 60 steps before found this seat's walls around it (bolt in a bore, nut in a pocket), or it is a
        bolt let go upright with its tip at least 15 mm down the bore."""
        if not self.cfg.trust_seated or self.inhand_reliable or not goal.seat or goal.part not in self.placed:
            return False
        name = goal.part
        seat, part = self.s.seats.get(goal.seat), self.s.parts.get(name)
        if seat is None or part is None:
            return False
        if not ((part.shape == "bolt" and seat.kind == HOLE) or (part.shape == "nut" and seat.kind == POCKET)):
            return False
        step, pp, Rp = self.placed[name]
        stalled = bool(getattr(self, "_insert_stalled", {}).get(name, True))
        at_seat = self._released_at_seat(goal, pp)
        pr = self._probed_at.get(name)
        probed = pr is not None and pr[1] == seat.seat_id and 0 <= step - pr[0] <= 60
        deep, depth = False, float("nan")
        if part.shape == "bolt":
            # let go upright with its tip at least 15 mm down the bore: it cannot fall over or out from there (the
            # stall flag is also set when the descend merely stopped short of its command with the bolt already in)
            tip = pp + part.kit.tip_x * Rp[:, 0]
            depth = seat.top_z - float(tip[2])
            deep = (float(Rp[2, 0]) > math.cos(math.radians(10)) and depth > 0.015
                    and float(np.linalg.norm(tip[:2] - seat.xy)) < seat.radius)
        ok = at_seat and ((probed and not stalled) or deep)
        if (name, step) not in self.__dict__.setdefault("_ts_clean_logged", set()):
            self._ts_clean_logged.add((name, step))
            self.trace.events.append(f"{self.step}: {name} trust_seated: release at {step} "
                                     f"{'clean' if ok else 'NOT clean'} (stalled {int(stalled)}, at seat "
                                     f"{int(at_seat)}, probed {int(probed)}, tip {1000 * depth:.0f} mm down, "
                                     f"upright+deep {int(deep)})")
        return ok

    def _ts_contrary(self, goal) -> bool:
        """trust_seated: is the evidence against a clean-seated part strong enough to re-open its goal? One look
        that puts it off its seat is not (logged once, the part stays placed)."""
        name = goal.part
        step = self.placed[name][0]
        seat = self.s.seats[goal.seat]
        cur = self.s.parts.get(name)
        looks = self.__dict__.setdefault("_ts_looks", {}).setdefault(name, [])   # (stamp, xy) of off-seat looks
        looks[:] = [e for e in looks if e[0] > step]                             # a new release starts over
        off = None
        if cur is not None and cur.stamp > step + 2 and cur.confidence >= 0.5:
            d = float(np.linalg.norm(cur.pos[:2] - seat.xy))
            # a part that left its seat lands within its own length of it (bolt) / 6 cm (nut): an estimate further
            # out is a phantom or a re-assigned detection, not evidence (b&n eval 9320003: seat check 0.02 and the
            # bolt 'standing' 124 mm away, from one look, re-opened a bolt let go 47 mm down its bore: 700 steps)
            reach = (cur.kit.length + cur.kit.head_height + 0.02) if cur.shape == "bolt" else 0.06
            if d > reach:
                if (name, int(cur.stamp)) not in self.__dict__.setdefault("_ts_far_logged", set()):
                    self._ts_far_logged.add((name, int(cur.stamp)))
                    self.trace.events.append(f"{self.step}: {name} trust_seated: look at {cur.stamp} puts it "
                                             f"{1000 * d:.0f} mm from {goal.seat}, {cur.cls()}: further than it can "
                                             f"have gone, ignored")
            elif cur.cls() in ("lying", "on_edge") or d > 0.03:
                off = np.array(cur.pos[:2], dtype=float)
                if not looks or cur.stamp - looks[-1][0] >= self.cfg.trust_seated_gap:
                    looks.append((int(cur.stamp), off))
                    self.trace.events.append(f"{self.step}: {name} trust_seated: look at {cur.stamp} puts it "
                                             f"{1000 * d:.0f} mm from {goal.seat}, {cur.cls()} "
                                             f"(off-seat look {len(looks)})")
            elif d < 0.008:
                looks.clear()                                                    # a look puts it back at its seat
        e = (self.s.extra or {}).get("seat_filled", {}).get(goal.seat) if self.cfg.seatcheck else None
        p = float(e["p"][0]) if e and e.get("part") == name and int(e.get("step", -1)) >= step else None
        if p is not None and p > self.cfg.seatcheck_accept:
            return False
        strong = (p is not None and p < self.cfg.seatcheck_retry and off is not None) or (
            len(looks) >= 2 and float(np.linalg.norm(looks[-1][1] - looks[-2][1])) < 0.03
            and (p is None or p < 0.5))
        if strong and name not in self.__dict__.setdefault("_ts_reopened", set()):
            self._ts_reopened.add(name)
            self.trace.events.append(f"{self.step}: {name} trust_seated: strong evidence it left {goal.seat} "
                                     f"(seat check {'-' if p is None else round(p, 2)}, {len(looks)} off-seat looks): "
                                     f"re-opened")
        return strong

    def _released_at_seat(self, goal, pp: np.ndarray) -> bool:
        """The hand let the part go over its seat: centre within the seat's clearance (+2 mm), below its top + 4 cm."""
        seat = self.s.seats.get(goal.seat) if goal.seat else None
        if seat is None or goal.part not in self.s.parts:
            return False
        k = self.s.parts[goal.part].kit
        if seat.kind == TRAY:
            u, v = seat.local(pp[:2])
            return abs(u) <= seat.half[0] and abs(v) <= seat.half[1]
        ref = pp
        if k.shape == "bolt":
            ref = pp + k.tip_x * self.placed[goal.part][2][:, 0]      # the tip is what goes in
        clear = max(seat.radius - 0.5 * k.diameter, 0.5 * (seat.across_flats - k.across_flats), 0.0) + 0.002
        return float(np.linalg.norm(ref[:2] - seat.xy)) < max(clear, 0.004) and float(pp[2]) < seat.top_z + 0.04

    def _seat_seen_filled(self, goal, seat, since: int) -> bool:
        """A look newer than the release reports some part of this part's shape and size at the seat."""
        k = self.s.parts[goal.part].kit
        for n, p in self.s.parts.items():
            if p.shape != k.shape or abs(p.kit.width - k.width) > 0.004 or p.stamp <= since:
                continue
            if float(np.linalg.norm(p.pos[:2] - seat.xy)) < 0.008:
                return True
        return False

    def seat_ok(self, goal) -> bool:
        """The teacher's own (deliberately loose) seat test on the state, for retry decisions: a perception
        estimate is noisy near the engine's tolerances, so this asks "is it in the seat" rather than "is it
        within the pass band"."""
        if goal.part not in self.s.parts:
            return False
        ps = self.s.parts[goal.part]
        k = ps.kit
        flat_tilt = lambda: math.acos(min(1.0, abs(float(ps.R[2, 2]))))  # noqa: E731
        if not goal.seat:                       # washer on a standing bolt
            if goal.on not in self.s.parts:
                return False
            b = self.s.parts[goal.on]
            under = b.point(b.kit.under_head_x)
            return (flat_tilt() < math.radians(12) and float(np.linalg.norm(ps.pos[:2] - under[:2])) < 0.004
                    and abs(float(ps.pos[2]) - 0.5 * k.thickness - float(under[2])) < 0.004)
        seat = self.s.seats[goal.seat]
        if seat.kind == TRAY:
            pts = [ps.pos] if k.shape != "bolt" else [ps.pos, ps.point(k.head_x), ps.point(k.tip_x)]
            inside = all(abs(u) <= seat.half[0] and abs(v_) <= seat.half[1]
                         for u, v_ in (seat.local(p_[:2]) for p_ in pts))
            ok = inside and float(ps.pos[2]) - k.lying_radius < seat.top_z + 0.03
            if ok and goal.pose == "standing":
                ok = float(ps.R[2, 0]) < -math.cos(math.radians(10))
            return ok
        if seat.kind == HOLE and k.shape == "washer":
            return (flat_tilt() < math.radians(12) and float(np.linalg.norm(ps.pos[:2] - seat.xy)) < 0.005
                    and abs(float(ps.pos[2]) - seat.top_z - 0.5 * k.thickness) < 0.003)
        if seat.kind == HOLE and k.shape == "bolt":
            rest = seat.top_z
            if goal.on and goal.on in self.s.parts:
                w = self.s.parts[goal.on]
                rest = float(w.pos[2]) + 0.5 * w.kit.thickness
            tilt = math.acos(max(-1.0, min(1.0, float(ps.R[2, 0]))))
            tip, uh = ps.point(k.tip_x), ps.point(k.under_head_x)
            off = max(np.linalg.norm(tip[:2] - seat.xy), np.linalg.norm(uh[:2] - seat.xy))
            return (tilt < math.radians(10) and off < seat.radius + 0.002 and float(tip[2]) < seat.top_z - 0.01
                    and float(uh[2]) < rest + 0.006)
        if seat.kind == POCKET and k.shape == "nut":
            off = float(np.linalg.norm(ps.pos[:2] - seat.xy))
            err = (ps.yaw - seat.flat_normal_yaw) % (math.pi / 3)
            err = min(err, math.pi / 3 - err)
            corner, apo = k.across_flats / math.sqrt(3.0), 0.5 * seat.across_flats
            fit = max(0.0, math.radians(30) - math.acos(min(1.0, apo / corner)))
            return (flat_tilt() < math.radians(10) and off < 0.5 * (seat.across_flats - k.across_flats) + 0.002
                    and abs(float(ps.pos[2]) - (seat.floor_z + 0.5 * k.thickness)) < 0.004
                    and err < fit + math.radians(3))
        return False

    def _yaw_least_wrist3(self, yaw0: float, p_part: np.ndarray, flip: bool, step: float) -> float:
        """Place yaw in {yaw0 + k*step}: the one that moves wrist joint 3 the least, margin kept."""
        q_now = float(self.q[5])
        n = max(1, int(round(2 * math.pi / step)))
        best_yaw, best_cost = yaw0, 1e9
        for k in range(n):
            yaw = yaw0 + k * step
            Rp = rot_z(yaw) @ (np.diag([1.0, -1.0, -1.0]) if flip else np.eye(3))
            ps, Rs = self.site_for_part(p_part, Rp)
            q, ok = self.arm.solve(self.q, ps, Rs, iters=80)
            cost = self._wrist3_cost(float(q[5]), q_now) if ok else 1e3
            if cost < best_cost:
                best_yaw, best_cost = yaw, cost
        return best_yaw

    def _relook_above(self, name: str, height: float) -> Iterator[Action]:
        """Wrist look `height` metres above the part. Does not return to the start pose."""
        if name not in self.s.parts or self.inhand_reliable:
            return
        self._set_phase(f"relook:{name}")
        p, _R = self.pose(name)
        k = self.s.parts[name].kit
        _p, Rn = self.site_cmd()
        Rs = self._topdown_R(Rn[:, 1])
        top = float(p[2]) + (0.5 * (k.length + k.head_height) if k.shape == "bolt" else 0.5 * max(k.width, k.thickness))
        reach = self.r.reach_for_gap(max(0.0, self.r.gap())) + float(self.r.pad_half[1])
        above = np.array([p[0], p[1], max(float(p[2]) + float(height), top + reach + 0.05)])
        yield from self.go_high(self.grip, above, Rs)
        yield from self.move((above, Rs), self.cfg.v_fast, tol_p=0.006, tol_r=0.05, max_steps=80)
        self.src.hint(Hint.HOVER, name, self.step)
        yield from self.hold(max(self.cfg.look_steps, 12))

    def rescan(self, name: str) -> Iterator[Action]:
        """Hook (from #103, 50-stale-track-sub4): back to the start pose (the step-0 views, arm out of the tripod
        images) and hint VERIFY there, so the source runs a full re-detection with every camera; ~30-60 steps of
        motion, one full estimate. relook_no_home: a wrist look above the part, no return to the start pose."""
        if self.cfg.relook_no_home:
            yield from self._relook_above(name, float(self.cfg.relook_no_home_h))
            return
        self._set_phase(f"rescan:{name}")
        p, R = self.site_cmd()
        yield from self.move((np.array([p[0], p[1], max(float(p[2]), self.transit_z)]), R), self.cfg.v_near,
                             tol_p=0.01, tol_r=0.1, max_steps=80)
        if self._box_ok(self._q0):
            yield from self.move_joint(self._q0, 0.6)
        self.src.hint(Hint.VERIFY, name, self.step)
        yield from self.hold(max(self.cfg.verify_steps, 8))

    def _stuck_rounds(self, goal, since: int) -> int:
        """ordered_skip_stuck: rounds in a row that ended with this goal's part marked 'suspect' (in that round,
        i.e. at or after step `since`) at the same spot."""
        name = self.alias.get(goal.part, goal.part)
        if name not in self.suspect or self._suspect_step.get(name, -1) < since:
            self._stuck.pop(goal.part, None)
            return 0
        spot = self.suspect[name]
        n, prev = self._stuck.get(goal.part, (0, None))
        n = n + 1 if prev is not None and float(np.linalg.norm(prev - spot)) < 0.01 else 1
        self._stuck[goal.part] = (n, spot.copy())
        return n

    def _reacq_skip(self, name: str) -> bool:
        """#121: the pushed nut was not found at its landing spot: skip this goal for the round (as a suspect
        estimate: the next round tries again if the estimate is unchanged)."""
        if getattr(self, "_reacq_lost", None) != name or name not in self.s.parts:
            return False
        self._reacq_lost = None
        self.suspect[name] = np.array(self.pose(name)[0][:2], float)
        self.trace.events.append(f"{self.step}: {name} lost after the push: next goal")
        return True

    def do_goal(self, goal, want: str = "", depth: int = 0) -> Iterator[Action]:
        from dataclasses import replace as _replace
        if not want:
            want = self.want_kit.get(goal.part) or self.s.parts[goal.part].kit_id   # the size the plan asked for
            if goal.part in self.alias:
                goal = _replace(goal, part=self.alias[goal.part])
        name = goal.part
        seat = self.s.seats[goal.seat] if goal.seat else None
        g = self.s.parts[name].kit
        if self.touch_kit.get(name, want) != want:
            return                                     # touch already ruled this part out and nothing replaced it
        if name in self.suspect and name in self.s.parts and getattr(self, "_round", 0) < 1 and \
                float(np.linalg.norm(self.pose(name)[0][:2] - self.suspect[name])) < 0.01:
            return                                     # still reported where grasps found nothing: later
        prior = self.trace.attempts.get(name, 0)
        t_goal = self.step
        for attempt in range(self.cfg.max_attempts):
            if self.cfg.goal_step_cap > 0 and attempt >= 2 and self.held is None and \
                    self.step - t_goal > self.cfg.goal_step_cap and len(self.s.goals) > 1 and \
                    name not in getattr(self, "_capped", set()):
                # two attempts took this long (slow misses): the other goals get their turn, the rounds come back
                self._capped = getattr(self, "_capped", set()) | {name}
                self.trace.events.append(f"{self.step}: {name} {attempt} attempts took {self.step - t_goal} steps: "
                                         f"the other goals first")
                return
            if (prior or attempt) and self._order_skip(goal) and name not in self._order_bailed:
                # ladder, ordered: too few steps left to finish this goal and the later ones in order
                self._order_bailed.add(name)
                self.trace.events.append(f"{self.step}: {name} left for the later goals ({self._ep_left()} steps left)")
                return
            self.trace.attempts[name] = attempt + 1
            sc = self._seatcheck(goal)
            if sc:
                self.trace.events.append(f"{self.step}: {name} placed (seatcheck)")
                return
            if sc is None and self.seat_ok(goal):
                return
            if getattr(self, "_gave_up", {}).get(name) == getattr(self, "_round", 0):
                self.trace.events.append(f"{self.step}: {name} laid down {self._laydowns.get(name, 0)} times, other goals first")
                return
            if sc is None and self.trust_own_placement(goal):
                self.trace.events.append(f"{self.step}: {name} placed (own estimate; perception stale)")
                return
            self._xy_corr = np.zeros(3)
            self._soft_close = None
            self._held_onedge = None
            self.grasp_kind = ""
            st = self.state_of(name)
            self._picked_state = st
            self.trace.events.append(f"{self.step}: {name} attempt {attempt + 1} state {st}")
            hist = self.pushes.setdefault(name, [])
            self._oe_now = None
            oe = self._onedge_grasp_ok(name, g, seat, st)
            stuck = len(hist) >= self.cfg.push_max_unchanged and all(h == st for h in hist[-self.cfg.push_max_unchanged:])
            if oe:
                self._oe_grasps[name] = self._oe_grasps.get(name, 0) + 1
                self.trace.events.append(f"{self.step}: {name} on edge, tray goal: grasp it on edge "
                                         f"(try {self._oe_grasps[name]})")
            elif stuck and not self.inhand_reliable:
                # pushed twice and still reported the same: the push misses it, or the reading is wrong (a lying
                # bolt read as standing, a flat nut as on edge). Grasp it as if it were down.
                self.trace.events.append(f"{self.step}: {name} still '{st}' after {len(hist)} pushes: grasp it as is")
                st = "flat" if g.shape == "nut" else "lying"
                self._picked_state = st
                if g.shape == "nut":
                    self.force_flat.add(name)      # pose() then aims at a flat nut, not the on-edge reading
            if g.shape == "nut" and st == "on_edge" and not oe:
                hist.append(st)
                self._reacq_lost = None
                yield from self.push_over_nut(name)
                if self._reacq_skip(name):
                    return
                continue
            tilted_push = 0 if (self.cfg.tilted_to_hole == "push" and seat is not None and seat.kind == HOLE) else 2
            if (g.shape == "bolt" and st == "standing" and seat is not None and seat.kind == HOLE) or \
                    (g.shape == "bolt" and st == "tilted" and attempt >= tilted_push):
                hist.append(st)
                yield from self.push_over_bolt(name)
                continue
            # -------- grasp
            if g.shape == "bolt":
                if st == "lying":
                    # by the head (let go nearer the seat) unless the bolt is long: a long bolt held at its head
                    # pivots in the pads when it is turned upright
                    on_head = (self.cfg.head_grasp and seat is not None and seat.kind == HOLE
                               and g.length <= head_grasp_len_limit(self.cfg) + 1e-6
                               and not (self.cfg.head_miss_fallback and name in self.head_missed))
                    if on_head:
                        self.grasp_kind = "head"
                    self._m30_low = bool(on_head and self.cfg.m30_lone_low and g.kit_id == "bolt_m30x100"
                                         and not goal.on and self._lone_bolt_plan())
                    yield from self.pick_lying_bolt(name, near_tip=(goal.pose == "standing"), on_head=on_head)
                elif st == "standing" and seat is not None and seat.kind == TRAY:
                    self.grasp_kind = "coaxial"
                    yield from self.pick_standing_bolt_coaxial(name)
                else:
                    yield from self.pick_side_bolt(name)
            elif g.shape == "nut" and oe:
                yield from self.pick_onedge_nut(name)
                if self.grasped(name):
                    self._oe_now = name
            elif g.shape == "nut":
                tip = (seat.top_z - seat.floor_z + 0.003) if seat is not None and seat.kind == POCKET else 0.004
                if seat is not None and seat.kind == POCKET:
                    self._centre_plan = (1 if self.cfg.speed_centre1 else self.cfg.centre_nut, 60.0)
                self._grasp_abort = None
                yield from self.pick_flat_nut(name, tip)
                if self._grasp_abort == name:
                    self._grasp_abort = None
                    self._centre_plan = (0, 0.0)
                    hist.append("on_edge")
                    yield from self.push_over_nut(name)
                    continue
            else:
                if seat is None and goal.on and self.cfg.wob_tip_look:
                    yield from self.look_at_base(goal.on)
                if seat is None or seat.kind == HOLE:
                    self._centre_plan = (self.cfg.centre_washer, 90.0)
                yield from self.pick_washer(name, wall=seat is None and bool(goal.on))
            if not self.grasped(name):
                self.trace.events.append(f"{self.step}: {name} grasp missed")
                if g.shape == WASHER and os.environ.get("RC_WASHER_SUPPORT_PLANE", "1") == "1":
                    self._report_empty_washer_close(name)
                if name in self._reopened:
                    # verify_seat re-opened it on a look that put it off the seat, and nothing is there: that look
                    # was a misread (a seated M16 re-associated to a detection 13 cm away). Placed after all.
                    self.placed[name] = self._reopened.pop(name)
                    self._misread.add(name)
                    self.trace.events.append(f"{self.step}: {name} nothing where the re-open look put it: placed")
                    yield from self.gripper(self.preshape(g.width), max_steps=16)
                    yield from self.lift(0.08)
                    return
                aim0 = getattr(self, "_grasp_est", None)
                if self.cfg.miss_refutes_push_pred and name in self.pushed and name not in self._pred_refuted and \
                        aim0 is not None and aim0[0] == name and \
                        float(np.linalg.norm(np.asarray(aim0[1][:2]) - self.pushed[name][1][:2])) < 0.005:
                    # pose() aimed at where the push should have rolled it, because the estimate stayed at the
                    # pre-push spot. A miss there says the push did not move it (it was flat already, or the push
                    # passed above it): the camera's estimate is the one to believe (b&n s7000: 44 mm off, x7)
                    self._pred_refuted.add(name)
                    self.trace.events.append(f"{self.step}: {name} not where the push should have put it: "
                                             f"aim at the estimate")
                if self.grasp_kind == "head":
                    self.head_missed.add(name)
                aimed = getattr(self, "_grasp_est", None)
                spot = np.array(aimed[1][:2] if aimed is not None and aimed[0] == name else self.pose(name)[0][:2])
                spots = self.miss_spots.setdefault(name, [])
                spots.append(spot)
                if self._gm_active():
                    self._gm_fail(name, "grasp missed")
                    if self._gm_on() and not (g.shape == "nut" and name not in self.pushed) and \
                            (yield from self._gm_after_miss(name, g, goal)):
                        continue            # a wider look, another cell or another strategy next (never the same cell)
                if not self.inhand_reliable and len(spots) >= 2 and float(np.linalg.norm(spots[-1] - spots[-2])) < 0.01:
                    # two misses at the same estimated spot: the estimate is suspect. Look again (a stale state gets
                    # a full refresh with the wrist look); if it still says the same spot, try the other goals first
                    yield from self.gripper(self.preshape(g.width), max_steps=16)
                    yield from self.lift(0.08)
                    stamp0 = self.s.parts[name].stamp
                    yield from self.relook(name, force=True)
                    now = self.pose(name)[0][:2]
                    if self.cfg.suspect_unseen_rescan and float(np.linalg.norm(now - spot)) < 0.01 and \
                            self.s.parts[name].stamp <= stamp0 and name not in self._rescanned:
                        # the close look at the spot detected nothing (s1_016_pose s0: the miss flung the M20 nut
                        # 25 cm, its track stayed at the old spot for the rest of the episode): look with every camera
                        self._rescanned.add(name)
                        yield from self.rescan(name)
                        now = self.pose(name)[0][:2]
                        self.trace.events.append(f"{self.step}: {name} nothing seen at the miss spot, rescan: "
                                                 f"{1000 * float(np.linalg.norm(now - spot)):.0f} mm")
                    if float(np.linalg.norm(now - spot)) < 0.01:
                        self.suspect[name] = spot.copy()
                        self._suspect_step[name] = self.step
                        self.trace.events.append(f"{self.step}: {name} estimate suspect at the same spot, next goal")
                        return
                    continue
                if g.shape == "nut" and not self.inhand_reliable and name not in self.pushed:
                    # cameras confuse a nut on edge with a flat one: a push at on-edge height tips it if so, and
                    # passes above it if it really is flat
                    yield from self.gripper(self.preshape(g.width), max_steps=16)
                    yield from self.lift(0.08)
                    self._reacq_lost = None
                    yield from self.push_over_nut(name, fallback=True)
                    if self._reacq_skip(name):
                        return
                    continue
                yield from self.gripper(self.preshape(g.width), max_steps=16)
                yield from self.lift(0.08)
                continue
            wrong = self.touch_mismatch(name, want)
            if self._oe_now == name:
                # held on edge across its thickness: the kit touch table is for flat holds (an M16 on edge reads like
                # an M12 flat). Keep it; any orientation counts in the tray, lowered by its on-edge grasp height
                self.trace.events.append(f"{self.step}: {name} held on edge ({self.r.gap() * 1000:.1f} mm): carry it")
                wrong = None
                self._held_onedge = name
                self._held_onedge_h = float(self.r.site_live()[0][2]) - self.s.table_z
            if wrong is not None and getattr(self, "_lean_top", None) == name and \
                    abs(self.r.gap() - g.diameter) < 0.003:
                # lean_topdown: the pads hold the leaning shank askew, the reading is a little under its diameter
                self.trace.events.append(f"{self.step}: {name} touch reads {wrong} ({self.r.gap() * 1000:.1f} mm) on a "
                                         f"from-above hold of the leaning shank: keeping it")
                wrong = None
            self._lean_top = None
            if wrong is not None and self.cfg.touch_head_keep and g.shape == "bolt" and seat is not None and \
                    seat.kind == TRAY and self.touch_other_hold(name, want):
                self.trace.events.append(f"{self.step}: {name} touch reads {wrong} ({self.r.gap() * 1000:.1f} mm), "
                                         f"= {want} held the other way and the only bolt: keeping it")
                wrong = None
            if wrong is not None and self.cfg.touch_onedge and g.shape == "nut" and \
                    self._touch_edge.get(name, 0) < self.cfg.touch_onedge_max:
                ax = self.touch_onedge_axis(name, want, wrong)
                if ax is not None and self.cfg.onedge_tray_keep and seat is not None and seat.kind == TRAY and \
                        not self.inhand_reliable:
                    self.trace.events.append(f"{self.step}: {name} touch reads {want} on edge "
                                             f"({self.r.gap() * 1000:.1f} mm), tray goal: keeping it")
                    self.touch_kit[name] = want
                    self._held_onedge = name
                    self._held_onedge_h = float(self.r.site_live()[0][2]) - self.s.table_z
                    wrong, ax = None, None
                if ax is not None:
                    self._touch_edge[name] = self._touch_edge.get(name, 0) + 1
                    xy = np.array(self.r.site_live()[0][:2], float)
                    self.trace.events.append(f"{self.step}: {name} touch reads {want} on edge "
                                             f"({self.r.gap() * 1000:.1f} mm): push it over")
                    yield from self.gripper(self.preshape(g.width), max_steps=10)
                    yield from self.lift(0.08)
                    yield from self.push_edge_nut(name, xy, ax)
                    continue
            retry = self.__dict__.setdefault("_touch_retry", {})
            exact = wrong is not None and abs(float(self.r.gap()) - self.touch_expected_now(wrong, "")) < self.cfg.touch_exact
            if wrong is not None and self.cfg.touch_v2 and g.shape == "nut" and name not in retry and not exact:
                # a nut's first disagreeing read: it may be the right nut held on edge or tilted (read across its
                # thickness or corners). Put it back, push it at on-edge height along the pad axis (that tips an
                # on-edge nut and passes over a flat one), grasp again; only a second disagreeing read rules it out
                retry[name] = wrong
                ax = np.asarray(self.r.site_live()[1], float)[:, 1].copy()
                ax[2] = 0.0
                if float(np.linalg.norm(ax)) > 0.3:
                    self.__dict__.setdefault("_edge_hint", {})[name] = ax / np.linalg.norm(ax)
                self.trace.events.append(f"{self.step}: {name} touch reads {wrong} ({self.r.gap() * 1000:.1f} mm), "
                                         f"not {want}: may be on edge, push and grasp again")
                yield from self.gripper(self.preshape(g.width), max_steps=10)
                yield from self.lift(0.08)
                yield from self.push_over_nut(name, fallback=True)
                continue
            if wrong is not None and self.cfg.touch_v2 and g.shape == "washer" and name not in retry and not exact and \
                    float(self.r.gap()) < self.touch_expected_now(want, "") - self.cfg.touch_tol:
                # a washer reading well UNDER the one wanted: the pads can catch the ring across its band (one pad
                # in the hole; sim, M33 onto a bolt: 6.9 mm 'M12'). Grasp again before ruling it out
                retry[name] = wrong
                self.trace.events.append(f"{self.step}: {name} touch reads {wrong} ({self.r.gap() * 1000:.1f} mm), "
                                         f"not {want}: caught off-centre? grasp again")
                self._gm_fail(name, "caught off-centre")
                yield from self.gripper(self.preshape(g.width), max_steps=10)
                yield from self.lift(0.08)
                yield from self.relook(name, force=True)
                continue
            if wrong is not None:
                # the wrong part (a size misread: an M24 for the M30): never seat it. Put it back down, tell the
                # source, and go for the part that really is the goal's size
                sub = self.substitute(goal.part, name, want, wrong)
                if sub is None and self.cfg.touch_v2 and len(self.s.goals) <= 1:
                    # one goal and no other candidate: skipping scores 0 whatever this part is, so seat it
                    self.trace.events.append(f"{self.step}: {name} touch reads {wrong} ({self.r.gap() * 1000:.1f} mm), "
                                             f"not {want}, but no other {want} candidate on a one-goal task: keeping it")
                    wrong = None
                elif sub is None and (self.cfg.touch_keep_only or want in getattr(self, "_ordered_keep", ())):
                    # the only candidate left for this kit: the best size match there is, so seat it (risk: if it is
                    # a decoy, a decoy in a seat zeroes the rep; hence off by default)
                    self.trace.events.append(f"{self.step}: {name} touch reads {wrong} ({self.r.gap() * 1000:.1f} mm), "
                                             f"not {want}, but no other {want} candidate: keeping it")
                    wrong = None
            if wrong is not None:
                self.touch_kit[name] = wrong
                self.trace.events.append(f"{self.step}: {name} touch reads {wrong} "
                                         f"({self.r.gap() * 1000:.1f} mm), not {want}: put back")
                self.src.hint(Hint.SIZE, name, self.step)
                tell = getattr(self.src, "touch_size", None)
                if callable(tell):
                    tell(name, wrong, float(self.r.gap()), self.step)
                yield from self.gripper(self.preshape(g.width), max_steps=16)
                yield from self.lift(0.08)
                if sub is None:
                    self.trace.events.append(f"{self.step}: no other {want} candidate, goal skipped")
                    return
                self.trace.events.append(f"{self.step}: trying {sub} as the {want}")
                orig = next((gp for gp, a in self.alias.items() if a == name), name)
                self.alias[orig] = sub
                if self.s.parts[sub].kit_id == wrong:   # swapped labels: sub is the goal's size, name is sub's
                    self.alias[sub] = name
                    self.touch_kit.setdefault(sub, want)
                    self._apply_touch_kits()
                if depth < 2:                          # fresh attempts for the other part
                    yield from self.do_goal(_replace(goal, part=sub), want=want, depth=depth + 1)
                return
            if self.cfg.soft_final_depth > 0 and g.shape == "washer" and getattr(self, "_soft_gap", None) is not None \
                    and getattr(self, "_soft_close", None) is not None \
                    and name not in getattr(self, "_soft_skip", ()):
                # soft_final_depth: the catch and the touch / hold checks ran at the calibrated soft close; now hold
                # the ring across its diameter for the lift and the carry
                if self.cfg.soft_final_centre and not self._centred and not self.inhand_reliable:
                    yield from self.centre_squeeze(name, self.preshape(g.width), 1, 90.0)
                gap0 = float(self.r.gap())
                # open first: the 8 mm pinch lifts the ring ~7 mm up the pads; relaxing from there leaves it loose
                # near the pad tips. Cracked open just past its width (a wide snap flicks it off a pad), it drops flat
                # between the pads, and the re-close takes it across the diameter at table height
                yield from self.gripper(self.r.grip_for_gap(g.width + self.cfg.soft_final_open), max_steps=16)
                self._soft_gap = max(0.0, g.width - self.cfg.soft_final_depth)
                self._soft_close = self.r.grip_for_gap(self._soft_gap)
                yield from self.gripper(0.0, max_steps=20)
                yield from self.hold(2, 0.0)
                self.trace.events.append(f"{self.step}: {name} re-gripped across the diameter "
                                         f"({1000 * gap0:.1f} -> {1000 * float(self.r.gap()):.1f} mm)")
                if not self.grasped(name):
                    self.trace.events.append(f"{self.step}: {name} lost when the pads re-gripped: grasp again")
                    self._gm_fail(name, "lost at the re-grip")
                    if self._gm_on() and name in self._gm and self._gm[name].n_fail >= 2:
                        self.__dict__.setdefault("_look_n", {}).pop((getattr(self, "_round", 0), self.alias.get(name, name)), None)
                    yield from self.gripper(self.preshape(g.width), max_steps=16)
                    yield from self.lift(0.08)
                    continue
                if self.cfg.soft_final_test_lift:
                    # a re-grip that will slip shows the pads closing in as the ring creeps down-out during the
                    # first lift steps (0.26 mm in the failing cells vs 0.01 mm in passing ones). Test-lift 6 mm
                    # and bail to the pinch (this part, this episode) if the gap narrowed or the ring is gone:
                    # the drop then happens at the pick site, where a pinch re-grasp still works — mid-carry drops
                    # land in pockets / on the fixture and are unrecoverable (v4_42 s7002, b1_010 s7002)
                    gap_rc = float(self.r.gap())
                    yield from self.lift(0.006)
                    if not self.grasped(name) or gap_rc - float(self.r.gap()) > 1e-4:
                        self.__dict__.setdefault("_soft_skip", set()).add(name)
                        self.trace.events.append(f"{self.step}: {name} re-grip fails the test lift "
                                                 f"(gap {1000 * gap_rc:.2f} -> {1000 * float(self.r.gap()):.2f} mm): "
                                                 "pinch grasp only from here")
                        yield from self.gripper(self.preshape(g.width), max_steps=16)
                        yield from self.lift(0.08)
                        continue
            self.held, self.T_sp = None, None
            self.measure_hold(name)                    # grasp frame from the estimate right after the re-look
            self._set_phase(f"lift:{name}")
            yield from self.lift(0.06 if st != "tilted" else 0.05)
            self.src.hint(Hint.GRASPED, name, self.step)
            if not self.grasped(name):
                self.held, self.T_sp = None, None
                self.trace.events.append(f"{self.step}: {name} dropped on lift")
                self._gm_fail(name, "dropped on the lift")
                if self._gm_on() and name in self._gm and self._gm[name].n_fail >= 2:
                    self.__dict__.setdefault("_look_n", {}).pop((getattr(self, "_round", 0), self.alias.get(name, name)), None)
                yield from self.hold(8)
                continue
            self._hold_read = self._reading()          # hold_check: the reading a secure hold gives
            self._reopened.pop(name, None)             # really held: the re-open was right
            # -------- place
            if self.cfg.laydown_not_placed:
                # audit #13: a stall flag left by an earlier insertion must not send this placement to _verify_seat
                self._insert_stalled.pop(name, None)
                self._laid_down = None
                lf0 = getattr(self, "_learned_from", None)
            place_t0 = self.step
            try:
                yield from self._place(goal, name, g, seat)
            except Dropped:
                self.trace.events.append(f"{self.step}: {name} dropped during the carry")
                self._gm_fail(name, "dropped in the carry")
                self.held, self.T_sp = None, None
                self.placed.pop(name, None)
                yield from self.gripper(self.preshape(g.width), max_steps=16)
                stamp0 = self.s.parts[name].stamp if name in self.s.parts else -1
                multi = self._gm_on() and name in self._gm and self._gm[name].n_fail >= 2
                if multi:
                    self.__dict__.setdefault("_look_n", {}).pop((getattr(self, "_round", 0), self.alias.get(name, name)), None)
                    if self.cfg.gm_relook_radius > 0.08:
                        self.src.hint(f"radius:{float(self.cfg.gm_relook_radius):.3f}", name, self.step)
                yield from self.relook(name, force=True)
                if multi and name in self.s.parts and self.s.parts[name].stamp <= stamp0:
                    self.trace.events.append(f"{self.step}: gm: {name} unseen after carry drop: rescan")
                    yield from self.rescan(name)
                continue
            if self.cfg.laydown_not_placed and getattr(self, "_laid_down", None) == name:
                # laid down for a re-grasp: not placed, nothing to verify; the next attempt grasps it from a fresh look
                self._laid_down = None
                lf = getattr(self, "_learned_from", None)
                if lf is not None and lf is not lf0 and lf[0] == name:
                    self._fix_corr = lf[1]     # the seat this insertion 'found' was not its seat (as _verify_seat does)
                    self._learned_from = None
                    self.trace.events.append(f"{self.step}: {name} search offset undone (laid down, not seated)")
                self.trace.events.append(f"{self.step}: {name} laid down, not placed: no verify look")
                continue
            others = any(g2.part != goal.part and not self._goal_done(g2) for g2 in self.s.goals) \
                if (self.cfg.post_place_hold_last or self.cfg.verify_skip_clean) else True
            if not (self.cfg.post_place_hold_last and others):
                yield from self.hold(2 if self.cfg.speed_waits and g.shape != "washer" else 6)
            yield from self.lift(0.05)
            clean = (self.cfg.verify_skip_clean and others and seat is not None and seat.kind in (HOLE, POCKET)
                     and not getattr(self, "_insert_stalled", {}).get(name, True))
            if clean:
                self.trace.events.append(f"{self.step}: {name} went in on the first try: no verify look")
            if self._mg_verify_skip(goal, name, g, seat):
                return
            if not clean and not self.inhand_reliable and seat is not None and self.cfg.verify_steps:
                yield from self.verify_look(name, seat)
                if self.cfg.verify_seat:
                    yield from self._verify_seat(goal, name, seat)
            sc = self._seatcheck(goal)
            if sc or (sc is None and self.seat_ok(goal)):
                self._gm_forget(goal)
                return

    def _mg_verify_skip(self, goal, name: str, g, seat) -> bool:
        """mg_skip_verify: skip the verify look after a clean insertion (bolt into a bore, nut into a pocket, no stall)
        that the hand's own estimate counts as placed, while another goal of a multi-goal task is still unmet and
        fewer than mg_verify_budget steps are left per unmet goal."""
        if not self.cfg.mg_skip_verify or self.inhand_reliable or seat is None or name not in self.placed:
            return False
        if not ((g.shape == "bolt" and seat.kind == HOLE) or (g.shape == "nut" and seat.kind == POCKET)):
            return False
        if self._insert_stalled.get(name, True):
            return False
        goals = list(getattr(self.s, "goals", ()) or ())
        n_other = sum(1 for g2 in goals if g2.part != goal.part and not self._goal_done(g2))
        if len(goals) < 2 or n_other == 0:
            return False
        if self.cfg.mg_verify_budget > 0 and self._ep_left() >= self.cfg.mg_verify_budget * n_other:
            return False
        if not (self.seat_ok(goal) or self.trust_own_placement(goal)):
            return False
        self.trace.events.append(f"{self.step}: {name} clean insertion, own estimate placed: no verify look "
                                 f"({self._ep_left()} steps left, other goals unmet)")
        self._gm_forget(goal)
        return True

    def _place(self, goal, name: str, g, seat) -> Iterator[Action]:
        if seat is None:
            if g.shape != "washer" or not goal.on:
                raise NotImplementedError(f"{g.shape} with no seat")
            yield from self.place_washer_on_bolt(name, goal.on)
        elif seat.kind == TRAY:
            others_open = any(g2.part != goal.part and not self._goal_done(g2) for g2 in self.s.goals)
            yield from self.place_tray(name, seat, goal.pose, last=not others_open)
        elif seat.kind == HOLE and g.shape == "washer":
            yield from self.place_washer_over_hole(name, seat)
        elif seat.kind == HOLE and g.shape == "bolt":
            yield from self.place_hole(name, seat, on=goal.on)
        elif seat.kind == POCKET:
            yield from self.place_pocket(name, seat)
        else:
            raise NotImplementedError(f"{g.shape} to {seat.kind}")

    def _goal_done(self, goal) -> bool:
        part = self.alias.get(goal.part, goal.part) if hasattr(self, "alias") else goal.part
        g2 = goal if part == goal.part else type(goal)(**{**goal.__dict__, "part": part})
        try:
            sc = self._seatcheck(g2)
            if sc is not None:
                return sc
            return self.seat_ok(g2) or self.trust_own_placement(g2)
        except (KeyError, ValueError):
            return False

    def _hard_order(self) -> bool:
        """Ordered plan that must not skip ahead. soft_then (camera sources): a weakly ordered plan is soft."""
        if not self.s.ordered:
            return False
        if self.cfg.soft_then and not self.inhand_reliable and \
                (getattr(self.s, "extra", None) or {}).get("order_cue") == "weak":
            return False
        return True

    def _seatcheck(self, goal) -> bool | None:
        """seatcheck_v1 verdict on this goal's seat from a look made after the part's last release: True (seated),
        False (empty / near-miss: not placed) or None (no fresh verdict, flag off, or unsure)."""
        if not self.cfg.seatcheck or self.inhand_reliable or not goal.seat or goal.part not in self.placed:
            return None
        if not self.cfg.seatcheck_through and any(g.seat == goal.seat and g.on for g in getattr(self.s, "goals", ())):
            return None
        e = (self.s.extra or {}).get("seat_filled", {}).get(goal.seat)
        if not e or e.get("part") != goal.part or int(e.get("step", -1)) < self.placed[goal.part][0]:
            return None
        p = float(e["p"][0])
        seen = self.__dict__.setdefault("_sc_logged", set())
        if (goal.seat, int(e["step"])) not in seen:    # one trace line per verdict
            seen.add((goal.seat, int(e["step"])))
            what = ("says seated" if p > self.cfg.seatcheck_accept else
                    "says not seated" if p < self.cfg.seatcheck_retry else "unsure")
            self.trace.events.append(f"{self.step}: {goal.part} seatcheck {what} (p {p:.2f}, look at {e['step']})")
        if p > self.cfg.seatcheck_accept:
            return True
        if p < self.cfg.seatcheck_retry:
            if goal.part in getattr(self, "_misread", ()):
                return None     # verify_seat: a grasp where a look put it off its seat found nothing (physical evidence)
            if self._ts_clean_seated(goal) and not self._ts_contrary(goal):
                if (goal.part, int(e["step"])) not in self.__dict__.setdefault("_ts_sc_logged", set()):
                    self._ts_sc_logged.add((goal.part, int(e["step"])))
                    self.trace.events.append(f"{self.step}: {goal.part} trust_seated: seat check alone (p {p:.2f}) "
                                             f"does not re-open a probed, clean insertion")
                return None     # trust_seated: one disagreeing look against a probed clean insertion
            if not self.cfg.seatcheck_mouth and Teacher._sc_mouth_washer(self, goal):
                return None
            return False
        return None

    def _sc_mouth_washer(self, goal) -> bool:
        """seatcheck_mouth: the goal is a washer over a bore whose mouth (bore + chamfers) it barely covers."""
        try:
            k = self.s.parts[goal.part].kit
            seat = self.s.seats[goal.seat]
        except (AttributeError, KeyError, TypeError):
            return False
        if k.shape != "washer" or seat.kind != HOLE or not seat.diameter:
            return False
        return float(k.outer_diameter) <= float(seat.diameter) + 2.0 * float(seat.chamfer) + 0.004

    def order_goals(self) -> list:
        goals = list(self.s.goals)
        if self.s.ordered:
            return goals
        # unordered: holes before pockets (a nut in place never blocks a bolt), then tray
        rank = {HOLE: 0, POCKET: 1, TRAY: 2}

        def key(g):
            kind = self.s.seats[g.seat].kind if g.seat else TRAY
            base = rank.get(kind, 3)
            if g.on:                   # after the goal of the part it rests on
                base += 5
            return base
        goals = sorted(goals, key=key)
        return self._order_by_travel(goals, key) if self.cfg.mf_order else goals

    def _order_by_travel(self, goals: list, key) -> list:
        """mf_order: within each run of goals of one rank, the order with the least hand travel in the plane (hand
        -> part -> its seat -> next part ...). Only called for instructions without an order."""
        import itertools

        def spot(g, end: bool):
            try:
                if not end:
                    return np.asarray(self.s.parts[g.part].pos[:2], float)
                if g.seat:
                    return np.asarray(self.s.seats[g.seat].xy, float)[:2]
                return np.asarray(self.s.parts[g.on].pos[:2], float)
            except Exception:  # noqa: BLE001 - an unknown part / seat: leave the order alone
                return None
        out, at = [], np.asarray(self.site_cmd()[0][:2], float)
        for _k, run in itertools.groupby(goals, key=key):
            run = list(run)
            if 1 < len(run) <= 6 and all(spot(g, e) is not None for g in run for e in (False, True)):
                best, best_d = run, None
                for perm in itertools.permutations(run):
                    d, p = 0.0, at
                    for g in perm:
                        a, b = spot(g, False), spot(g, True)
                        d += float(np.linalg.norm(a - p)) + float(np.linalg.norm(b - a))
                        p = b
                    if best_d is None or d < best_d - 1e-6:
                        best, best_d = list(perm), d
                if [g.part for g in best] != [g.part for g in run]:
                    self.trace.events.append(f"{self.step}: goal order by travel: {','.join(g.part for g in best)}")
                run = best
            out.extend(run)
            last = spot(run[-1], True) if run else None
            if last is not None:
                at = last
        return out

    # ---------------------------------------------- self-correction: slip, verify-in-seat, escalation ladder
    def _ep_left(self) -> int:
        """Steps left in the episode (the state's step is the episode's; the controller may have been restarted)."""
        st = getattr(self.s, "step", None)
        now = max(self.step, int(st)) if isinstance(st, (int, np.integer)) else self.step
        return int(self.cfg.step_budget) - now

    def _check_slip(self) -> None:
        """hold_check: the gripper reading fell clearly below its value right after the lift and no longer reads as
        a hold: the part slipped out during the carry. Stop now (do_goal's Dropped handler re-looks and re-grasps)
        instead of carrying an empty hand to the seat and 'placing' nothing."""
        ref = getattr(self, "_hold_read", None)
        name = self.held
        if ref is None or name not in self.s.parts:
            return
        r = self._reading()
        if r < ref - self.cfg.hold_check_margin and not self.grasped(name):
            self._hold_read = None
            self.trace.events.append(f"{self.step}: {name} slipped out of the pads in the carry "
                                     f"(reading {r:.3f}, {ref:.3f} at the lift)")
            raise Dropped(name)

    def _request_redetect(self, why: str) -> Iterator[Action]:
        """A full re-detection with every camera: rise clear of the tripod views, then tell the source. The camera
        source runs a full tripod look on RELEASED (no part named: nothing is claimed); a dedicated REDETECT hint
        (stale-track work, #70) is used when the state module has one."""
        self._set_phase("redetect")
        self.trace.events.append(f"{self.step}: full re-detection ({why})")
        p, R = self.site_cmd()
        up = np.array([p[0], p[1], max(float(p[2]), self.transit_z + 0.05)])
        yield from self.move((up, R), self.cfg.v_fast, tol_p=0.01, tol_r=0.1, max_steps=60)
        self.src.hint(getattr(Hint, "REDETECT", Hint.RELEASED), "", self.step)
        yield from self.hold(4)

    def _learn_seat_offset(self, name: str, seat) -> None:
        """insert_search: the held part just dropped into its seat at a search offset, so the seat really is where
        the part's axis is now. Shift every seat by the difference (the camera fixture estimate is off as a whole),
        as learn_fixture_offset does after a bore probe."""
        pp, Rp = self.pose(name)
        k = self.s.parts[name].kit
        axis_xy = 0.5 * (pp[:2] + (pp + k.tip_x * Rp[:, 0])[:2]) if k.shape == "bolt" else pp[:2]
        corr = axis_xy - (np.asarray(seat.xy, float) - self._fix_corr)
        if self.cfg.search_learn and self.cfg.fixture_corr and float(np.linalg.norm(corr)) <= self.cfg.fixture_corr_max + 0.002:
            self._learned_from = (name, np.array(self._fix_corr, float).copy())   # undone if verify re-opens it
            self._fix_corr = corr
            self.trace.events.append(f"{self.step}: {name} found its seat {1000 * float(np.linalg.norm(corr)):.1f} mm "
                                     f"from the estimate: fixture offset {np.round(1000 * corr, 1).tolist()} mm")

    def _on_surface(self, cur, seat) -> bool:
        """A fresh estimate shows the part resting ON something rather than sunk into the block: a bolt lying or on
        its head, or with its tip above the block top; a nut or washer on edge, or not below the top face. A part
        sunk into the block is in a seat even when the seat estimate is off (the camera fixture error), so it is
        never pulled back out."""
        cls = cur.cls()
        if cls in ("lying", "on_edge"):
            return True
        k = cur.kit
        if k.shape == "bolt":
            tip = cur.point(k.tip_x)
            return float(tip[2]) > seat.top_z - 0.005
        if seat.kind == POCKET:
            return float(cur.pos[2]) > seat.top_z - 0.002
        return float(np.linalg.norm(cur.pos[:2] - seat.xy)) > 0.02    # a washer over a hole: nothing to sink into

    def _verify_seat(self, goal, name: str, seat) -> Iterator[Action]:
        """verify_seat: the insertion stalled at least once (rim contact; the part may have slid up in the pads, so
        the hand's estimate of how deep it went is not to be trusted) and no look since the release confirms the
        part in its seat: look again with every camera (and reset the part's track where the source supports it)
        before trust_own_placement may accept the hand's estimate. A fresh estimate off the seat then re-opens the
        goal through trust_own_placement's own fresh-look rule."""
        if not getattr(self, "_insert_stalled", {}).get(name) or name not in self.placed:
            return
        if self._seatcheck(goal):
            return          # seatcheck: the learned verdict on the look just made says seated (no re-detect, no re-open)
        step = self.placed[name][0]
        cur = self.s.parts.get(name)
        if self.seat_ok(goal) or (self._seat_seen_filled(goal, seat, step)
                                  and not (cur is not None and cur.stamp > step + 2 and cur.confidence >= 0.5)):
            return          # in the seat, or something of its size is seen there and no fresh look says otherwise
        reset = getattr(Hint, "TRACK_RESET", None)
        if reset is not None:
            self.src.hint(reset, name, step)
        yield from self._request_redetect(f"{name} insertion stalled, not seen in {goal.seat}")
        yield from self.verify_look(name, seat)
        cur = self.s.parts.get(name)
        fresh = cur is not None and cur.stamp > step + 2
        where = (f"{1000 * float(np.linalg.norm(cur.pos[:2] - seat.xy)):.0f} mm from the seat, {cur.cls()}"
                 if fresh else "not re-found")
        self.trace.events.append(f"{self.step}: {name} verify-in-seat: {where}")
        if fresh and cur.confidence >= 0.5 and not self.seat_ok(goal) and self._on_surface(cur, seat):
            self._reopened[name] = self.placed.pop(name)     # seen out of its seat: the hand's estimate is set aside
            lf = getattr(self, "_learned_from", None)
            if lf is not None and lf[0] == name:
                # the 'found' seat was a stall the hand mistook for a drop-in (the part slid up in the pads): the
                # offset it taught is wrong too
                self._fix_corr = lf[1]
                self._learned_from = None
                self.trace.events.append(f"{self.step}: {name} search offset undone (not in the seat after all)")

    def _order_skip(self, goal=None) -> bool:
        """ladder, ordered task: an earlier goal is still unmet and too few steps remain to finish it and the rest
        in order. Doing the later goals anyway loses only a completion that is out of reach, and each one placed
        adds its progress point."""
        if not (self.cfg.ladder and self.s.ordered and self._ep_left() < self.cfg.order_skip_left):
            return False
        goals = list(self.s.goals)
        if goal is not None and goals and goals[-1].part == goal.part:
            return False                         # the last goal: nothing to skip ahead to
        return True

    def _plan_missing(self) -> int:
        """Mentions of the instruction the planner found no part for (the source notes it in the state's extra)."""
        try:
            return int((getattr(self.s, "extra", None) or {}).get("plan_missing", 0))
        except (TypeError, ValueError):
            return 0

    def _find_missing_goals(self) -> Iterator[Action]:
        """ordered_look_first: a full re-detection from the start pose (the source plans the instruction again on what
        it sees), then up to ordered_survey_max wrist looks from above (an unclaimed part of the missing kind first: a
        size misread or a phantom; then the middle of the scene), each followed by the same re-plan."""
        n0 = self._plan_missing()
        yield from self._request_redetect(f"plan has {n0} unresolved mention(s)")
        self._last_redetect = self.step
        self.src.hint("replan", "", self.step)
        yield from self.hold(3)
        n1 = self._plan_missing()
        self.trace.events.append(f"{self.step}: ordered: tripod look for the missing goal part(s): unresolved {n0} -> "
                                 f"{n1}, {len(self.s.goals)} goal(s)")
        for k in range(max(0, self.cfg.ordered_survey_max)):
            if n1 == 0 or self._ep_left() < 600:
                break
            spot = self._missing_spot(k)
            if spot is None:
                break
            yield from self._survey_look(spot)
            n2 = self._plan_missing()
            self.trace.events.append(f"{self.step}: ordered: wrist look {k + 1} at {np.round(spot, 3).tolist()}: "
                                     f"unresolved {n1} -> {n2}, {len(self.s.goals)} goal(s)")
            n1 = n2

    def _replan_unordered(self, goals: list) -> Iterator[Action]:
        """replan_unordered (audit #3): an unordered plan still missing a mention's part asks the source to look
        again with every camera and plan the instruction again; new goals are appended to `goals` (this round's list,
        so the loop over it reaches them). No arm motion, at most replan_unordered_max hints an episode."""
        n0 = self._plan_missing()
        k = getattr(self, "_replan_unordered_n", 0)
        if (n0 <= 0 or self.s.ordered or self.inhand_reliable or k >= self.cfg.replan_unordered_max
                or self.held is not None or self.out_of_time()):
            return
        self._replan_unordered_n = k + 1
        self.src.hint("replan", "", self.step)
        yield from self.hold(3)
        have = {g.part for g in goals}
        new = [g for g in self.s.goals if g.part not in have and g.part in self.s.parts]
        for g in new:
            goals.append(g)
            self.want_kit.setdefault(g.part, self.s.parts[g.part].kit_id)
        self.trace.events.append(f"{self.step}: unordered replan {k + 1}: unresolved {n0} -> {self._plan_missing()}, "
                                 f"{len(new)} goal(s) added")

    def _missing_spot(self, k: int):
        """xy to look at for the k-th wrist look: unclaimed parts of the missing kind (least confident first), then
        the centroid of every tracked part."""
        extra = getattr(self.s, "extra", None) or {}
        kinds = set(extra.get("plan_missing_kinds") or [])
        used = {g.part for g in self.s.goals} | set(self.alias.values())
        cand = sorted((p.confidence, n) for n, p in self.s.parts.items() if n not in used and p.shape in kinds)
        spots = [np.asarray(self.s.parts[n].pos[:2], float) for _c, n in cand]
        if self.cfg.blindspot_survey:
            spots.append(np.asarray(self.cfg.blindspot_xy, float))
        if self.s.parts:
            xy = np.array([np.asarray(p.pos[:2], float) for p in self.s.parts.values()])
            c, lo, hi = xy.mean(axis=0), xy.min(axis=0), xy.max(axis=0)
            m = 0.06            # the missed part can sit just outside the box of the tracked ones
            spots += [c, np.array([hi[0] + m, c[1]]), np.array([lo[0] - m, c[1]]),
                      np.array([c[0], hi[1] + m]), np.array([c[0], lo[1] - m])]
        return spots[k] if k < len(spots) else None

    def _survey_look(self, xy: np.ndarray) -> Iterator[Action]:
        """Wrist camera above (x, y) at ordered_look_h over the table, then the source's re-detect + re-plan."""
        self._set_phase("relook:survey")
        _p, Rn = self.site_cmd()
        Rs = self._topdown_R(Rn[:, 1])
        above = np.array([float(xy[0]), float(xy[1]), self.s.table_z + self.cfg.ordered_look_h])
        yield from self.go_high(self.grip, above, Rs)
        yield from self.move((above, Rs), self.cfg.v_fast, tol_p=0.01, tol_r=0.08, max_steps=80)
        self.src.hint("replan", "", self.step)
        yield from self.hold(max(self.cfg.look_steps, 5))

    def _look_first(self, goal) -> bool:
        """ordered_look_first: a soft order, a 2-goal task, this goal is unmet and its part is unseen (no estimate) or
        still where step 0 put it (never moved), and fewer than ordered_look_max holds so far for this goal."""
        cfg = self.cfg
        if not (cfg.ordered_look_first and cfg.ordered_look_max > 0 and self.s.ordered and not self.inhand_reliable
                and len(self.s.goals) == 2):
            return False
        n = getattr(self, "_look_first_n", {})
        if n.get(goal.part, 0) >= cfg.ordered_look_max:
            return False
        name = self.alias.get(goal.part, goal.part)
        ps = self.s.parts.get(name)
        if ps is None:
            return True
        p0 = getattr(self, "_pos0", {}).get(name)
        if p0 is None or name in self.placed:
            return False
        return float(np.linalg.norm(np.asarray(ps.pos[:2], float) - p0[:2])) < cfg.ordered_look_unmoved

    def _look_first_step(self, goal) -> Iterator[Action]:
        """ordered_look_first: clear what made the goal return at once (touch verdicts, suspect spot, missed spots,
        lay-down give-up) and look at the whole scene again, so the next round tries this goal first."""
        n = getattr(self, "_look_first_n", None)
        if n is None:
            n = self._look_first_n = {}
        n[goal.part] = n.get(goal.part, 0) + 1
        name = self.alias.get(goal.part, goal.part)
        self.trace.events.append(f"{self.step}: ordered: {goal.part} unseen or unmoved, not the later goal: look "
                                 f"{n[goal.part]}/{self.cfg.ordered_look_max}")
        self._ordered_unblock(goal)
        gave_up = getattr(self, "_gave_up", {})
        for d in (self.suspect, self.miss_spots, self.pushes, gave_up):
            d.pop(name, None)
            d.pop(goal.part, None)
        if self.step - getattr(self, "_last_redetect", -10**6) >= 40:
            yield from self._request_redetect(f"ordered: {goal.part} unseen or unmoved")
            self._last_redetect = self.step
        else:
            yield from self.hold(10)

    def _ladder_step(self, unmet: list) -> Iterator[Action]:
        """One rung of the escalation ladder, when a round made no progress or the rounds ran out with goals unmet:
        a full re-detection, every 'not now' mark on the unmet parts cleared (suspect spot, lay-down give-up, missed
        spots, push history), and on every second rung the other grasp (head vs shank, side grasp vs push-over for
        a leaning bolt). Always takes steps, so the loop in actions() ends with the budget."""
        lvl = self._ladder = getattr(self, "_ladder", 0) + 1
        names = [self.alias.get(g.part, g.part) for g in unmet]
        if self.step - getattr(self, "_last_redetect", -10**6) >= 60:
            yield from self._request_redetect(f"ladder {lvl}: {names} unmet, {self._ep_left()} steps left")
            self._last_redetect = self.step
        else:
            # the last rung found nothing to do either: wait (cheap; no full look) rather than re-detect every few
            # steps (each full look costs /act compute)
            self._set_phase("redetect")
            yield from self.hold(20)
        gave_up = getattr(self, "_gave_up", {})
        for g in unmet:
            n = self.alias.get(g.part, g.part)
            for d in (self.suspect, self.miss_spots, self.pushes, gave_up):
                d.pop(n, None)
            want = self.want_kit.get(g.part)
            if lvl % 2 == 0 and want and self.touch_kit.get(n, want) != want:
                # touch ruled the goal's part out and nothing replaced it (an off-axis grip reads another size):
                # grasp and measure it once more
                self.touch_kit.pop(n, None)
                self.alias.pop(g.part, None)
                self.trace.events.append(f"{self.step}: ladder {lvl}: {n} re-measured by touch (was ruled out)")
            if lvl % 2 == 0:
                if n in self.head_missed:
                    self.head_missed.discard(n)
                else:
                    self.head_missed.add(n)
        if lvl % 2 == 0:
            self.cfg = _dc_replace(self.cfg, tilted_to_hole="push" if self.cfg.tilted_to_hole == "side" else "side")
            self.trace.events.append(f"{self.step}: ladder {lvl}: other grasp (head/shank swapped, leaning bolt: "
                                     f"{self.cfg.tilted_to_hole})")

    def actions(self) -> Iterator[Action]:
        # the size each goal asked for: the label its part was picked by, before any touch override
        self.want_kit = {g.part: self.s.parts[g.part].kit_id for g in self.s.goals if g.part in self.s.parts}
        if self.cfg.watchdog and self.cfg.wd_sanity and not self.inhand_reliable:
            self.src = _PlausibleParts(self.src, self.trace)
            self.s = self._observe(self.step)
        if self._plan_missing() > 0 and self.cfg.ordered_look_first and (self.s.ordered or self.cfg.blindspot_survey) \
                and not self.inhand_reliable:
            # an ordered instruction names a part the step-0 look did not find: the plan has fewer goals than the
            # instruction, and the goals that are left would go first. Look for it before any goal.
            yield from self._find_missing_goals()
            self.want_kit = {g.part: self.s.parts[g.part].kit_id for g in self.s.goals if g.part in self.s.parts}
        goals = self.order_goals()
        self._order_parts = [g.part for g in goals]      # head_press: the last goal in execution order
        self._pos0 = {n: np.array(p.pos, float) for n, p in self.s.parts.items()}   # step-0 estimates (ordered_look_first)
        self._goals_at_start = bool(goals)     # the judge-time wrapper restarts a controller that began with none
        self._round = 0
        if self.cfg.topple_prepass and len(goals) > 1:
            yield from self._topple_prepass(goals)
        budget = self.cfg.wd_goal_budget if (self.cfg.watchdog and self.cfg.wd_budget_main and len(goals) > 1) else 0
        while True:
            step0, retry = self.step, False
            for goal in goals:
                if self._round and self._goal_done(goal):
                    continue
                for _try in range(2):
                    try:
                        yield from self._goal_budgeted(goal, budget)
                        break
                    except Exception as exc:  # noqa: BLE001
                        # a bad estimate (NaN pose, a part that vanished from the state) or a skill bug on an odd
                        # goal (NotImplementedError, TypeError...): drop the hand frame, go on with the other goals.
                        # Anything escaping here would end the generator and park the arm for the rest of the episode.
                        self.trace.events.append(f"{self.step}: {goal.part} skill error {type(exc).__name__}: {exc}")
                        self.held, self.T_sp = None, None
                        yield from self.hold(5)
                if self.cfg.replan_unordered:
                    yield from self._replan_unordered(goals)
                if self.s.ordered and not self._goal_done(goal):
                    if self._order_skip(goal):
                        self.trace.events.append(f"{self.step}: ordered: {goal.part} not done with "
                                                 f"{self._ep_left()} steps left, the later goals for partial credit")
                        continue
                    if not self._hard_order():
                        if self._look_first(goal):
                            # never the later goal while this one's part is unseen or has not moved: look again
                            yield from self._look_first_step(goal)
                            retry = True
                            break
                        self.trace.events.append(f"{self.step}: soft order: {goal.part} not done, next goal")
                        continue
                    stuck = self._stuck_rounds(goal, step0) if self.cfg.ordered_skip_stuck > 0 else 0
                    if stuck >= self.cfg.ordered_skip_stuck > 0:
                        # the same failed grasp again at the same spot: waiting earns nothing (the arm parks after
                        # round 7). A later goal placed first forfeits only a completion that this goal blocks
                        # anyway, and adds its doneness point (score.py: incomplete credit)
                        self.trace.events.append(f"{self.step}: ordered: {goal.part} stuck {stuck} rounds at the same "
                                                 f"spot, the later goals too")
                        continue
                    # an ordered task latches failure if a later goal lands first: come back to this one (next
                    # round) rather than skip ahead
                    self.trace.events.append(f"{self.step}: ordered: {goal.part} not done, not skipping ahead")
                    if self.cfg.ordered_retry and self._ordered_unblock(goal):
                        retry = True
                    break
            self._round += 1
            unmet = [g for g in goals if not self._goal_done(g)]
            # a round goes on if it made progress, or ordered_retry (#115) cleared what blocked an ordered goal; past
            # 6 rounds, or with nothing left to clear, the ladder takes over while steps remain
            more = self.cfg.revisit_goals and (self.step != step0 or retry) and self._round <= 6
            if unmet and not more and self.cfg.ladder and self._ep_left() > self.cfg.ladder_min_left:
                yield from self._ladder_step(unmet)     # never park with goals unmet and steps left
                more = True
            if not unmet or not more:
                break
            self.trace.events.append(f"{self.step}: round {self._round + 1} for {[g.part for g in unmet]}")
        # park clear of the parts and wait for the hold
        yield from self._park()
        if self.cfg.watchdog:
            yield from self.watchdog(goals)
        while True:
            yield from self.hold(1)

    def _topple_prepass(self, goals) -> Iterator[Action]:
        """(topple_prepass) Every push the goals' parts need (an on-edge nut that is not grasped on edge, a standing
        bolt going to a hole) before the first placement: a pushed part then has the other goals' time to settle and
        be re-seen by the cameras, and no push happens next to a part already placed. Same tests as do_goal."""
        for goal in goals:
            name = self.alias.get(goal.part, goal.part)
            if name not in self.s.parts or self.held is not None or self._goal_done(goal):
                continue
            g = self.s.parts[name].kit
            seat = self.s.seats.get(goal.seat) if goal.seat else None
            try:
                st = self.state_of(name)
                if g.shape == "nut" and st == "on_edge" and not self._onedge_grasp_ok(name, g, seat, st):
                    self.pushes.setdefault(name, []).append(st)
                    self.trace.events.append(f"{self.step}: {name} on edge: pushed over before any placement")
                    self._reacq_lost = None
                    yield from self.push_over_nut(name)
                    self._reacq_skip(name)
                elif g.shape == "bolt" and seat is not None and seat.kind == HOLE and (
                        st == "standing" or (st == "tilted" and self.cfg.tilted_to_hole == "push")):
                    self.pushes.setdefault(name, []).append(st)
                    self.trace.events.append(f"{self.step}: {name} {st}: pushed over before any placement")
                    yield from self.push_over_bolt(name)
            except Exception as exc:  # noqa: BLE001
                self.trace.events.append(f"{self.step}: {name} prepass error {type(exc).__name__}: {exc}")
                self.held, self.T_sp = None, None

    def _park(self) -> Iterator[Action]:
        self._set_phase("done")
        p, R = self.site_cmd()
        yield from self.move((np.array([p[0], p[1], max(p[2], self.s.table_z + 0.25)]), R), self.cfg.v_near, tol_p=0.01, tol_r=0.1)

    # ================================================================ watchdog (issue #46)
    def _left(self) -> int:
        return self.cfg.wd_step_limit - self.step

    @property
    def _wd_force(self) -> str | None:
        return self.__dict__.get("_wd_force_part")

    @_wd_force.setter
    def _wd_force(self, part: str | None) -> None:
        """Force a re-place of `part`: its seat test reads False (an instance-level override of seat_ok, so the
        skills need no hook) until it is grasped."""
        self.__dict__["_wd_force_part"] = part
        if part is None:
            self.__dict__.pop("seat_ok", None)
        else:
            self.seat_ok = lambda goal: goal.part != part and Teacher.seat_ok(self, goal)

    def _goal_budgeted(self, goal, budget: int) -> Iterator[Action]:
        """do_goal on a soft step budget: once spent, stop at the next attempt boundary (nothing in the hand, no
        motion of the new attempt sent yet), so the next goal gets its turn; the goal is revisited later."""
        if budget <= 0 and self._wd_force is None:
            yield from self.do_goal(goal)
            return
        start, n_ev = self.step, len(self.trace.events)
        gen = self.do_goal(goal)
        try:
            for a in gen:
                new = self.trace.events[n_ev:]
                n_ev = len(self.trace.events)
                if budget > 0 and self.step - start > budget and self.held is None and \
                        any(" attempt " in e for e in new):
                    self.trace.events.append(f"{self.step}: wd {goal.part} budget {budget} spent, next goal")
                    return
                if self.held == goal.part and self._wd_force == goal.part:
                    self._wd_force = None          # forced re-place: grasped, the seat test counts again
                yield a
        finally:
            gen.close()
            if self._wd_force == goal.part:
                self._wd_force = None

    def _wd_seat(self, goal):
        """What verify_look needs (xy, top_z) for a goal's seat; a washer on a bolt: the bolt's tip."""
        if goal.seat:
            return self.s.seats.get(goal.seat)
        b = self.s.parts.get(goal.on) if goal.on else None
        if b is None:
            return None
        from types import SimpleNamespace
        tip = b.point(b.kit.tip_x)
        return SimpleNamespace(xy=np.asarray(tip[:2], float), top_z=float(tip[2]))

    def _wd_tightness(self, goal) -> int:
        """Re-place order for near misses: the tightest pass bands first."""
        seat = self.s.seats.get(goal.seat) if goal.seat else None
        shape = self.s.parts[goal.part].shape if goal.part in self.s.parts else ""
        if seat is None:
            return 1                                    # washer on a bolt
        if seat.kind == HOLE and shape == "washer":
            return 0                                    # washer over a bore: 5 mm centring
        return {POCKET: 2, HOLE: 3, TRAY: 4}.get(seat.kind, 5)

    def _wd_residual(self, goal) -> float:
        seat = self._wd_seat(goal)
        ps = self.s.parts.get(goal.part)
        if seat is None or ps is None:
            return 0.0
        return float(np.linalg.norm(ps.pos[:2] - seat.xy))

    def _wd_search_look(self, name: str, k: int) -> Iterator[Action]:
        """A part whose grasps missed at its estimate: re-look from viewpoints offset around it (a different view
        of the part, the arm out of the side cameras' line), stopping once the estimate moves off the missed spot."""
        spots = self.miss_spots.get(name) or ([self.suspect[name]] if name in self.suspect else [])
        if not spots or self.cfg.wd_search <= 0 or name not in self.s.parts or self.inhand_reliable:
            return
        if not self._look_open(name):
            return
        self._spend_look(name)
        spot = np.asarray(spots[-1], float)
        r = self.cfg.wd_search
        for j in range(2):
            a = 0.5 * math.pi * (k + 2 * j)
            off = np.array([r * math.cos(a), r * math.sin(a), 0.0])
            yield from self._look_from(name, off)
            if float(np.linalg.norm(self.pose(name)[0][:2] - spot[:2])) > 0.01:
                self.trace.events.append(f"{self.step}: wd {name} search look moved the estimate")
                return

    def _look_from(self, name: str, off: np.ndarray, extra_h: float = 0.0) -> Iterator[Action]:
        """Wrist look at `name` from a viewpoint offset by `off` (xy) from its estimate: a different view of the part,
        the arm out of the side cameras' line. No look-cap accounting (the callers decide)."""
        p, _R = self.pose(name)
        _p, Rn = self.site_cmd()
        Rs = self._topdown_R(Rn[:, 1])
        above = np.array([p[0] + off[0], p[1] + off[1],
                          max(float(p[2]) + self.cfg.relook_h, self.s.table_z + 0.16) + float(extra_h)])
        self._set_phase(f"relook:{name}")
        yield from self.go_high(self.grip, above, Rs)
        yield from self.move((above, Rs), self.cfg.v_fast, tol_p=0.006, tol_r=0.05, max_steps=80)
        self.src.hint(Hint.HOVER, name, self.step)
        yield from self.hold(max(self.cfg.look_steps, 12))

    def watchdog(self, goals) -> Iterator[Action]:
        """Parked, and still being stepped: some goal is not met (see TeacherConfig.watchdog)."""
        cfg = self.cfg
        for k in range(cfg.wd_passes):
            yield from self.hold(cfg.wd_hold)
            if self._left() < cfg.wd_min_left:
                return
            self.trace.events.append(f"{self.step}: wd pass {k + 1}: still running {cfg.wd_hold} steps after park")
            # fresh wrist looks at every goal's seat (perception re-classifies and re-measures the part in it)
            if not self.inhand_reliable:
                seen = []
                for g in goals:
                    seat = self._wd_seat(g)
                    if seat is None or any(float(np.linalg.norm(seat.xy - x)) < 0.01 for x in seen):
                        continue
                    seen.append(np.asarray(seat.xy, float))
                    try:
                        yield from self.verify_look(g.part, seat)
                    except Exception:  # noqa: BLE001
                        pass
                    if self._left() < cfg.wd_min_left:
                        return
            # own placements are no longer trusted: the episode says otherwise
            for g in goals:
                self.placed.pop(g.part, None)
            reopen = [g for g in goals if g.part in self.s.parts and not self._goal_done(g)]
            if not reopen:
                # every goal looks seated, yet not met: a near miss. Re-place one, tightest band first, rotating
                cands = sorted((g for g in goals if g.part in self.s.parts),
                               key=lambda g: (self._wd_tightness(g), -self._wd_residual(g)))
                if not cands:
                    return
                if cfg.wd_replace_max > 0:
                    # a re-place that left the residual where the last pick of the same part left it is futile
                    # (the unchanged-residual loop: the same part re-placed every pass to the step limit). After
                    # wd_replace_max futile picks a part is left as-is; with nobody left to try, park for good.
                    fut = getattr(self, "_wd_replace_fut", None)
                    if fut is None:
                        self._wd_replace_fut = fut = {}
                    lastr = getattr(self, "_wd_replace_res", None)
                    if lastr is None:
                        self._wd_replace_res = lastr = {}
                    live = []
                    for g in cands:
                        r = self._wd_residual(g)
                        if g.part in lastr and abs(r - lastr[g.part]) < cfg.wd_replace_tol:
                            fut[g.part] = fut.get(g.part, 0) + 1
                        elif g.part in lastr:
                            fut[g.part] = 0
                        if fut.get(g.part, 0) < cfg.wd_replace_max:
                            live.append(g)
                    if not live:
                        self.trace.events.append(f"{self.step}: wd re-places futile (residual unchanged "
                                                 f"{cfg.wd_replace_max}x per goal): parking")
                        return
                    cands = live
                force = cands[k % len(cands)]
                if cfg.wd_replace_max > 0:
                    self._wd_replace_res[force.part] = self._wd_residual(force)
                self._wd_force = force.part
                reopen = [force]
                self.trace.events.append(f"{self.step}: wd all goals look seated: re-place {force.part} "
                                         f"(residual {1000 * self._wd_residual(force):.1f} mm)")
            else:
                self.trace.events.append(f"{self.step}: wd re-open {[g.part for g in reopen]}")
            self._round += 1
            for g in reopen:
                if self._left() < cfg.wd_min_left:
                    return
                name = g.part
                # changed strategy: a fresh start on this part (no suspect spot, no push history), the other grasp
                # for a bolt, and a look from another viewpoint where grasps missed
                missed = name in self.suspect or bool(self.miss_spots.get(name))
                if missed:
                    try:
                        yield from self._wd_search_look(name, k)
                    except Exception:  # noqa: BLE001
                        pass
                self.suspect.pop(name, None)
                self.miss_spots.pop(name, None)
                self.pushes.pop(name, None)
                if self.s.parts[name].shape == "bolt" and self.cfg.head_miss_fallback:
                    if k % 2 == 0:
                        self.head_missed.add(name)
                    else:
                        self.head_missed.discard(name)
                if self._wd_force is not None and self._wd_force != name:
                    self._wd_force = None
                try:
                    yield from self._goal_budgeted(g, cfg.wd_goal_budget)
                except Exception as exc:  # noqa: BLE001  (as in the rounds: never end the generator)
                    self.trace.events.append(f"{self.step}: {name} skill error {type(exc).__name__}: {exc}")
                    self.held, self.T_sp = None, None
                    self._wd_force = None
                    yield from self.hold(5)
                if self._hard_order() and not self._goal_done(g):
                    break                          # ordered: never place a later goal before this one
            yield from self._park()


class _PlausibleParts:
    """StateSource wrapper (watchdog, camera sources): a part estimate below the table is impossible (seen on every
    washer-over-bore rep: the verify look re-reads the seated washer ~0.3 m away and ~6 cm under the table, and the
    teacher then chases that phantom for the rest of the episode). Such an estimate is replaced by the part's last
    plausible one, stamp included, so the teacher treats it as stale (own-placement logic, watchdog re-look)."""

    def __init__(self, src, trace: Trace, below: float = 0.015):
        self.src, self.trace, self.below = src, trace, below
        self.last: dict = {}
        self.flagged: set[str] = set()

    def __getattr__(self, k):
        return getattr(self.src, k)

    def hint(self, event: str, part: str, step: int) -> None:
        self.src.hint(event, part, step)

    def observe(self, step: int):
        s = self.src.observe(step)
        if s is None or not getattr(s, "parts", None):
            return s
        parts = None
        for n, p in s.parts.items():
            if float(p.pos[2]) >= s.table_z - self.below:
                self.last[n] = p
                continue
            if n not in self.flagged:
                self.flagged.add(n)
                self.trace.events.append(f"{step}: wd {n} estimate {1000 * (float(p.pos[2]) - s.table_z):.0f} mm "
                                         f"under the table: kept the last plausible one")
            if n in self.last:
                if parts is None:
                    parts = dict(s.parts)
                parts[n] = self.last[n]
        return _dc_replace(s, parts=parts) if parts is not None else s


# ==================================================================== robot interface
class RobotIO:
    """What the teacher needs from the robot side (simulator: `fastener_engine.SimRobot`; judge time: the same
    methods from the /act request's proprio plus a tracked command).

      arm                    ArmBase: fk(q) -> (p, R) of the gripperframe site, jac(), step_toward(), solve()
      q_cmd()                commanded joint target after the last step (HOME_Q + every applied delta)
      joint_pos()            live joints (proprio joint_pos)
      joint_vel()            live joint velocities (proprio joint_vel)
      site_live()            live site pose (proprio ee_pos, ee_quat as a 3x3)
      gap()                  pad inner gap (m) from the proprio gripper reading
      grip_for_gap(gap)      gripper command 0..1 for a free pad gap
      reach_for_gap(gap)     pad-centre distance along the site z at that gap
      pad_half               pad box half sizes (x width, z length, y thickness)
      collisions(q, held)    list of robot-vs-scene contacts at arm pose q (may be approximate; [] = clear)
    """


def run_episode(*args, **kwargs) -> dict:
    """Simulator episode runner (lives in `fastener_sim`; imported lazily so this module stays judge-safe)."""
    from .fastener_sim import run_episode as _run
    return _run(*args, **kwargs)
