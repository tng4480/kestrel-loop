"""Goal views -> cross-check of the planner's goals at step 0 (flag RC_GOAL_VIEWS, on since sub6; =0 turns it off).

The request's `goal` holds the finished scene from the same three cameras (wrist/left/right). The engine renders it
from this episode's own start (same fixture pose, clutter, lighting, camera jitter) with every goal part seated and the
arm parked at HOME, where every episode also starts. So, pixel for pixel, the step-0 views and the goal views differ
only where a goal part left its start spot and where it arrived. That gives, without trusting the detector's size:

  (a) which seats are filled in the goal (image change at the seat), and the size a part there must have
      (a nut in hex_m30 IS an M30 nut, a bolt in bore_m24 IS an M24 bolt);
  (b) which perceived parts move (image change at their start spot) and which never move (decoys, clutter, phantoms);
  (c) nothing about the order: that stays with the planner.

Cameras: the side cameras calibrated by the classical pipeline against the step-0 fixture, the wrist camera from the
joint readings (one extra ~0.3 s at step 0, no detector pass). `cross_check` then, on the perception estimator's step-0 state:
  - swaps a goal whose part the goal views show unmoved for the one moved part of that shape no goal uses yet;
  - moves a goal off a seat the goal views show empty onto the one filled seat of that kind no goal uses yet;
  - sets a nut/bolt's kit to the size of the hex/bore seat it fills in the goal;
  - builds goals from the goal views when the planner returned none (filled seats <- moved parts of that shape).
Every change needs a confident image-change reading; otherwise the planner's goals stand.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import replace
from typing import Any

import numpy as np

ENABLED = os.environ.get("RC_GOAL_VIEWS", "1") == "1"   # on since sub6
# Which rules act (eval A/B): veto/swap, seat retarget, kit fix, fallback goals.
RULES = set((os.environ.get("RC_GOAL_VIEWS_RULES") or "swap,seat,kit,fallback").split(","))

SEAT_KIT = {"hex_m24": "nut_m24", "hex_m30": "nut_m30", "hex_m36": "nut_m36",
            "bore_m16": "bolt_m16x50", "bore_m24": "bolt_m24x70", "bore_m30": "bolt_m30x100"}
SEAT_SHAPE = {"hex": "nut", "bore": "bolt"}
VIEWS = ("left", "right", "wrist")
DIFF_LEVEL = 18.0          # grey-level change that counts as "changed" (JPEG noise is ~1-3)
MOVED_FRAC = 0.30          # share of a part's disc that changed in at least one view: it moves
STILL_FRAC = 0.06          # share below which a visible part counts as unchanged in that view
SEAT_FRAC = 0.25           # share of a seat's disc that changed: the seat is filled in the goal


def _grey(img) -> np.ndarray | None:
    if img is None:
        return None
    import cv2
    a = np.ascontiguousarray(np.asarray(img)[..., :3])
    return cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32), (5, 5), 0)


def _disc_change(diff: np.ndarray, cam, centre: np.ndarray, radius: float) -> dict | None:
    """Share of pixels inside the projected disc (radius in metres around `centre`) whose grey level changed."""
    u, v, d = cam.project(np.asarray(centre, float)[None, :])
    u, v, d = float(u[0]), float(v[0]), float(d[0])
    h, w = diff.shape
    if d <= 0.05:
        return None
    r = float(np.clip(cam.f * radius / d, 4.0, 80.0))
    if u < -r or v < -r or u > w + r or v > h + r:
        return None
    x0, x1 = int(max(0, math.floor(u - r))), int(min(w, math.ceil(u + r + 1)))
    y0, y1 = int(max(0, math.floor(v - r))), int(min(h, math.ceil(v + r + 1)))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m = (xx - u) ** 2 + (yy - v) ** 2 <= r * r
    inside = m.sum() / max(math.pi * r * r, 1.0)        # share of the disc inside the image
    if inside < 0.5:
        return None
    patch = diff[y0:y1, x0:x1][m]
    return {"frac": round(float((patch > DIFF_LEVEL).mean()), 3), "mean": round(float(patch.mean()), 2),
            "r_px": round(r, 1)}


def _moved(per: dict) -> tuple[bool, bool]:
    """(moved, still) from the per-view change shares at a part's start spot. Moved: a clear change in one view
    confirmed by a second view (or by the wrist view, or the only view that sees it); a lone side-view change is
    usually a goal part passing through that camera's line of sight. Still: no view changed."""
    fr = sorted((x["frac"] for x in per.values()), reverse=True)
    if not fr:
        return False, False
    moved = fr[0] >= MOVED_FRAC and (len(fr) == 1 or fr[1] >= 0.08 or per.get("wrist", {}).get("frac", 0.0) >= MOVED_FRAC)
    return moved, fr[0] < STILL_FRAC


def _part_radius(kit) -> float:
    if kit.shape == "bolt":
        return 0.30 * (kit.length + kit.head_height)
    if kit.shape == "nut":
        return 0.45 * kit.across_flats
    return 0.45 * kit.outer_diameter


def _seat_disc(seat) -> tuple[np.ndarray, float]:
    xy = np.asarray(seat.xy, float)
    if seat.kind == "hex_pocket":
        return np.array([xy[0], xy[1], seat.top_z + 0.01]), 0.45 * seat.across_flats
    return np.array([xy[0], xy[1], seat.top_z + 0.01]), 0.65 * max(seat.diameter, 0.02)


def _cameras(est, obs: dict, imgs: dict) -> dict:
    """Side cameras calibrated on the step-0 views against the step-0 fixture (the classical pipeline's own
    `_calibrate_side_camera`, ~0.1 s for both), wrist camera from the joint readings. The goal views come from the
    same cameras, so one calibration serves both."""
    V, D = est.V, est.D
    st = est.state
    fx = np.array([float(st.fixture.x), float(st.fixture.y), float(st.fixture.yaw)])
    proprio = obs.get("proprio") or {}
    cams = {}
    caps = V._ur12e_capsules(proprio)
    for name in ("left", "right"):
        img = imgs.get(name)
        if img is None:
            continue
        h, w = img.shape[:2]
        pos, mat = V.side_camera_pose(name)
        nom = V.Camera(name, pos, mat, V.SIDE_CAMERA_FOVY, w, h)
        try:
            cams[name], _ = V._calibrate_side_camera(img, name, V._edge_maps(img),
                                                     V._project_capsules_mask(caps, nom, pad_px=5.0), fx)
        except Exception:  # noqa: BLE001  nominal pose: still within a few pixels on the public profile
            cams[name] = nom
    img = imgs.get("wrist")
    if img is not None:
        h, w = img.shape[:2]
        try:
            cams["wrist"] = D.make_wrist_camera(proprio=proprio, width=w, height=h)
        except Exception:  # noqa: BLE001
            pass
    return cams


def parse(obs: dict[str, Any], est) -> dict | None:
    """Read the goal views against the step-0 views. `est` is the perception Estimator right after its step-0 look
    (state in its internal world frame). Returns a dict of readings, or None without goal views."""
    goal = obs.get("goal")
    if not isinstance(goal, dict) or est is None or est.state is None:
        return None
    t0 = time.perf_counter()
    from ghost.perception import _decode
    imgs = obs.get("images") or {}
    rgb0 = {v: _decode(imgs.get(v)) for v in VIEWS}
    g0 = {v: _grey(rgb0[v]) for v in VIEWS}
    gg = {v: _grey(_decode(goal.get(v))) for v in VIEWS}
    diffs = {v: np.abs(g0[v] - gg[v]) for v in VIEWS
             if g0[v] is not None and gg[v] is not None and g0[v].shape == gg[v].shape}
    if not diffs:
        return None
    cams = _cameras(est, obs, rgb0)
    st = est.state
    parts = {}
    for name, p in st.parts.items():
        per = {}
        for v, dif in diffs.items():
            if v in cams:
                r = _disc_change(dif, cams[v], p.pos, _part_radius(p.kit))
                if r is not None:
                    per[v] = r
        moved, still = _moved(per)
        changed = bool(per) and max(x["frac"] for x in per.values()) >= MOVED_FRAC
        parts[name] = {"views": per, "moved": moved, "changed": changed, "still": still, "kit": p.kit_id,
                       "shape": p.shape}
    seats = {}
    for sid, s in st.seats.items():
        if s.kind == "tray":
            continue
        c, rad = _seat_disc(s)
        per = {}
        for v, dif in diffs.items():
            if v in cams:
                r = _disc_change(dif, cams[v], c, rad)
                if r is not None:
                    per[v] = r
        fr = sorted((x["frac"] for x in per.values()), reverse=True)
        # filled: a clear change in at least one view and some change in a second one (one view can be the arm's
        # shadow edge); empty: every view that sees it is unchanged
        filled = bool(fr) and fr[0] >= SEAT_FRAC and (len(fr) < 2 or fr[1] >= 0.5 * SEAT_FRAC)
        empty = bool(fr) and fr[0] < STILL_FRAC
        seats[sid] = {"views": per, "filled": filled, "empty": empty}
    return {"parts": parts, "seats": seats, "ms": round(1000 * (time.perf_counter() - t0), 1)}


def _seat_type(sid: str) -> str:
    return sid.split("_", 1)[0] if sid.startswith(("hex_", "bore_")) else ""


def cross_check(goals: list, ordered: bool, parts: dict, seats: dict, gv: dict, FS) -> tuple[list, dict, list[str]]:
    """Planner goals + goal-view readings -> (goals, kit fixes {part: kit}, notes). Pure function (no images)."""
    notes: list[str] = []
    kits: dict[str, str] = {}
    if not gv:
        return goals, kits, notes
    gp, gs = gv["parts"], gv["seats"]
    out = [replace(g) for g in goals]
    used = {g.part for g in out} | {g.on for g in out if g.on}

    # 1. a goal on a part the goal views show unmoved -> the one moved part of that shape no goal uses
    if "swap" in RULES:
        for g in out:
            r = gp.get(g.part)
            if r is None or not r["still"]:
                continue
            shape = parts[g.part].shape
            # any clear change counts here: the swap also needs the planned part unchanged in every view
            cands = [n for n, x in gp.items() if x.get("changed", x["moved"]) and n not in used and parts[n].shape == shape]
            if len(cands) > 1 and g.seat in SEAT_KIT:                      # prefer the one the seat's size fits
                fit = [n for n in cands if parts[n].kit_id == SEAT_KIT[g.seat]]
                cands = fit if len(fit) == 1 else cands
            if len(cands) == 1:
                notes.append(f"swap {g.part}({parts[g.part].kit_id}, unmoved in goal) -> {cands[0]}({parts[cands[0]].kit_id})")
                for g2 in out:
                    if g2.on == g.part:
                        g2.on = cands[0]
                # a goal whose seat gives no size (tray, on a part): the planner chose the old part by its label,
                # usually the size the instruction asked for, so the part swapped in takes that label (hl1 tr099:
                # "Stand the M16 bolt ..." swapped onto the real M16 bolt, read as M24, went 103 -> 0)
                if g.seat not in SEAT_KIT and parts[cands[0]].kit_id != parts[g.part].kit_id:
                    kits[cands[0]] = parts[g.part].kit_id
                    notes.append(f"kit {cands[0]}: {parts[cands[0]].kit_id} -> {parts[g.part].kit_id} (the planner's pick)")
                used.discard(g.part)
                used.add(cands[0])
                g.part = cands[0]
    # 2. a goal on a hex/bore seat the goal views show empty -> the one filled seat of that kind no goal uses
    if "seat" in RULES:
        targeted = {g.seat for g in out if g.seat}
        for g in out:
            t = _seat_type(g.seat)
            if not t or not gs.get(g.seat, {}).get("empty"):
                continue
            if t == "bore" and parts[g.part].shape == "washer":
                continue                                                    # a washer over a hole: the bore stays open
            cands = [sid for sid, x in gs.items() if x["filled"] and _seat_type(sid) == t and sid not in targeted]
            if len(cands) == 1:
                notes.append(f"seat {g.part}: {g.seat} (empty in goal) -> {cands[0]}")
                targeted.discard(g.seat)
                targeted.add(cands[0])
                g.seat = cands[0]
    # 3. a nut going to a hex pocket the goal views show filled takes that pocket's size (a nut only seats in its
    #    own pocket); a bolt going to a filled bore takes the bore's size only when read bigger than the bore (it
    #    could not go in). A bolt read smaller keeps its size: tasks put an M24 bolt in the M30 hole on purpose
    #    (hl1 tr019: 7 of 7 such upsizes went from success to 0 on the A/Bs, none helped).
    if "kit" in RULES:
        for g in out:
            want = SEAT_KIT.get(g.seat)
            p = parts.get(g.part)
            if want is None or p is None or p.shape != SEAT_SHAPE[_seat_type(g.seat)] or p.kit_id == want:
                continue
            if not gs.get(g.seat, {}).get("filled") or gp.get(g.part, {}).get("still"):
                continue                                 # an unmoved part is not what fills the seat (undetected goal part)
            if p.shape == "bolt" and p.kit.diameter <= FS.KIT[want].diameter + 1e-6:
                continue
            kits[g.part] = want
            notes.append(f"kit {g.part}: {p.kit_id} -> {want} (fills {g.seat} in goal)")
    # 4. no goals from the planner: filled seats <- moved parts of that shape (closest size first)
    if not out and "fallback" in RULES:
        free = {n for n, x in gp.items() if x["moved"]}
        for sid, x in sorted(gs.items()):
            t = _seat_type(sid)
            if not x["filled"] or not t:
                continue
            shape = SEAT_SHAPE[t]
            want = FS.KIT[SEAT_KIT[sid]]
            cands = [n for n in free if parts[n].shape == shape]
            if not cands:
                if t == "bore":                     # a filled bore no bolt goes to: a washer lies over it
                    washers = sorted(n for n in free if parts[n].shape == "washer")
                    if washers:
                        free.discard(washers[0])
                        out.append(FS.GoalState(washers[0], sid))
                        notes.append(f"fallback {washers[0]} -> over {sid}")
                continue
            n = min(cands, key=lambda c, w=want: abs(parts[c].kit.across_flats - w.across_flats))
            free.discard(n)
            out.append(FS.GoalState(n, sid))
            if parts[n].kit_id != SEAT_KIT[sid] and not (shape == "bolt" and parts[n].kit.diameter <= want.diameter):
                kits[n] = SEAT_KIT[sid]
            notes.append(f"fallback {n} -> {sid}")
        for n in sorted(free):
            if parts[n].shape in ("bolt", "nut", "washer"):
                out.append(FS.GoalState(n, "tray"))
                notes.append(f"fallback {n} -> tray")
    return out, kits, notes


def apply(obs: dict[str, Any], est) -> dict | None:
    """Parse the goal views and rewrite the estimator's step-0 goals/kits in place. Returns the readings + notes."""
    est.__dict__.pop("_measure_kit", None)
    gv = parse(obs, est)
    if gv is None:
        return None
    st = est.state
    goals, kits, notes = cross_check(list(st.goals or []), bool(st.ordered), st.parts, st.seats, gv, est.FS)
    parts = dict(st.parts)
    for n, k in kits.items():
        if n in parts and k in est.FS.KIT:
            parts[n] = replace(parts[n], kit_id=k)
    est.state = replace(st, parts=parts, goals=goals)
    # the size a filled hex/bore seat gives is final: the wrist re-look's size measurement must not flip it back
    # (it also moves the goal to the "matching" seat when it resizes a part)
    locked = {g.part for g in goals if g.seat in SEAT_KIT and gv["seats"].get(g.seat, {}).get("filled")
              and g.part in parts and parts[g.part].kit_id == SEAT_KIT[g.seat]}
    est.__dict__.pop("_measure_kit", None)                 # an earlier episode's lock
    if locked and "kit" in RULES:
        orig, episode = est._measure_kit, est.fixture_info    # fixture_info is replaced at every new episode

        def measure_kit(cur, *a, **k):
            if est.fixture_info is episode and cur.name in locked:
                return None
            return orig(cur, *a, **k)
        est._measure_kit = measure_kit
    gv["notes"] = notes
    gv["locked"] = sorted(locked)
    est.log.append({"step": 0, "kind": "goal_views", "notes": notes, "ms": gv["ms"],
                    "goals": [(g.part, g.seat, g.on) for g in goals]})
    return gv
