"""Instruction -> the teacher's goal list, on the parts the state currently holds (judge time).

Runs the vendored planner (`fastener_planner.plan`) on the state's parts and seats and converts its goals to
`fastener_state.GoalState` in the engine's goal convention, which the teacher's skills read:

    planner dest            GoalState
    "<seat id>"             (part, seat)
    "over:<bore>"           (washer, bore)                  washer lying over the hole's mouth
    "on:<bolt>" (washer)    (washer, "", on=bolt)           washer around a standing bolt's shank
    "on:<washer>" (bolt)    (bolt, <washer's bore>, on=washer)
    "through:<bore>:<w>"    (bolt, bore, on=washer w)      bolt into the hole through the washer lying over it
    bolt -> bore that a washer goal lies over               (bolt, bore, on=washer)   ("... then the bolt through it")
"""
from __future__ import annotations

from .planner import plan
from .fastener_state import GoalState

_MATERIAL = {"aluminum": "aluminium", "stainless steel": "stainless_steel", "steel": "stainless_steel"}


def planner_inputs(state) -> tuple[list[str], list[dict], dict]:
    names, parts = [], []
    for name, p in state.parts.items():
        names.append(name)
        mat = (p.material or "").lower()
        parts.append({"kit": p.kit_id, "shape": p.shape, "pos": tuple(float(x) for x in p.pos),
                      "material": _MATERIAL.get(mat, mat) or None, "pose": p.cls(),
                      "confidence": float(p.confidence)})
    seats = {sid: (float(s.xy[0]), float(s.xy[1]), float(s.top_z)) for sid, s in state.seats.items()}
    return names, parts, seats


def plan_goals(instruction: str, state) -> tuple[list[GoalState], bool, list[str]]:
    names, parts, seats = planner_inputs(state)
    p = plan(instruction or "", parts, seats)
    goals: list[GoalState] = []
    shape = {n: state.parts[n].shape for n in names}
    for g in p.goals:
        name = names[g.part]
        if g.dest.startswith("through:"):
            _, seat, w = g.dest.split(":", 2)
            goals.append(GoalState(name, seat, on=names[int(w)]))
        elif g.dest.startswith("over:"):
            goals.append(GoalState(name, g.dest.split(":", 1)[1]))
        elif g.dest.startswith("on:"):
            base = names[int(g.dest.split(":", 1)[1])]
            if shape[name] == "washer":
                goals.append(GoalState(name, "", on=base))
            else:
                goals.append(GoalState(name, "", on=base))      # seat filled below from the washer's goal
        else:       # keep the asked pose: "stand the bolt on its head in the tray" -> pose "standing"
            goals.append(GoalState(name, g.dest, pose=getattr(g, "pose", "") or ""))
    over = {gs.seat: gs.part for gs in goals if shape[gs.part] == "washer" and gs.seat.startswith("bore_")}
    for gs in goals:
        if shape[gs.part] != "bolt":
            continue
        if gs.on and not gs.seat:
            gs.seat = next((g2.seat for g2 in goals if g2.part == gs.on and g2.seat), "")
        elif gs.seat in over and not gs.on:
            gs.on = over[gs.seat]
    return goals, bool(p.ordered), list(p.notes)
