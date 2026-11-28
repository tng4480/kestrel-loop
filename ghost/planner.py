# Vendored from rc/planner/fastener_planner.py by tools/build_teacher_submission.py. Do not edit here.
"""Instruction -> ordered goals for the fastener tasks. Pure Python + NumPy, no engine, safe to vendor into a submission.

    goals = plan(instruction, parts, seats)
    # parts: [{"kit": "bolt_m24x70", "shape": "bolt", "pos": (x, y, z), "material": "brass" | None, "pose": "lying", ...}]
    # seats: {"tray": (x, y, z), "bore_m16": (...), ...}
    # -> Plan(goals=[Goal(part=<index into parts>, dest="bore_m24" | "tray" | "on:<index>" | "over:<seat>"), ...],
    #         ordered=bool, notes=[...])

Grammar, written from the public instruction pools (contestants/RULES.md) and generalised:
- A *part mention* is a noun (bolt, nut, washer) with modifiers in the same phrase: sizes (M16, "smaller", "largest"),
  materials or colours (brass/gold, nylon/white, aluminium/silver, stainless/steel/grey), position ("nearer the tray",
  "closest to the robot"), "other". "it" / "them" refer back to the last mention and don't create a new one.
- A *destination* follows its part: the tray; "the hole that matches its size" / "its hole" (matching bore);
  "hex pocket" (matching pocket); explicit seat sizes ("the M24 hole"); "on / onto / over the <part>" (stack);
  "over / on the hole" (washer over a bore).
- Order: "then", "first", "before", "after", "followed by" make the plan ordered (in mention order, with
  "A after B" swapped).
Grounding resolves relative words against the parts actually seen: "smaller bolt" = the smallest bolt present, and
"the nut" prefers kit-size parts (M24-M36 nuts, M33 washer) over M12-M20 clutter unless a size is named.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

KINDS = ("bolt", "nut", "washer")
SIZE_OF = {"m12": 12, "m16": 16, "m20": 20, "m24": 24, "m30": 30, "m33": 33, "m36": 36}
CLUTTER_MAX = 20          # M12-M20 nuts and washers are clutter unless named
MATERIAL_WORDS = {
    "brass": "brass", "gold": "brass", "golden": "brass", "yellow": "brass",
    "nylon": "nylon", "white": "nylon", "plastic": "nylon",
    "aluminium": "aluminium", "aluminum": "aluminium", "silver": "aluminium",
    "stainless": "stainless_steel", "steel": "stainless_steel", "grey": "stainless_steel", "gray": "stainless_steel",
}
SMALL = ("smaller", "smallest", "small", "shorter", "shortest", "thinner", "thinnest", "little")
LARGE = ("larger", "largest", "large", "bigger", "biggest", "big", "longer", "longest", "thicker", "thickest")
ORDER_WORDS = (" then ", "first", " before ", " after ", "followed by", "next,", "finally")
POSE_WORDS = {"standing": "standing", "upright": "standing", "vertical": "standing", "lying": "lying",
              "horizontal": "lying", "fallen": "lying", "leaning": "leaning", "tilted": "leaning", "propped": "leaning"}
_GOAL_STANDING = re.compile(r"\b(standing|stood|upright|vertical(ly)?|on its head|head[- ]down)\b")


@dataclass
class Goal:
    part: int                 # index into the parts list
    dest: str                 # seat id ("tray", "bore_m24", ...), "on:<part index>", "over:<seat id>" or
                              # "through:<seat id>:<washer index>" (a bolt into a hole through the washer on it)
    mention: str = ""         # the phrase that produced it, for logs
    pose: str = ""            # tray goals: "standing" = the bolt stands on its head in the tray


@dataclass
class Plan:
    goals: list[Goal] = field(default_factory=list)
    ordered: bool = False
    notes: list[str] = field(default_factory=list)


@dataclass
class _Mention:
    kind: str
    size: int | None = None
    rel_size: str | None = None          # "small" | "large"
    material: str | None = None
    near: str | None = None              # "tray" | "robot" | "fixture"
    far: str | None = None
    other: bool = False
    text: str = ""
    start: int = 0
    end: int = 0
    dest: str | None = None              # "tray" | "hole" | "pocket" | "seat:<id>" | "on" | "over_hole" | ...
    dest_size: int | None = None
    on_mention: "._Mention | None" = None
    every: bool = False                  # "each nut", "all three nuts", "the bolts": one goal per matching part
    dest_rel: str | None = None          # "small" | "large": "the smallest hole"
    pose: str | None = None              # current pose named as a modifier: "the standing bolt"
    goal_pose: str = ""                  # pose asked for at the destination: "stand the bolt on its head in the tray"
    count: int | None = None             # "both bolts" = 2, "all three nuts" = 3


def _size(kit: str) -> int:
    m = re.search(r"_m(\d+)", kit or "")
    return int(m.group(1)) if m else 0


def _kind(part: dict) -> str:
    return str(part.get("shape") or (part.get("kit") or "").split("_")[0])


_NOUN = re.compile(r"\b(bolts?|nuts?|washers?)\b")
_PRON = re.compile(r"\b(it|them|this|that one)\b")


def _parse_mentions(text: str) -> list[_Mention]:
    t = " " + text.lower().replace(",", " , ").replace(".", " . ") + " "
    out: list[_Mention] = []
    for m in _NOUN.finditer(t):
        kind = m.group(1).rstrip("s")
        # modifiers: up to 5 words before the noun within the same phrase, plus a trailing "nearer the tray" clause
        pre = t[max(0, m.start() - 60):m.start()]
        words = pre.split()[-5:]
        # stop at a determiner boundary: keep words after the last "the/a/an/of"
        for i in range(len(words) - 1, -1, -1):
            if words[i] in ("the", "a", "an", "of", "one"):
                words = words[i + 1:]
                break
        post = t[m.end():m.end() + 40]
        mt = _Mention(kind=kind, text=(" ".join(words) + " " + m.group(1)).strip(), start=m.start(), end=m.end())
        quant = re.search(r"\b(each|every|all|both|all three|all the|all of the)\s+(?:\w+\s+){0,2}$", t[max(0, m.start() - 30):m.start()])
        mt.every = bool(quant) or m.group(1).endswith("s")
        cm = re.search(r"\b(both|two|three|four|five)\s+(?:\w+\s+){0,2}$", t[max(0, m.start() - 30):m.start()])
        if cm and mt.every:
            mt.count = {"both": 2, "two": 2, "three": 3, "four": 4, "five": 5}[cm.group(1)]
        # partitive: "the smaller of the two bolts", "the largest of the nuts" -> one part, picked by the adjective
        part_m = re.search(r"\b(\w+)\s+of\s+(?:the\s+)?(?:two|three|both|\d+)?\s*$", t[max(0, m.start() - 40):m.start()])
        if part_m and not quant:
            mt.every = False
            adj = part_m.group(1)
            if adj in SMALL:
                mt.rel_size = "small"
            elif adj in LARGE:
                mt.rel_size = "large"
            elif adj in MATERIAL_WORDS:
                mt.material = MATERIAL_WORDS[adj]
        for w in words:
            if w in SIZE_OF:
                mt.size = SIZE_OF[w]
            elif re.fullmatch(r"m\d+(x\d+)?", w):
                mt.size = int(re.match(r"m(\d+)", w).group(1))
            elif w in SMALL:
                mt.rel_size = "small"
            elif w in LARGE:
                mt.rel_size = "large"
            elif w in MATERIAL_WORDS:
                mt.material = MATERIAL_WORDS[w]
            elif w in ("other", "second", "remaining"):
                mt.other = True
            elif w in POSE_WORDS and kind == "bolt":
                mt.pose = POSE_WORDS[w]
        if kind == "bolt" and re.search(r"\b(on its side)\b", post[:15]):
            mt.pose = "lying"
        if "stainless steel" in pre[-25:]:
            mt.material = "stainless_steel"
        mm = re.search(r"\b(\d{2})\s*-?\s*mm\b", pre[-20:])          # "the 30 mm nut", "a 16-mm bolt"
        if mm and mt.size is None and int(mm.group(1)) in SIZE_OF.values():
            mt.size = int(mm.group(1))
        if re.search(r"\b(middle|medium|mid)(-sized|-size)?\b", pre[-25:]) and mt.rel_size is None:
            mt.rel_size = "mid"
        pm = re.match(r"\s*(?:that is |which is |)(nearer|nearest|closer|closest|farther|farthest|further|furthest)"
                      r" (?:to |from )?(?:the )?(tray|robot|fixture|arm|block)", post)
        if pm:
            mt.end = m.end() + pm.end()
            target = {"arm": "robot", "block": "fixture"}.get(pm.group(2), pm.group(2))
            if pm.group(1).startswith(("near", "clos")):
                mt.near = target
            else:
                mt.far = target
        sm = re.match(r"\s*(m\d+)", post)
        if sm and mt.size is None:
            mt.size = SIZE_OF.get(sm.group(1))
        out.append(mt)
    # drop mentions that are destinations of a stacking relation ("onto the bolt"): handled in _attach_destinations
    return out


def _attach_destinations(text: str, mentions: list[_Mention]) -> list[_Mention]:
    t = " " + text.lower().replace(",", " , ").replace(".", " . ") + " "
    keep: list[_Mention] = []
    for i, m in enumerate(mentions):
        # a mention right after "on/onto/over/through" is the base of a relation, not a part to move
        before = t[max(0, m.start - 30):m.start]
        rel = re.search(r"\b(on top of|onto|on|over|around|through|into)\s+(?:the\s+|a\s+)?(?:\w+\s+){0,3}$", before)
        if rel and keep and rel.group(1) in ("on top of", "onto", "on", "over", "around"):
            base = keep[-1]
            if base.dest is None:
                base.dest = "on"
                base.on_mention = m
            continue
        if rel and keep and rel.group(1) == "through" and m.kind == "washer":
            base = keep[-1]
            if base.dest in (None, "hole"):
                base.dest = "through"
            base.on_mention = m
            # "the bolt through the washer into the M30 hole": the hole comes after the washer
            nxt = mentions[i + 1].start if i + 1 < len(mentions) else len(t)
            seg = t[m.end:nxt]
            ms = re.search(r"\b(m\d+)\s+(hole|bore)", seg)
            if ms and base.dest_size is None:
                base.dest_size = SIZE_OF.get(ms.group(1))
            sup = re.search(r"\b(\w+)\s+(?:hole|bore)", seg)
            if sup and base.dest_rel is None and sup.group(1) in SMALL + LARGE:
                base.dest_rel = "small" if sup.group(1) in SMALL else "large"
            continue
        nxt = mentions[i + 1].start if i + 1 < len(mentions) else len(t)
        seg = t[m.end:nxt]
        if m.dest is None:
            ms = re.search(r"\b(m\d+)\s+(hole|bore|pocket|hex)", seg)
            if re.search(r"\b(tray|bin|box|container|basket|dish)\b", seg):
                m.dest = "tray"
            elif re.search(r"\b(hex|pocket)", seg):
                m.dest = "pocket"
            elif re.search(r"\b(hole|bore)", seg):
                m.dest = "over_hole" if m.kind == "washer" and re.search(r"\b(over|on|cover|above)\b", seg) else "hole"
            elif re.search(r"\bnext to\b|\bbeside\b", seg):
                m.dest = "next_to"
            if ms:
                m.dest_size = SIZE_OF.get(ms.group(1))
            lead = t[max(0, m.start - 30):m.start]
            if m.kind == "bolt" and m.dest == "tray" and (_GOAL_STANDING.search(seg) or re.search(r"\bstand\s+(?:\w+\s+){0,3}$", lead)):
                m.goal_pose = "standing"
            sup = re.search(r"\b(\w+)\s+(?:hole|bore|hex pocket|pocket)", seg)
            if sup and sup.group(1) in SMALL:
                m.dest_rel = "small"
            elif sup and sup.group(1) in LARGE:
                m.dest_rel = "large"
        keep.append(m)
    # "Insert the X and the Y into their holes": share a trailing destination backwards
    for i in range(len(keep) - 2, -1, -1):
        if keep[i].dest is None and keep[i + 1].dest in ("hole", "pocket", "tray"):
            keep[i].dest = "hole" if keep[i].kind == "bolt" else ("pocket" if keep[i].kind == "nut" else keep[i + 1].dest)
    return keep


def _candidates(parts: list[dict], m: _Mention, used: set[int]) -> list[int]:
    idx = [i for i, p in enumerate(parts) if _kind(p) == m.kind and i not in used]
    if m.size is not None:
        exact = [i for i in idx if _size(parts[i].get("kit", "")) == m.size]
        idx = exact or idx
    elif m.kind in ("nut", "washer") and m.rel_size is None:
        main = [i for i in idx if _size(parts[i].get("kit", "")) > CLUTTER_MAX]
        idx = main or idx
    if m.material:
        mat = [i for i in idx if (parts[i].get("material") or "") == m.material]
        idx = mat or idx
    if m.pose:
        pz = [i for i in idx if _pose(parts[i]) == m.pose]
        idx = pz or idx
    return idx


def _pose(part: dict) -> str:
    p = str(part.get("pose") or "")
    return {"tilted": "leaning"}.get(p, p)


def _pick(parts: list[dict], idx: list[int], m: _Mention, seats: dict) -> int | None:
    if not idx:
        return None
    if m.rel_size:
        sizes = [_size(parts[i].get("kit", "")) for i in idx]
        if m.rel_size == "mid":
            u = sorted(set(sizes))
            target = u[len(u) // 2]
        else:
            target = min(sizes) if m.rel_size == "small" else max(sizes)
        idx = [i for i, s in zip(idx, sizes) if s == target]
    ref = None
    if m.near or m.far:
        key = m.near or m.far
        if key == "robot":
            ref = (0.0, 0.0)
        elif key == "tray" and "tray" in seats:
            ref = tuple(seats["tray"][:2])
        elif key == "fixture":
            pts = [v for k, v in seats.items() if k != "tray"]
            ref = tuple(np.mean([p[:2] for p in pts], axis=0)) if pts else None
    if ref is not None:
        d = [math.dist(parts[i]["pos"][:2], ref) for i in idx]
        return idx[int(np.argmin(d) if m.near else np.argmax(d))]
    return max(idx, key=lambda i: float(parts[i].get("confidence", 1.0)))


def _seat_for(m: _Mention, part: dict, seats: dict) -> str | None:
    size = m.dest_size or _size(part.get("kit", ""))
    if m.dest == "tray":
        return "tray"
    if m.dest == "hole":
        sid = f"bore_m{size}"
        return sid if sid in seats else None
    if m.dest == "pocket":
        sid = f"hex_m{size}"
        return sid if sid in seats else None
    if m.dest == "over_hole":
        # a washer over "the hole": the bore it fits best (washer M33 inner 34 mm covers bore_m30 / bore_m24 / bore_m16)
        sid = f"bore_m{m.dest_size}" if m.dest_size else None
        return f"over:{sid}" if sid in seats else None
    return None


def plan(instruction: str, parts: list[dict], seats: dict) -> Plan:
    text = instruction or ""
    low = " " + text.lower() + " "
    mentions = _attach_destinations(text, _parse_mentions(text))
    out = Plan(ordered=any(w in low for w in ORDER_WORDS))
    used: set[int] = set()
    chosen: list[tuple[_Mention, int]] = []
    for m in mentions:
        if m.every:
            idx = _candidates(parts, m, used)
            if not idx:
                out.notes.append(f"no {m.kind}s for '{m.text}'")
            if m.count and len(idx) > m.count:           # "all three nuts": the three most confident
                idx = sorted(idx, key=lambda j: -float(parts[j].get("confidence", 1.0)))[:m.count]
            for i in sorted(idx, key=lambda j: _size(parts[j].get("kit", ""))):
                used.add(i)
                chosen.append((m, i))
            continue
        i = _pick(parts, _candidates(parts, m, used), m, seats)
        if i is None:
            out.notes.append(f"no {m.kind} for '{m.text}'")
            continue
        used.add(i)
        chosen.append((m, i))
    for m, i in chosen:
        dest = None
        if m.dest == "through" and m.on_mention is not None and m.kind == "bolt":
            # "the bolt through the washer into the M30 hole": washer over the hole first (unless it is already
            # there), then the bolt through it
            w = _pick(parts, _candidates(parts, m.on_mention, {i} | used), m.on_mention, seats)
            if w is None:
                w = _pick(parts, _candidates(parts, m.on_mention, {i}), m.on_mention, seats)
            seat = _bore_for(m, parts[i], seats)
            if w is not None and seat:
                if not _in_seat(parts[w], seats.get(seat)) and not any(g.part == w for g in out.goals):
                    out.goals.append(Goal(w, f"over:{seat}", m.on_mention.text))
                    used.add(w)
                dest = f"through:{seat}:{w}"
        elif m.dest in ("on", "through") and m.on_mention is not None:
            cands = _candidates(parts, m.on_mention, {i})
            if m.kind == "washer" and m.on_mention.kind == "bolt" and m.on_mention.pose is None:
                # a washer goes over the shank of a bolt standing on its head: prefer a standing bolt
                st = [j for j in cands if _pose(parts[j]) == "standing"]
                cands = st or cands
            base = _pick(parts, cands, m.on_mention, seats)
            dest = f"on:{base}" if base is not None else None
        elif m.dest in ("over_hole", "hole", "pocket") and m.dest_rel and not m.dest_size:
            pre = "bore_" if m.dest in ("over_hole", "hole") else "hex_"
            ss = sorted((k for k in seats if k.startswith(pre)), key=lambda k: int(k.split("_m")[1]))
            if ss:
                sid = ss[0] if m.dest_rel == "small" else ss[-1]
                dest = f"over:{sid}" if m.dest == "over_hole" else sid
        elif m.dest == "over_hole" and not m.dest_size:
            # "over the hole" without a size: the hole the instruction's bolt (if any) goes to, else the largest
            bores = sorted((k for k in seats if k.startswith("bore_")), key=lambda k: -int(k.split("_m")[1]))
            dest = f"over:{bores[0]}" if bores else None
        else:
            dest = _seat_for(m, parts[i], seats)
        if dest is None:
            out.notes.append(f"no destination for '{m.text}' ({m.dest})")
            continue
        out.goals.append(Goal(i, dest, m.text, pose=m.goal_pose if dest == "tray" else ""))
    over = {g.part: g.dest.split(":", 1)[1] for g in out.goals if g.dest.startswith("over:")}
    if re.search(r"through (it|the washer)", low) and over:
        washer, seat = next(iter(over.items()))
        for m, i in chosen:
            if m.kind != "bolt":
                continue
            # the bolt goes into the washer's hole and rests on the washer: dest "through:<seat>:<washer index>"
            out.goals = [g for g in out.goals if g.part != i]
            out.goals.append(Goal(i, f"through:{seat}:{washer}", m.text))
            out.notes = [n for n in out.notes if "'" + m.text + "'" not in n]
    _pair_washer_bolt(out, parts, seats)
    _one_per_seat(out, parts)
    lead = low.strip()
    if len(out.goals) == 2 and " then " not in low and not any(g.dest.startswith("through:") for g in out.goals):
        if lead.startswith("before "):
            out.goals.reverse()                  # "Before seating the nut, put the bolt in" -> bolt first
        elif re.search(r" after (?!that|this|which|it\b|wards)", low) and not lead.startswith("after "):
            out.goals.reverse()                  # "Seat the nut after inserting the bolt" -> bolt first
    return out


def _bore_for(m: _Mention, part: dict, seats: dict) -> str | None:
    """The hole a bolt goes into: a named size, "the largest/smallest hole", else the bolt's own size."""
    if m.dest_size:
        sid = f"bore_m{m.dest_size}"
        return sid if sid in seats else None
    if m.dest_rel:
        ss = sorted((k for k in seats if k.startswith("bore_")), key=lambda k: int(k.split("_m")[1]))
        return (ss[0] if m.dest_rel == "small" else ss[-1]) if ss else None
    sid = f"bore_m{_size(part.get('kit', ''))}"
    return sid if sid in seats else None


def _in_seat(part: dict, seat) -> bool:
    """A part already sitting at a fixture seat (a washer laid over a hole before the episode starts)."""
    if seat is None or len(seat) < 3:
        return False
    p = part.get("pos") or (0.0, 0.0, 0.0)
    return math.dist(p[:2], seat[:2]) < 0.02 and float(p[2]) > float(seat[2]) - 0.02


def _pair_washer_bolt(out: Plan, parts: list[dict], seats: dict) -> None:
    """A washer and a bolt going to the same hole: the washer goes first and the bolt goes through it (a washer
    can't go over a seated bolt). A bolt aimed at a hole that already has a washer on it goes through that washer."""
    moved = {g.part for g in out.goals}
    for k, gb in enumerate(list(out.goals)):
        if _kind(parts[gb.part]) != "bolt" or not gb.dest.startswith("bore_"):
            continue
        seat = gb.dest
        gw = next((g for g in out.goals if _kind(parts[g.part]) == "washer" and g.dest in (seat, f"over:{seat}")), None)
        if gw is not None:
            out.goals[out.goals.index(gb)] = Goal(gb.part, f"through:{seat}:{gw.part}", gb.mention)
            iw, ib = out.goals.index(gw), next(j for j, g in enumerate(out.goals) if g.part == gb.part)
            if iw > ib:
                out.goals.insert(ib, out.goals.pop(iw))
            out.notes.append(f"bolt {gb.part} through washer {gw.part} in {seat}")
            continue
        sitting = [j for j, p in enumerate(parts) if _kind(p) == "washer" and j not in moved and _in_seat(p, seats.get(seat))]
        if sitting:
            out.goals[out.goals.index(gb)] = Goal(gb.part, f"through:{seat}:{sitting[0]}", gb.mention)
            out.notes.append(f"bolt {gb.part} through the washer {sitting[0]} already on {seat}")


def _one_per_seat(out: Plan, parts: list[dict]) -> None:
    """Two parts of the same kind can't share a hole or pocket (a clutter nut misread as M30 next to the real one):
    the more confident part keeps the seat. The tray and stacking goals are exempt."""
    best: dict[tuple[str, str], Goal] = {}
    for g in out.goals:
        if g.dest == "tray" or ":" in g.dest:
            continue
        key = (g.dest, _kind(parts[g.part]))
        o = best.get(key)
        if o is None or float(parts[g.part].get("confidence", 1.0)) > float(parts[o.part].get("confidence", 1.0)):
            best[key] = g
    drop = [g for g in out.goals if g.dest != "tray" and ":" not in g.dest and best[(g.dest, _kind(parts[g.part]))] is not g]
    for g in drop:
        out.goals.remove(g)
        out.notes.append(f"dropped part {g.part}: {g.dest} already taken by a more confident {_kind(parts[g.part])}")
