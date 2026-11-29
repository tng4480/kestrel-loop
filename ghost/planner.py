# Vendored from rc/planner/fastener_planner.py by tools/build_teacher_submission.py --sync. Do not edit here.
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
import os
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
SMALL = ("smaller", "smallest", "small", "shorter", "shortest", "thinner", "thinnest", "little", "littlest", "tiniest",
         "tiny", "narrowest", "narrower")
LARGE = ("larger", "largest", "large", "bigger", "biggest", "big", "longer", "longest", "thicker", "thickest", "widest",
         "wider", "wide")
MID = ("middle", "medium", "mid")
ORDER_WORDS = (" then ", "first", " before ", " after ", "followed by", "next,", "finally", "step one", "step 1", "1)",
               "afterward", "once ", "when you are done", "lastly", "to start", "subsequently", "begin by",
               "begin with", "start by", "start with", "to begin")   # not bare "second" / "in order" ("in order to")
POSE_WORDS = {"standing": "standing", "upright": "standing", "vertical": "standing", "lying": "lying",
              "horizontal": "lying", "fallen": "lying", "leaning": "leaning", "tilted": "leaning", "propped": "leaning"}
_GOAL_STANDING = re.compile(r"\b(standing|stood|upright|vertical(ly)?|on its head|head[- ]down)\b")

# ---------------------------------------------------------------- normalisation (stress-set fixes, PR #32)
_NUM_WORDS = {"twelve": "12", "sixteen": "16", "twenty-four": "24", "twenty four": "24", "twenty": "20",
              "thirty-three": "33", "thirty three": "33", "thirty-six": "36", "thirty six": "36", "thirty": "30"}
# Words a typo of which should still parse (one transposition / substitution / insertion / deletion away)
_VOCAB = ("bolt", "bolts", "washer", "washers", "tray", "hole", "holes", "pocket", "pockets", "nearest", "nearer",
          "closest", "closer", "farther", "further", "furthest", "farthest", "smaller", "smallest", "larger", "largest",
          "bigger", "biggest", "through", "upright", "standing", "vertically", "middle", "medium", "tiniest", "widest",
          "narrowest", "matching", "hexagonal", "shorter", "longer", "shortest", "longest", "onto", "over")
_REAL_WORDS = {"hold", "home", "whole", "role", "pole", "gray", "grey", "boat", "boot", "bold", "hose", "hope", "holy",
               "washed", "rocket", "locket", "stray", "pray", "both", "lower", "onto", "into", "oven", "ever", "over",
               "cover", "lover", "tree", "trap", "holds", "poles", "roles", "toward", "towards", "other", "closet",
               "fathers", "father", "nearly", "hold", "dolt", "thorough", "trough", "wider", "matching", "marching",
               # common English words one edit from a key word: never "corrected" ("even though the washer ..."
               # must not become "through the washer")
               "though", "thought", "tough", "although", "throughout", "dearest", "dearer", "closed", "closes",
               "close", "lager", "stranding", "muddle", "riddle", "fiddle", "meddle", "watching", "patching",
               "batching", "catching", "socket", "washes", "masher", "basher", "longed", "shorted", "digger",
               "wisest", "holed", "boll", "trey", "unto", "hole", "tray", "bolt", "nuts", "bolted", "holds",
               "sorter", "lighter", "tighter", "packet", "rocked"}


def _edit1(a: str, b: str) -> bool:
    """Damerau-Levenshtein distance exactly 1 (adjacent transposition counts as one)."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        if len(diff) == 1:
            return True
        return len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]]
    if len(a) > len(b):
        a, b = b, a
    for i in range(len(b)):
        if b[:i] + b[i + 1:] == a:
            return True
    return False


def _fix_typo(m: re.Match) -> str:
    w = m.group(0)
    if len(w) < 4 or w in _VOCAB or w in _REAL_WORDS:
        return w
    hits = [v for v in _VOCAB if len(v) >= 4 and _edit1(w, v)]
    return hits[0] if len(hits) == 1 else w


_SEATN = r"(?:hole|bore|pocket|hex pocket)"
_BORE_W = {"20": "m16", "28": "m24", "35": "m30"}            # bore diameters (rc_engine SEATS)
_HEX_W = {"41": "m24", "51": "m30", "60": "m36"}             # hex pocket across flats
_WASHER_OD = {"24": "m12", "30": "m16", "37": "m20", "60": "m33"}   # washer outer diameters (no M24/M30/M37/M60 washer)
# audit #22 (RC_BOLT_LENGTH=1; default off = the old plan): a bolt named by its length ("the 50 mm bolt", "the bolt
# that is 70 mm long") is its kit. Without it "50 mm" became m50, matched no bolt and fell back to the most confident
# one (the M24 decoy). With the flag on, a named size that no visible part has gives no part ("no X for" note).
_BOLT_LEN = {"50": "m16x50", "70": "m24x70", "100": "m30x100"}      # kit lengths; never a diameter (M12-M36)
_MM = r"\s*-?\s*(?:mm|millimet(?:re|er)s?)"
_LEN_ADJ = r"(?:(?!(?:bolt|nut|washer|the|a|an|and|or|then|to|into|in|on|it|its|from|of|with|at|by)\b)[\w-]+\s+){0,2}?"


def _bolt_length_on() -> bool:
    return os.environ.get("RC_BOLT_LENGTH", "1") == "1"


def _bolt_lengths(t: str) -> str:
    """'the 50 mm (long) bolt', 'the fifty-millimetre bolt', 'the bolt that is 100 mm long' -> the kit size token
    (m16x50 / m24x70 / m30x100) before the noun. Runs before the generic 'NN mm' -> 'mNN' rewrite, so diameters
    ('the 30 mm nut', 'the 16 mm bolt') are untouched; a 3-digit size that is no kit ('120 mm') becomes m120."""
    for w, d in (("one hundred", "100"), ("a hundred", "100"), ("hundred", "100"), ("fifty", "50"), ("seventy", "70")):
        t = re.sub(rf"\b{w}(?=[\s-]*(?:mm|millimet))", d, t)
    t = re.sub(rf"\b(50|70|100){_MM}(?:[\s-]+long)?(\s+{_LEN_ADJ}bolts?\b)", lambda m: _BOLT_LEN[m.group(1)] + m.group(2), t)
    t = re.sub(rf"\b(bolts?)\s*,?\s+(?:that is |which is |that's |)(?:about |roughly |)(50|70|100){_MM}"
               rf"(?:[\s-]+long\b|\s+in length\b)", lambda m: _BOLT_LEN[m.group(2)] + " " + m.group(1), t)
    t = re.sub(rf"\b(bolts?)\s+(?:with a length of|of length|of)\s+(50|70|100){_MM}(?:\s+in length)?\b",
               lambda m: _BOLT_LEN[m.group(2)] + " " + m.group(1), t)
    return re.sub(rf"\b(\d{{3}}){_MM}\b", r"m\1", t)


def _normalize(text: str) -> str:
    """Rewrite wording variants into the forms the grammar below parses. Lower case, same meaning:
    typos in key words ('the blot' -> 'the bolt'), sizes in millimetres or words ('the 16-millimetre nut',
    'thirty-three mm' -> 'm16', 'm33'), 'M 16' / 'M-16' / 'M30 x 100', 'opening' = hole, 'hex recess / slot /
    cavity / socket' = hex pocket, 'the hole for the M16 bolt' / "the M16 bolt's hole" -> 'the m16 hole',
    'the nut marked M30' -> 'the m30 nut', 'second-largest' / 'medium-sized' -> 'middle', 'cover the hole with the
    washer' -> 'put the washer over the hole', 'over the shank of the bolt' -> 'over the bolt'."""
    t = (text or "").lower().replace("\u00d7", "x").replace("\u2019", "'")
    t = re.sub(r"[a-z]+", _fix_typo, t)
    for w, d in _NUM_WORDS.items():
        t = re.sub(rf"\b{w}(?=[\s-]*(?:mm|millimet))", d, t)
    # a seat named by its real width (engine seat table, the same in every pack since 8eda78f): bores 20 / 28 /
    # 35 mm, hex pockets 41 / 51 / 60 mm across flats ("the 20 mm hole" = bore_m16, as in the public task notes);
    # a washer by its outer diameter. The two number sets never overlap with the M sizes they map to.
    t = re.sub(r"\b(20|28|35)\s*-?\s*(?:mm|millimet(?:re|er)s?)((?:\s+(?:wide|diameter|round|vertical))*\s+"
               r"(?:hole|bore|opening)s?\b)", lambda m: _BORE_W[m.group(1)] + m.group(2), t)
    t = re.sub(r"\b(41|51|60)\s*-?\s*(?:mm|millimet(?:re|er)s?)((?:\s+(?:wide|across|flats|hex|hexagonal|hex-shaped))*"
               r"\s+(?:pocket|recess|cavity|slot|socket)s?\b)", lambda m: _HEX_W[m.group(1)] + m.group(2), t)
    t = re.sub(r"\b(24|30|37|60)\s*-?\s*(?:mm|millimet(?:re|er)s?)((?:\s+(?:wide|diameter|round|flat|outer))*\s+washers?\b)",
               lambda m: _WASHER_OD[m.group(1)] + m.group(2), t)
    if _bolt_length_on():
        t = _bolt_lengths(t)
    t = re.sub(r"\b(\d{2})\s*-?\s*(?:mm|millimet(?:re|er)s?)\b", r"m\1", t)
    t = re.sub(r"\bm[\s-](\d{2})\b", r"m\1", t)
    t = re.sub(r"\b(m\d{2})\s*x\s*(\d{2,3})\b", r"\1x\2", t)
    t = re.sub(r"\b(m\d{2}(?:x\d+)?)-(?:size|sized)\b", r"\1", t)
    t = re.sub(r"\bopenings\b", "holes", t)
    t = re.sub(r"\bopening\b", "hole", t)
    t = re.sub(r"\b(?:hex|hexagonal|hex-shaped|six-sided|hexagon)\s+(?:recess|cavity|slot|socket|seat|pocket)(e?s?)\b",
               r"hex pocket\1", t)
    t = re.sub(r"\bnut (pocket|recess|cavity|slot)\b", "hex pocket", t)
    t = re.sub(r"\bsecond[- ](?:largest|biggest|smallest)\b", "middle", t)
    t = re.sub(r"\b(bolt|nut|washer)\s+of\s+(?:the\s+)?(?:middle|medium|intermediate)\s+(?:length|size)\b", r"middle \1", t)
    t = re.sub(r"\b(bolt|nut|washer)\s+of\s+(?:the\s+)?(smallest|largest|greatest|shortest|longest)\s+(?:length|size)\b",
               lambda m: {"greatest": "largest"}.get(m.group(2), m.group(2)) + " " + m.group(1), t)
    t = re.sub(r"\b(?:medium|middle|mid)(?:[- ]sized?)\b", "middle", t)
    # seat named by its part: "the (round) hole for the m16 bolt" -> "the m16 hole"; "the m16 bolt's hole"
    t = re.sub(r"\b((?:(?:vertical|round)\s+)?(?:hole|bore|hex pocket|pocket))\s+(?:meant\s+|made\s+)?for\s+(?:the|an?)\s+"
               r"(m\d{2})(?:x\d+)?\s+(?:bolt|nut)\b", r"\2 \1", t)
    t = re.sub(r"\b(m\d{2})(?:x\d+)?\s+(?:bolt|nut)'s\s+((?:(?:vertical|round)\s+)?(?:hole|bore|hex pocket|pocket))",
               r"\1 \2", t)
    t = re.sub(r"\b(bolt|nut|washer)\s+(?:marked|labelled|labeled|sized)\s+(m\d{2}(?:x\d+)?)\b", r"\2 \1", t)
    t = re.sub(r"\bcover\s+(the\s+[^,.;]*?(?:hole|bore))\s+with\s+(the\s+[^,.;]*?washer)\b", r"put \2 over \1", t)
    t = re.sub(r"\b(over|onto|on|around)\s+(?:the\s+)?(?:shank|top|stem)\s+of\s+", r"\1 ", t)
    return t


# Decoy / avoid tails: a part named here must get no goal (a decoy in a goal seat zeroes the repetition)
_AVOID = [
    re.compile(r"\b(?:do not|don't|dont|never)\s+(?:move|use|touch|pick up|grab|disturb|place|put|insert|lift)\b[^.;]*"),
    re.compile(r"\b(?:leave|leaving|keep|keeping)\s+(the\s[^.;]*?)\s+(?:where it is|alone|untouched|in place|as it is|"
               r"on the table|out of [^.;,]*|where it was)"),
    re.compile(r"\b(?:ignore|ignoring|avoid|avoiding|except|excluding|apart from)\s+[^.;]*"),
    re.compile(r"(?:,|\bbut|\band)\s+not\s+the\b[^.;,]*"),
    re.compile(r"\bmake sure\s+(the\s[^.;]*?)\s+(?:does not|doesn't|do not|don't|never|stays|remains)\b"),
    re.compile(r"(?:^|[.;:!]\s*)(the\s[^.;:]*?)\s+(?:is a decoy|is a distractor|is not needed|is not used|isn't needed|"
               r"stays where it is|stays put|remains where it is|should stay|must stay|stays on the table)"),
]


# Regression guards for the decoy tails above (sub2 -> sub3 hunt). Without them a tail ran to the end of the sentence
# ("Ignore the clutter and put the M16 bolt into its hole" marked the bolt as a decoy), the plan came out empty and
# the arm idled: an exact 0 on every repetition.
AVOID_CLAUSE_BOUND = True     # a tail covers only its own clause and at most the first part noun in it
EMPTY_PLAN_FALLBACK = True    # tails that leave no goal at all are ignored (an empty plan scores 0 for certain)
_CLAUSE_END = re.compile(r"\s,|,|:|\b(?:and|while|then|so|but|before|after|when|whilst|instead)\b")
_AVOID_LEAVE_BOUNDED = re.compile(r"\b(?:leave|leaving|keep|keeping)\s+(the\s[^.;,]*?)\s+(?:where it is|alone|untouched|"
                                  r"in place|as it is|on the table|out of [^.;,]*|where it was)")
_AVOID_SURE_BOUNDED = re.compile(r"\bmake sure\s+(the\s[^.;,]*?)\s+(?:does not|doesn't|do not|don't|never|stays|remains)\b")


def _bound_span(t: str, a: int, b: int, grouped: bool) -> tuple[int, int]:
    """Cut an ungrouped tail ("ignore ...", "do not move ...") at the end of its clause and after its first part
    noun: the tail names one part, the rest of the sentence is the task."""
    if grouped:
        return a, b
    # skip the trigger words themselves ("apart from", "do not touch"), then cut at a clause boundary
    head = re.match(r"\s*,?\s*\S+(?:\s+(?:not|from|touch|move|use|pick up|grab|disturb|place|put|insert|lift))?", t[a:b])
    start = a + (head.end() if head else 0)
    c = _CLAUSE_END.search(t, start, b)
    if c:
        b = c.start()
    n = _NOUN.search(t, start, b)
    if n:
        b = n.end()
    return a, b


# A subordinate clause describes, it doesn't instruct: "Even though the nut is on its edge, seat the M30 nut ..."
# ("while you put the bolt in its hole" / "while avoiding the nut" is the instruction itself, not an aside)
_ASIDE = re.compile(r"\b(?:even though|though|although|while|whereas|because|since|even if|unless|now that)\b"
                    r"(?!\s+(?:you|we|i)\b)(?!\s+\w+ing\b)[^,.;:]*")


# "the hole that matches the larger bolt", "the pocket that fits the M30 nut", "the hole meant for the bolt"
_SEATREF = re.compile(r"\b(?:hole|bore|pocket)s?\s+(?:that\s+(?:matches|fits|suits|takes)|which\s+(?:matches|fits|takes)|"
                      r"(?:meant\s+|made\s+|sized\s+)?for|matching|of)\s+(?:the\s+|a\s+)?(?:[\w-]+\s+){0,2}$")


def _avoid_spans(t: str) -> list[tuple[int, int]]:
    spans = []
    for k, rx in enumerate(_AVOID):
        if AVOID_CLAUSE_BOUND and k == 1:
            rx = _AVOID_LEAVE_BOUNDED
        elif AVOID_CLAUSE_BOUND and k == 4:
            rx = _AVOID_SURE_BOUNDED
        for m in rx.finditer(t):
            a, b = m.span(1) if m.groups() else m.span()
            if AVOID_CLAUSE_BOUND:
                a, b = _bound_span(t, a, b, bool(m.groups()))
            spans.append((a, b))
    return spans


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
    order_cue: str = ""     # ordered plans: "strong" or "weak" (order_cue()); metadata only, `ordered` is unchanged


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
    avoid: bool = False                  # named in a decoy tail ("leave the M24 bolt where it is"): no goal
    aside: bool = False                  # in a subordinate clause ("even though the nut is on its edge"): no goal
    seatref: bool = False                # names a seat by its part: "the hole that matches the larger bolt"
    anaphor: bool = False                # "that bolt" / "the same bolt": the part named just before
    dest_ref: "._Mention | None" = None  # the seat-ref mention giving this mention's seat size


def _size(kit: str) -> int:
    m = re.search(r"_m(\d+)", kit or "")
    return int(m.group(1)) if m else 0


def _kind(part: dict) -> str:
    return str(part.get("shape") or (part.get("kit") or "").split("_")[0])


_NOUN = re.compile(r"\b(bolts?|nuts?|washers?)\b")
_PRON = re.compile(r"\b(it|them|this|that one)\b")


def _parse_mentions(text: str, use_avoid: bool = True) -> list[_Mention]:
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
        if re.search(r"\b(middle|medium|mid)(-sized|-size)?\b", " ".join(words)) and mt.rel_size is None:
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
    spans = _avoid_spans(t) if use_avoid else []
    for mt in out:
        mt.avoid = any(a <= mt.start < b for a, b in spans)
        if any(a <= mt.start < b for a, b in (m.span() for m in _ASIDE.finditer(t))):
            mt.avoid = mt.aside = True           # no goal, no shared destination, and no part reserved
        before = t[max(0, mt.start - 60):mt.start]
        if _SEATREF.search(before) or re.match(r"'s\s+(?:[\w-]+\s+)?(?:hole|bore|hex pocket|pocket)\b", t[mt.end:mt.end + 30]):
            mt.seatref = True
        mt.anaphor = bool(re.search(r"\b(?:that|this|the same|the said)\s+$", before))
    # drop mentions that are destinations of a stacking relation ("onto the bolt"): handled in _attach_destinations
    return out


# audit #20 (RC_PLAN_LOCATIVE=1, default off = the old search): the destination was the first seat word anywhere in
# the segment after the part, by priority tray > pocket > hole, so "the nut next to the tray into its pocket" went to
# the tray and "the nut in its hole" to a bore (the teacher raises NotImplementedError on a nut to a bore). With the
# flag: locative phrases ("near / next to / beside / closest to / by the X") are cut from the destination search
# (only when a seat word is left), the seat word right after the goal preposition wins, and a nut's hole is its
# pocket. Part selectors ("the bolt nearer the tray") are parsed in _parse_mentions and never reach this search.
_LOCATIVE = re.compile(r"\b(?:(?:that|which)\s+(?:is|are|sits|lies)\s+)?(?:near(?:er|est)?(?:\s+to)?|next to|beside|"
                       r"clos(?:e|er|est) to|by)\s+(?:the\s+|a\s+|an\s+)?(?:[\w'-]+\s+){0,2}?(?:tray|bin|box|"
                       r"container|basket|dish|fixture|block|robot|arm|hex pocket|pocket|hole|bore|edge)s?\b")
_SEAT_WORD = re.compile(r"\b(?:tray|bin|box|container|basket|dish)\b|\b(?:hex|pocket|hole|bore)")
_GOAL_SEAT = re.compile(r"\b(?:into|in|inside|to|onto|over|within|at)\s+(?:[\w'-]+\s+){0,4}?"
                        r"(?:(tray|bin|box|container|basket|dish)\b|(hex|pocket)|(hole|bore))")


def _dest_window(seg: str) -> str:
    """The segment with locative phrases cut, if a seat word is left; else the segment as it is."""
    cut = _LOCATIVE.sub(" ", seg)
    return cut if cut != seg and _SEAT_WORD.search(cut) else seg


def _goal_seat_word(seg: str) -> str | None:
    """'tray' / 'pocket' / 'hole' for the seat word right after the first goal preposition, else None."""
    g = _GOAL_SEAT.search(seg)
    if g is None:
        return None
    return "tray" if g.group(1) else "pocket" if g.group(2) else "hole"


def _attach_destinations(text: str, mentions: list[_Mention]) -> list[_Mention]:
    t = " " + text.lower().replace(",", " , ").replace(".", " . ") + " "
    locative = os.environ.get("RC_PLAN_LOCATIVE", "1") == "1"
    keep: list[_Mention] = []
    for i, m in enumerate(mentions):
        if m.avoid:
            continue                             # a decoy tail: neither a part to move nor a relation base
        if m.seatref:
            if keep and keep[-1].dest_ref is None:
                keep[-1].dest_ref = m            # its size names the previous mention's seat; never a goal part
            continue
        # a mention right after "on/onto/over/through" is the base of a relation, not a part to move
        before = t[max(0, m.start - 30):m.start]
        rel = re.search(r"\b(on top of|onto|on|over|around|through|into)\s+(?:the\s+|a\s+)?(?:[\w'-]+\s+){0,3}$", before)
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
            ms = re.search(r"\b(m\d+)\s+" + _ADJ + r"(hole|bore)", seg)
            if ms and base.dest_size is None:
                base.dest_size = SIZE_OF.get(ms.group(1))
            sup = re.search(r"\b(\w+)\s+" + _SEAT_ADJ + r"(?:hole|bore)", seg)
            if sup and base.dest_rel is None and sup.group(1) in SMALL + LARGE + MID:
                base.dest_rel = _rel_of(sup.group(1))
            continue
        nxt = mentions[i + 1].start if i + 1 < len(mentions) else len(t)
        seg = t[m.end:nxt]
        if m.dest is None:
            dseg = _dest_window(seg) if locative else seg
            ms = re.search(r"\b(m\d+)\s+" + _ADJ + r"(hole|bore|pocket|hex)", dseg)
            word = _goal_seat_word(dseg) if locative else None
            if word is not None:
                m.dest = word
                if m.dest == "hole" and m.kind == "washer" and re.search(r"\b(over|on|cover|above)\b", seg):
                    m.dest = "over_hole"
            elif re.search(r"\b(tray|bin|box|container|basket|dish)\b", dseg):
                m.dest = "tray"
            elif re.search(r"\b(hex|pocket)", dseg):
                m.dest = "pocket"
            elif re.search(r"\b(hole|bore)", dseg):
                m.dest = "over_hole" if m.kind == "washer" and re.search(r"\b(over|on|cover|above)\b", seg) else "hole"
            elif re.search(r"\bnext to\b|\bbeside\b", dseg):
                m.dest = "next_to"
            if locative and m.kind == "nut" and m.dest == "hole":
                m.dest = "pocket"                # a nut's "hole" is its hex pocket (a nut can't go into a bore)
            if ms:
                m.dest_size = SIZE_OF.get(ms.group(1))
            lead = t[max(0, m.start - 30):m.start]
            if m.kind == "bolt" and m.dest == "tray" and (_GOAL_STANDING.search(seg) or re.search(r"\bstand\s+(?:\w+\s+){0,3}$", lead)):
                m.goal_pose = "standing"
            sup = re.search(r"\b(\w+)\s+" + _SEAT_ADJ + r"(?:hole|bore|hex pocket|pocket)", dseg)
            if sup and sup.group(1) in SMALL + LARGE + MID:
                m.dest_rel = _rel_of(sup.group(1))
        keep.append(m)
    # "Insert the X and the Y into their holes": share a trailing destination backwards
    for i in range(len(keep) - 2, -1, -1):
        if keep[i].dest is None and keep[i + 1].dest in ("hole", "pocket", "tray"):
            if keep[i + 1].dest == "tray":       # "Place the bolt and the washer in the tray"
                keep[i].dest = "tray"
            else:
                keep[i].dest = "hole" if keep[i].kind == "bolt" else ("pocket" if keep[i].kind == "nut" else keep[i + 1].dest)
    return keep


_ADJ = r"(?:(?!bolt|nut|washer)[\w-]+\s+){0,2}?"     # after a size: "the m24 round hole"
_SEAT_ADJ = r"(?:(?:round|vertical|circular|hexagonal|hex-shaped|fixture's|fixture)\s+)?"   # "the largest vertical hole"


def _rel_of(word: str) -> str:
    return "small" if word in SMALL else "large" if word in LARGE else "mid"


def _rank_pick(keys: list[str], rel: str) -> str:
    """'small' / 'mid' / 'large' among seat ids sorted by size."""
    return keys[0] if rel == "small" else keys[-1] if rel == "large" else keys[len(keys) // 2]


def _candidates(parts: list[dict], m: _Mention, used: set[int]) -> list[int]:
    idx = [i for i, p in enumerate(parts) if _kind(p) == m.kind and i not in used]
    if m.size is not None:
        exact = [i for i in idx if _size(parts[i].get("kit", "")) == m.size]
        if not exact and _bolt_length_on() and not any(_kind(p) == m.kind and _size(p.get("kit", "")) == m.size
                                                       for p in parts):
            return []                        # audit #22: a size no visible part of the kind has -> no part, no guess
        idx = exact or idx
    elif m.kind in ("nut", "washer") and m.rel_size is None and not (m.near or m.far):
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
        # rank among every visible part of the kind, not only the unused ones: in "the smallest bolt in the tray
        # and the medium bolt in its hole" the medium bolt is the middle of all three
        every = _candidates(parts, m, set())
        sizes = sorted({_size(parts[i].get("kit", "")) for i in every} | {_size(parts[i].get("kit", "")) for i in idx})
        main = [z for z in sizes if z > CLUTTER_MAX]
        if m.kind != "bolt" and m.rel_size == "mid" and len(main) >= 3:
            # M12-M20 clutter doesn't shift "the middle-sized nut" (review #40). Only for "middle": clutter never
            # shares a named part's kind (RULES), so "the smallest of the three nuts" may well be the M12 itself
            sizes = main
        if m.rel_size == "mid":
            target = sizes[len(sizes) // 2]
        else:
            target = sizes[0] if m.rel_size == "small" else sizes[-1]
        hit = [i for i in idx if _size(parts[i].get("kit", "")) == target]
        if not hit:                              # the ranked part is taken: fall back to the rank among the rest
            ss = [_size(parts[i].get("kit", "")) for i in idx]
            target = sorted(set(ss))[len(set(ss)) // 2] if m.rel_size == "mid" else (min(ss) if m.rel_size == "small" else max(ss))
            hit = [i for i in idx if _size(parts[i].get("kit", "")) == target]
        idx = hit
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


# issue #80: plain sequencing ("A, then B") is how the engine words UNORDERED tasks too (public bolt_and_nut_to_fixture:
# "Put the smaller of the two bolts in its matching hole, then the nut in its matching hex pocket." is unordered).
# order_cue() tells a strong cue (an explicit dependency: first, before, only then/after, in this order, must, once, ...)
# from weak sequencing only (then, followed by, next, afterwards, finally). Metadata: the plan stays ordered either
# way; the teacher's soft_then flag (default off) lets a weakly ordered plan move on past a stuck goal.
_STRONG_ORDER = re.compile(r"\b(first|firstly|before|only (then|after|once|when)|in (this|that|the given|the stated|the "
                           r"same|exactly this) order|must|once|after|step (one|1)|begin (by|with)|start (by|with)"
                           r"|to (start|begin)|when you are done|not until)\b|\b1\)")


def order_cue(instruction: str) -> str:
    """'strong', 'weak' (sequencing words only) or '' (no order word at all)."""
    low = " " + _normalize(instruction or "").lower() + " "
    if _STRONG_ORDER.search(low):
        return "strong"
    return "weak" if any(w in low for w in ORDER_WORDS) else ""


def plan(instruction: str, parts: list[dict], seats: dict, use_avoid: bool = True) -> Plan:
    out = _plan(instruction, parts, seats, use_avoid)
    if out.ordered:
        out.order_cue = order_cue(instruction) or "strong"
    if EMPTY_PLAN_FALLBACK and use_avoid and not out.goals:
        alt = _plan(instruction, parts, seats, False)
        if alt.goals:
            alt.notes.append("decoy tails left no goal: planned without them")
            if alt.ordered:
                alt.order_cue = order_cue(instruction) or "strong"
            return alt
    return out


def _plan(instruction: str, parts: list[dict], seats: dict, use_avoid: bool = True) -> Plan:
    text = _normalize(instruction or "")
    low = " " + text.lower() + " "
    raw = _parse_mentions(text, use_avoid)
    mentions = _attach_destinations(text, raw)
    out = Plan(ordered=any(w in low for w in ORDER_WORDS))
    used: set[int] = set()
    copies = _duplicate_detections(parts)
    if copies:
        used |= copies                           # a second detection of one physical part is never planned
        out.notes.append(f"duplicate detections ignored: {sorted(copies)}")
    chosen: list[tuple[_Mention, int]] = []
    # decoy tails first: the part they name is never a goal part ("the other bolt" names whatever is left over)
    for m in raw:
        if m.avoid and not m.other and not m.aside:
            specific = m.size is not None or m.rel_size or m.near or m.far or m.pose
            if not specific and any(x.kind == m.kind and not x.avoid for x in raw):
                continue                         # "leave the bolt on the left": a reference we can't resolve
            i = _pick(parts, _candidates(parts, m, used), m, seats)
            if i is not None:
                used.add(i)
                out.notes.append(f"avoid part {i} ('{m.text}')")
    # parts named inside a seat reference: they size the seat and are what "that bolt" refers to
    refs: list[tuple[int, str, int]] = []      # (text position, kind, part index)
    for m in raw:
        if m.seatref and not m.avoid:
            i = _pick(parts, _candidates(parts, m, used), m, seats)
            if i is not None:
                refs.append((m.start, m.kind, i))
                for x in mentions:
                    if x.dest_ref is m and x.dest_size is None:
                        x.dest_size = _size(parts[i].get("kit", ""))
    for m in mentions:
        if m.anaphor and not m.every:
            prior = [r for r in refs if r[0] < m.start and r[1] == m.kind and r[2] not in used]
            if prior:
                i = prior[-1][2]
                used.add(i)
                chosen.append((m, i))
                refs.append((m.start, m.kind, i))
                continue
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
        cands = _candidates(parts, m, used)
        if m.rel_size and m.dest in ("hole", "pocket") and not m.dest_size and not m.dest_rel:
            # "the smallest nut in the hex pocket that matches its size": only parts that have such a seat can be
            # meant (an M12 clutter nut has no pocket); the tray takes any part, so ranks there stay as they are
            pre = "bore_m" if m.dest == "hole" else "hex_m"
            fit = [j for j in cands if f"{pre}{_size(parts[j].get('kit', ''))}" in seats]
            cands = fit or cands
        i = _pick(parts, cands, m, seats)
        if i is None:
            out.notes.append(f"no {m.kind} for '{m.text}'")
            continue
        used.add(i)
        chosen.append((m, i))
        refs.append((m.start, m.kind, i))
    washer_bore = os.environ.get("RC_PLANNER_WASHER_BORE", "1") == "1"
    through_bore = _through_bolt_bore(text, low, raw, chosen, parts, seats) if washer_bore else None
    default_over: set[int] = set()              # washers whose over-hole came from the unsized default (audit #9)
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
                sid = _rank_pick(ss, m.dest_rel)
                dest = f"over:{sid}" if m.dest == "over_hole" else sid
        elif m.dest == "over_hole" and not m.dest_size:
            # "over the hole" without a size: the hole the instruction's bolt (if any) goes to, else the largest
            bores = sorted((k for k in seats if k.startswith("bore_")), key=lambda k: -int(k.split("_m")[1]))
            dest = f"over:{bores[0]}" if bores else None
            if washer_bore:
                # audit #9 (RC_PLANNER_WASHER_BORE=1): the bore of the bolt sent through it, else the largest as before
                dest = f"over:{through_bore}" if through_bore else dest
                default_over.add(i)
        else:
            dest = _seat_for(m, parts[i], seats)
        if dest is None:
            out.notes.append(f"no destination for '{m.text}' ({m.dest})")
            continue
        out.goals.append(Goal(i, dest, m.text, pose=m.goal_pose if dest == "tray" else ""))
    over = {g.part: g.dest.split(":", 1)[1] for g in out.goals if g.dest.startswith("over:")}
    if re.search(r"through (it|the washer)", low) and over:
        washer, seat = next(iter(over.items()))
        t2 = " " + text.lower().replace(",", " , ").replace(".", " . ") + " "
        starts = sorted(x.start for x in raw)
        for m, i in chosen:
            if m.kind != "bolt":
                continue
            # only the subject of the "through" clause goes through the washer, not every bolt mentioned
            nxt = next((st for st in starts if st > m.start), len(t2))
            if "through" not in t2[m.end:nxt] and m.dest != "through":
                continue
            # the bolt goes into the washer's hole and rests on the washer: dest "through:<seat>:<washer index>"
            dest = f"through:{seat}:{washer}"
            if washer_bore and washer in default_over:
                # audit #9: the washer's hole was a guess, so a bolt of another size keeps its own hole
                own = _bore_for(m, parts[i], seats)
                dest = own if own and own != seat else dest
            out.goals = [g for g in out.goals if g.part != i]
            out.goals.append(Goal(i, dest, m.text))
            out.notes = [n for n in out.notes if "'" + m.text + "'" not in n]
    _pair_washer_bolt(out, parts, seats)
    seen_parts: set[int] = set()
    for g in list(out.goals):                    # a part has at most one goal (engine rule): keep the first
        if g.part in seen_parts:
            out.goals.remove(g)
            out.notes.append(f"dropped a second goal for part {g.part}")
        seen_parts.add(g.part)
    _one_per_seat(out, parts)
    lead = low.strip()
    if len(out.goals) == 2 and " then " not in low and not any(g.dest.startswith("through:") for g in out.goals):
        if lead.startswith("before "):
            out.goals.reverse()                  # "Before seating the nut, put the bolt in" -> bolt first
        elif re.search(r" after (?!that|this|which|it\b|wards)", low) and not lead.startswith("after "):
            out.goals.reverse()                  # "Seat the nut after inserting the bolt" -> bolt first
    return out


def _through_bolt_bore(text: str, low: str, raw: list[_Mention], chosen: list, parts: list[dict],
                       seats: dict) -> str | None:
    """Audit #9: the hole of the bolt sent through the washer ("..., then insert the M24 bolt through it"), found
    the way the "through it" pass finds that bolt. None when no such bolt is named or they need different holes."""
    t2 = " " + text.lower().replace(",", " , ").replace(".", " . ") + " "
    starts = sorted(x.start for x in raw)
    through_ref = re.search(r"through (it|the washer)", low) is not None
    bores = set()
    for m, i in chosen:
        if m.kind != "bolt":
            continue
        nxt = next((st for st in starts if st > m.start), len(t2))
        if m.dest == "through" or (through_ref and "through" in t2[m.end:nxt]):
            b = _bore_for(m, parts[i], seats)
            if b:
                bores.add(b)
    return next(iter(bores)) if len(bores) == 1 else None


def _bore_for(m: _Mention, part: dict, seats: dict) -> str | None:
    """The hole a bolt goes into: a named size, "the largest/smallest hole", else the bolt's own size."""
    if m.dest_size:
        sid = f"bore_m{m.dest_size}"
        return sid if sid in seats else None
    if m.dest_rel:
        ss = sorted((k for k in seats if k.startswith("bore_")), key=lambda k: int(k.split("_m")[1]))
        return _rank_pick(ss, m.dest_rel) if ss else None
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
    if os.environ.get("RC_BOLT_ON_WASHER", "1") != "0":
        # audit #5 (default on; RC_BOLT_ON_WASHER=0 is the old plan): "put the bolt on (top of) the washer" with the
        # washer going over a hole is the bolt through that washer into the hole. Left as "on:<w>" the judged
        # converter (Estimator._plan) gives the bolt no seat and the teacher's _place raises on it.
        for gb in list(out.goals):
            if _kind(parts[gb.part]) != "bolt" or not gb.dest.startswith("on:"):
                continue
            try:
                w = int(gb.dest.split(":", 1)[1])
            except ValueError:
                continue
            gw = next((g for g in out.goals if g.part == w and _kind(parts[w]) == "washer"
                       and (g.dest.startswith("over:bore_") or g.dest.startswith("bore_"))), None)
            if gw is None:
                continue
            seat = gw.dest.split(":", 1)[1] if gw.dest.startswith("over:") else gw.dest
            ib = out.goals.index(gb)
            out.goals[ib] = Goal(gb.part, f"through:{seat}:{w}", gb.mention)
            iw = out.goals.index(gw)
            if iw > ib:
                out.goals.insert(ib, out.goals.pop(iw))
            out.notes.append(f"bolt {gb.part} on washer {w}: through it in {seat}")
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


_FOOTPRINT = {"nut": 1.5, "washer": 1.8, "bolt": 1.0}   # across flats / outer diameter / shank, per mm of M size


def _duplicate_detections(parts: list[dict]) -> set[int]:
    """Two detections of one kit closer than the part's own width can't be two physical parts (a nut's across-flats,
    a washer's outer diameter, a bolt's shank): the less confident one is a copy (duplicate perceived kits gave one
    nut two goals on the cameras)."""
    out: set[int] = set()
    for i, a in enumerate(parts):
        for j in range(i + 1, len(parts)):
            b = parts[j]
            if a.get("kit") != b.get("kit") or i in out or j in out:
                continue
            width = 0.9 * _FOOTPRINT.get(_kind(a), 1.0) * _size(a.get("kit", "")) / 1000.0
            if math.dist(a["pos"][:2], b["pos"][:2]) < width:
                ca, cb = float(a.get("confidence", 1.0)), float(b.get("confidence", 1.0))
                out.add(j if cb <= ca else i)
    return out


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
