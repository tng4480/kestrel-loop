"""Per-task TeacherConfig overrides, chosen by the observation's `task_id` (the organisers' RULES.md: "You may branch
on `task_id`"). Off unless a table is given: with no table every task gets the plain TeacherConfig().

The table is a JSON object, read once from (first found) the env RC_TASK_ROUTES (a JSON string or a file path),
`<weights>/task_routes.json`, or `task_routes.json` next to this file:

    {"default": {"release_part_gap": 0.006},
     "routes": {"bolt_to_tray": {"carry_blend": true}, "3": {"insert_two_phase": 0.01}}}

`default` applies to every task, then the task's own entry on top, then, when the episode's first joint reading
says this is the real arm (start_looks_real), the optional `"real": {...}` entry on top of both. Names that are not TeacherConfig fields and
values of the wrong kind are dropped with a log line, never raised: a bad table must not cost an episode. The table
holds settings only; it says nothing about what a task is.
"""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from typing import Any

_TABLE: dict[str, Any] | None = None
_SRC = ""


def _read(weights: Path | None) -> tuple[dict[str, Any], str]:
    env = (os.environ.get("RC_TASK_ROUTES") or "").strip()
    cands: list[tuple[str, str | Path]] = []
    if env.startswith("{"):
        cands.append(("env", env))
    elif env:
        cands.append(("env file", Path(env)))
    if weights is not None:
        cands.append(("weights", Path(weights) / "task_routes.json"))
    cands.append(("repo", Path(__file__).with_name("task_routes.json")))
    for label, src in cands:
        try:
            if isinstance(src, Path):
                if not src.is_file():
                    continue
                text = src.read_text()
            else:
                text = src
            tab = json.loads(text)
            if not isinstance(tab, dict):
                raise ValueError("not a JSON object")
            return tab, label
        except Exception as exc:  # noqa: BLE001
            print(f"[ghost] task routes: {label} unreadable ({exc!r}), ignored", flush=True)
    return {}, ""


def load(weights: Path | None = None, force: bool = False) -> dict[str, Any]:
    global _TABLE, _SRC
    if _TABLE is None or force:
        _TABLE, _SRC = _read(weights)
        if _TABLE:
            print(f"[ghost] task routes from {_SRC}: default={len(_TABLE.get('default') or {})} settings, "
                  f"{len(_TABLE.get('routes') or {})} tasks", flush=True)
    return _TABLE


def overrides_for(task_id: Any, table: dict[str, Any] | None = None) -> dict[str, Any]:
    tab = load() if table is None else table
    out: dict[str, Any] = {}
    for part in (tab.get("default"), (tab.get("routes") or {}).get(str(task_id if task_id is not None else ""))):
        if isinstance(part, dict):
            out.update(part)
    return out


def _coerce(cur: Any, val: Any) -> Any:
    """`val` as the kind of the field's current value; raises ValueError when it does not fit."""
    if isinstance(cur, bool):
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)) and val in (0, 1):
            return bool(val)
        raise ValueError("not a bool")
    if isinstance(val, bool):
        raise ValueError("a bool for a non-bool setting")
    if isinstance(cur, int):
        if isinstance(val, int) or (isinstance(val, float) and float(val).is_integer()):
            return int(val)
        raise ValueError("not an int")
    if isinstance(cur, float):
        if isinstance(val, (int, float)):
            return float(val)
        raise ValueError("not a number")
    if isinstance(cur, str):
        if isinstance(val, str):
            return val
        raise ValueError("not a string")
    raise ValueError("this setting cannot be set from a table")


def start_looks_real(joint_pos, home_q, table: dict[str, Any] | None = None) -> bool | None:
    """Sim or real arm, from the first joint reading of an episode. The simulator starts the arm on the nominal home
    pose to within float rounding; a real arm's encoders never read it that exactly. True = real, False = sim, None
    = cannot tell (no reading, or the arm is not near home at all: synthetic tests, odd starts).
    `real_exact` (rad, default 3e-6) and `real_near` (rad, default 0.05) in the table set the two bounds."""
    tab = table if table is not None else (load() or {})
    try:
        exact, near = float(tab.get("real_exact", 3e-6)), float(tab.get("real_near", 0.05))
        q = [float(v) for v in list(joint_pos)[:6]]
        h = [float(v) for v in list(home_q)[:6]]
    except (TypeError, ValueError):
        return None
    if len(q) < 6 or len(h) < 6 or any(v != v for v in q):
        return None
    off = max(abs(a - b) for a, b in zip(q, h))
    return None if off > near else off > exact


def cfg_for(task_id: Any, config_cls, table: dict[str, Any] | None = None, real: bool = False):
    """A `config_cls()` with the task's overrides, or None when there are none (the caller's default path).
    Layers, later ones on top: `default`, the task's entry, and with `real` the table's `real` entry."""
    tab = load() if table is None else table
    layers = [tab.get("default"), (tab.get("routes") or {}).get(str(task_id if task_id is not None else ""))]
    if real:
        layers.append(tab.get("real"))
    if not any(isinstance(part, dict) and part for part in layers):
        return None
    cfg = config_cls()
    names = {f.name for f in dataclasses.fields(cfg)}
    good: dict[str, Any] = {}
    for part in layers:                 # a dropped value leaves the earlier layer's value in place
        for k, v in (part.items() if isinstance(part, dict) else ()):
            if k not in names:
                print(f"[ghost] task routes: no setting {k!r}, dropped", flush=True)
                continue
            try:
                good[k] = _coerce(getattr(cfg, k), v)
            except ValueError as exc:
                print(f"[ghost] task routes: {k}={v!r} dropped ({exc})", flush=True)
    return dataclasses.replace(cfg, **good) if good else None


_ENV_SAVED: dict[str, str | None] = {}
_ENV_NEVER = {"RC_WEIGHTS_DIR", "RC_TASK_ROUTES", "RC_SCRATCH", "RC_CELL"}


def env_for(task_id: Any, table: dict[str, Any] | None = None) -> dict[str, str]:
    """The table's `"env": {"default": {...}, "<task_id>": {...}}` section for this task: RC_* variables only."""
    tab = load() if table is None else table
    sec = tab.get("env") if isinstance(tab.get("env"), dict) else {}
    out: dict[str, str] = {}
    for part in (sec.get("default"), sec.get(str(task_id if task_id is not None else ""))):
        for k, v in (part.items() if isinstance(part, dict) else ()):
            if not (isinstance(k, str) and k.startswith("RC_")) or k in _ENV_NEVER or isinstance(v, (dict, list)):
                print(f"[ghost] task routes: env {k!r} dropped", flush=True)
                continue
            out[k] = ("1" if v else "0") if isinstance(v, bool) else str(v)
    return out


def apply_env(task_id: Any, table: dict[str, Any] | None = None, environ=None) -> dict[str, str]:
    """Start of an episode: put back every variable the last episode's entry changed, then set this task's. Only
    code that reads the variable after this call sees it (TeacherConfig defaults and per-call reads do; module
    constants read at import do not). Returns what was set."""
    env = os.environ if environ is None else environ
    for k, old in list(_ENV_SAVED.items()):
        if old is None:
            env.pop(k, None)
        else:
            env[k] = old
    _ENV_SAVED.clear()
    want = env_for(task_id, table)
    for k, v in want.items():
        _ENV_SAVED[k] = env.get(k)
        env[k] = v
    if want:
        print(f"[ghost] task routes: env for this episode: {sorted(want)}", flush=True)
    return want
