# Task routes: settings per `task_id`

Organisers' rule (contestant pack, `contestants/RULES.md`, lines 72-73):

> Hidden tasks reach your policy under anonymous ids `"1"`–`"4"`. You may branch on `task_id`, but do not
> try to learn hidden task names or contents.

So the table below may hold settings per id. It must not hold, and nobody should write down, what an id "is".

## Our table

`policy/task_routes.py` reads one JSON object, first found of: env `RC_TASK_ROUTES` (a JSON string or a file path),
`<weights>/task_routes.json`, `policy/task_routes.json`. No table = every task runs the plain `TeacherConfig()`.

```json
{
  "default": {},
  "routes": {
    "bolt_to_tray":            {"carry_blend": true},
    "bolt_and_nut_to_fixture": {"release_part_gap": 0.006},
    "1": {},
    "2": {},
    "3": {},
    "4": {}
  }
}
```

- Keys under a task are `TeacherConfig` field names; values must have the field's kind (bool / int / float / str).
- `default` applies to every task, the task's entry on top. An id with no entry and an empty `default` gets no
  overrides (identical to no table).
- A wrong name or kind is dropped with a `[ghost] task routes:` line on stdout; it never raises.
- The entries above are examples of the shape, not measured choices. `release_part_gap` exists only on a build
  that includes `rr-sim2real-release-gap`; on other builds it is dropped with a log line.
- Optional `"real": {...}` entry: applied on top of both when the episode's first joint reading is near the home
  pose but not exactly on it (`start_looks_real`: the simulator starts exactly at home, a real arm's encoders do
  not; bounds `real_exact` 3e-6 rad and `real_near` 0.05 rad, both settable in the table). With no `real` entry the
  test is not even run. NOT yet checked against the engine's actual step-0 reading: before relying on it, confirm
  one `[ghost] task routes: start reading says simulator` line in a sim run.
- Optional `"env": {"default": {"RC_X": "1"}, "<task_id>": {"RC_Y": "0"}}` section: `RC_*` environment variables
  set at the start of each episode of that task and put back at the start of the next episode. It reaches only code
  that reads the variable AFTER the episode starts: `TeacherConfig` defaults (`RC_SPEED_*`, `RC_FAST_CONTACT`,
  `RC_MG_*`, ...) and per-call reads. It does NOT reach module constants read once at import (in `policy/teacher.py`:
  `RC_TEACHER_*`, `RC_GHOST_TRACE*`; and the import-time constants of `ghost/controller.py` and perception): for
  those the variable changes but the behaviour does not. Check with `grep -n "os.environ" <file>`: a read at the
  left margin is import-time. `RC_WEIGHTS_DIR`, `RC_TASK_ROUTES`, `RC_SCRATCH`, `RC_CELL` are refused. Prefer a
  `routes` entry whenever the setting is a `TeacherConfig` field.

How to fill it: (1) for each task id take the per-task column of the judged / matrix A/B for each candidate flag;
(2) put a flag under an id only where its own A/B on that id is positive beyond noise, otherwise leave it out;
(3) rebuild, run `pytest tests/test_teacher_task_routes.py` and the build selftest, and check the
`[ghost] task routes from ...` line appears once in the run log.

## How Sim2Real Squad (Team 22) structured theirs, for reference

Described from `abyyworld/sim2real-squad-policy`, `bank/routes.json` and `bank/router.py` at `af79f5d` (their last
push, 29 Nov 10:52 UTC). Read it there; it is not reproduced here. They route whole copies of the policy ("trees"),
not settings: the manifest entry point is a router class which, on the first non-warm-up observation, looks up
`task_id`, imports that tree's policy class, sets that task's environment variables, and uses a second tree if the
first fails to load. The file has six parts; the shape, with placeholder names, is:

```json
{
  "entry":    "<module:Class every tree exposes>",
  "trees":    {"<TREE_NAME>": "<folder of that copy of the policy>"},
  "default":  "<TREE_NAME for an id with no route>",
  "routes":   {"<task_id>": "<TREE_NAME>"},
  "env":      {"<task_id or TREE_NAME>": {"<ENV_VAR>": "<value>"}},
  "fallback": {"<task_id>": "<TREE_NAME>", "*": "<TREE_NAME>"}
}
```

At that commit: six trees; each of the two public ids and each of the four anonymous ids has its own route; `env`
entries exist for the two public ids only; every id has a fallback tree.

Differences: theirs can route anything (six code trees, about six times the repo); ours routes `TeacherConfig`
fields only and has no fallback tree (a bad entry is dropped and the default config runs).

## Shipped table (`task_routes.json`, branch `hidden-routes-v1`)

Filled from judged per-id scores only; it records settings, not what any id is.

| id | entry | judged evidence |
|---|---|---|
| `1`, `4` | `speed_w3` off, `fast_contact` off, `speed_probe_v` on, `wob_tip_look` off = the SUB29 (`f59cda0`) values of the four fields that differ on stack-13 | SUB30 (stack-13 `7195423`) vs SUB29: id 1 85.07 -> 80.49, id 4 66.30 -> 63.70 |
| `2`, `3`, public ids | none (stack-13 defaults) | id 3 identical (69.02); bolt-and-nut +2.30 on stack-13; no per-id evidence for anything else |

The four fields are flipped together because only the bundle was judged; which one costs ids 1 and 4 is not isolated.
Needs a stack-13-based build (`fast_contact`, `speed_w3` do not exist on the SUB29 line; there they are dropped
with a log line and the entry reduces to that line's own defaults).
