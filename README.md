# GHOST teacher-line submission (judge-time package)

Entry point `serve.py` (program form, `manifest.json`, contract v0, schema 3): it serves the same
`policy.teacher:TeacherPolicy` behind a copy of the image's class server with HTTP/1.1 keep-alive and TCP_NODELAY
(one TCP connection per repetition instead of one per /act; see the `serve.py` docstring). To go back to the class
form, set `"entry_point": "policy.teacher:TeacherPolicy"`. This folder is copied to its own public
repo by `tools/build_teacher_submission.py`; nothing here may import `rc.*`, the engine or MuJoCo.

| Path | What |
|---|---|
| `policy/teacher.py` | `Policy` wrapper: memoised per (episode_id, step), resets per episode, perception -> state -> controller -> clamped joint deltas; holds (gripper open) if the controller is missing or raises |
| `ghost/kin.py` | Exact NumPy UR12e + 2F-140 FK and Jacobian (vendored from fastener_v2, Apache-2.0); `BASE_WORLD` for the real cell |
| `ghost/arm.py` | `NumpyArm`: same `fk / jac / step_toward / solve` as `rc/oracle/fastener_arm.Arm`, approximate `collisions` (sphere sets vs table and fixture boxes) |
| `ghost/runtime_view.py` | `RuntimeView`: the proprio half of the teacher's `EngineView` (tracked command, site pose, gripper tables, holding check) |
| `ghost/calib.json` | Engine-measured gripper and collision tables (`tools/calib_teacher_runtime.py`; re-run on a new engine) |
| `ghost/perception/` | Perception slot: vendored `estimate(obs, prev_state) -> FastenerState` |
| `ghost/controller.py` etc. | Teacher skills, vendored from `rc/oracle/` by the build tool once they read `FastenerState` |
| `rc_sdk/`, `scripts/`, `examples/` | Starter SDK and self-test, unchanged from the contestant pack |

Check: `python scripts/selftest.py --weights $RC_WEIGHTS_DIR` must end with ALL PASS; `pytest tests/test_teacher_submission.py`
compares the NumPy arm with the engine.

## Kick-off runbook (new engine, e.g. the real-cell `v3-cell` engine)

1. `git pull` main; point `RC_ENGINE` at the new engine's `engine/` folder.
2. Re-measure the engine tables: `python tools/calib_teacher_runtime.py`. That rewrites `ghost/calib.json` (gripper
   reading→gap, pad corners, collision spheres) and prints an FK body-frame check, which must stay at ~0 mm.
3. Frame constants, if observations move to the robot base frame: the teacher's `rc/oracle/fastener_geom.TABLE_Z`
   (−0.187 on the real cell; `ghost/arm.py` reads the same constant). `ghost/kin.BASE_WORLD` stays zero when
   observations are in the base frame. Perception's cell config: `/weights/perception/cell.json`.
4. `python tools/build_teacher_submission.py --sync`, then `pytest tests/test_teacher_submission.py`.
   `test_judge_robot_covers_teacher_robot_io` catches a teacher `RobotIO` method the package doesn't implement.
5. Truth check (should match the sim teacher): `python tools/eval_teacher_submission.py --state truth --seeds 0-7`.
6. Real path: `python tools/eval_teacher_submission.py --state perception --seeds 0-11`, plus `--pack configs/fastener_tasks --tasks all`.
7. Build the two repos: `python tools/build_teacher_submission.py --out DIR --selftest --weights $RC_WEIGHTS_DIR --weights-out WDIR`.
   Push DIR to the public GitHub repo; upload WDIR as a public, ungated HF model repo (it becomes `/weights`).

Switches, for evaluation only: `RC_TEACHER_FREEZE=0` disables DescentFreeze; `RC_TEACHER_TRACKER=1` enables HeldPartTracker
(off: the teacher owns the held part; A/B results are in `notes/SKILLS_PROGRESS.md`). `RC_TEACHER_DEBUG=1` prints
controller tracebacks.
