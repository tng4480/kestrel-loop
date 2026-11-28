# kestrel-loop

Robot arm policy. Entry point `policy.teacher:TeacherPolicy` (contract v0, `manifest.json`).

- `policy/`: the policy served to the runner.
- `ghost/`: controller, kinematics, planner and perception.
- `rc_sdk/`, `scripts/`: SDK and self-test.

Weights are mounted at `/weights` from the companion model repository.

Self-test: `python scripts/selftest.py --weights /path/to/weights`.

Licences: `ghost/perception/` is Apache-2.0 (see `ghost/perception/LICENSE` and `NOTICE`); the detector weights are AGPL-3.0 (Ultralytics YOLO derivative, licence files in the model repo).
