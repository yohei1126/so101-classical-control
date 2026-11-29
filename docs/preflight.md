# Comparison preflight

Issue [#36](https://github.com/yohei1126/so101-classical-control/issues/36). The Applied2 comparison of the Applied1 ACT policy with classical control on the layout39 sponge-to-paper task is only meaningful if both sides ran under the same, recorded conditions. This page describes the three pieces that enforce that. All of it lives in `src/so101_classical_control/eval/`.

ACT is compared with classical control on the real robot only (this is the scope of the comparison; the record schema does not enforce it). MuJoCo is used for the classical-control precheck and for joint-limit checks. No result in this repository is an ACT or real-robot measurement; the metric fields are filled by the caller.

## Common conditions

`eval/data/layout39_conditions.json`, loaded and validated by `eval/conditions.py`.

- Every value has a source (a repository path, a PR or Issue, or a public document) in the file's `sources` table.
- A value without a source stays `null` and has a `pending` entry with status `保留` and a reason. The validator lists them and never fills them in.
- Real-robot values recovered for Issue #36 (see the `sources` table in the file): the 2026-10-26 table layout (public commit `60bfe8013c5c4f170817e1231a6120c8f48c3cd1`), the commanded home pose from `lerobot-hw/scripts/home_arm.py`, the visual success rule, a 30 s episode limit, a 30 Hz control loop, and the LeRobot follower calibration path and SHA-256. The course report and notes were read from a local checkout; `GH_TOKEN_YOHEI1126` cannot read that repository on GitHub (HTTP 404).

## Run records

`eval/run_log.py`. Both runners call `build_record` and `write_record`. One JSON file per run, the same schema for ACT and classical control (`run-record/1`):

- SHA-256 of the `policy`, `condition`, `mjcf`, and `calibration` artifacts. A slot without a file carries a reason instead.
- `environment`: `mujoco_mps`, `mujoco_gpu`, or `so101_real`.
- `metrics`: `success`, `completion_time_s`, the final sponge and paper positions, `logged_steps`, `video_frames`, `notes`, and `extra` for any other named value. The writer stores them exactly as passed and never computes one.
- `timestamp_utc`, `run_id`, and `source.kind` (`native` or `imported`).

## Importing the Applied1 ACT results (pending)

`eval/act_import.py` reads the 2026-10-30 live-log format (`act_live_YYYYMMDD_HHMMSS.log`) and writes ordinary run records. On the hardware workspace the logs are `lerobot-hw/outputs/logs/`; the evaluation folder `lerobot-hw/outputs/real_eval_layout39_20261030` holds checkpoint scores and videos. The logs record fps, episode_time_s, steps, inference times, and a measured start pose; they do not record a success flag, a duration field, or final sponge/paper positions. Per-trial success comes from an optional `trials.json` sidecar. `import_act_real_eval` raises `ImportPending` only when the source directory is missing. Command: `so101-preflight import-act --source <dir> --out <dir>`.

## Preflight checks

`eval/preflight.py`, run with `uv run python -m so101_classical_control.eval.preflight_cli` (`validate-conditions`, `check-run`, `compare`; add `--strict` to treat 保留 as a failure). Each check exists for an incident recorded in this repository, and cites it in code.

| Check | What it catches | Source |
|---|---|---|
| `joint_limits.range` | A recorded joint position outside `jnt_range` (inclusive, no tolerance) | PR #32, PR #31 |
| `joint_limits.targets` | A commanded target outside `jnt_range`; in MuJoCo runs also inside the 1e-3 rad soft-limit inset | PR #32, PR #31 |
| `mjcf.loads` | An MJCF that does not load | Issue #33 |
| `calibration.not_stale` | A calibration computed on a different MJCF than the run used | PR #28, PR #29 |
| `video.frames_match_steps` | A video whose frame count differs from the logged steps | PR #32 |
| `comparable.*` | Two runs with a different task, condition file, environment, MJCF, or calibration are reported as not comparable; pending condition values are reported (the last two reports surface the condition validator and are not incident rules) | Issue #24, Issue #35, PR #28, PR #29 |
| `dynamics.torque_within_limits` | Finite-difference `qdot`/`qddot` + `mujoco.mj_inverse` against MJCF actuator limits; reports worst joint, step, and margin, or `保留` if a joint has no MJCF limit | Feasibility check (not an incident-based rule); enabled in `check-run` via `--check-dynamics` |

A run where no check could decide anything is reported as `skipped`, never as a pass (`--strict` fails it).

There is no rule for rad/deg or sign mismatches, or for a control period against an action-chunk period, because no such incident is recorded in this repository. A value in degrees is still caught by the range check, and trajectory files must declare `"unit": "rad"`.
