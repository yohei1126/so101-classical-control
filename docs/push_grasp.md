# Push then grasp (simulation)

Issue [#53](https://github.com/yohei1126/so101-classical-control/issues/53).

This page describes a simulation-only extension of the sponge-to-paper task: a
flat book starts on a board away from its edge, a classical **push** skill slides
it to the edge, and a **grasp** skill then picks it up from the overhang. The
skills run end-to-end on `SimBackend` and write a `run-record/1` JSON, a preflight
trajectory JSON, and `top_cam` / `wrist_cam` PNG frames.

Nothing on this page is a real-robot measurement. The grasp is a classical
simulation **stand-in** for the ACT policy used on the physical arm (see
[Limitations](#limitations)).

## Scene layout

The scene is [`src/so101_classical_control/sim/assets/push_grasp_scene.xml`](../src/so101_classical_control/sim/assets/push_grasp_scene.xml),
loaded through `sim/push_grasp_scene.py`. It is derived from `sponge_paper_scene.xml`
and keeps the same arm, desk, desk-fixed `top_cam`, and `desk_marker` site.

![top_cam view at the end of a composed run: the gripper holds the red book at the blue board edge](images/push_grasp_top_cam.png)

**Sim simplification.** The 140 x 70 cm desk edges are out of the arm's reach, so
the scene adds a raised board whose `+X` edge is a documented reachable "desk
edge". It is a board on the desk, not the real desk edge.

| Item | Value |
|---|---|
| Board top height | `z = 0.02` m |
| Board `+X` edge | `x = 0.36` m (reachable; about 0.10 m inside the reach) |
| Book size | 8 x 6 x 2 cm, lying flat (`z in [0.020, 0.040]`) |
| Book starting centre | `(0.24, 0.0, 0.030)` m |
| Book leading edge at start | `x = 0.28` m, `0.08` m from the board edge |

These constants live in `sim/push_grasp_scene.py`
(`BOARD_EDGE_X_M`, `BOARD_TOP_Z_M`, `BOOK_HALF_EXTENTS_M`, `BOOK_INITIAL_CENTER_M`).

### An in-place grasp on the starting layout does not lift the book

The book lies flat on the solid board, away from the edge. Aiming the same
`GraspSkill` motion at the book's centroid where it lies on the board
(`GraspParams(in_place=True)`) closes the jaws on the book but does not lift it.
The in-place target is the book centroid, with no `jaw_y_offset_m`; that offset
is applied only by the edge grasp.

Measured at commit `d04b1e9` with `MUJOCO_GL=egl`: `GraspParams(in_place=True)`
returns `success = false` with `lift_m = -0.00010775542021090531` (about
`-0.0001 m`), below the `0.03 m` threshold. The book after the attempt was at
about `(0.2404, 0.0197, 0.0299)` m, so the jaws did contact it. This is what the
test `test_starting_layout_grasp_aimed_at_the_book_does_not_lift_it` measures. It
is the measured motivation for the push, and it is the only in-place claim made
here: no claim is made that the board "blocks" the jaws. The grasp as written
simply does not lift the book before the push.

The centroid-aimed in-place motion was introduced in `d04b1e9`. The older
in-place figure belongs to a different experiment: commit `c636991` had no
`GraspParams(in_place=True)`, and its in-place run used the default (edge) grasp
aimed at empty space past the book. After the push, the same grasp lifts the
book (see [Measured results](#measured-results-commit-c636991)).

## Skills

The package is `src/so101_classical_control/skills/`. Every skill returns a
`SkillResult(name, success, reason, trajectory)`, where `success` is measured
from simulation state and the trajectory is a
`so101_classical_control.planning.JointTrajectory`. All motion is joint-space
cubic blending; every waypoint is solved with
`planning.solve_approach_ik` and the standard soft-limit inset
(`eval.preflight.SOFT_LIMIT_INSET_RAD`, `1e-3` rad). An unreachable waypoint makes
the skill fail; it is never silently clipped into a pretend success.

The arm is 5-DoF. Near this workspace a pure top-down or horizontal gripper
orientation is outside the reachable set, so the skills use a 45-degree tilted
radial approach (`skills/base.py: radial_tilt_direction`).

### `approach`

Moves the open gripper to a hover pose above the book's push-contact point.
Success: the measured jaw-midpoint is within `0.01 m` of the target. Passing
`ApproachParams.target_pinch_m` lets a caller request an arbitrary point; an
unreachable point returns `success = false` with a reason.

### `push`

Positions the closed gripper behind the book at the book's mid-height and slides
it along `+X` in the desk plane, contacting the book with the jaw/knuckles, then
retracts. The far-end IK solution is found first and the intermediate waypoints
are seeded from it so the arm stays on one IK branch.

Success criteria (named constants in `skills/push.py`):

| Constant | Value | Meaning |
|---|---|---|
| `PUSH_MIN_TRAVEL_M` | `0.06` m | minimum `+X` displacement of the book |
| `MIN_EDGE_OVERHANG_M` | `0.0` m | book leading edge at least at the board edge |
| `MAX_EDGE_OVERHANG_M` | `0.03` m | beyond this the book is treated as falling |
| `BOOK_Z_TOL_M` | `0.01` m | book still resting at board-top + half thickness |

The "final distance to edge" is the book's leading edge minus `BOARD_EDGE_X_M`;
a positive value is the overhang, and the book must still be supported.

### `grasp`

> **Stand-in notice.** `GraspSkill` is a classical, scripted grasp and is
> purposely named `"grasp"` so the ACT policy can later replace it. It uses the
> vendored parallel-jaw gripper and real MuJoCo contact on the 2 cm overhanging
> tongue, but it has not been run on hardware and is not the ACT policy.

It aims at the midpoint of the overhanging tongue, descends open, closes the
jaws (jaw midpoint offset `0.03 m` along `+Y` to straddle the 6 cm width, wrist
roll seed `-1.57` rad), lifts, and holds.

Success criteria (named constants in `skills/grasp.py`):

| Constant | Value | Meaning |
|---|---|---|
| `GRASP_LIFT_MIN_M` | `0.03` m | minimum rise of the book |
| `GRASP_HOLD_S` | `0.3` s | time the book must stay lifted after the lift |

### `run_push_then_grasp`

`skills/sequence.py: run_push_then_grasp(backend, out_dir=...)` runs
`approach -> push -> grasp`, stopping at the first failure. With `out_dir` it
writes:

- `<run_id>.json` — `run-record/1` via `eval/run_log.py` `build_record` / `write_record`,
  with `metrics.extra` holding the final book position, the final edge distance,
  the push travel, the grasp lift, and `grasp_is_act_standin: true`; the
  `notes` field carries the stand-in notice.
- `trajectory.json` — the preflight trajectory format (`"unit": "rad"`,
  `joint_names`, `commanded_targets`, `measured_positions`, `timestamps_s`).
- `top_cam.png` and `wrist_cam.png` of the final state.

The record's `environment` field is the existing fixed label `mujoco_mps`
(`run_push_then_grasp(..., environment=...)` defaults to it), whatever GL
backend the host actually used. This run rendered on this machine with
`MUJOCO_GL=egl`, but the `environment` label is `mujoco_mps` regardless of that
backend; it is a run-record label, not a description of the host GL setup.

## How to run

Demo (headless; writes PNG frames, an animated GIF of `top_cam`, the run record,
and the trajectory JSON):

```bash
MUJOCO_GL=osmesa uv run --frozen python -m so101_classical_control.skills.demo \
  --out results/push_grasp_demo
```

`--out` defaults to `results/push_grasp_demo` (gitignored). `--stride N` sets the
GIF frame stride, and `--keep-frames` also writes individual PNG frames. The demo
exits non-zero if the sequence fails.

From Python:

```python
from so101_classical_control.sim import SimBackend
from so101_classical_control.sim.push_grasp_scene import push_grasp_scene_xml_path
from so101_classical_control.skills import run_push_then_grasp

with SimBackend(push_grasp_scene_xml_path()) as backend:
    result = run_push_then_grasp(backend, out_dir="results/push_grasp_demo")
print(result.success, result.detail)
```

## Auditing a run with preflight

The produced trajectory is in the format `so101-preflight check-run` expects.
The `run-record/1` JSON points its `mjcf` artifact at the push-then-grasp scene:

```bash
MUJOCO_GL=osmesa uv run --frozen python -m so101_classical_control.eval.preflight_cli \
  check-run --record results/push_grasp_demo/<run_id>.json \
  --trajectory results/push_grasp_demo/trajectory.json --check-dynamics
```

Measured at commit `c636991`: `mjcf.loads`, `joint_limits.range`,
`joint_limits.targets` (with the `1e-3 rad` inset), and
`dynamics.torque_within_limits` pass; `video.frames_match_steps` and
`calibration.not_stale` are skipped (no video and no calibration in this run).
The dynamics check reported the worst joint as `shoulder_lift` at step 18 with a
margin of `1.2320 N*m`.

## Measured results (commit `c636991`)

One composed run at commit `c636991` on this machine with `MUJOCO_GL=egl`;
values are read from simulation state, not invented. They are a single
deterministic run, not a success rate. The composed-run figures were reproduced
on `d04b1e9` with the same values except the in-place row, whose centroid-aimed
measurement is from `d04b1e9`.

| Quantity | Value |
|---|---|
| Composed `approach -> push -> grasp` success | `true` |
| Control steps logged / completion time | `576` / `11.80 s` |
| Approach residual | `0.0002 m` |
| Push travel | `0.0981 m` |
| Final edge distance (overhang) | `0.0181 m` |
| Book resting height after push | `0.0299 m` |
| Grasp lift (held `0.30 s`) | `0.0507 m` |
| Final book position | `(0.3407, 0.0080, 0.0806)` m |
| In-place grasp (no push) success / lift, measured at `d04b1e9` | `false` / `-0.0001 m` |

Re-running the same code gives the same result (covered by
`tests/test_push_grasp_skills.py::test_sequence_is_deterministic`).

## Limitations

- **The grasp is a simulation stand-in for the ACT policy.** It uses real MuJoCo
  contact, but it is classical and scripted, not ACT. Real-robot behavior is
  **not measured** here, and no hardware or network was used.
- **The board is a sim simplification.** It is a raised board with a reachable
  edge, not the real 140 x 70 cm desk edge, which is out of the arm's reach.
- **5-DoF orientation.** The arm cannot hold a pure top-down or horizontal gripper
  orientation near this workspace, so the skills use a 45-degree tilted radial
  approach. The grasp succeeds from that tilt.
- **Book thickness.** The 2 cm book is the geometry the vendored jaws close on in
  this simulation. A thinner book was not measured on the committed scene.
- **No place skill.** The composed sequence is `approach -> push -> grasp`; a
  `place` stage is optional in the Issue and is not implemented.
- **Condition artifact.** The run record uses the shared `layout39` condition
  file as its condition artifact, like the existing pick-and-place runner. This
  is a simulation-only feasibility run, not a `layout39` comparison.
