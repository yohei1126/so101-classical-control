# LLM skill loop

Issue [#54](https://github.com/yohei1126/so101-manipulation/issues/54).

This page describes `src/so101_classical_control/agent/`: a small layer that
turns a language instruction into a sequence of named skills, checks that
sequence before anything moves, runs it, and asks a multimodal judge whether the
task succeeded. On failure the loop retries **exactly once** and then stops.

Everything here is offline. The tests and the scripted demo use a scripted LLM,
a scripted judge, a fake executor, and synthetic images. No model is called, no
network is touched, and no hardware moves. The `SimBackend` adapter described
below instead drives the real simulation with the concrete skills and a
**measured** judge; it is still simulation only. Nothing in this page is a robot
result.

## Goals, and what is intentionally not measured

- A plan is drawn **only** from named skills (`approach`, `push`, `grasp`,
  `place`). Unknown skills, extra keys, bad types, and over-long plans are
  rejected before execution.
- The **LLM never commands joints or torque**. It emits skill names and small,
  validated parameters as data. Joint targets are produced only by an executor,
  and only after the gate approves the plan.
- A safety gate checks the joint-space waypoints a skill *would* command against
  the documented joint limits and the desk floor, and rejects a violating plan
  with **no command issued**.
- The judge reads `top_cam` and/or `wrist_cam` and returns a strict JSON
  `{success, stage?, reason}`. A malformed judge response is treated as a
  failure, never a success.
- On failure the loop re-plans and runs **one** retry, then stops whether the
  retry succeeded or not.
- A trial log records the plan, the gate decision, the judge output, and whether
  a retry ran.

What is **not** measured, and why: real-robot behavior, timing, and a
pick-and-place success rate. The scripted demo is plumbing; the `SimBackend`
adapter runs the concrete #53 skills in simulation only. The sibling change for
Issue #53 provides those concrete `push`/`grasp` skills, and
`agent/sim_executor.py` now binds them (see "SimBackend adapter" below).

## Layout

| Module | Role |
|---|---|
| `interfaces.py` | `SkillExecutor` and `LLMClient` Protocols; `Plan`, `SkillStep`, `SkillOutcome`, `JudgeVerdict`, `GateDecision`, `AttemptRecord`, `TrialRecord`; `SKILL_NAMES`. |
| `workspace.py` | `WorkspaceBounds` (desk floor) and `DEFAULT_WORKSPACE`. |
| `gate.py` | `SafetyGate` and `gate_for_scene()`: joint-limit and workspace checks on previews. |
| `planner.py` | `SkillPlanner`, `build_prompt`, and `parse_plan` (strict JSON validation). |
| `judge.py` | `LLMJudge`, `build_judge_prompt`, and `parse_verdict` (malformed is a failure). |
| `llm.py` | `StubLLM` (scripted) and `GeminiClient` (opt-in REST adapter, stdlib only). |
| `executor.py` | `FakeSkillExecutor`: scripted outcomes, in-limit previews, full call log. |
| `loop.py` | `run_agent` (plan -> gate -> execute -> judge -> one retry) and `write_trial`. |
| `demo.py` | `python -m so101_classical_control.agent.demo`: scripted two-attempt demo. |
| `sim_executor.py` | `SimSkillExecutor`: binds the Protocol to the #53 skills on `SimBackend`. |
| `sim_demo.py` | `python -m so101_classical_control.agent.sim_demo`: simulated failure-then-retry demo. |

## Safety model

The order is fixed: **plan -> gate -> execute -> judge**. The gate runs before
any command, and there is no other path to a joint command in this package.

1. **The LLM output is data only.** `parse_plan` accepts a single JSON object
   `{"steps": [{"skill": ..., "params": {...}}]}`. It rejects a missing or extra
   top-level key, a non-list or empty `steps`, more than `MAX_PLAN_STEPS` (8)
   steps, a step whose keys are not exactly `skill` and `params`, a skill not in
   `SKILL_NAMES`, `params` that is not an object of scalar values, non-string
   parameter names, and non-finite numbers (`NaN`/`Infinity`). A rejected plan
   is logged and the loop stops with zero commands, before any executor call.
2. **The gate previews without moving.** `SafetyGate.check` calls
   `SkillExecutor.joint_targets_preview(skill, params)` and checks each returned
   joint mapping:
   - all five arm joints and `gripper` are present and finite; a missing joint
     is a rejection, just like an out-of-range one;
   - every named joint (the five arm joints and `gripper`) is inside the MJCF
     `jnt_range` inset by
     [`SOFT_LIMIT_INSET_RAD`](../src/so101_classical_control/eval/preflight.py)
     (1e-3 rad), the same margin the MuJoCo preflight applies to commanded
     targets; a joint name outside `JOINT_NAMES` is rejected, so a misspelled key
     cannot slip a target past the check;
   - the forward-kinematics tool position is at or above the desk top surface
     (`z = 0` in the `baseframe`, the only constraint in `WorkspaceBounds`).

   Only the desk floor is checked in Cartesian space. There is **no** separate
   horizontal reach check: the DH sum-of-link-lengths bound
   (`SO101_WORKSPACE_RADIUS_BOUND`) already bounds the full 3D distance from the
   base to `gripperframe`, so for any joint configuration the forward-kinematics
   tool point is inside it and its horizontal distance is too. Comparing the
   horizontal distance against that same bound could never reject a waypoint,
   so it is not claimed as a constraint.

   A violating plan returns `GateDecision(allowed=False, violations=[...])` and
   `run_agent` executes nothing, so the trial records `commands_issued: 0`.
3. **One retry.** If the judge reports failure, the loop re-plans once, gates the
   new plan again, executes and judges it again, and then stops. A gate-rejected
   plan (first or retry) stops immediately; the loop never retries a rejection,
   because the plan must be changed, not re-run.

The joint limits are read from the shared scene with
`eval.preflight.joint_limits_from_mjcf`; the only workspace fact is the model's
own desk surface height. No threshold here is tuned or invented.

## The judge

`LLMJudge` sends the instruction, the executed outcomes, and the `top_cam` /
`wrist_cam` images to the `LLMClient`, and parses a strict JSON verdict. The
parser accepts a bool `success`, a string `reason`, and an optional string
`stage`. Anything else — no JSON, wrong types, non-object — becomes
`JudgeVerdict(success=False, malformed=True, ...)`. A malformed judge can never
turn a failed attempt into a pass.

## Plugging in the Gemini adapter

`GeminiClient` is off by default. Constructing it without `allow_network=True`
raises `PermissionError`, and calling `complete` without a `GEMINI_API_KEY`
environment variable raises `RuntimeError` before any request is built. The
transport is injectable (`opener=`), so tests assert the request shape without a
socket:

```python
from so101_classical_control.agent import GeminiClient, SkillPlanner, LLMJudge

llm = GeminiClient(allow_network=True, model="gemini-2.0-flash")  # opt in
planner = SkillPlanner(llm)
judge = LLMJudge(llm)
```

The adapter uses only the standard library (`urllib`, `json`, `base64`, and a
tiny in-module PNG encoder), posts to the Gemini `generateContent` endpoint, and
reads the key from `GEMINI_API_KEY`. CI never sets `allow_network=True` and never
sets the key, so the adapter is never exercised over the network; the unit tests
use a fake transport.

## SimBackend adapter and simulated demo

`src/so101_classical_control/agent/sim_executor.py` provides `SimSkillExecutor`,
which implements the `SkillExecutor` Protocol on a `SimBackend` driving the
push-then-grasp scene. One `run_agent` call then runs
`plan -> gate -> execute -> judge -> one retry` against the real simulation. The
skills are reused rather than reimplemented: the preview and the execution share
each skill's pure `Skill.plan()`.

- `skill_names` is `("approach", "push", "grasp")`. There is no `place` skill, so
  a `place` step is rejected by the gate as not implemented.
- `joint_targets_preview` returns the skill's commanded IK segment endpoints, not
  every `0.02 s` trajectory sample. It commands no joints, steps no physics, and
  changes neither the book pose nor `backend.time_s`; the tests assert a
  book-pose/joint/time checksum before and after every preview.
- `execute` runs the concrete `ApproachSkill` / `PushSkill` / `GraspSkill` and
  maps the measured `SkillResult` to a `SkillOutcome`. An unreachable IK or a
  skill failure is a failed outcome, never a success. An unexpected
  `ValueError` from the backend (for example a negative duration that reached
  `SimBackend.step`) is re-raised as `SkillExecutionError`, so a missed range is
  a recorded failed attempt rather than a crash of the loop.
- `capture_images` returns the backend's `top_cam` and `wrist_cam` RGB frames.
- Parameters are a flat mapping of JSON scalars. An empty mapping uses the skill
  defaults. A name the skill does not accept, a wrong value type, a tuple-only
  field such as `target_pinch_m`, a negative duration or hold time, or an
  `n_waypoints` below the push skill's minimum of 2 raises
  `SkillExecutionError` while the params are built, so the adapter fails closed.
  Because `_build_params` also backs `joint_targets_preview`, an invalid value
  makes the preview fail and the gate rejects the whole plan with zero commands
  issued (`preview failed (...)` is recorded as a violation); a zero duration or
  hold time stays allowed.

### Preview versus execute state

The gate previews every step of a plan *before* any step executes. A later skill
(`push` or `grasp`) is therefore planned from the backend state at preview time,
which for a whole-plan pre-execution gate is the initial book pose and arm
configuration. `execute` then calls `Skill.plan` again after earlier skills have
moved the arm and the book, so the waypoints it commands can differ from the ones
the gate checked. This is a documented gap, not hidden: the gate is a
joint-limit and workspace check on each skill's IK endpoints from the state it
sees, not a contact-physics simulation. The tests measure it on this scene
(`grasp` previewed at the start versus after `approach -> push`) and confirm a
post-skill preview matches the fresh plan the following execute would use.

The grasp is the #53 classical simulation stand-in for the ACT policy. Nothing
in this section is a robot result.

### Failure-then-retry demo

```bash
MUJOCO_GL=osmesa uv run --frozen python -m so101_classical_control.agent.sim_demo --out <dir>
```

The demo makes exactly one `run_agent` call with `StubLLM` as the planner and a
**measured** judge (`MeasuredGraspJudge`). The judge reads the book rise from the
backend and requires every executed skill to succeed, so a scripted response
cannot disagree with the simulation.

1. The first plan is a grasp-only `GraspParams(in_place=True)` attempt at the
   starting layout. It does not lift the book, so it fails honestly and visibly.
2. The one retry plans `approach -> push -> grasp` and lifts the book.

The scene is **not** reset between attempts: the retry plans and executes from
the displaced layout the failed grasp left behind, and succeeds from that state.
The demo writes `trial.json`, per-attempt `top_cam` / `wrist_cam` PNGs, and
`trial.gif` animating `top_cam` across both attempts. `--out` defaults to
`results/agent_sim_demo` (gitignored). It exits non-zero when the trial does not
end in success.

### Measured demo result (commit `5013395`)

One deterministic run at commit `5013395` on this machine with `MUJOCO_GL=egl`;
values are read from simulation state, not invented. They are a single run, not
a success rate.

| Quantity | Value |
|---|---|
| First attempt (`grasp`, in place) | failed, book rise `-0.0001 m` |
| Retry plan | `approach -> push -> grasp` |
| Retry grasp lift | `0.0517 m` |
| Final book rise vs start (judge) | `0.0516 m` |
| `final_success` | `true` |

Re-running the same code gives the same final book pose
(`tests/test_sim_skill_executor.py::test_retry_path_is_deterministic`).

## Trial log

`run_agent` builds a `TrialRecord` and writes it as JSON when `out_dir` is given
(`<name>.json`, default `trial.json`). The shape is `agent-trial/1`:

- `instruction`, `retry_ran`, `final_success`, `stopped_reason`, `schema_version`;
- `attempts[]`: `index`, `plan` (or `null`), `plan_error`, `gate` (or `null`),
  `outcomes[]`, `judge` (or `null`), `commands_issued`, `retry`.

`commands_issued` counts skill executions, the only path to a joint command, so a
rejected or malformed plan records `0`.

## Offline demo

```bash
python -m so101_classical_control.agent.demo --out <dir>
```

It uses `StubLLM` + `FakeSkillExecutor` + synthetic frames drawn with Pillow, and
runs two attempts: the first is judged a failure, the second (the one retry) a
success. It writes `trial.json` and `trial.gif` (a GIF animating that one
failure followed by one retry). **This is a scripted offline demo, not a robot
result.** Measured facts only carry the commit SHA they were measured on; the
demo output is a deterministic artifact of the scripted responses, not a
performance measurement.

## Tests

`tests/test_agent_*.py` is deterministic, offline, headless, and fast. It covers:

- planner validation for every rejection rule and all named skills;
- judge parsing, with malformed responses treated as failures;
- the gate on joint-limit and workspace violations, and that a rejected plan
  executes nothing;
- the loop for success-first-try, failure-then-success, failure-then-failure
  (one retry only), malformed LLM output, malformed judge output, and gate
  rejection with zero commands;
- trial-log shape and JSON round trip;
- the Gemini adapter with a mocked transport, and that the disabled default
  raises;
- the offline demo (trial log + multi-frame GIF);
- a socket/`urllib` tripwire proving the loop and demo never open a connection.

`tests/test_sim_skill_executor.py` covers the `SimBackend` adapter on the
push-then-grasp scene: the three advertised skill names, previews that leave the
book pose, joints, and time unchanged and issue no command, measured
success/failure mapping (including an unreachable IK), the absent `place` skill,
unknown and tuple-only parameters failing closed, image capture from both
cameras, a full one-call failure-then-retry, gate rejection of a `place` step and
an unreachable parameter with zero commands and no motion, measured book lift
matching the verdict, determinism of the retry path, and a network tripwire.

The simulated demo itself is not run by `pytest` beyond the loop assertions
above (it renders frames), so the full suite stays fast and headless.
