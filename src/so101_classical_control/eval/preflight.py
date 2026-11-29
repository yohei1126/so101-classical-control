"""Deterministic preflight checks for the ACT vs classical-control comparison.

Every check here exists because the incident it cites is recorded in this
repository (a PR, an Issue, or a commit). A check without a recorded incident
is not added. Checks return :class:`CheckResult` values and never raise for a
bad run; a check that cannot decide because a fact is missing returns
``PENDING`` instead of guessing.

Incidents covered:

``joint_limits.range``
    PR #32 (fk_sweep settled 6.13e-6 to 2.60e-4 rad past ``jnt_range``, found on
    the Issue #30 run) and PR #31 (a top-down grasp needed ``wrist_flex`` about
    1.673 rad against the 1.658 rad limit). Inclusive check against the MJCF
    ``jnt_range``, with no tolerance.
``joint_limits.targets``
    PR #31 and PR #32: commanding exact ``ctrlrange`` endpoints let the MuJoCo
    soft limit settle past ``jnt_range``. MuJoCo runs must command targets inset
    from the limits by :data:`SOFT_LIMIT_INSET_RAD`.
``mjcf.loads``
    Issue #33: ``docs/crosscheck/crosscheck_scene.xml`` did not load because
    ``meshdir`` was missing.
``calibration.not_stale``
    PRs #28 and #29: moving ``top_cam`` changed its pose by 332 to 338 mm and 33
    to 37 degrees, so results computed on the old scene went stale (a committed
    summary no longer matched its regeneration).
``video.frames_match_steps``
    PR #32: every rendered mp4 was a 9729-byte clip of the initial pose; the
    frame count did not match the logged trajectory.
``comparable.*``
    Issue #24 (a different model source is reported as "different model", not
    pass/fail), PRs #28 and #29 (a changed scene changes results), and Issue #35
    (the same test gave 1.58e-9 on macOS and passed on Linux, so results differ
    between platforms).

Not covered, on purpose: rad/deg and sign mismatches, and a control-period vs
action-chunk mismatch. Nothing in this repository records such an incident.

Feasibility checks (not incident-based rules):

``dynamics.torque_within_limits``
    Computes joint velocities and accelerations by finite differences, runs
    ``mujoco.mj_inverse`` at each step, and compares ``qfrc_inverse`` against
    actuator limits read from the MJCF. Reports ``PENDING`` (保留) when the
    MJCF defines no torque limit for a joint.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from .conditions import PENDING_STATUS, validate_conditions

#: Margin, radians, that a MuJoCo run keeps between a commanded target and a
#: joint limit. This is the value PR #32 introduced as FK_SWEEP_ENDPOINT_INSET in
#: sim/l03_demo.py. Reason: observed soft-limit overshoot was 6.13e-6 to 2.60e-4
#: rad, and the ctrlrange vs jnt_range mismatch is about 3.7e-6 rad, so 1e-3 rad
#: is larger than both. It makes the check stricter, not looser.
SOFT_LIMIT_INSET_RAD: Final[float] = 1e-3

MUJOCO_ENVIRONMENTS: Final[tuple[str, ...]] = ("mujoco_mps", "mujoco_gpu")

DYNAMICS_SOURCE: Final[str] = (
    "feasibility check (not an incident-based rule): MuJoCo mj_inverse against MJCF actuator limits"
)

JointLimits = Mapping[str, tuple[float, float]]


class Status(StrEnum):
    """Outcome of one check."""

    PASS = "pass"
    FAIL = "fail"
    PENDING = "pending"  # a needed fact is missing (保留); the check could not decide
    SKIPPED = "skipped"  # the check does not apply to this run


@dataclass(frozen=True)
class CheckResult:
    """One check outcome, with the incident that justifies the check."""

    check_id: str
    status: Status
    message: str
    source: str

    @property
    def failed(self) -> bool:
        """Whether this result is a failure."""
        return self.status is Status.FAIL


def joint_limits_from_mjcf(path: str | Path) -> dict[str, tuple[float, float]]:
    """Return ``jnt_range`` of every limited hinge or slide joint in an MJCF file."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(path))
    limits: dict[str, tuple[float, float]] = {}
    for index in range(model.njnt):
        if not model.jnt_limited[index]:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, index)
        low, high = model.jnt_range[index]
        limits[name] = (float(low), float(high))
    return limits


def _series(values: Sequence[Any]) -> list[float]:
    """Convert a series to floats; a non-numeric cell becomes NaN so the check fails on it."""
    converted: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int | float):
            converted.append(math.nan)
        else:
            converted.append(float(value))
    return converted


def check_joint_positions_in_range(
    limits: JointLimits, positions_rad: Mapping[str, Sequence[float]]
) -> CheckResult:
    """Every recorded joint position lies inside ``jnt_range``, inclusive, no tolerance."""
    source = "PR #32 (overshoot past jnt_range), PR #31 (wrist_flex 1.673 rad vs 1.658 rad limit)"
    if not any(len(series) for series in positions_rad.values()):
        return CheckResult("joint_limits.range", Status.SKIPPED, "no positions to check", source)
    problems: list[str] = []
    for joint, series in positions_rad.items():
        if joint not in limits:
            problems.append(f"{joint}: no limit in the MJCF")
            continue
        low, high = limits[joint]
        for step, value in enumerate(_series(series)):
            if not (low <= value <= high):  # also false for NaN
                problems.append(f"{joint}[{step}]={value!r} outside [{low}, {high}] rad")
                break
    if problems:
        return CheckResult("joint_limits.range", Status.FAIL, "; ".join(problems), source)
    return CheckResult("joint_limits.range", Status.PASS, "all positions inside jnt_range", source)


def check_commanded_targets(
    limits: JointLimits,
    targets_rad: Mapping[str, Sequence[float]],
    environment: str,
) -> CheckResult:
    """Commanded targets stay inside ``jnt_range``; MuJoCo runs also keep the soft-limit inset."""
    source = "PR #31 (unreachable target), PR #32 (soft-limit overshoot at exact endpoints)"
    inset = SOFT_LIMIT_INSET_RAD if environment in MUJOCO_ENVIRONMENTS else 0.0
    if not any(len(series) for series in targets_rad.values()):
        return CheckResult("joint_limits.targets", Status.SKIPPED, "no targets to check", source)
    problems: list[str] = []
    for joint, series in targets_rad.items():
        if joint not in limits:
            problems.append(f"{joint}: no limit in the MJCF")
            continue
        low, high = limits[joint]
        for step, value in enumerate(_series(series)):
            if not (low + inset <= value <= high - inset):
                problems.append(
                    f"{joint}[{step}]={value!r} outside [{low + inset}, {high - inset}] rad"
                )
                break
    if problems:
        return CheckResult("joint_limits.targets", Status.FAIL, "; ".join(problems), source)
    margin = f"with the {inset} rad inset" if inset else "no inset (real robot)"
    return CheckResult(
        "joint_limits.targets", Status.PASS, f"all targets inside jnt_range, {margin}", source
    )


def check_mjcf_loads(mjcf_path: str | Path) -> CheckResult:
    """The MJCF named by the conditions loads in MuJoCo."""
    source = "Issue #33 (crosscheck_scene.xml did not load: missing meshdir)"
    path = Path(mjcf_path)
    if not path.is_file():
        return CheckResult("mjcf.loads", Status.FAIL, f"{path} does not exist", source)
    try:
        import mujoco

        mujoco.MjModel.from_xml_path(str(path.resolve()))
    except Exception as error:  # MuJoCo raises a bare ValueError with the file error text
        return CheckResult("mjcf.loads", Status.FAIL, f"{path} does not load: {error}", source)
    return CheckResult("mjcf.loads", Status.PASS, f"{path} loads", source)


def check_calibration_not_stale(record: Mapping[str, Any]) -> CheckResult:
    """A simulation calibration must have been computed against the MJCF the run used."""
    source = "PR #28 and PR #29 (scene change moved top_cam 332-338 mm / 33-37 deg)"
    check_id = "calibration.not_stale"
    if record["environment"] not in MUJOCO_ENVIRONMENTS:
        return CheckResult(
            check_id, Status.SKIPPED, "calibration is not tied to an MJCF here", source
        )
    calibration = record["artifacts"]["calibration"]
    mjcf = record["artifacts"]["mjcf"]
    if calibration["sha256"] is None:
        return CheckResult(check_id, Status.SKIPPED, "no calibration used", source)
    bound = record["calibration_bound_mjcf_sha256"]
    if bound is None or mjcf["sha256"] is None:
        return CheckResult(
            check_id,
            Status.PENDING,
            f"{PENDING_STATUS}: the MJCF hash the calibration was computed against is not recorded",
            source,
        )
    if bound != mjcf["sha256"]:
        return CheckResult(
            check_id,
            Status.FAIL,
            f"calibration was computed on MJCF {bound[:12]}, run used {mjcf['sha256'][:12]}",
            source,
        )
    return CheckResult(check_id, Status.PASS, "calibration matches the MJCF used", source)


def check_video_matches_steps(record: Mapping[str, Any]) -> CheckResult:
    """A run that reports both counts must have one video frame per logged step."""
    source = "PR #32 (every mp4 was the 9729-byte initial pose, not the trajectory)"
    steps = record["metrics"]["logged_steps"]
    frames = record["metrics"]["video_frames"]
    if steps is None or frames is None:
        return CheckResult("video.frames_match_steps", Status.SKIPPED, "no video reported", source)
    if steps != frames:
        return CheckResult(
            "video.frames_match_steps",
            Status.FAIL,
            f"{frames} video frames for {steps} logged steps",
            source,
        )
    return CheckResult("video.frames_match_steps", Status.PASS, f"{frames} frames", source)


def _load_mjcf_model(model_or_path: str | Path | Any) -> Any:
    import mujoco

    if isinstance(model_or_path, mujoco.MjModel):
        return model_or_path
    return mujoco.MjModel.from_xml_path(str(Path(model_or_path).resolve()))


def _joint_addresses(model: Any, joint_names: Sequence[str]) -> dict[str, tuple[int, int]]:
    """Return ``{joint_name: (qpos_adr, dof_adr)}`` for 1-DOF joints in ``model``."""
    import mujoco

    one_dof = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    addresses: dict[str, tuple[int, int]] = {}
    for name in joint_names:
        jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jnt_id == -1:
            raise KeyError(f"unknown joint {name!r} in MJCF")
        if int(model.jnt_type[jnt_id]) not in one_dof:
            raise ValueError(f"joint {name!r} is not a 1-DOF hinge or slide joint")
        addresses[name] = (int(model.jnt_qposadr[jnt_id]), int(model.jnt_dofadr[jnt_id]))
    return addresses


def actuator_torque_limits_from_mjcf(
    model_or_path: str | Path | Any,
) -> dict[str, tuple[float, float] | None]:
    """Return actuator torque/force limits ``(low, high)`` per 1-DOF joint, or ``None``.

    Reads ``actuator_forcelimited`` / ``actuator_forcerange`` first, and falls back
    to ``actuator_ctrllimited`` / ``actuator_ctrlrange`` scaled by gear only for
    direct fixed-gain, zero-bias force/torque actuators. Never invents a limit.
    """
    import mujoco

    model = _load_mjcf_model(model_or_path)
    one_dof = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    limits: dict[str, tuple[float, float] | None] = {}
    for jnt_id in range(model.njnt):
        if int(model.jnt_type[jnt_id]) not in one_dof:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jnt_id)
        if name is None:
            continue
        jnt_limit: tuple[float, float] | None = None
        for act_id in range(model.nu):
            if (
                int(model.actuator_trntype[act_id]) != int(mujoco.mjtTrn.mjTRN_JOINT)
                or int(model.actuator_trnid[act_id, 0]) != jnt_id
            ):
                continue
            act_limit: tuple[float, float] | None = None
            if model.actuator_forcelimited[act_id]:
                low, high = model.actuator_forcerange[act_id]
                act_limit = (float(low), float(high))
            elif (
                int(model.actuator_gaintype[act_id]) == int(mujoco.mjtGain.mjGAIN_FIXED)
                and int(model.actuator_biastype[act_id]) == int(mujoco.mjtBias.mjBIAS_NONE)
                and model.actuator_ctrllimited[act_id]
            ):
                gear = float(model.actuator_gear[act_id, 0])
                c_low, c_high = model.actuator_ctrlrange[act_id]
                t_low, t_high = gear * float(c_low), gear * float(c_high)
                act_limit = (min(t_low, t_high), max(t_low, t_high))
            if act_limit is not None:
                if jnt_limit is None:
                    jnt_limit = act_limit
                else:
                    jnt_limit = (max(jnt_limit[0], act_limit[0]), min(jnt_limit[1], act_limit[1]))
        limits[name] = jnt_limit
    return limits


@contextmanager
def _disabled_contact(model: Any) -> Iterator[None]:
    """Temporarily disable MuJoCo contacts and always restore ``model.opt.disableflags``."""
    import mujoco

    saved_flags = int(model.opt.disableflags)
    model.opt.disableflags = saved_flags | int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    try:
        yield
    finally:
        model.opt.disableflags = saved_flags


def _lagrange_second_derivative(t_pts: Any, y_pts: Any, t_eval: float) -> Any:
    """Return the second derivative of the Lagrange interpolant through ``t_pts``."""
    import numpy as np

    n_pts = len(t_pts)
    result = np.zeros(y_pts.shape[1], dtype=float)
    for j in range(n_pts):
        others = [m for m in range(n_pts) if m != j]
        denom = 1.0
        for m in others:
            denom *= float(t_pts[j] - t_pts[m])
        # Second derivative of prod_{m != j} (t - t_m):
        # 2 * sum_{p < r in others} prod_{m != j,p,r} (t - t_m).
        # For n_pts == 3 (1 factor left) this is 2; for n_pts == 4 it is 2 * sum(t_eval - t_m).
        if n_pts == 3:
            numer = 2.0
        else:
            numer = 2.0 * sum(t_eval - float(t_pts[m]) for m in others)
        result += (numer / denom) * y_pts[j]
    return result


def _trajectory_kinematics(q_mat: Any, t: Any) -> tuple[Any, Any]:
    """Compute finite-difference ``(qdot, qddot)`` without halving cubic endpoint acceleration."""
    import numpy as np

    n_steps = q_mat.shape[0]
    if n_steps == 1:
        return np.zeros_like(q_mat), np.zeros_like(q_mat)
    if n_steps == 2:
        return np.gradient(q_mat, t, axis=0, edge_order=1), np.zeros_like(q_mat)

    qdot = np.gradient(q_mat, t, axis=0, edge_order=2)
    qddot = np.zeros_like(q_mat)
    for i in range(1, n_steps - 1):
        qddot[i] = _lagrange_second_derivative(t[i - 1 : i + 2], q_mat[i - 1 : i + 2], float(t[i]))
    if n_steps == 3:
        qddot[0] = qddot[1]
        qddot[2] = qddot[1]
    else:
        qddot[0] = _lagrange_second_derivative(t[:4], q_mat[:4], float(t[0]))
        qddot[-1] = _lagrange_second_derivative(t[-4:], q_mat[-4:], float(t[-1]))
    return qdot, qddot


def gravity_torque(
    model_or_path: str | Path | Any,
    q_rad: Mapping[str, float],
) -> dict[str, float]:
    """Return the gravity torque ``g(q)`` via ``mj_inverse`` with zero velocity and acceleration.

    Contact constraints are temporarily disabled so arbitrary poses return pure
    gravity torque without desk or self-collision penalty forces.
    """
    import mujoco

    model = _load_mjcf_model(model_or_path)
    addresses = _joint_addresses(model, list(q_rad.keys()))
    data = mujoco.MjData(model)
    for name, value in q_rad.items():
        if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(
            float(value)
        ):
            raise ValueError(f"joint angle for {name!r} must be a finite number, got {value!r}")
        qpos_adr, _ = addresses[name]
        data.qpos[qpos_adr] = float(value)
    with _disabled_contact(model):
        mujoco.mj_inverse(model, data)
    return {name: float(data.qfrc_inverse[dof_adr]) for name, (_, dof_adr) in addresses.items()}


def check_torque_within_limits(
    mjcf_path_or_model: str | Path | Any,
    positions_rad: Mapping[str, Sequence[float]],
    *,
    dt_s: float | None = None,
    timestamps_s: Sequence[float] | None = None,
) -> CheckResult:
    """Feasibility check: inverse-dynamics torques stay within MJCF actuator limits."""
    import mujoco
    import numpy as np

    check_id = "dynamics.torque_within_limits"
    source = DYNAMICS_SOURCE
    if not positions_rad or not any(len(series) for series in positions_rad.values()):
        return CheckResult(check_id, Status.SKIPPED, "no trajectory positions to check", source)

    joint_names = list(positions_rad.keys())
    lengths = {len(positions_rad[name]) for name in joint_names}
    if len(lengths) != 1:
        return CheckResult(
            check_id, Status.FAIL, "all joint series in trajectory must have equal length", source
        )
    n_steps = next(iter(lengths))

    if dt_s is not None and timestamps_s is not None:
        return CheckResult(
            check_id, Status.FAIL, "specify either dt_s or timestamps_s, not both", source
        )
    if dt_s is None and timestamps_s is None:
        return CheckResult(
            check_id,
            Status.PENDING,
            f"{PENDING_STATUS}: trajectory has no dt or timestamps for inverse dynamics",
            source,
        )

    if dt_s is not None:
        if (
            isinstance(dt_s, bool)
            or not isinstance(dt_s, int | float)
            or not math.isfinite(float(dt_s))
            or float(dt_s) <= 0.0
        ):
            return CheckResult(
                check_id, Status.FAIL, f"dt_s must be positive, got {dt_s!r}", source
            )
        t = np.arange(n_steps, dtype=float) * float(dt_s)
    else:
        assert timestamps_s is not None
        ts = _series(timestamps_s)
        if len(ts) != n_steps or any(not math.isfinite(v) for v in ts):
            return CheckResult(
                check_id,
                Status.FAIL,
                "timestamps_s must be finite and match trajectory length",
                source,
            )
        if any(ts[i + 1] <= ts[i] for i in range(len(ts) - 1)):
            return CheckResult(
                check_id, Status.FAIL, "timestamps_s must be strictly increasing", source
            )
        t = np.asarray(ts, dtype=float)

    q_cols = [_series(positions_rad[name]) for name in joint_names]
    q_mat = np.column_stack(q_cols)
    if not np.all(np.isfinite(q_mat)):
        return CheckResult(
            check_id, Status.FAIL, "trajectory contains non-finite positions", source
        )

    qdot, qddot = _trajectory_kinematics(q_mat, t)

    model = _load_mjcf_model(mjcf_path_or_model)
    try:
        addresses = _joint_addresses(model, joint_names)
    except (KeyError, ValueError) as error:
        return CheckResult(check_id, Status.FAIL, str(error), source)

    limits = actuator_torque_limits_from_mjcf(model)
    missing_limits = [name for name in joint_names if limits.get(name) is None]
    limited_joints = [
        (idx, name) for idx, name in enumerate(joint_names) if limits.get(name) is not None
    ]

    data = mujoco.MjData(model)
    worst: tuple[float, str, int, float, float, float] | None = None

    with _disabled_contact(model):
        for step in range(n_steps):
            for j_idx, name in enumerate(joint_names):
                qpos_adr, dof_adr = addresses[name]
                data.qpos[qpos_adr] = float(q_mat[step, j_idx])
                data.qvel[dof_adr] = float(qdot[step, j_idx])
                data.qacc[dof_adr] = float(qddot[step, j_idx])
            mujoco.mj_inverse(model, data)
            for _, name in limited_joints:
                _, dof_adr = addresses[name]
                tau = float(data.qfrc_inverse[dof_adr])
                limit = limits[name]
                assert limit is not None
                low, high = limit
                margin = min(tau - low, high - tau)
                if worst is None or margin < worst[0]:
                    worst = (margin, name, step, tau, low, high)

    if worst is not None and worst[0] < 0.0:
        margin, name, step, tau, low, high = worst
        return CheckResult(
            check_id,
            Status.FAIL,
            f"worst joint {name} at step {step}: torque {tau:.4f} N*m outside "
            f"[{low:.4f}, {high:.4f}] (margin {margin:.4f} N*m)",
            source,
        )
    if missing_limits:
        return CheckResult(
            check_id,
            Status.PENDING,
            f"{PENDING_STATUS}: no actuator torque limit in MJCF for {', '.join(missing_limits)}",
            source,
        )
    assert worst is not None
    margin, name, step, _, _, _ = worst
    return CheckResult(
        check_id,
        Status.PASS,
        f"all torques within limits; worst joint {name} at step {step} (margin {margin:.4f} N*m)",
        source,
    )


def check_run(
    record: Mapping[str, Any],
    *,
    positions_rad: Mapping[str, Sequence[float]] | None = None,
    targets_rad: Mapping[str, Sequence[float]] | None = None,
    dynamics_positions_rad: Mapping[str, Sequence[float]] | None = None,
    dt_s: float | None = None,
    timestamps_s: Sequence[float] | None = None,
) -> list[CheckResult]:
    """Run every single-run check that the given inputs allow."""
    results = [check_video_matches_steps(record), check_calibration_not_stale(record)]
    path = record["artifacts"]["mjcf"]["path"]
    if path is None:
        return results
    results.insert(0, check_mjcf_loads(path))
    if results[0].failed:
        return results
    limits = joint_limits_from_mjcf(path)
    if positions_rad is not None:
        results.append(check_joint_positions_in_range(limits, positions_rad))
    if targets_rad is not None:
        results.append(check_commanded_targets(limits, targets_rad, record["environment"]))
    if dynamics_positions_rad is not None:
        results.append(
            check_torque_within_limits(
                path, dynamics_positions_rad, dt_s=dt_s, timestamps_s=timestamps_s
            )
        )
    return results


def _hash_pair(
    a: Mapping[str, Any], b: Mapping[str, Any], slot: str, check_id: str, source: str
) -> CheckResult:
    left = a["artifacts"][slot]["sha256"]
    right = b["artifacts"][slot]["sha256"]
    if left is None and right is None:
        return CheckResult(check_id, Status.SKIPPED, f"neither run has a {slot}", source)
    if left is None or right is None:
        return CheckResult(
            check_id, Status.SKIPPED, f"only one run has a {slot}; nothing to compare", source
        )
    if left != right:
        return CheckResult(
            check_id,
            Status.FAIL,
            f"not comparable: {slot} differs ({left[:12]} vs {right[:12]})",
            source,
        )
    return CheckResult(check_id, Status.PASS, f"same {slot}", source)


def check_runs_comparable(
    a: Mapping[str, Any],
    b: Mapping[str, Any],
    conditions: Mapping[str, Any] | None = None,
) -> list[CheckResult]:
    """Decide whether two run records may be compared.

    A ``FAIL`` means "not comparable", reported as such rather than as a better
    or worse result (Issue #24). ``PENDING`` means a needed fact is missing.
    """
    results: list[CheckResult] = []
    source = "Issue #24 (different model is not pass/fail), PRs #28/#29 (scene change)"

    if a["task"] != b["task"]:
        results.append(
            CheckResult(
                "comparable.task",
                Status.FAIL,
                f"not comparable: {a['task']} vs {b['task']}",
                source,
            )
        )
    else:
        results.append(CheckResult("comparable.task", Status.PASS, "same task and layout", source))

    left_cond = a["artifacts"]["condition"]["sha256"]
    right_cond = b["artifacts"]["condition"]["sha256"]
    if left_cond is None or right_cond is None:
        results.append(
            CheckResult(
                "comparable.condition",
                Status.PENDING,
                f"{PENDING_STATUS}: a run has no condition-file hash, so equal conditions cannot "
                "be verified",
                source,
            )
        )
    else:
        results.append(_hash_pair(a, b, "condition", "comparable.condition", source))

    if a["environment"] != b["environment"]:
        results.append(
            CheckResult(
                "comparable.environment",
                Status.FAIL,
                f"not comparable: {a['environment']} vs {b['environment']}",
                "Issue #35 (results differ between platforms), Issue #24",
            )
        )
    else:
        results.append(
            CheckResult(
                "comparable.environment",
                Status.PASS,
                f"both {a['environment']}",
                "Issue #35 (results differ between platforms), Issue #24",
            )
        )

    results.append(_hash_pair(a, b, "mjcf", "comparable.mjcf", source))
    results.append(_hash_pair(a, b, "calibration", "comparable.calibration", source))

    if conditions is not None:
        report = validate_conditions(conditions)
        # Not an incident rule: it surfaces the condition-file validator (pending values
        # are reported, never filled in), as required by Issue #36.
        report_source = "Issue #36 (unsourced or pending condition values must be reported)"
        if not report.ok:
            results.append(
                CheckResult(
                    "comparable.conditions_valid",
                    Status.FAIL,
                    "; ".join(report.errors),
                    report_source,
                )
            )
        elif report.pending:
            listed = ", ".join(item.path for item in report.pending)
            results.append(
                CheckResult(
                    "comparable.conditions_complete",
                    Status.PENDING,
                    f"{PENDING_STATUS}: condition values still pending: {listed}",
                    report_source,
                )
            )
        else:
            results.append(
                CheckResult(
                    "comparable.conditions_complete", Status.PASS, "no pending values", source
                )
            )
    return results


def overall_status(results: Sequence[CheckResult]) -> Status:
    """``FAIL`` if any check failed, else ``PENDING`` if any is pending.

    Otherwise ``PASS`` if at least one check passed, and ``SKIPPED`` when no check
    decided anything (so an empty run is never reported as a pass).
    """
    statuses = {result.status for result in results}
    if Status.FAIL in statuses:
        return Status.FAIL
    if Status.PENDING in statuses:
        return Status.PENDING
    if Status.PASS in statuses:
        return Status.PASS
    return Status.SKIPPED
