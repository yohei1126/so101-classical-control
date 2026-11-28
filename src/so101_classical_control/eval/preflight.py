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
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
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


def check_run(
    record: Mapping[str, Any],
    *,
    positions_rad: Mapping[str, Sequence[float]] | None = None,
    targets_rad: Mapping[str, Sequence[float]] | None = None,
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
