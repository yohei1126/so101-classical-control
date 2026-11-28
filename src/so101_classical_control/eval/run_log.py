"""One JSON record per run, with one schema for ACT and classical-control runs.

Both runners call :func:`build_record` and :func:`write_record`. A record holds:

* the SHA-256 of the artifacts the run used (``policy``, ``condition``,
  ``mjcf``, ``calibration``). Every slot is either a file that exists and is
  hashed, or an explicit "not available" with a reason. A slot is never silently
  empty.
* the environment: ``mujoco_mps``, ``mujoco_gpu``, or ``so101_real``.
* the metrics, exactly as the caller passed them. This module never computes,
  rounds, defaults, or fabricates a metric value; an unreported metric is
  ``null``.
* a UTC timestamp and a run id.

The same schema also holds results imported later from outside this repository
(see :mod:`so101_classical_control.eval.act_import`). An imported record sets
``source.kind`` to ``"imported"`` and gives a reason for every artifact it
cannot hash.
"""

from __future__ import annotations

import json
import math
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from .conditions import file_sha256, load_conditions, lookup

RUN_RECORD_SCHEMA_VERSION: Final[str] = "run-record/1"

ENVIRONMENTS: Final[tuple[str, ...]] = ("mujoco_mps", "mujoco_gpu", "so101_real")
RUNNER_KINDS: Final[tuple[str, ...]] = ("act", "classical")
ARTIFACT_SLOTS: Final[tuple[str, ...]] = ("policy", "condition", "mjcf", "calibration")

#: Metric fields. ``success`` and ``completion_time_s`` are keys of
#: ``pick_and_place_outcome.txt`` (sim/l03_demo.py, PR #31); the two final positions
#: are its ``sponge_final_x/y/z`` and ``paper_x/y/z`` lines as 3-vectors.
#: ``logged_steps`` and ``video_frames`` exist for the PR #32 check. ``extra``
#: holds named values the caller needs beyond these (for example the real-robot
#: metrics of the Applied1 evaluation, whose names are not yet known here).
METRIC_FIELDS: Final[tuple[str, ...]] = (
    "success",
    "completion_time_s",
    "final_sponge_position_m",
    "final_paper_position_m",
    "logged_steps",
    "video_frames",
    "notes",
    "extra",
)

_SHA256_RE: Final = re.compile(r"^[0-9a-f]{64}$")
_TIMESTAMP_RE: Final = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


@dataclass(frozen=True)
class Unavailable:
    """An artifact slot that has no file, with the reason why."""

    reason: str


def _slot(artifact: Path | str | Unavailable) -> dict[str, Any]:
    if isinstance(artifact, Unavailable):
        if not artifact.reason.strip():
            raise ValueError("an unavailable artifact needs a reason")
        return {"path": None, "sha256": None, "reason": artifact.reason}
    path = Path(artifact)
    return {"path": str(path), "sha256": file_sha256(path), "reason": None}


def _metrics(supplied: Mapping[str, Any]) -> dict[str, Any]:
    unknown = sorted(set(supplied) - set(METRIC_FIELDS))
    if unknown:
        raise ValueError(f"unknown metric fields {unknown}; put new names under 'extra'")
    # Copy only; no value is computed or defaulted. Unreported fields stay null.
    return {name: supplied.get(name) for name in METRIC_FIELDS}


def utc_timestamp(now: datetime | None = None) -> str:
    """Return a UTC timestamp like ``2026-11-28T10:00:00Z``."""
    moment = (now or datetime.now(UTC)).astimezone(UTC)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def build_record(
    *,
    environment: str,
    runner_kind: str,
    runner_name: str,
    artifacts: Mapping[str, Path | str | Unavailable],
    metrics: Mapping[str, Any],
    task: Mapping[str, str] | None = None,
    control_hz: float | None = None,
    calibration_bound_mjcf_sha256: str | None = None,
    timestamp_utc: str | None = None,
    run_id: str | None = None,
    imported_from: str | None = None,
) -> dict[str, Any]:
    """Build one run record.

    ``artifacts`` must name all four slots in :data:`ARTIFACT_SLOTS`. Each is a
    path (hashed here) or :class:`Unavailable`. ``task`` (``id`` and ``layout``)
    is read from the condition file when that slot is a path; otherwise the
    caller must pass it. ``calibration_bound_mjcf_sha256`` is the SHA-256 of the
    MJCF that the calibration was computed against, when the caller knows it
    (used by the stale-calibration check). ``metrics`` values are stored as
    given.
    """
    if set(artifacts) != set(ARTIFACT_SLOTS):
        raise ValueError(f"artifacts must name exactly {list(ARTIFACT_SLOTS)}")
    slots = {name: _slot(artifacts[name]) for name in ARTIFACT_SLOTS}

    if task is None:
        condition_path = artifacts["condition"]
        if isinstance(condition_path, Unavailable):
            raise ValueError("pass task when the condition artifact is unavailable")
        conditions = load_conditions(condition_path)
        task = {"id": lookup(conditions, "task.id"), "layout": lookup(conditions, "task.layout")}

    stamp = timestamp_utc or utc_timestamp()
    record: dict[str, Any] = {
        "schema_version": RUN_RECORD_SCHEMA_VERSION,
        "run_id": run_id
        or f"{environment}-{runner_kind}-{stamp.replace('-', '').replace(':', '')}"
        f"-{uuid.uuid4().hex[:8]}",
        "timestamp_utc": stamp,
        "environment": environment,
        "runner": {"kind": runner_kind, "name": runner_name},
        "task": {"id": task["id"], "layout": task["layout"]},
        "control_hz": control_hz,
        "artifacts": slots,
        "calibration_bound_mjcf_sha256": calibration_bound_mjcf_sha256,
        "metrics": _metrics(metrics),
        "source": (
            {"kind": "native", "origin": None}
            if imported_from is None
            else {"kind": "imported", "origin": imported_from}
        ),
    }
    errors = validate_record(record)
    if errors:
        raise ValueError("invalid run record: " + "; ".join(errors))
    return record


def _is_utc_timestamp(text: str) -> bool:
    if not _TIMESTAMP_RE.match(text):
        return False
    try:
        datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return False
    return True


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _validate_metrics(metrics: Any) -> list[str]:
    if not isinstance(metrics, Mapping):
        return ["metrics must be an object"]
    errors: list[str] = []
    if set(metrics) != set(METRIC_FIELDS):
        errors.append(f"metrics must have exactly the fields {list(METRIC_FIELDS)}")
        return errors
    if metrics["success"] is not None and not isinstance(metrics["success"], bool):
        errors.append("metrics.success must be true, false, or null")
    for name in ("completion_time_s",):
        if metrics[name] is not None and not _is_finite_number(metrics[name]):
            errors.append(f"metrics.{name} must be a finite number or null")
    for name in ("final_sponge_position_m", "final_paper_position_m"):
        value = metrics[name]
        if value is not None and not (
            isinstance(value, list) and len(value) == 3 and all(map(_is_finite_number, value))
        ):
            errors.append(f"metrics.{name} must be null or three finite numbers (metres)")
    for name in ("logged_steps", "video_frames"):
        value = metrics[name]
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            errors.append(f"metrics.{name} must be an integer or null")
        elif value is not None and value < 0:
            errors.append(f"metrics.{name} must not be negative")
    notes = metrics["notes"]
    if notes is not None and not (
        isinstance(notes, list) and all(isinstance(n, str) for n in notes)
    ):
        errors.append("metrics.notes must be null or a list of strings")
    if metrics["extra"] is not None:
        try:
            json.dumps(metrics["extra"], allow_nan=False)
        except (TypeError, ValueError):
            errors.append("metrics.extra must be a JSON object with finite numbers only")
        else:
            if not isinstance(metrics["extra"], Mapping):
                errors.append("metrics.extra must be null or an object")
    return errors


def validate_record(record: Mapping[str, Any]) -> list[str]:
    """Return the schema errors of a run record (empty when valid)."""
    errors: list[str] = []
    if record.get("schema_version") != RUN_RECORD_SCHEMA_VERSION:
        errors.append(f"schema_version must be {RUN_RECORD_SCHEMA_VERSION!r}")
    if not isinstance(record.get("run_id"), str) or not record.get("run_id"):
        errors.append("run_id must be a non-empty string")
    stamp = record.get("timestamp_utc")
    if not isinstance(stamp, str) or not _is_utc_timestamp(stamp):
        errors.append("timestamp_utc must be a real UTC time like 2026-11-28T10:00:00Z")
    if record.get("environment") not in ENVIRONMENTS:
        errors.append(f"environment must be one of {list(ENVIRONMENTS)}")
    runner = record.get("runner")
    if not isinstance(runner, Mapping) or runner.get("kind") not in RUNNER_KINDS:
        errors.append(f"runner.kind must be one of {list(RUNNER_KINDS)}")
    elif not isinstance(runner.get("name"), str) or not runner["name"]:
        errors.append("runner.name must be a non-empty string")
    task = record.get("task")
    if not isinstance(task, Mapping) or not all(
        isinstance(task.get(key), str) and task.get(key) for key in ("id", "layout")
    ):
        errors.append("task.id and task.layout must be non-empty strings")
    hz = record.get("control_hz")
    if hz is not None and not (_is_finite_number(hz) and hz > 0):
        errors.append("control_hz must be null or a positive number")

    artifacts = record.get("artifacts")
    if not isinstance(artifacts, Mapping) or set(artifacts) != set(ARTIFACT_SLOTS):
        errors.append(f"artifacts must name exactly {list(ARTIFACT_SLOTS)}")
    else:
        for name in ARTIFACT_SLOTS:
            slot = artifacts[name]
            digest = slot.get("sha256") if isinstance(slot, Mapping) else None
            reason = slot.get("reason") if isinstance(slot, Mapping) else None
            if not isinstance(slot, Mapping) or set(slot) != {"path", "sha256", "reason"}:
                errors.append(f"artifacts.{name} must have path, sha256, reason")
            elif digest is not None:
                if not isinstance(digest, str) or not _SHA256_RE.match(digest):
                    errors.append(f"artifacts.{name}.sha256 must be 64 lowercase hex digits")
                if not isinstance(slot["path"], str) or not slot["path"]:
                    errors.append(f"artifacts.{name} has a hash but no path")
                if reason is not None:
                    errors.append(f"artifacts.{name} has a hash, so its reason must be null")
            else:
                if slot["path"] is not None:
                    errors.append(f"artifacts.{name} has a path but no hash")
                if not isinstance(reason, str) or not reason.strip():
                    errors.append(f"artifacts.{name} has no hash, so it needs a reason")

    bound = record.get("calibration_bound_mjcf_sha256")
    if bound is not None and not (isinstance(bound, str) and _SHA256_RE.match(bound)):
        errors.append("calibration_bound_mjcf_sha256 must be null or 64 lowercase hex digits")
    errors.extend(_validate_metrics(record.get("metrics")))

    source = record.get("source")
    if not isinstance(source, Mapping) or source.get("kind") not in ("native", "imported"):
        errors.append("source.kind must be 'native' or 'imported'")
    elif source["kind"] == "imported" and not (
        isinstance(source.get("origin"), str) and source["origin"]
    ):
        errors.append("an imported record needs source.origin")
    elif source["kind"] == "native" and source.get("origin") is not None:
        errors.append("a native record must have source.origin null")
    return errors


def write_record(record: Mapping[str, Any], directory: str | Path) -> Path:
    """Write ``<run_id>.json`` under ``directory``; never overwrite an existing file."""
    errors = validate_record(record)
    if errors:
        raise ValueError("invalid run record: " + "; ".join(errors))
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{record['run_id']}.json"
    with target.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return target


def load_record(path: str | Path) -> dict[str, Any]:
    """Read a run record and validate it."""
    with Path(path).open(encoding="utf-8") as handle:
        record = json.load(handle)
    errors = validate_record(record) if isinstance(record, dict) else ["not a JSON object"]
    if errors:
        raise ValueError(f"{path}: " + "; ".join(errors))
    return record
