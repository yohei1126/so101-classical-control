"""Common conditions of the layout39 sponge-to-paper comparison (Issue #36).

The Applied2 comparison of the Applied1 ACT policy with classical control only
means something if both sides ran under the same, recorded conditions. This
module loads the single condition file, ``data/layout39_conditions.json``, and
validates it.

The file follows three rules, and :func:`validate_conditions` enforces them:

* Every non-null value has a source in the ``sources`` table. A source is a path
  in this repository, a PR or Issue, or a public document. A source entry covers
  its own path and everything below it.
* Every value without a source stays ``null`` and has a ``pending`` entry with
  the status ``保留`` (pending) and a reason. The validator reports each one; it
  never fills a value in.
* A ``pending`` entry must point at a value that is still ``null``. Filling a
  value without removing its entry is an error.

Nothing here reads the real robot or the Applied1 results.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

#: Status text that marks a value as pending (保留).
PENDING_STATUS: Final[str] = "保留"
#: Schema tag of the condition file.
CONDITIONS_SCHEMA_VERSION: Final[str] = "conditions/1"

PACKAGE_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
DEFAULT_CONDITIONS_PATH: Final[Path] = (
    Path(__file__).resolve().parent / "data" / ("layout39_conditions.json")
)

#: Top-level keys that are metadata, not condition values.
_META_KEYS: Final[frozenset[str]] = frozenset({"schema_version", "sources", "pending"})

#: Value paths the file must contain (as a value or as an explicit ``null``).
REQUIRED_PATHS: Final[tuple[str, ...]] = (
    "task.id",
    "task.layout",
    "layout_geometry.real_sponge_paper_placement",
    "initial_pose.sim_joint_positions_rad",
    "initial_pose.real_joint_positions_rad",
    "goal.description",
    "goal.sim_success",
    "goal.real_success",
    "time_limit_s",
    "control.sim_frame_dt_s",
    "control.sim_model_timestep_s",
    "control.real_hz",
    "mjcf.path",
    "calibration.sim_reference",
    "calibration.real_reference",
    "policy.act.name",
    "policy.act.retrain",
)

#: Numeric values that must be finite and positive when they are not pending.
_POSITIVE_PATHS: Final[tuple[str, ...]] = (
    "time_limit_s",
    "control.sim_frame_dt_s",
    "control.sim_model_timestep_s",
    "control.real_hz",
)


@dataclass(frozen=True)
class PendingItem:
    """One condition value that is still pending (保留)."""

    path: str
    reason: str


@dataclass(frozen=True)
class ConditionReport:
    """Result of :func:`validate_conditions`.

    ``errors`` are structural problems (an unsourced value, a missing entry). A
    file with errors is invalid. ``pending`` lists the values still marked 保留;
    a file with pending values and no errors is valid but incomplete.
    """

    errors: tuple[str, ...] = field(default_factory=tuple)
    pending: tuple[PendingItem, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        """Whether the file has no structural error."""
        return not self.errors

    @property
    def complete(self) -> bool:
        """Whether the file is valid and nothing is pending."""
        return self.ok and not self.pending


def load_conditions(path: str | Path | None = None) -> dict[str, Any]:
    """Load a condition file (default: the layout39 file shipped in the package)."""
    source = Path(path) if path is not None else DEFAULT_CONDITIONS_PATH
    with source.open(encoding="utf-8") as handle:
        loaded = json.load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"{source}: top level must be a JSON object")
    return loaded


def file_sha256(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file's bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_mjcf_path(conditions: Mapping[str, Any]) -> Path:
    """Return the absolute MJCF path named by ``mjcf.path`` (package-root relative)."""
    relative = lookup(conditions, "mjcf.path")
    if not isinstance(relative, str):
        raise ValueError("mjcf.path must be a string")
    candidate = Path(relative)
    return candidate if candidate.is_absolute() else PACKAGE_ROOT / candidate


def lookup(conditions: Mapping[str, Any], path: str) -> Any:
    """Return the value at a dotted path; raise ``KeyError`` if a key is missing."""
    node: Any = conditions
    for key in path.split("."):
        if not isinstance(node, Mapping) or key not in node:
            raise KeyError(path)
        node = node[key]
    return node


def _leaves(node: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Yield ``(dotted_path, value)`` for every leaf; lists and ``null`` are leaves."""
    if isinstance(node, Mapping):
        for key, value in node.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            yield from _leaves(value, child)
    else:
        yield prefix, node


def _value_leaves(conditions: Mapping[str, Any]) -> dict[str, Any]:
    leaves: dict[str, Any] = {}
    for key, value in conditions.items():
        if key in _META_KEYS:
            continue
        leaves.update(_leaves(value, str(key)))
    return leaves


def _covers(source_path: str, leaf_path: str) -> bool:
    return leaf_path == source_path or leaf_path.startswith(source_path + ".")


def _has_source(leaf_path: str, sources: Mapping[str, Any]) -> bool:
    return any(
        _covers(source_path, leaf_path) and isinstance(text, str) and text.strip()
        for source_path, text in sources.items()
    )


def validate_conditions(conditions: Mapping[str, Any]) -> ConditionReport:
    """Validate a condition mapping and report its pending (保留) values."""
    errors: list[str] = []
    pending_items: list[PendingItem] = []

    if conditions.get("schema_version") != CONDITIONS_SCHEMA_VERSION:
        errors.append(f"schema_version must be {CONDITIONS_SCHEMA_VERSION!r}")

    leaves = _value_leaves(conditions)
    for required in REQUIRED_PATHS:
        if not any(_covers(required, leaf) for leaf in leaves):
            errors.append(f"missing required value: {required}")

    sources = conditions.get("sources", {})
    if not isinstance(sources, Mapping):
        errors.append("sources must be an object")
        sources = {}
    pending_raw = conditions.get("pending", [])
    if not isinstance(pending_raw, list):
        errors.append("pending must be a list")
        pending_raw = []

    pending_paths: set[str] = set()
    for entry in pending_raw:
        if not isinstance(entry, Mapping):
            errors.append(f"pending entry is not an object: {entry!r}")
            continue
        path = entry.get("path")
        reason = entry.get("reason")
        if not isinstance(path, str) or not path:
            errors.append(f"pending entry without a path: {entry!r}")
            continue
        if entry.get("status") != PENDING_STATUS:
            errors.append(f"pending entry {path}: status must be {PENDING_STATUS!r}")
        if not isinstance(reason, str) or not reason.strip():
            errors.append(f"pending entry {path}: a reason is required")
            continue
        if path in pending_paths:
            errors.append(f"pending entry {path} is listed twice")
        pending_paths.add(path)
        if path not in leaves:
            errors.append(f"pending entry {path} does not point at a value in the file")
        elif leaves[path] is not None:
            errors.append(f"pending entry {path} is filled in; remove the entry or set null")
        else:
            pending_items.append(PendingItem(path=path, reason=reason))

    for path, value in leaves.items():
        if value is None:
            if path not in pending_paths:
                errors.append(f"{path} is null but has no pending (保留) entry")
        elif not _has_source(path, sources):
            errors.append(f"{path} has a value but no source")

    live_paths = {path for path, value in leaves.items() if value is not None}
    for source_path in sources:
        if not any(_covers(source_path, leaf) for leaf in live_paths):
            errors.append(f"source {source_path} does not cover any value in the file")

    for path in _POSITIVE_PATHS:
        value = leaves.get(path)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int | float):
            errors.append(f"{path} must be a number")
        elif not math.isfinite(value) or value <= 0:
            errors.append(f"{path} must be finite and positive")

    return ConditionReport(errors=tuple(errors), pending=tuple(pending_items))
