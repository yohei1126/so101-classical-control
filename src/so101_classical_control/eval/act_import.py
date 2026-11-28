"""Import Applied1 ACT real-robot evaluation logs into run records.

The 2026-10-30 layout39 live results live outside this repository, under
``lerobot-hw/outputs/``. The evaluation folder
``outputs/real_eval_layout39_20261030`` holds checkpoint scores and renamed
videos; the machine-written per-trial files are the live logs
``outputs/logs/act_live_20261030_*.log``. Those logs do not contain a success
flag or a final sponge/paper pose. Success labels, when they exist, come from a
sidecar ``trials.json`` (see the fixture under ``tests/fixtures/act_real_eval/``).

:func:`import_act_real_eval` reads that log format and writes ordinary run
records (:mod:`so101_classical_control.eval.run_log`) with
``source.kind == "imported"``. It never computes a success flag, a duration, or
a pose that the files do not record.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

from .conditions import PENDING_STATUS, file_sha256
from .run_log import Unavailable, build_record

#: Evaluation folder (relative to the hardware workspace).
ACT_REAL_EVAL_DIR: Final[str] = "lerobot-hw/outputs/real_eval_layout39_20261030"
#: Live-log folder (relative to the hardware workspace).
ACT_REAL_LOG_DIR: Final[str] = "lerobot-hw/outputs/logs"

#: Log timestamps are wall-clock Asia/Singapore (UTC+8), as stated in
#: PhysicalAI-Applied1-202609/notes/live_act_20261030.ja.md.
LOG_TIMEZONE_OFFSET: Final[timedelta] = timedelta(hours=8)

_LOG_NAME_RE: Final = re.compile(r"act_live_(\d{8})_(\d{6})\.log$")
_DONE_RE: Final = re.compile(
    r"\[done\] steps=(?P<steps>\d+) infer_ms mean=(?P<mean>[0-9.]+) "
    r"p50=(?P<p50>[0-9.]+) max=(?P<max>[0-9.]+)"
)
_ACT_LOADED_RE: Final = re.compile(
    r"\[act\] loaded (?P<path>\S+) step=(?P<step>\S+) val_l1=(?P<val_l1>\S+) "
    r"chunk=(?P<chunk>\S+)"
)
_STATE0_RE: Final = re.compile(r"\[LIVE\] 0000 state\s+(?P<body>.*)$")
_VIDEO_RE: Final = re.compile(r"\[video\] saved (?P<path>\S+)")
_FLOATS_RE: Final = re.compile(r"[+-]?\d+(?:\.\d+)?")
_JOINTS: Final[tuple[str, ...]] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

FIELD_MAPPING: Final[dict[str, str]] = {
    "environment": "fixed: so101_real",
    "runner.kind": "fixed: act",
    "runner.name": "from the log [act] loaded path (policy file name)",
    "task.id": "fixed: sponge_to_paper_pick_and_place",
    "task.layout": "fixed: layout39",
    "source.kind": "fixed: imported",
    "source.origin": f"the live log path, under {ACT_REAL_LOG_DIR} or a given logs directory",
    "timestamp_utc": (
        "from the act_live_YYYYMMDD_HHMMSS.log filename, interpreted as "
        "Asia/Singapore (UTC+8) as stated in live_act_20261030.ja.md"
    ),
    "control_hz": "from the log [args] fps (the control-loop rate of that trial)",
    "artifacts.policy": (
        "hashed if the checkpoint path in [act] loaded / [args] checkpoint is "
        "readable; otherwise Unavailable with that path as the reason"
    ),
    "artifacts.condition": (
        "Unavailable: the Applied1 evaluation predates the condition file. The "
        "values now in layout39_conditions.json were recovered from the sources "
        "cited there."
    ),
    "artifacts.mjcf": "Unavailable: ACT on the real robot does not use an MJCF",
    "artifacts.calibration": (
        "Unavailable with the LeRobot follower calibration path and SHA-256 "
        "recorded in layout39_conditions.json; the JSON itself is not vendored"
    ),
    "metrics.success": (
        "from an optional trials.json sidecar, keyed by log stem; null when the "
        "sidecar has no per-trial flag (L1 4/5 in the notes does not name the "
        "failed trial)"
    ),
    "metrics.completion_time_s": (
        f"{PENDING_STATUS}: the logs record steps and fps, not a duration field; "
        "this importer does not compute one"
    ),
    "metrics.final_sponge_position_m": (
        f"{PENDING_STATUS}: the live logs do not record a final sponge position"
    ),
    "metrics.final_paper_position_m": (
        f"{PENDING_STATUS}: the live logs do not record a final paper position"
    ),
    "metrics.logged_steps": "from the log [done] steps= line, if present",
    "metrics.notes": "from optional trials.json note and group_record fields; otherwise null",
    "metrics.extra": (
        "values copied from the log: logged_steps, infer_ms_{mean,p50,max}, "
        "checkpoint, training_step, val_l1, chunk, n_action_steps, "
        "temporal_ensemble, temporal_ensemble_k, episode_time_s, fps, "
        "measured_start_joint_positions (deg and gripper.pos), video_basename, "
        "device. Plus any sidecar fields such as setting or group_record."
    ),
}


def public_path(path: str | Path | None) -> str | None:
    """Return a path with any directory above ``lerobot-hw/`` or ``.cache/`` removed."""
    if path is None:
        return None
    text = str(path).replace("\\", "/")
    for marker in ("/lerobot-hw/", "lerobot-hw/", "/.cache/", ".cache/"):
        index = text.find(marker)
        if index != -1:
            clipped = text[index:]
            return clipped[1:] if clipped.startswith("/") else clipped
    return Path(text).name


class ImportPending(NotImplementedError):
    """The ACT real-eval import cannot run until the source files are readable."""


def _literal_args(text: str) -> dict[str, Any]:
    """Parse the ``[args]`` line, which is a Python dict that may contain Path()."""
    cleaned = re.sub(r"PosixPath\((['\"].*?['\"])\)", r"\1", text)
    loaded = ast.literal_eval(cleaned)
    if not isinstance(loaded, dict):
        raise ValueError(" [args] line is not a dict")
    return loaded


def timestamp_from_log_name(name: str) -> str:
    """Return a UTC timestamp from ``act_live_YYYYMMDD_HHMMSS.log`` (UTC+8 wall time)."""
    match = _LOG_NAME_RE.search(name)
    if not match:
        raise ValueError(f"cannot read a timestamp from log name {name!r}")
    local = datetime.strptime(match.group(1) + match.group(2), "%Y%m%d%H%M%S")
    return (local - LOG_TIMEZONE_OFFSET).replace(tzinfo=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_act_live_log(path: str | Path) -> dict[str, Any]:
    """Parse one ``act_live_*.log`` into a plain dict of values the file actually has."""
    log_path = Path(path)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    args: dict[str, Any] | None = None
    loaded: dict[str, Any] = {}
    done: dict[str, Any] = {}
    state0: dict[str, float] | None = None
    video: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("[args] "):
            args = _literal_args(line[len("[args] ") :])
        elif (match := _ACT_LOADED_RE.search(line)) is not None:
            loaded = match.groupdict()
        elif (match := _STATE0_RE.search(line)) is not None:
            numbers = [float(v) for v in _FLOATS_RE.findall(match.group("body"))]
            if len(numbers) != 6:
                raise ValueError(f"{log_path}: [LIVE] 0000 state has {len(numbers)} numbers")
            state0 = dict(zip(_JOINTS, numbers, strict=True))
        elif (match := _VIDEO_RE.search(line)) is not None:
            video = match.group("path")
        elif (match := _DONE_RE.search(line)) is not None:
            done = {
                "logged_steps": int(match.group("steps")),
                "infer_ms_mean": float(match.group("mean")),
                "infer_ms_p50": float(match.group("p50")),
                "infer_ms_max": float(match.group("max")),
            }
    if args is None:
        raise ValueError(f"{log_path}: no [args] line")
    checkpoint = loaded.get("path") or args.get("checkpoint")
    return {
        "log_path": str(log_path),
        "log_name": log_path.name,
        "timestamp_utc": timestamp_from_log_name(log_path.name),
        "args": args,
        "checkpoint": None if checkpoint is None else str(checkpoint),
        "training_step": loaded.get("step"),
        "val_l1": loaded.get("val_l1"),
        "chunk": loaded.get("chunk"),
        "measured_start_joint_positions": state0,
        "video_path": video,
        "done": done,
    }


def _policy_artifact(checkpoint: str | None) -> Path | Unavailable:
    if not checkpoint:
        return Unavailable("the log does not name a checkpoint")
    path = Path(checkpoint)
    if path.is_file():
        return path
    return Unavailable(f"checkpoint not readable here: {public_path(checkpoint) or checkpoint}")


def _calibration_artifact() -> Unavailable:
    return Unavailable(
        "LeRobot follower calibration "
        ".cache/huggingface/lerobot/calibration/robots/so_follower/follower.json "
        "sha256=5bf21669ba83b497d5e1eb4d0afd54705c5dd55182beb6432f2d250a3f59f333 "
        "(file not vendored; hash as recorded in layout39_conditions.json)"
    )


def _extra(parsed: Mapping[str, Any], sidecar: Mapping[str, Any]) -> dict[str, Any]:
    args = parsed["args"]
    done = parsed["done"]
    extra: dict[str, Any] = {
        "checkpoint": public_path(parsed["checkpoint"]),
        "training_step": parsed["training_step"],
        "val_l1": parsed["val_l1"],
        "chunk": parsed["chunk"],
        "n_action_steps": args.get("n_action_steps"),
        "temporal_ensemble": args.get("temporal_ensemble"),
        "temporal_ensemble_k": args.get("temporal_ensemble_k"),
        "episode_time_s": args.get("episode_time_s"),
        "fps": args.get("fps"),
        "device": args.get("device"),
        "measured_start_joint_positions": parsed["measured_start_joint_positions"],
        "video_basename": Path(parsed["video_path"]).name if parsed["video_path"] else None,
    }
    extra.update(done)
    for key in ("setting", "trial", "group_record", "note"):
        if key in sidecar:
            extra[key] = sidecar[key]
    return extra


def _record_from_parsed(
    parsed: Mapping[str, Any],
    sidecar: Mapping[str, Any],
    *,
    imported_from: str,
) -> dict[str, Any]:
    args = parsed["args"]
    fps = args.get("fps")
    extra = _extra(parsed, sidecar)
    success = sidecar.get("success", None)
    if success is not None and not isinstance(success, bool):
        raise ValueError(
            f"{parsed['log_name']}: trials.json success must be true, false, or omitted"
        )
    notes = []
    if sidecar.get("note"):
        notes.append(str(sidecar["note"]))
    if sidecar.get("group_record"):
        notes.append(f"group_record: {sidecar['group_record']}")
    metrics: dict[str, Any] = {
        "success": success,
        "logged_steps": parsed["done"].get("logged_steps"),
        "notes": notes or None,
        "extra": extra,
    }
    runner_name = Path(parsed["checkpoint"]).name if parsed["checkpoint"] else "act"
    record = build_record(
        environment="so101_real",
        runner_kind="act",
        runner_name=runner_name,
        artifacts={
            "policy": _policy_artifact(parsed["checkpoint"]),
            "condition": Unavailable(
                "the Applied1 evaluation predates the condition file; values were "
                "recovered later from the sources cited in layout39_conditions.json"
            ),
            "mjcf": Unavailable("ACT on the real robot does not use an MJCF"),
            "calibration": _calibration_artifact(),
        },
        metrics=metrics,
        task={"id": "sponge_to_paper_pick_and_place", "layout": "layout39"},
        control_hz=None if fps is None else float(fps),
        timestamp_utc=parsed["timestamp_utc"],
        imported_from=public_path(imported_from) or imported_from,
    )
    policy = record["artifacts"]["policy"]
    if policy["path"]:
        policy["path"] = public_path(policy["path"]) or policy["path"]
    return record


def _load_trials(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None or not path.is_file():
        return {}
    import json

    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{path}: trials sidecar must be a JSON object keyed by log name")
    trials: dict[str, dict[str, Any]] = {}
    for key, value in loaded.items():
        if key.startswith("_"):
            continue
        if not isinstance(value, dict):
            raise ValueError(f"{path}: entry {key!r} must be an object")
        trials[key] = value
    return trials


def find_live_logs(directory: Path) -> list[Path]:
    """Return ``act_live_*.log`` files in ``directory``, sorted by name."""
    return sorted(directory.glob("act_live_*.log"))


def import_act_real_eval(
    source_dir: str | Path,
    *,
    logs_dir: str | Path | None = None,
    trials_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Convert ACT live-eval logs under ``source_dir`` into run records.

    Parameters
    ----------
    source_dir
        The evaluation folder (for example ``real_eval_layout39_20261030``) or a
        directory that itself contains ``act_live_*.log``.
    logs_dir
        Directory of ``act_live_*.log`` files. Default: ``source_dir`` if it
        contains those logs, otherwise ``source_dir / "logs"``.
    trials_path
        Optional JSON object keyed by log file name, with optional ``success``
        (bool) and free-text fields. Default: ``source_dir / "trials.json"``.
    """
    root = Path(source_dir)
    if not root.exists():
        raise ImportPending(
            f"ACT real-eval import is pending (保留): {root} is not present. "
            f"The 2026-10-30 files are at {ACT_REAL_EVAL_DIR} and {ACT_REAL_LOG_DIR}."
        )
    if logs_dir is not None:
        log_root = Path(logs_dir)
    elif find_live_logs(root):
        log_root = root
    else:
        log_root = root / "logs"
    logs = find_live_logs(log_root)
    if not logs:
        raise FileNotFoundError(
            f"no act_live_*.log under {log_root}; for the 2026-10-30 eval pass "
            f"logs_dir pointing at {ACT_REAL_LOG_DIR}"
        )
    if trials_path is not None:
        sidecar_file = Path(trials_path)
        if not sidecar_file.is_file():
            raise FileNotFoundError(f"trials sidecar not found: {sidecar_file}")
        trials = _load_trials(sidecar_file)
    else:
        sidecar_file = root / "trials.json"
        trials = _load_trials(sidecar_file if sidecar_file.is_file() else None)
    records = []
    for log in logs:
        parsed = parse_act_live_log(log)
        records.append(
            _record_from_parsed(
                parsed,
                trials.get(log.name, trials.get(log.stem, {})),
                imported_from=str(log),
            )
        )
    return records


def hash_if_present(path: str | Path) -> str | None:
    """Return a file's SHA-256, or ``None`` if the file is not readable."""
    candidate = Path(path)
    return file_sha256(candidate) if candidate.is_file() else None
