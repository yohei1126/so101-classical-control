"""Shared builders for the comparison-preflight tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from so101_classical_control.eval.conditions import (
    DEFAULT_CONDITIONS_PATH,
    load_conditions,
    resolve_mjcf_path,
)
from so101_classical_control.eval.run_log import Unavailable, build_record

SCENE = resolve_mjcf_path(load_conditions())
TIMESTAMP = "2026-11-28T10:00:00Z"


def make_record(
    tmp_path: Path,
    *,
    environment: str = "mujoco_gpu",
    runner_kind: str = "classical",
    mjcf: Path | Unavailable = SCENE,
    calibration: Path | Unavailable | None = None,
    condition: Path | Unavailable = DEFAULT_CONDITIONS_PATH,
    metrics: dict[str, Any] | None = None,
    bound: str | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Build a valid record from real files; metrics are test values, not results."""
    policy: Path | Unavailable
    if runner_kind == "act":
        policy = tmp_path / "last.pt"
        policy.write_bytes(b"test policy bytes")
    else:
        policy = Unavailable("classical control has no policy file")
    return build_record(
        environment=environment,
        runner_kind=runner_kind,
        runner_name="test-runner",
        artifacts={
            "policy": policy,
            "condition": condition,
            "mjcf": mjcf,
            "calibration": calibration or Unavailable("no calibration in this test"),
        },
        metrics=metrics or {},
        task={"id": "sponge_to_paper_pick_and_place", "layout": "layout39"},
        timestamp_utc=TIMESTAMP,
        run_id=run_id or f"{environment}-{runner_kind}-test",
        calibration_bound_mjcf_sha256=bound,
    )
