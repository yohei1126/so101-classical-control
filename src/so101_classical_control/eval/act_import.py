"""Import plan for the Applied1 ACT real-robot results (stub; no data is read).

The Applied1 ACT real-robot evaluation results live outside this repository, on
Yohei's Mac under ``~/work/lerobot-hw`` (for example
``outputs/real_eval_layout39_20261030``). That machine is offline, so nothing
here reads, opens, or guesses those files, and no ACT metric value exists in
this repository.

What is fixed already is the target: an imported ACT run is one ordinary run
record (:mod:`so101_classical_control.eval.run_log`) with
``source.kind == "imported"``. The schema needs no change for it. Only the
source side of the mapping below is open; each open item is marked 保留 and must
be filled from the real files, not from memory, once the Mac is online.

:func:`import_act_real_eval` raises :class:`ImportPending` until then.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

from .conditions import PENDING_STATUS

#: Where the results are said to live, on the Mac. Unverified from this machine.
ACT_REAL_EVAL_SOURCE_HINT: Final[str] = (
    "~/work/lerobot-hw/outputs/real_eval_layout39_20261030 (Yohei's Mac)"
)

#: Policy file of the Applied1 ACT run, exactly as it is (no retraining).
ACT_POLICY_NAME: Final[str] = "act_so101_layout39_lighttrim_40_mix0.5_20261028/last.pt"

#: Run-record field -> where its value comes from. Values starting with the
#: pending marker are open until the source files can be read.
FIELD_MAPPING: Final[dict[str, str]] = {
    "environment": "fixed: so101_real",
    "runner.kind": "fixed: act",
    "runner.name": f"fixed: the policy {ACT_POLICY_NAME}",
    "task.id": "fixed: from the condition file (sponge_to_paper_pick_and_place)",
    "task.layout": "fixed: layout39",
    "source.kind": "fixed: imported",
    "source.origin": f"the evaluation folder on the Mac, {ACT_REAL_EVAL_SOURCE_HINT}",
    "timestamp_utc": f"{PENDING_STATUS}: the evaluation time per episode, taken from its files",
    "control_hz": f"{PENDING_STATUS}: the control rate the evaluation used, taken from its files",
    "artifacts.policy": (
        "last.pt hashed on the Mac; if it cannot be hashed there, Unavailable with a reason"
    ),
    "artifacts.condition": (
        "Unavailable: the Applied1 evaluation predates the condition file. Set it only after "
        "Yohei confirms the evaluation matched the layout39 conditions."
    ),
    "artifacts.mjcf": "Unavailable: ACT on the real robot does not use an MJCF",
    "artifacts.calibration": f"{PENDING_STATUS}: whatever calibration the evaluation used, if any",
    "metrics.success": f"{PENDING_STATUS}: the per-episode success flag in the result files",
    "metrics.completion_time_s": f"{PENDING_STATUS}: per-episode time, if the files record it",
    "metrics.final_sponge_position_m": f"{PENDING_STATUS}: only if the files record it",
    "metrics.final_paper_position_m": f"{PENDING_STATUS}: only if the files record it",
    "metrics.extra": (
        f"{PENDING_STATUS}: every other metric of the Applied1 evaluation, under its own name "
        "and unit, copied as recorded"
    ),
}


class ImportPending(NotImplementedError):
    """The ACT real-eval import cannot run until the source files are readable."""


def import_act_real_eval(source_dir: str | Path) -> list[dict[str, Any]]:
    """Convert the Applied1 ACT real-eval results into run records (not implemented).

    Raises
    ------
    ImportPending
        Always. The result files are on a machine that is offline, and their
        field names are not known here. See :data:`FIELD_MAPPING`.
    """
    raise ImportPending(
        f"ACT real-eval import is pending (保留): {source_dir} is not read. "
        f"The results are at {ACT_REAL_EVAL_SOURCE_HINT}, which needs the Mac online. "
        "Fill the 保留 rows of FIELD_MAPPING from the real files, then implement this function; "
        "do not invent metric values."
    )
