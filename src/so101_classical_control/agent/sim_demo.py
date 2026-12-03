"""End-to-end simulated skill-loop demo: one failure, then one successful retry.

Run it with::

    MUJOCO_GL=osmesa uv run --frozen python -m so101_classical_control.agent.sim_demo \
        --out <dir>

It drives a real :class:`~so101_classical_control.sim.SimBackend` on the
push-then-grasp scene through exactly one :func:`~so101_classical_control.agent.loop.run_agent`
call:

1. The first scripted plan is a grasp-only attempt at the starting layout with
   ``GraspParams(in_place=True)``. That grasp does not lift the book (see
   ``docs/push_grasp.md``), so it fails honestly and visibly.
2. The one retry re-plans as ``approach -> push -> grasp`` and lifts the book.

The scene is **not** reset between attempts. The retry therefore plans and
executes from the layout the failed grasp left behind; that retry succeeds from
that displaced state (the simulator is deterministic).

The verdict is measured from simulation state, not scripted: :class:`MeasuredGraspJudge`
compares the final book rise against ``GRASP_LIFT_MIN_M`` and requires every
executed skill to report success. The grasp is a classical simulation stand-in
for the ACT policy; this is not a robot result.

The demo writes ``trial.json``, per-attempt ``top_cam`` / ``wrist_cam`` PNGs, and
``trial.gif`` animating ``top_cam`` across both attempts. ``--out`` defaults to
``results/agent_sim_demo`` (gitignored). It exits non-zero when the trial does
not end in success.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np

from ..sim import SimBackend
from ..sim.push_grasp_scene import push_grasp_scene_xml_path
from ..skills.grasp import GRASP_LIFT_MIN_M
from .gate import gate_for_scene
from .interfaces import JudgeVerdict, SkillOutcome
from .llm import StubLLM
from .loop import run_agent, write_trial
from .planner import SkillPlanner
from .sim_executor import SimSkillExecutor

__all__ = ["MeasuredGraspJudge", "main", "run_demo"]

#: Instruction the demo plans for.
INSTRUCTION: Final[str] = "Move the book to the board edge and lift it."
#: First attempt: grasp-only, aimed at the book's centroid; it does not lift.
_INITIAL_PLAN: Final[str] = json.dumps(
    {"steps": [{"skill": "grasp", "params": {"in_place": True}}]}
)
#: The one retry: push the book to the edge, then grasp and lift it.
_RETRY_PLAN: Final[str] = json.dumps(
    {
        "steps": [
            {"skill": "approach", "params": {}},
            {"skill": "push", "params": {}},
            {"skill": "grasp", "params": {}},
        ]
    }
)
#: Default output directory (gitignored).
_DEFAULT_OUT: Final[str] = "results/agent_sim_demo"
#: ``top_cam`` sampling stride, in control steps, for the GIF.
_FRAME_STRIDE: Final[int] = 20
#: Milliseconds each GIF frame is shown.
_GIF_FRAME_MS: Final[int] = 450
#: Animated GIF file name.
GIF_FILE: Final[str] = "trial.gif"


class MeasuredGraspJudge:
    """Judge success from simulation state: book rise plus every skill outcome.

    This is not a language-model judge. It reads the book height through the
    backend and compares the rise against ``GRASP_LIFT_MIN_M``, and it requires
    every executed skill to have reported success. It therefore cannot disagree
    with the simulation.
    """

    def __init__(
        self,
        backend: SimBackend,
        initial_book_z_m: float,
        *,
        min_lift_m: float = GRASP_LIFT_MIN_M,
    ) -> None:
        self._backend = backend
        self._initial_book_z_m = float(initial_book_z_m)
        self._min_lift_m = float(min_lift_m)

    def judge(
        self,
        instruction: str,
        images: Mapping[str, np.ndarray],
        outcomes: tuple[SkillOutcome, ...],
    ) -> JudgeVerdict:
        """Return a verdict computed from the current book height and outcomes."""
        del instruction, images
        book_z = float(self._backend.get_body_pose("book")[2, 3])
        lift = book_z - self._initial_book_z_m
        failed = [outcome.skill for outcome in outcomes if not outcome.success]
        if failed:
            return JudgeVerdict(
                success=False,
                reason=f"skill(s) failed: {', '.join(failed)}; book rise {lift:.4f} m",
                stage=failed[-1],
            )
        if not outcomes:
            return JudgeVerdict(success=False, reason="no skill was executed")
        success = lift >= self._min_lift_m
        return JudgeVerdict(
            success=success,
            reason=f"book rise {lift:.4f} m vs {self._min_lift_m} m",
            stage="grasp",
        )


def _caption_image(frame: np.ndarray, caption: str) -> Any:
    """Return ``frame`` as a Pillow image with a caption bar drawn on top."""
    from PIL import Image, ImageDraw

    image = Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 20), fill=(20, 20, 20))
    draw.text((5, 5), caption, fill=(240, 240, 240))
    return image


def _plan_label(attempt: Mapping[str, object]) -> str:
    """Return a short ``a -> b`` label for an attempt's plan."""
    plan = attempt.get("plan")
    if not isinstance(plan, dict):
        return "(rejected)"
    steps = plan.get("steps") or []
    return " -> ".join(str(step.get("skill")) for step in steps if isinstance(step, dict))


def _gif_frames(record_json: Mapping[str, object], executor: SimSkillExecutor) -> list[Any]:
    """Build the GIF frames: both attempts' ``top_cam`` samples plus verdict frames."""
    attempts = record_json.get("attempts") or []
    frames: list[Any] = []
    total = len(attempts)
    for index, attempt in enumerate(attempts):
        if not isinstance(attempt, dict):
            continue
        label = f"Attempt {index + 1}/{total}: {_plan_label(attempt)}"
        if index < len(executor.frames_by_attempt):
            sampled = executor.frames_by_attempt[index]
        else:
            sampled = []
        for position, frame in enumerate(sampled):
            suffix = " (start)" if position == 0 else ""
            frames.append(_caption_image(frame, label + suffix))
        verdict = attempt.get("judge") or {}
        status = "SUCCESS" if verdict.get("success") else "FAILURE"
        if index < len(executor.captures):
            end_frame = executor.captures[index]["top_cam"]
            frames.append(
                _caption_image(
                    end_frame,
                    f"Attempt {index + 1} judged {status}: {verdict.get('reason', '')}",
                )
            )
    return frames


def _save_png(path: Path, image: np.ndarray) -> Path:
    """Write an RGB ``uint8`` image as a PNG."""
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB").save(path)
    return path


def _save_gif(path: Path, frames: list[Any]) -> Path:
    """Write the caption frames as an animated GIF."""
    if not frames:
        raise ValueError("no frames to write to the GIF")
    images = list(frames)
    images[0].save(
        path,
        format="GIF",
        save_all=True,
        append_images=images[1:],
        duration=_GIF_FRAME_MS,
        loop=0,
    )
    return path


def run_demo(out_dir: str | Path) -> tuple[Path, Path]:
    """Run the failure-then-retry demo and write the trial log, PNGs, and GIF.

    Returns ``(trial_json_path, gif_path)``.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scene = push_grasp_scene_xml_path()

    with SimBackend(scene) as backend:
        initial_book_z_m = float(backend.get_body_pose("book")[2, 3])
        executor = SimSkillExecutor(
            backend, capture_frames=True, frame_stride=_FRAME_STRIDE
        )
        judge = MeasuredGraspJudge(backend, initial_book_z_m)
        llm = StubLLM([_INITIAL_PLAN, _RETRY_PLAN])
        record = run_agent(
            INSTRUCTION,
            executor,
            SkillPlanner(llm),
            judge,
            gate_for_scene(scene),
        )

    trial_path = write_trial(record, out, name="trial")

    for index, images in enumerate(executor.captures):
        for camera, image in images.items():
            _save_png(out / f"attempt_{index + 1}_{camera}.png", image)

    gif_path = _save_gif(out / GIF_FILE, _gif_frames(record.to_dict(), executor))
    return trial_path, gif_path


def _build_parser() -> argparse.ArgumentParser:
    """Return the argument parser, whose help text is the how-to."""
    parser = argparse.ArgumentParser(
        prog="so101-agent-sim-demo",
        description=(
            "Run the simulated skill loop on the push-then-grasp scene: one failing "
            "grasp-only attempt followed by one successful approach/push/grasp retry. "
            "Headless, deterministic, and offline."
        ),
    )
    parser.add_argument(
        "--out",
        default=_DEFAULT_OUT,
        help=f"output directory for trial.json, PNGs, and the GIF (default: {_DEFAULT_OUT})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the demo; return 0 when the trial succeeds, 1 otherwise."""
    arguments = _build_parser().parse_args(argv)
    trial_path, gif_path = run_demo(arguments.out)
    trial = json.loads(Path(trial_path).read_text(encoding="utf-8"))
    print(f"[agent.sim_demo] trial log: {trial_path}")
    print(f"[agent.sim_demo] animation: {gif_path}")
    print(f"[agent.sim_demo] final_success: {trial['final_success']}")
    for attempt in trial["attempts"]:
        verdict = attempt.get("judge") or {}
        print(
            f"  attempt {attempt['index'] + 1}: "
            f"plan={_plan_label(attempt)!r} retry={attempt['retry']} "
            f"judge.success={verdict.get('success')}"
        )
    return 0 if trial["final_success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
