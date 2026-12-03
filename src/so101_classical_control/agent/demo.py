"""Scripted offline demo of the skill loop (Issue #54).

Run it with::

    python -m so101_classical_control.agent.demo --out <dir>

It is a **scripted offline demo, not a robot result**. It uses a scripted
:class:`~.llm.StubLLM`, a :class:`~.executor.FakeSkillExecutor`, and small
synthetic camera frames drawn with Pillow. No model is called, no network is
touched, and no hardware moves. The demo runs two attempts -- the first judged a
failure, the second (the one retry) judged a success -- writes the trial log
``trial.json``, and writes ``trial.gif`` animating that one failure followed by
one retry.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import numpy as np
from PIL import Image, ImageDraw

from .executor import FakeSkillExecutor
from .gate import gate_for_scene
from .interfaces import SkillOutcome, TrialRecord
from .judge import LLMJudge
from .llm import StubLLM
from .loop import run_agent, write_trial
from .planner import SkillPlanner

#: Animated GIF written by the demo.
GIF_FILE: Final[str] = "trial.gif"
#: Instruction the demo plans for.
INSTRUCTION: Final[str] = "Move the sponge onto the paper."
#: Milliseconds each GIF frame is shown.
GIF_FRAME_MS: Final[int] = 900
#: Size of the synthetic camera frames, width x height.
FRAME_SIZE: Final[tuple[int, int]] = (320, 180)

#: The two plans the stub returns: an initial attempt and one retry.
_PLAN_JSON: Final[str] = json.dumps(
    {
        "steps": [
            {"skill": "approach", "params": {"target": "sponge"}},
            {"skill": "grasp", "params": {"target": "sponge"}},
            {"skill": "place", "params": {"target": "paper"}},
        ]
    }
)
#: Judge responses: first attempt a failure, the retry a success.
_VERDICT_FAILURE: Final[str] = json.dumps(
    {"success": False, "stage": "place", "reason": "sponge is left of the paper"}
)
_VERDICT_SUCCESS: Final[str] = json.dumps(
    {"success": True, "reason": "sponge rests on the paper"}
)


class _DemoExecutor(FakeSkillExecutor):
    """Fake executor whose captured frame reflects the current attempt's state.

    The first attempt's ``capture_images`` returns a synthetic frame with the
    sponge off the paper; later attempts return one with the sponge on the
    paper. This is what the animated GIF shows.
    """

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.capture_count = 0

    def capture_images(self) -> dict[str, np.ndarray]:
        """Return a synthetic ``top_cam`` frame for the current attempt."""
        on_paper = self.capture_count > 0
        self.capture_count += 1
        return {"top_cam": _synthetic_top_cam(on_paper=on_paper)}


def _synthetic_top_cam(*, on_paper: bool) -> np.ndarray:
    """Draw a small synthetic overhead view of the desk, paper, and sponge."""
    width, height = FRAME_SIZE
    image = Image.new("RGB", (width, height), (120, 96, 64))
    draw = ImageDraw.Draw(image)
    # Paper (light rectangle) on the right, sponge (yellow) either off or on it.
    paper_box = (width - 120, 40, width - 20, height - 40)
    draw.rectangle(paper_box, fill=(235, 235, 228), outline=(180, 180, 170))
    if on_paper:
        sponge_box = (width - 100, 70, width - 60, height - 70)
    else:
        sponge_box = (40, 70, 80, height - 70)
    draw.rectangle(sponge_box, fill=(240, 190, 30), outline=(150, 120, 20))
    return np.asarray(image, dtype=np.uint8)


def _caption_image(frame: np.ndarray, caption: str) -> Image.Image:
    """Return ``frame`` with a caption bar drawn along the top."""
    image = Image.fromarray(frame).convert("RGB")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 22), fill=(20, 20, 20))
    draw.text((6, 6), caption, fill=(240, 240, 240))
    return image


def _gif_frames(record: TrialRecord) -> list[Image.Image]:
    """Build the GIF frames from a :class:`~.interfaces.TrialRecord`."""
    trial = record.to_dict()
    frames: list[Image.Image] = []
    for attempt in trial["attempts"]:
        index = int(attempt["index"]) + 1
        plan_skills = (
            ", ".join(step["skill"] for step in attempt["plan"]["steps"])
            if attempt["plan"]
            else "(rejected)"
        )
        frames.append(
            _caption_image(_synthetic_top_cam(on_paper=False), f"Attempt {index}: {plan_skills}")
        )
        judge = attempt["judge"] or {}
        label = "SUCCESS" if judge.get("success") else "FAILURE"
        on_paper = bool(judge.get("success"))
        frames.append(
            _caption_image(
                _synthetic_top_cam(on_paper=on_paper),
                f"Attempt {index} judged {label}: {judge.get('reason', '')}",
            )
        )
    return frames


def run_demo(out_dir: str | Path) -> tuple[Path, Path]:
    """Run the scripted two-attempt demo and write the trial log and GIF.

    Returns ``(trial_json_path, gif_path)``.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    llm = StubLLM([_PLAN_JSON, _VERDICT_FAILURE, _PLAN_JSON, _VERDICT_SUCCESS])
    executor = _DemoExecutor(
        outcomes={
            "approach": [True, True],
            "grasp": [SkillOutcome("grasp", True, "jaws closed on sponge")] * 2,
            "place": [True, True],
        }
    )
    gate = gate_for_scene()
    record = run_agent(
        INSTRUCTION,
        executor,
        SkillPlanner(llm),
        LLMJudge(llm),
        gate,
    )
    trial_path = write_trial(record, out, name="trial")

    frames = _gif_frames(record)
    gif_path = out / GIF_FILE
    if frames:
        frames[0].save(
            gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=GIF_FRAME_MS,
            loop=0,
        )
    return trial_path, gif_path


def _build_parser() -> argparse.ArgumentParser:
    """Return the argument parser, whose help text is the how-to."""
    parser = argparse.ArgumentParser(
        description=(
            "Run the scripted offline skill-loop demo: plan, gate, execute, judge, "
            "and one retry. No model, network, or hardware is used."
        ),
    )
    parser.add_argument(
        "--out",
        default="results/agent_demo",
        help="output directory for trial.json and trial.gif (default: results/agent_demo)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the demo and print the written paths."""
    arguments = _build_parser().parse_args(argv)
    trial_path, gif_path = run_demo(arguments.out)
    print(f"[agent.demo] trial log: {trial_path}")
    print(f"[agent.demo] animation: {gif_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
