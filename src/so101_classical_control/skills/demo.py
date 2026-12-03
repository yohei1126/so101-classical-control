"""Headless demo: run push-then-grasp and write frames, a GIF, and run records.

Run ``python -m so101_classical_control.skills.demo --help``. The output
directory defaults to ``results/push_grasp_demo`` (gitignored); nothing large is
committed.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..sim import SimBackend
from ..sim.push_grasp_scene import push_grasp_scene_xml_path
from .sequence import run_push_then_grasp

__all__ = ["main"]

_DEFAULT_OUT = Path("results/push_grasp_demo")
#: GIF frame duration, milliseconds, for the default stride of 10 steps at 0.02 s.
_GIF_FRAME_MS = 100


def _save_png(path: Path, image: np.ndarray) -> Path:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB").save(path)
    return path


def _save_gif(path: Path, frames: list[np.ndarray]) -> Path:
    from PIL import Image

    if not frames:
        raise ValueError("no frames to write to the GIF")
    images = [Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB") for frame in frames]
    images[0].save(
        path,
        format="GIF",
        save_all=True,
        append_images=images[1:],
        duration=_GIF_FRAME_MS,
        loop=0,
    )
    return path


def build_parser() -> argparse.ArgumentParser:
    """Build the demo argument parser."""
    parser = argparse.ArgumentParser(
        prog="so101-push-grasp-demo", description=__doc__.split("\n")[0]
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=_DEFAULT_OUT,
        help=f"output directory (default: {_DEFAULT_OUT}, gitignored)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=10,
        help="capture one top_cam frame every N control steps for the GIF (default: 10)",
    )
    parser.add_argument(
        "--keep-frames",
        action="store_true",
        help="also write every captured frame as an individual PNG under <out>/frames/",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the demo; return 0 on success, 1 when the sequence failed."""
    args = build_parser().parse_args(argv)
    if args.stride < 1:
        print("error: --stride must be at least 1", file=sys.stderr)
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frames: list[np.ndarray] = []

    with SimBackend(push_grasp_scene_xml_path()) as backend:
        result = run_push_then_grasp(
            backend,
            out_dir=out,
            frame_stride=args.stride,
            frame_sink=frames.append,
        )

    gif_path = _save_gif(out / "top_cam.gif", frames) if frames else None
    frame_paths: list[Path] = []
    if args.keep_frames:
        for index, frame in enumerate(frames):
            frame_paths.append(_save_png(out / "frames" / f"top_cam_{index:04d}.png", frame))

    for skill in result.skills:
        print(f"[{'OK' if skill.success else 'FAIL'}] {skill.skill}: {skill.reason}")
    print(f"success: {result.success}")
    print(f"steps: {result.logged_steps}, completion_time_s: {result.completion_time_s:.2f}")
    for key, value in sorted(result.detail.items()):
        print(f"  {key}: {value:.4f}")
    if result.record_path is not None:
        print(f"run record: {result.record_path}")
    if result.trajectory_path is not None:
        print(f"trajectory: {result.trajectory_path}")
    for path in result.frame_paths:
        print(f"frame: {path}")
    if gif_path is not None:
        print(f"gif: {gif_path}")
    for path in frame_paths:
        print(f"frame: {path}")
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
