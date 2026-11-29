"""Tests for quantitative physical layout verification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from so101_classical_control.eval.layout_check import (
    LayoutOutOfToleranceError,
    LayoutTolerances,
    main,
    verify_layout,
)
from so101_classical_control.eval.layout_live import (
    ReferenceContext,
    build_live_html,
    evaluate_live_frame,
)


def _make_scene(
    path: Path,
    *,
    sponge_box: tuple[int, int, int, int] | None = (420, 190, 500, 290),
    paper_box: tuple[int, int, int, int] = (280, 20, 540, 190),
) -> Path:
    img = Image.new("RGB", (640, 480), (150, 115, 75))
    draw = ImageDraw.Draw(img)
    draw.rectangle(list(paper_box), fill=(190, 215, 235))
    if sponge_box is not None:
        draw.rectangle(list(sponge_box), fill=(230, 200, 35))
    img.save(path)
    return path


def test_layout_check_passes_within_tolerance(tmp_path: Path) -> None:
    ref = _make_scene(tmp_path / "ref.png")
    cur = _make_scene(tmp_path / "cur.png", sponge_box=(426, 194, 506, 294))
    out_dir = tmp_path / "out"

    rc = main(["--image", str(cur), "--reference", str(ref), "--out-dir", str(out_dir)])
    assert rc == 0
    assert (out_dir / "layout_check_overlay.png").is_file()
    assert (out_dir / "layout_check.html").is_file()
    assert (out_dir / "layout_check_report.json").is_file()

    result = verify_layout(cur, ref)
    assert result.passed
    assert result.sponge_diff is not None
    assert result.sponge_diff.shift_px < 10.0


def test_layout_check_fails_when_sponge_shifted(tmp_path: Path) -> None:
    ref = _make_scene(tmp_path / "ref.png")
    cur = _make_scene(tmp_path / "cur.png", sponge_box=(520, 190, 600, 290))
    out_dir = tmp_path / "out"

    with pytest.raises(LayoutOutOfToleranceError, match="sponge shift"):
        verify_layout(cur, ref)

    rc = main(["--image", str(cur), "--reference", str(ref), "--out-dir", str(out_dir)])
    assert rc == 1
    assert (out_dir / "layout_check_overlay.png").is_file()


def test_layout_check_fails_when_sponge_missing(tmp_path: Path) -> None:
    cur = _make_scene(tmp_path / "missing.png", sponge_box=None)
    with pytest.raises(LayoutOutOfToleranceError, match="sponge not detected"):
        verify_layout(cur)


def test_layout_check_border_margin_enforced(tmp_path: Path) -> None:
    cur = _make_scene(tmp_path / "clipped.png", paper_box=(280, 0, 540, 180))
    tol = LayoutTolerances(border_margin_px=2)
    with pytest.raises(LayoutOutOfToleranceError, match="touches image border"):
        verify_layout(cur, tolerances=tol)
    assert np.isfinite(verify_layout(cur).paper.centroid_xy[0])  # type: ignore[union-attr]


def test_layout_live_evaluate_frame_pass_and_fail(tmp_path: Path) -> None:
    ref_path = _make_scene(tmp_path / "ref.png")
    tol = LayoutTolerances()
    ref = ReferenceContext(ref_path, tol)

    ok_rgb = np.asarray(Image.open(_make_scene(tmp_path / "ok.png")).convert("RGB"))
    jpeg_ok, metrics_ok = evaluate_live_frame(ok_rgb, ref, tol)
    assert len(jpeg_ok) > 0
    assert metrics_ok["passed"] is True

    bad_rgb = np.asarray(
        Image.open(_make_scene(tmp_path / "bad.png", sponge_box=(520, 190, 600, 290))).convert(
            "RGB"
        )
    )
    _, metrics_bad = evaluate_live_frame(bad_rgb, ref, tol)
    assert metrics_bad["passed"] is False
    assert "ERRORS:" in metrics_bad["summary"]

    assert b"Ref Overlay" in build_live_html(has_reference=True)
    assert b"Ref Overlay" not in build_live_html(has_reference=False)
