"""Quantitative physical layout verification for SO-101 ``top_cam`` stills.

Detects the yellow sponge and white paper in a ``top_cam`` image, measures their
pixel footprints (centroid, bounding box, PCA orientation, border clipping),
compares them against an Applied1 reference frame when provided, generates visual
comparison artifacts (annotated PNG + interactive HTML overlay), and raises
:class:`LayoutOutOfToleranceError` (or exits non-zero from CLI) when out of
tolerance.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
import webbrowser
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


class LayoutOutOfToleranceError(ValueError):
    """Raised when the detected physical layout is outside tolerances."""


@dataclass(frozen=True)
class LayoutTolerances:
    """Quantitative pass/fail thresholds for ``top_cam`` layout checks."""

    min_sponge_px: int = 1500
    min_paper_px: int = 5000
    max_sponge_shift_px: float = 30.0
    max_paper_shift_px: float = 30.0
    max_sponge_angle_diff_deg: float = 12.0
    max_paper_angle_diff_deg: float = 10.0
    min_sponge_iou: float = 0.55
    min_paper_iou: float = 0.65
    border_margin_px: int = 0


@dataclass(frozen=True)
class ObjectMetrics:
    """Measured 2D image-space geometry of a segmented object."""

    name: str
    pixel_count: int
    centroid_xy: tuple[float, float]
    bbox: tuple[int, int, int, int]
    angle_deg: float
    clipped_edges: tuple[str, ...]


@dataclass(frozen=True)
class PairComparison:
    """Quantitative comparison between current and reference object masks."""

    name: str
    shift_px: float
    dx_px: float
    dy_px: float
    angle_diff_deg: float
    iou: float


@dataclass
class LayoutCheckResult:
    """Full quantitative and pass/fail result of a layout verification run."""

    image_path: str
    reference_path: str | None
    image_size: tuple[int, int]
    sponge: ObjectMetrics | None
    paper: ObjectMetrics | None
    ref_sponge: ObjectMetrics | None = None
    ref_paper: ObjectMetrics | None = None
    sponge_diff: PairComparison | None = None
    paper_diff: PairComparison | None = None
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return len(self.failures) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "image_path": self.image_path,
            "reference_path": self.reference_path,
            "image_size": list(self.image_size),
            "sponge": asdict(self.sponge) if self.sponge else None,
            "paper": asdict(self.paper) if self.paper else None,
            "ref_sponge": asdict(self.ref_sponge) if self.ref_sponge else None,
            "ref_paper": asdict(self.ref_paper) if self.ref_paper else None,
            "sponge_diff": asdict(self.sponge_diff) if self.sponge_diff else None,
            "paper_diff": asdict(self.paper_diff) if self.paper_diff else None,
            "failures": list(self.failures),
            "warnings": list(self.warnings),
        }


def _largest_connected_component(mask: np.ndarray) -> np.ndarray:
    """Return a boolean mask containing only the largest 4-connected component."""
    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    best_pts: list[tuple[int, int]] = []
    ys, xs = np.where(mask)
    for sy, sx in zip(ys.tolist(), xs.tolist(), strict=True):
        if visited[sy, sx]:
            continue
        queue = deque([(sy, sx)])
        visited[sy, sx] = True
        pts: list[tuple[int, int]] = []
        while queue:
            y, x = queue.popleft()
            pts.append((y, x))
            if y > 0 and mask[y - 1, x] and not visited[y - 1, x]:
                visited[y - 1, x] = True
                queue.append((y - 1, x))
            if y + 1 < h and mask[y + 1, x] and not visited[y + 1, x]:
                visited[y + 1, x] = True
                queue.append((y + 1, x))
            if x > 0 and mask[y, x - 1] and not visited[y, x - 1]:
                visited[y, x - 1] = True
                queue.append((y, x - 1))
            if x + 1 < w and mask[y, x + 1] and not visited[y, x + 1]:
                visited[y, x + 1] = True
                queue.append((y, x + 1))
        if len(pts) > len(best_pts):
            best_pts = pts
    out = np.zeros_like(mask, dtype=bool)
    if best_pts:
        by, bx = zip(*best_pts, strict=True)
        out[by, bx] = True
    return out


def segment_sponge_and_paper(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Segment the yellow sponge and white paper from an RGB ``top_cam`` image."""
    pil_img = Image.fromarray(rgb, mode="RGB")
    hsv = np.asarray(pil_img.convert("HSV"), dtype=np.float32)
    hue_deg = hsv[..., 0] * (360.0 / 255.0)
    sat = hsv[..., 1] / 255.0
    val = hsv[..., 2] / 255.0

    sponge_raw = (hue_deg >= 38.0) & (hue_deg <= 68.0) & (sat >= 0.45) & (val >= 0.45)
    sponge_mask = _largest_connected_component(sponge_raw)

    rgb_i16 = rgb.astype(np.int16)
    r, g, b = rgb_i16[..., 0], rgb_i16[..., 1], rgb_i16[..., 2]
    # Cool-lit white paper has B - R >= 18 against the warm wood desk; fall back
    # to neutral bright low-saturation white for synthetic or neutral-lit images.
    paper_cool = (b - r >= 18) & (b >= 130) & (g >= 120) & (~sponge_mask)
    paper_mask = _largest_connected_component(paper_cool)
    if int(paper_mask.sum()) < 1000:
        paper_neutral = (sat <= 0.16) & (val >= 0.65) & (~sponge_mask)
        paper_mask = _largest_connected_component(paper_neutral)
    return sponge_mask, paper_mask


def measure_object(mask: np.ndarray, name: str, border_margin_px: int = 0) -> ObjectMetrics | None:
    """Measure pixel count, centroid, bounding box, PCA angle, and edge clipping."""
    ys, xs = np.where(mask)
    count = int(len(xs))
    if count == 0:
        return None
    cx = float(xs.mean())
    cy = float(ys.mean())
    xmin, ymin = int(xs.min()), int(ys.min())
    xmax, ymax = int(xs.max()), int(ys.max())
    h, w = mask.shape

    coords = np.column_stack([xs.astype(np.float64) - cx, ys.astype(np.float64) - cy])
    cov = np.cov(coords, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, int(np.argmax(eigvals))]
    angle_deg = float(math.degrees(math.atan2(major[1], major[0])))
    if angle_deg >= 90.0:
        angle_deg -= 180.0
    elif angle_deg < -90.0:
        angle_deg += 180.0

    clipped: list[str] = []
    if xmin <= border_margin_px:
        clipped.append("left")
    if ymin <= border_margin_px:
        clipped.append("top")
    if xmax >= (w - 1 - border_margin_px):
        clipped.append("right")
    if ymax >= (h - 1 - border_margin_px):
        clipped.append("bottom")

    return ObjectMetrics(
        name=name,
        pixel_count=count,
        centroid_xy=(cx, cy),
        bbox=(xmin, ymin, xmax, ymax),
        angle_deg=angle_deg,
        clipped_edges=tuple(clipped),
    )


def compute_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute intersection-over-union between two boolean masks."""
    union = int(np.logical_or(mask_a, mask_b).sum())
    if union == 0:
        return 0.0
    inter = int(np.logical_and(mask_a, mask_b).sum())
    return inter / union


def symmetric_angle_diff_deg(angle_a: float, angle_b: float) -> float:
    """Return smallest angular difference in [0, 90] deg for 180-deg symmetric boxes."""
    diff = abs(angle_a - angle_b) % 180.0
    return min(diff, 180.0 - diff)


def _compare_pair(
    name: str,
    cur: ObjectMetrics,
    ref: ObjectMetrics,
    cur_mask: np.ndarray,
    ref_mask: np.ndarray,
) -> PairComparison:
    dx = cur.centroid_xy[0] - ref.centroid_xy[0]
    dy = cur.centroid_xy[1] - ref.centroid_xy[1]
    return PairComparison(
        name=name,
        shift_px=math.hypot(dx, dy),
        dx_px=dx,
        dy_px=dy,
        angle_diff_deg=symmetric_angle_diff_deg(cur.angle_deg, ref.angle_deg),
        iou=compute_iou(cur_mask, ref_mask),
    )


def _load_rgb(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    if size is not None and img.size != size:
        img = img.resize(size, Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def evaluate_layout(
    image_path: Path,
    reference_path: Path | None = None,
    tolerances: LayoutTolerances = LayoutTolerances(),
) -> tuple[LayoutCheckResult, dict[str, np.ndarray]]:
    """Run quantitative layout checks and return (result, masks/images dict)."""
    cur_rgb = _load_rgb(image_path)
    h, w = cur_rgb.shape[:2]
    sponge_mask, paper_mask = segment_sponge_and_paper(cur_rgb)
    sponge = measure_object(sponge_mask, "sponge", tolerances.border_margin_px)
    paper = measure_object(paper_mask, "paper", tolerances.border_margin_px)

    failures: list[str] = []
    warnings: list[str] = []

    if sponge is None or sponge.pixel_count < tolerances.min_sponge_px:
        px = 0 if sponge is None else sponge.pixel_count
        failures.append(f"sponge not detected (px={px} < min={tolerances.min_sponge_px})")
    if paper is None or paper.pixel_count < tolerances.min_paper_px:
        px = 0 if paper is None else paper.pixel_count
        failures.append(f"paper not detected (px={px} < min={tolerances.min_paper_px})")

    for obj in (sponge, paper):
        if obj is not None and obj.clipped_edges:
            msg = f"{obj.name} touches image border: {','.join(obj.clipped_edges)}"
            if tolerances.border_margin_px > 0:
                failures.append(msg)
            else:
                warnings.append(msg)

    ref_rgb: np.ndarray | None = None
    ref_sponge: ObjectMetrics | None = None
    ref_paper: ObjectMetrics | None = None
    sponge_diff: PairComparison | None = None
    paper_diff: PairComparison | None = None

    if reference_path is not None:
        ref_rgb = _load_rgb(reference_path, size=(w, h))
        ref_sponge_mask, ref_paper_mask = segment_sponge_and_paper(ref_rgb)
        ref_sponge = measure_object(ref_sponge_mask, "sponge", tolerances.border_margin_px)
        ref_paper = measure_object(ref_paper_mask, "paper", tolerances.border_margin_px)

        if ref_sponge is None or ref_sponge.pixel_count < tolerances.min_sponge_px:
            px = 0 if ref_sponge is None else ref_sponge.pixel_count
            failures.append(
                f"reference sponge not detected (px={px} < min={tolerances.min_sponge_px})"
            )
        if ref_paper is None or ref_paper.pixel_count < tolerances.min_paper_px:
            px = 0 if ref_paper is None else ref_paper.pixel_count
            failures.append(
                f"reference paper not detected (px={px} < min={tolerances.min_paper_px})"
            )

        if sponge is not None and ref_sponge is not None:
            sponge_diff = _compare_pair("sponge", sponge, ref_sponge, sponge_mask, ref_sponge_mask)
            if sponge_diff.shift_px > tolerances.max_sponge_shift_px:
                failures.append(
                    f"sponge shift {sponge_diff.shift_px:.1f}px > "
                    f"{tolerances.max_sponge_shift_px:.1f}px"
                )
            if sponge_diff.angle_diff_deg > tolerances.max_sponge_angle_diff_deg:
                failures.append(
                    f"sponge angle diff {sponge_diff.angle_diff_deg:.1f}deg > "
                    f"{tolerances.max_sponge_angle_diff_deg:.1f}deg"
                )
            if sponge_diff.iou < tolerances.min_sponge_iou:
                failures.append(
                    f"sponge IoU {sponge_diff.iou:.3f} < {tolerances.min_sponge_iou:.3f}"
                )

        if paper is not None and ref_paper is not None:
            paper_diff = _compare_pair("paper", paper, ref_paper, paper_mask, ref_paper_mask)
            if paper_diff.shift_px > tolerances.max_paper_shift_px:
                failures.append(
                    f"paper shift {paper_diff.shift_px:.1f}px > "
                    f"{tolerances.max_paper_shift_px:.1f}px"
                )
            if paper_diff.angle_diff_deg > tolerances.max_paper_angle_diff_deg:
                failures.append(
                    f"paper angle diff {paper_diff.angle_diff_deg:.1f}deg > "
                    f"{tolerances.max_paper_angle_diff_deg:.1f}deg"
                )
            if paper_diff.iou < tolerances.min_paper_iou:
                failures.append(
                    f"paper IoU {paper_diff.iou:.3f} < {tolerances.min_paper_iou:.3f}"
                )

    result = LayoutCheckResult(
        image_path=str(image_path),
        reference_path=str(reference_path) if reference_path else None,
        image_size=(w, h),
        sponge=sponge,
        paper=paper,
        ref_sponge=ref_sponge,
        ref_paper=ref_paper,
        sponge_diff=sponge_diff,
        paper_diff=paper_diff,
        failures=failures,
        warnings=warnings,
    )
    artifacts = {"cur_rgb": cur_rgb, "sponge_mask": sponge_mask, "paper_mask": paper_mask}
    if ref_rgb is not None:
        artifacts["ref_rgb"] = ref_rgb
    return result, artifacts


def verify_layout(
    image_path: Path,
    reference_path: Path | None = None,
    tolerances: LayoutTolerances = LayoutTolerances(),
) -> LayoutCheckResult:
    """Evaluate layout and raise :class:`LayoutOutOfToleranceError` on failure."""
    result, _ = evaluate_layout(image_path, reference_path, tolerances)
    if not result.passed:
        raise LayoutOutOfToleranceError("; ".join(result.failures))
    return result


def _annotate_panel(
    rgb: np.ndarray,
    sponge: ObjectMetrics | None,
    paper: ObjectMetrics | None,
    title: str,
) -> Image.Image:
    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img)
    for obj, color in ((sponge, (255, 220, 0)), (paper, (0, 220, 255))):
        if obj is None:
            continue
        x0, y0, x1, y1 = obj.bbox
        draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
        cx, cy = obj.centroid_xy
        draw.line([cx - 8, cy, cx + 8, cy], fill=color, width=2)
        draw.line([cx, cy - 8, cx, cy + 8], fill=color, width=2)
        rad = math.radians(obj.angle_deg)
        draw.line(
            [cx, cy, cx + 32 * math.cos(rad), cy + 32 * math.sin(rad)],
            fill=(255, 60, 60),
            width=2,
        )
        draw.text((x0 + 4, max(4, y0 + 4)), f"{obj.name} ({cx:.0f},{cy:.0f})", fill=color)
    draw.rectangle([0, 0, img.width, 24], fill=(20, 20, 20))
    draw.text((8, 6), title, fill=(240, 240, 240))
    return img


def render_visual_report(
    result: LayoutCheckResult,
    artifacts: dict[str, np.ndarray],
    out_dir: Path,
) -> tuple[Path, Path, Path]:
    """Write overlay PNG, JSON report, and interactive HTML comparison page."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cur_panel = _annotate_panel(
        artifacts["cur_rgb"],
        result.sponge,
        result.paper,
        f"Current ({'PASS' if result.passed else 'FAIL'})",
    )
    panels = [cur_panel]
    if "ref_rgb" in artifacts:
        ref_panel = _annotate_panel(
            artifacts["ref_rgb"], result.ref_sponge, result.ref_paper, "Applied1 Reference"
        )
        panels.append(ref_panel)
        diff_arr = np.clip(
            np.abs(artifacts["cur_rgb"].astype(np.int16) - artifacts["ref_rgb"].astype(np.int16))
            * 2,
            0,
            255,
        ).astype(np.uint8)
        diff_panel = Image.fromarray(diff_arr, mode="RGB")
        ImageDraw.Draw(diff_panel).rectangle([0, 0, diff_panel.width, 24], fill=(20, 20, 20))
        ImageDraw.Draw(diff_panel).text((8, 6), "Abs Diff (x2)", fill=(240, 240, 240))
        panels.append(diff_panel)

    banner_h = 34
    total_w = sum(p.width for p in panels)
    max_h = max(p.height for p in panels)
    canvas = Image.new("RGB", (total_w, max_h + banner_h), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    banner_color = (22, 101, 52) if result.passed else (153, 27, 27)
    draw.rectangle([0, 0, total_w, banner_h], fill=banner_color)
    summary = (
        "PASS: layout within tolerance"
        if result.passed
        else "FAIL: " + "; ".join(result.failures)
    )
    draw.text((10, 10), summary[:160], fill=(255, 255, 255))
    x_off = 0
    for p in panels:
        canvas.paste(p, (x_off, banner_h))
        x_off += p.width

    overlay_path = out_dir / "layout_check_overlay.png"
    canvas.save(overlay_path)

    cur_raw_path = out_dir / "current_raw.png"
    Image.fromarray(artifacts["cur_rgb"]).save(cur_raw_path)
    ref_raw_html = ""
    if "ref_rgb" in artifacts:
        ref_raw_path = out_dir / "reference_raw.png"
        Image.fromarray(artifacts["ref_rgb"]).save(ref_raw_path)
        ref_raw_html = """
        <div class="card">
          <h3>Interactive Overlay (Current + Reference)</h3>
          <div>
            <label>Ref Opacity: <input type="range" id="op" min="0" max="100" value="45">
            <span id="opv">45%</span></label>
            <label><input type="checkbox" id="diff"> Difference Mode</label>
          </div>
          <div style="position:relative;width:640px;height:480px;margin-top:8px;">
            <img src="current_raw.png" style="width:640px;height:480px;display:block;">
            <img id="ov" src="reference_raw.png"
                 style="position:absolute;inset:0;width:640px;height:480px;opacity:0.45;">
          </div>
        </div>"""

    report_path = out_dir / "layout_check_report.json"
    report_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

    badge = (
        '<span style="background:#166534;color:#fff;padding:3px 10px;border-radius:6px;">'
        "PASS</span>"
        if result.passed
        else '<span style="background:#991b1b;color:#fff;padding:3px 10px;border-radius:6px;">'
        "FAIL</span>"
    )
    rows: list[str] = []
    for diff in (result.sponge_diff, result.paper_diff):
        if diff is not None:
            rows.append(
                f"<tr><td>{html.escape(diff.name)}</td>"
                f"<td>{diff.shift_px:.1f} px (dx={diff.dx_px:+.1f}, dy={diff.dy_px:+.1f})</td>"
                f"<td>{diff.angle_diff_deg:.1f} deg</td>"
                f"<td>{diff.iou:.3f}</td></tr>"
            )
    failures_html = "".join(f"<li>{html.escape(f)}</li>" for f in result.failures)
    warnings_html = "".join(f"<li>{html.escape(w)}</li>" for w in result.warnings)
    html_text = f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><title>SO-101 Layout Check</title>
<style>
body{{font-family:-apple-system,sans-serif;background:#111;color:#eee;margin:20px;}}
.card{{background:#1e1e1e;padding:12px;border-radius:8px;margin-top:14px;}}
table{{border-collapse:collapse;width:100%;max-width:720px;margin-top:8px;}}
th,td{{border:1px solid #333;padding:6px 10px;text-align:left;}}
</style></head><body>
<h2>SO-101 Physical Layout Check {badge}</h2>
<ul>{failures_html}</ul>
<ul style="color:#fde047;">{warnings_html}</ul>
<div class="card"><h3>Comparison Sheet</h3>
<img src="layout_check_overlay.png" style="max-width:100%;"></div>
{ref_raw_html}
<div class="card"><h3>Quantitative Diff</h3>
<table><tr><th>Object</th><th>Centroid Shift</th><th>Angle Diff</th><th>IoU</th></tr>
{"".join(rows)}</table></div>
<script>
const op=document.getElementById("op"),opv=document.getElementById("opv"),
ov=document.getElementById("ov"),diff=document.getElementById("diff");
if(op&&ov){{op.oninput=()=>{{opv.textContent=op.value+"%";ov.style.opacity=(op.value/100).toFixed(2);}};
diff.onchange=()=>{{ov.style.mixBlendMode=diff.checked?"difference":"normal";
if(diff.checked){{op.value=100;opv.textContent="100%";ov.style.opacity="1";}}}};}}
</script></body></html>"""
    html_path = out_dir / "layout_check.html"
    html_path.write_text(html_text, encoding="utf-8")
    return overlay_path, html_path, report_path


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Verify SO-101 top_cam physical layout quantitatively."
    )
    ap.add_argument("--image", required=True, type=Path, help="Current top_cam image path")
    ap.add_argument("--reference", type=Path, default=None, help="Applied1 reference image path")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/layout_check"),
        help="Directory for visual PNG/HTML and JSON report",
    )
    ap.add_argument("--max-sponge-shift-px", type=float, default=30.0)
    ap.add_argument("--max-paper-shift-px", type=float, default=30.0)
    ap.add_argument("--max-sponge-angle-deg", type=float, default=12.0)
    ap.add_argument("--max-paper-angle-deg", type=float, default=10.0)
    ap.add_argument("--min-sponge-iou", type=float, default=0.55)
    ap.add_argument("--min-paper-iou", type=float, default=0.65)
    ap.add_argument("--border-margin-px", type=int, default=0)
    ap.add_argument("--open", action="store_true", help="Open HTML report in default browser")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tolerances = LayoutTolerances(
        max_sponge_shift_px=args.max_sponge_shift_px,
        max_paper_shift_px=args.max_paper_shift_px,
        max_sponge_angle_diff_deg=args.max_sponge_angle_deg,
        max_paper_angle_diff_deg=args.max_paper_angle_deg,
        min_sponge_iou=args.min_sponge_iou,
        min_paper_iou=args.min_paper_iou,
        border_margin_px=args.border_margin_px,
    )
    result, artifacts = evaluate_layout(args.image, args.reference, tolerances)
    overlay_path, html_path, report_path = render_visual_report(result, artifacts, args.out_dir)

    print(f"status: {'PASS' if result.passed else 'FAIL'}")
    for obj in (result.sponge, result.paper):
        if obj is not None:
            print(
                f"  {obj.name}: px={obj.pixel_count} centroid=({obj.centroid_xy[0]:.1f}, "
                f"{obj.centroid_xy[1]:.1f}) angle={obj.angle_deg:.1f}deg bbox={obj.bbox}"
            )
    for diff in (result.sponge_diff, result.paper_diff):
        if diff is not None:
            print(
                f"  diff[{diff.name}]: shift={diff.shift_px:.1f}px "
                f"(dx={diff.dx_px:+.1f}, dy={diff.dy_px:+.1f}) "
                f"angle_diff={diff.angle_diff_deg:.1f}deg iou={diff.iou:.3f}"
            )
    for w in result.warnings:
        print(f"[WARN] {w}")
    print(f"visual_overlay: {overlay_path}")
    print(f"html_report:    {html_path}")
    print(f"json_report:    {report_path}")

    if args.open:
        webbrowser.open(html_path.resolve().as_uri())

    if not result.passed:
        for f in result.failures:
            print(f"[ERROR] {f}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
