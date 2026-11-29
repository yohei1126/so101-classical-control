"""Live browser preview server with real-time quantitative SO-101 layout checks.

Requires ``opencv-python`` (``cv2``) at runtime to capture camera streams.
Never opens or writes to the robot motor bus.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from so101_classical_control.eval.layout_check import (
    LayoutTolerances,
    ObjectMetrics,
    _annotate_panel,
    _compare_pair,
    _load_rgb,
    measure_object,
    segment_sponge_and_paper,
)


def _encode_jpeg(rgb: np.ndarray, quality: int = 85) -> bytes:
    from io import BytesIO

    buf = BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def build_live_html(has_reference: bool) -> bytes:
    """Build the interactive HTML dashboard for live layout alignment."""
    ref_controls = (
        """
    <label>Ref Overlay:
      <input type="range" id="opacity" min="0" max="100" value="40">
      <span id="opacityVal">40%</span>
    </label>
    <label>Blend:
      <select id="blend">
        <option value="normal" selected>Normal</option>
        <option value="difference">Difference</option>
      </select>
    </label>"""
        if has_reference
        else ""
    )
    ref_overlay_img = (
        '<img class="ref-overlay" id="refOverlay" src="/ref/top.jpg" alt="Reference">'
        if has_reference
        else ""
    )
    ref_card = (
        """
    <div class="card">
      <h2>Reference (Annotated)</h2>
      <div class="wrap">
        <img class="base" src="/ref/top_annotated.jpg" alt="Reference">
      </div>
    </div>"""
        if has_reference
        else ""
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>SO-101 Live Layout Check</title>
<style>
  body {{ font-family: -apple-system, sans-serif; background: #111; color: #eee; margin: 16px; }}
  h1 {{ font-size: 18px; margin: 0 0 10px; display: flex; align-items: center; gap: 12px; }}
  .badge {{ padding: 4px 12px; border-radius: 6px; font-size: 14px; font-weight: 700; }}
  .pass {{ background: #166534; color: #fff; }}
  .fail {{ background: #991b1b; color: #fff; }}
  .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 16px;
               margin-bottom: 12px; font-size: 14px; background: #1c1c1c;
               padding: 10px 12px; border-radius: 8px; }}
  .metrics {{ background: #1c1c1c; padding: 10px 12px; border-radius: 8px;
              margin-bottom: 12px; font-family: ui-monospace, monospace;
              font-size: 13px; white-space: pre-wrap; }}
  .grid {{ display: flex; flex-wrap: wrap; gap: 16px; }}
  .card {{ background: #1e1e1e; padding: 10px; border-radius: 8px; }}
  .card h2 {{ font-size: 14px; margin: 0 0 8px; color: #9ecbff; }}
  .wrap {{ position: relative; display: inline-block; width: 640px; height: 480px;
           background: #000; }}
  .wrap img.base {{ display: block; width: 640px; height: 480px; }}
  .wrap img.ref-overlay {{ position: absolute; inset: 0; width: 640px; height: 480px;
                           pointer-events: none; opacity: 0.40; }}
  button {{ background: #2563eb; color: #fff; border: 0; padding: 6px 12px;
            border-radius: 6px; cursor: pointer; font-size: 13px; }}
  button:hover {{ background: #1d4ed8; }}
  #saveStatus {{ color: #86efac; font-size: 13px; }}
</style>
</head>
<body>
  <h1>SO-101 Live Layout Check
    <span id="statusBadge" class="badge fail">CHECKING...</span>
  </h1>
  <div class="controls">
    {ref_controls}
    <button id="saveBtn">Save 3 top_cam stills</button>
    <span id="saveStatus"></span>
  </div>
  <div class="metrics" id="metricsBox">Waiting for camera frames...</div>
  <div class="grid">
    <div class="card">
      <h2>Live top_cam (Annotated)</h2>
      <div class="wrap">
        <img class="base" src="/stream/top" alt="live top_cam">
        {ref_overlay_img}
      </div>
    </div>
    {ref_card}
    <div class="card">
      <h2>Live wrist_cam</h2>
      <div class="wrap">
        <img class="base" src="/stream/wrist" alt="live wrist_cam">
      </div>
    </div>
  </div>
  <script>
    const op = document.getElementById("opacity");
    const opVal = document.getElementById("opacityVal");
    const refOv = document.getElementById("refOverlay");
    const blend = document.getElementById("blend");
    const saveBtn = document.getElementById("saveBtn");
    const saveStatus = document.getElementById("saveStatus");
    const badge = document.getElementById("statusBadge");
    const metricsBox = document.getElementById("metricsBox");

    if (op && refOv) {{
      op.addEventListener("input", () => {{
        opVal.textContent = op.value + "%";
        refOv.style.opacity = (op.value / 100).toFixed(2);
      }});
    }}
    if (blend && refOv && op) {{
      blend.addEventListener("change", () => {{
        refOv.style.mixBlendMode = blend.value;
        if (blend.value === "difference") {{
          op.value = 100;
          opVal.textContent = "100%";
          refOv.style.opacity = "1";
        }}
      }});
    }}
    saveBtn.addEventListener("click", async () => {{
      saveStatus.textContent = "Saving...";
      const res = await fetch("/capture3");
      saveStatus.textContent = await res.text();
    }});

    async function pollMetrics() {{
      try {{
        const res = await fetch("/metrics");
        const data = await res.json();
        badge.textContent = data.passed ? "PASS" : "FAIL";
        badge.className = "badge " + (data.passed ? "pass" : "fail");
        metricsBox.textContent = data.summary;
      }} catch (e) {{}}
      setTimeout(pollMetrics, 350);
    }}
    pollMetrics();
  </script>
</body>
</html>
""".encode()


class ReferenceContext:
    """Precomputed reference masks and annotated JPEG for live comparison."""

    def __init__(self, reference_path: Path, tolerances: LayoutTolerances) -> None:
        self.tolerances = tolerances
        self.rgb = _load_rgb(reference_path)
        self.sponge_mask, self.paper_mask = segment_sponge_and_paper(self.rgb)
        self.sponge = measure_object(self.sponge_mask, "sponge", tolerances.border_margin_px)
        self.paper = measure_object(self.paper_mask, "paper", tolerances.border_margin_px)
        self.raw_bytes = _encode_jpeg(self.rgb)
        ann = _annotate_panel(self.rgb, self.sponge, self.paper, "Reference")
        self.ann_bytes = _encode_jpeg(np.asarray(ann))
        h, w = self.rgb.shape[:2]
        self._resized_cache: dict[
            tuple[int, int],
            tuple[np.ndarray, np.ndarray, ObjectMetrics | None, ObjectMetrics | None],
        ] = {(w, h): (self.sponge_mask, self.paper_mask, self.sponge, self.paper)}

    def for_size(
        self, width: int, height: int
    ) -> tuple[np.ndarray, np.ndarray, ObjectMetrics | None, ObjectMetrics | None]:
        """Return reference masks and metrics resized to ``(width, height)``."""
        key = (width, height)
        cached = self._resized_cache.get(key)
        if cached is not None:
            return cached
        resized_pil = Image.fromarray(self.rgb, mode="RGB").resize(
            (width, height), Image.Resampling.BILINEAR
        )
        resized_rgb = np.asarray(resized_pil, dtype=np.uint8)
        s_mask, p_mask = segment_sponge_and_paper(resized_rgb)
        sponge = measure_object(s_mask, "sponge", self.tolerances.border_margin_px)
        paper = measure_object(p_mask, "paper", self.tolerances.border_margin_px)
        entry = (s_mask, p_mask, sponge, paper)
        self._resized_cache[key] = entry
        return entry


def evaluate_live_frame(
    rgb: np.ndarray,
    ref: ReferenceContext | None,
    tolerances: LayoutTolerances,
) -> tuple[bytes, dict[str, Any]]:
    """Annotate a live RGB frame and compute PASS/FAIL + quantitative summary."""
    s_mask, p_mask = segment_sponge_and_paper(rgb)
    sponge: ObjectMetrics | None = measure_object(s_mask, "sponge", tolerances.border_margin_px)
    paper: ObjectMetrics | None = measure_object(p_mask, "paper", tolerances.border_margin_px)

    ref_sponge_mask: np.ndarray | None = None
    ref_paper_mask: np.ndarray | None = None
    ref_sponge: ObjectMetrics | None = None
    ref_paper: ObjectMetrics | None = None
    if ref is not None:
        h, w = rgb.shape[:2]
        ref_sponge_mask, ref_paper_mask, ref_sponge, ref_paper = ref.for_size(w, h)

    failures: list[str] = []
    lines: list[str] = []
    if sponge is None or sponge.pixel_count < tolerances.min_sponge_px:
        px = 0 if sponge is None else sponge.pixel_count
        failures.append(f"sponge not detected (px={px})")
    else:
        lines.append(
            f"sponge: px={sponge.pixel_count} centroid=({sponge.centroid_xy[0]:.1f}, "
            f"{sponge.centroid_xy[1]:.1f}) angle={sponge.angle_deg:.1f}deg"
        )
        if ref is not None:
            if ref_sponge is None or ref_sponge.pixel_count < tolerances.min_sponge_px:
                px = 0 if ref_sponge is None else ref_sponge.pixel_count
                failures.append(f"reference sponge not detected (px={px})")
            elif ref_sponge_mask is not None:
                sd = _compare_pair("sponge", sponge, ref_sponge, s_mask, ref_sponge_mask)
                lines[-1] += (
                    f" | shift={sd.shift_px:.1f}px (dx={sd.dx_px:+.1f}, dy={sd.dy_px:+.1f}) "
                    f"angle_diff={sd.angle_diff_deg:.1f}deg IoU={sd.iou:.3f}"
                )
                if sd.shift_px > tolerances.max_sponge_shift_px:
                    failures.append(
                        f"sponge shift {sd.shift_px:.1f}px > {tolerances.max_sponge_shift_px:.1f}px"
                    )
                if sd.angle_diff_deg > tolerances.max_sponge_angle_diff_deg:
                    failures.append(
                        f"sponge angle {sd.angle_diff_deg:.1f}deg > "
                        f"{tolerances.max_sponge_angle_diff_deg:.1f}deg"
                    )
                if sd.iou < tolerances.min_sponge_iou:
                    failures.append(f"sponge IoU {sd.iou:.3f} < {tolerances.min_sponge_iou:.3f}")

    if paper is None or paper.pixel_count < tolerances.min_paper_px:
        px = 0 if paper is None else paper.pixel_count
        failures.append(f"paper not detected (px={px})")
    else:
        lines.append(
            f"paper : px={paper.pixel_count} centroid=({paper.centroid_xy[0]:.1f}, "
            f"{paper.centroid_xy[1]:.1f}) angle={paper.angle_deg:.1f}deg"
        )
        if ref is not None:
            if ref_paper is None or ref_paper.pixel_count < tolerances.min_paper_px:
                px = 0 if ref_paper is None else ref_paper.pixel_count
                failures.append(f"reference paper not detected (px={px})")
            elif ref_paper_mask is not None:
                pd = _compare_pair("paper", paper, ref_paper, p_mask, ref_paper_mask)
                lines[-1] += (
                    f" | shift={pd.shift_px:.1f}px (dx={pd.dx_px:+.1f}, dy={pd.dy_px:+.1f}) "
                    f"angle_diff={pd.angle_diff_deg:.1f}deg IoU={pd.iou:.3f}"
                )
                if pd.shift_px > tolerances.max_paper_shift_px:
                    failures.append(
                        f"paper shift {pd.shift_px:.1f}px > {tolerances.max_paper_shift_px:.1f}px"
                    )
                if pd.angle_diff_deg > tolerances.max_paper_angle_diff_deg:
                    failures.append(
                        f"paper angle {pd.angle_diff_deg:.1f}deg > "
                        f"{tolerances.max_paper_angle_diff_deg:.1f}deg"
                    )
                if pd.iou < tolerances.min_paper_iou:
                    failures.append(f"paper IoU {pd.iou:.3f} < {tolerances.min_paper_iou:.3f}")

    passed = len(failures) == 0
    if failures:
        lines.append("ERRORS: " + "; ".join(failures))
    else:
        lines.append("OK: All metrics within tolerance.")

    ann_pil = _annotate_panel(rgb, sponge, paper, f"Live ({'PASS' if passed else 'FAIL'})")
    return _encode_jpeg(np.asarray(ann_pil)), {"passed": passed, "summary": "\n".join(lines)}


class _CameraStream:
    def __init__(
        self,
        index: int,
        *,
        ref: ReferenceContext | None,
        tolerances: LayoutTolerances,
        annotate: bool,
    ) -> None:
        import cv2

        self._cv2 = cv2
        self.index = index
        self.ref = ref
        self.tolerances = tolerances
        self.annotate = annotate
        self.lock = threading.Lock()
        self.raw_jpeg: bytes | None = None
        self.ann_jpeg: bytes | None = None
        self.metrics: dict[str, Any] = {"passed": False, "summary": "Initializing..."}
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        cv2 = self._cv2
        cap = cv2.VideoCapture(self.index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        frame_idx = 0
        try:
            while self.running and cap.isOpened():
                ret, bgr = cap.read()
                if ret:
                    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    raw_bytes = buf.tobytes() if ok else None
                    if self.annotate and frame_idx % 3 == 0:
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        ann_bytes, metrics = evaluate_live_frame(rgb, self.ref, self.tolerances)
                        with self.lock:
                            self.raw_jpeg = raw_bytes
                            self.ann_jpeg = ann_bytes
                            self.metrics = metrics
                    else:
                        with self.lock:
                            self.raw_jpeg = raw_bytes
                    frame_idx += 1
                else:
                    time.sleep(0.05)
        finally:
            cap.release()

    def stop(self) -> None:
        self.running = False


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Live browser preview for SO-101 physical layout.")
    ap.add_argument("--top-index", type=int, default=1, help="OpenCV index for top_cam")
    ap.add_argument("--wrist-index", type=int, default=0, help="OpenCV index for wrist_cam")
    ap.add_argument("--reference", type=Path, default=None, help="Optional reference top_cam image")
    ap.add_argument("--save-dir", type=Path, default=Path("results/layout_check/stills"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--max-sponge-shift-px", type=float, default=30.0)
    ap.add_argument("--max-paper-shift-px", type=float, default=30.0)
    ap.add_argument("--max-sponge-angle-deg", type=float, default=12.0)
    ap.add_argument("--max-paper-angle-deg", type=float, default=10.0)
    ap.add_argument("--min-sponge-iou", type=float, default=0.55)
    ap.add_argument("--min-paper-iou", type=float, default=0.65)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        import cv2  # noqa: F401
    except ImportError:
        print(
            "[ERROR] opencv-python (cv2) is required for live camera streaming.",
            file=sys.stderr,
        )
        return 1

    tolerances = LayoutTolerances(
        max_sponge_shift_px=args.max_sponge_shift_px,
        max_paper_shift_px=args.max_paper_shift_px,
        max_sponge_angle_diff_deg=args.max_sponge_angle_deg,
        max_paper_angle_diff_deg=args.max_paper_angle_deg,
        min_sponge_iou=args.min_sponge_iou,
        min_paper_iou=args.min_paper_iou,
    )
    ref = ReferenceContext(args.reference, tolerances) if args.reference else None
    html_bytes = build_live_html(has_reference=ref is not None)
    cams = {
        "wrist": _CameraStream(args.wrist_index, ref=None, tolerances=tolerances, annotate=False),
        "top": _CameraStream(args.top_index, ref=ref, tolerances=tolerances, annotate=True),
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", html_bytes)
            elif self.path == "/ref/top.jpg" and ref is not None:
                self._send(200, "image/jpeg", ref.raw_bytes)
            elif self.path == "/ref/top_annotated.jpg" and ref is not None:
                self._send(200, "image/jpeg", ref.ann_bytes)
            elif self.path == "/metrics":
                cam = cams["top"]
                payload = json.dumps(cam.metrics).encode("utf-8")
                self._send(200, "application/json; charset=utf-8", payload)
            elif self.path == "/capture3":
                args.save_dir.mkdir(parents=True, exist_ok=True)
                saved = []
                cam = cams["top"]
                for idx in range(1, 4):
                    time.sleep(0.15)
                    with cam.lock:
                        data = cam.raw_jpeg
                    if data is not None:
                        p = args.save_dir / f"top_still_{idx}.jpg"
                        p.write_bytes(data)
                        saved.append(p)
                msg = f"Saved {len(saved)} stills to {args.save_dir}".encode()
                self._send(200, "text/plain; charset=utf-8", msg)
            elif self.path in ("/stream/top", "/stream/wrist"):
                key = self.path.split("/")[-1]
                cam = cams[key]
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        with cam.lock:
                            data = cam.ann_jpeg if cam.annotate and cam.ann_jpeg else cam.raw_jpeg
                        if data is not None:
                            self.wfile.write(
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(data)).encode()
                                + b"\r\n\r\n"
                                + data
                                + b"\r\n"
                            )
                        time.sleep(0.05)
                except (BrokenPipeError, ConnectionResetError):
                    return
            else:
                self.send_error(404)

        def _send(self, code: int, ctype: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Open in browser: http://{args.host}:{args.port}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for cam in cams.values():
            cam.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
