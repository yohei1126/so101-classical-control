"""Live browser tool for SO-101 joint-map calibration (torque OFF, read-only).

Displays:
- MuJoCo target reference image for each of the 7 poses
- Live top_cam video stream + snapshot capture
- Real-time LeRobot joint angles and deltas from Pose 1 (mjcf_home)
- One-click sampling and joint-map fitting/validation
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image

from so101_classical_control.backend import JOINT_NAMES
from so101_classical_control.real.backend import DEFAULT_CALIBRATION_PATH, DEFAULT_PORT
from so101_classical_control.real.joint_map import (
    DEFAULT_JOINT_MAP_DIR,
    DEFAULT_REFERENCE_POSES,
    _disable_torque_and_disconnect_on_failure,
    _disable_torque_immediately,
    build_lerobot_reader,
    default_joint_map_output_path,
    fit_joint_map,
    write_joint_map,
)
from so101_classical_control.sim.scene import scene_xml_path


def _encode_jpeg(rgb: np.ndarray, quality: int = 85) -> bytes:
    buf = BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def render_reference_jpegs(width: int = 400, height: int = 300) -> dict[int, bytes]:
    """Render all 7 MuJoCo reference poses to JPEG bytes."""
    model = mujoco.MjModel.from_xml_path(str(scene_xml_path()))
    data = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.15, 0.0, 0.25]
    cam.distance = 0.82
    cam.azimuth = 135.0
    cam.elevation = -20.0

    images: dict[int, bytes] = {}
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for idx, pose in enumerate(DEFAULT_REFERENCE_POSES):
            mujoco.mj_resetData(model, data)
            for j, val in pose.mjcf_target_rad.items():
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)
                data.qpos[model.jnt_qposadr[jid]] = val
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            images[idx] = _encode_jpeg(renderer.render())
    return images


class _CameraThread:
    def __init__(self, index: int) -> None:
        self.index = index
        self.lock = threading.Lock()
        self.raw_jpeg: bytes | None = None
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        import cv2

        cap = cv2.VideoCapture(self.index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        try:
            while self.running:
                ok, bgr = cap.read()
                if ok and bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    jpg = _encode_jpeg(rgb, quality=85)
                    with self.lock:
                        self.raw_jpeg = jpg
                else:
                    time.sleep(0.05)
        finally:
            cap.release()

    def stop(self) -> None:
        self.running = False


class _RobotPoller:
    def __init__(self, port: str, robot_id: str, calibration_path: Path) -> None:
        self.robot = build_lerobot_reader(
            port=port, robot_id=robot_id, calibration_path=calibration_path
        )
        try:
            if not self.robot.is_connected:
                self.robot.connect(calibrate=False)
            _disable_torque_immediately(self.robot)
            if not self.robot.is_calibrated:
                raise RuntimeError("SO-101 arm is not calibrated; run lerobot-calibrate first")
        except BaseException:
            _disable_torque_and_disconnect_on_failure(self.robot)
            raise
        self.bus_lock = threading.Lock()
        self.latest: dict[str, float] = {j: 0.0 for j in JOINT_NAMES}
        self.last_error: str | None = None
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self.running:
            try:
                with self.bus_lock:
                    obs = self.robot.get_observation()
                parsed = {
                    j: float(obs[f"{j}.pos" if f"{j}.pos" in obs else j]) for j in JOINT_NAMES
                }
                self.latest = parsed
                self.last_error = None
            except Exception as exc:
                self.last_error = str(exc)
            time.sleep(0.08)

    def sample_mean(self, samples: int = 5) -> dict[str, float]:
        buf: list[dict[str, float]] = []
        with self.bus_lock:
            for _ in range(samples):
                obs = self.robot.get_observation()
                buf.append(
                    {j: float(obs[f"{j}.pos" if f"{j}.pos" in obs else j]) for j in JOINT_NAMES}
                )
                time.sleep(0.03)
        return {f"{j}.pos": float(np.mean([row[j] for row in buf])) for j in JOINT_NAMES}

    def close(self) -> None:
        self.running = False
        self._thread.join(timeout=2.0)
        # If the poller is still inside get_observation, do not wait forever
        # on the lock; torque-off must still run.
        acquired = self.bus_lock.acquire(timeout=1.0)
        try:
            _disable_torque_and_disconnect_on_failure(self.robot)
        finally:
            if acquired:
                self.bus_lock.release()


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>SO-101 Live Joint Map</title>
<style>
  body { font-family: -apple-system, sans-serif; background: #111; color: #eee; margin: 16px; }
  h1 { font-size: 18px; margin: 0 0 10px; }
  .bar { display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
         background: #1c1c1c; padding: 10px 12px; border-radius: 8px; margin-bottom: 12px; }
  .pose-btn { background: #2d2d2d; color: #ddd; border: 1px solid #444; padding: 6px 10px;
              border-radius: 6px; cursor: pointer; font-size: 13px; }
  .pose-btn.active { background: #2563eb; color: #fff; border-color: #60a5fa; }
  .pose-btn.done { border-color: #22c55e; }
  .action-btn { background: #16a34a; color: #fff; border: 0; padding: 8px 14px;
                border-radius: 6px; cursor: pointer; font-weight: 600; font-size: 13px; }
  .fit-btn { background: #9333ea; color: #fff; border: 0; padding: 8px 14px;
             border-radius: 6px; cursor: pointer; font-weight: 600; font-size: 13px; }
  .grid { display: flex; flex-wrap: wrap; gap: 14px; align-items: flex-start; }
  .card { background: #1c1c1c; padding: 10px; border-radius: 8px; }
  .card h2 { font-size: 14px; margin: 0 0 8px; color: #9ecbff; }
  img.view { width: 420px; height: 315px; object-fit: contain; background: #000; display: block; }
  table { border-collapse: collapse; font-family: ui-monospace, monospace; font-size: 13px; }
  th, td { padding: 6px 10px; border-bottom: 1px solid #333; text-align: right; }
  th:first-child, td:first-child { text-align: left; }
  .ok { color: #4ade80; font-weight: 700; }
  .warn { color: #facc15; font-weight: 700; }
  .bad { color: #f87171; font-weight: 700; }
  .status { margin-top: 10px; padding: 10px; background: #18181b; border-radius: 6px;
            font-family: ui-monospace, monospace; font-size: 13px; white-space: pre-wrap; }
</style>
</head>
<body>
  <h1>SO-101 Live Joint Map (Torque OFF, Read-Only)</h1>
  <div class="bar" id="poseTabs"></div>
  <div class="bar">
    <span id="poseDesc" style="font-size:14px;color:#fde047;"></span>
    <button class="action-btn" onclick="samplePose()">Sample Pose + Save top_cam Still</button>
    <button class="fit-btn" onclick="fitMap()">Fit &amp; Save Joint Map</button>
  </div>
  <div class="grid">
    <div class="card">
      <h2>Target Reference (MuJoCo)</h2>
      <img class="view" id="refImg" src="/ref/0.jpg" alt="target">
    </div>
    <div class="card">
      <h2>Live top_cam</h2>
      <img class="view" src="/stream/top" alt="top_cam">
    </div>
    <div class="card">
      <h2>Live Joint Angles (LeRobot units)</h2>
      <table>
        <thead>
          <tr><th>Joint</th><th>Live</th><th>Delta vs [1/7]</th><th>Target</th><th>Check</th></tr>
        </thead>
        <tbody id="jointRows"></tbody>
      </table>
      <div class="status" id="statusBox">Sample [1/7] mjcf_home first to see deltas.</div>
    </div>
  </div>
<script>
let currentIdx = 0;
let posesMeta = [];
let sampled = {};

async function loadState() {
  const res = await fetch('/state');
  const st = await res.json();
  posesMeta = st.poses;
  sampled = st.sampled;

  const tabs = document.getElementById('poseTabs');
  tabs.innerHTML = '';
  posesMeta.forEach((p, idx) => {
    const b = document.createElement('button');
    const act = idx === currentIdx ? ' active' : '';
    const done = sampled[p.name] ? ' done' : '';
    b.className = 'pose-btn' + act + done;
    b.textContent = `[${idx+1}/7] ${p.name}` + (sampled[p.name] ? ' ✓' : '');
    b.onclick = () => {
      currentIdx = idx;
      document.getElementById('refImg').src = `/ref/${idx}.jpg`;
    };
    tabs.appendChild(b);
  });

  const cur = posesMeta[currentIdx];
  document.getElementById('poseDesc').textContent = cur.description;

  const home = sampled['mjcf_home'] ? sampled['mjcf_home'].lerobot_reading : null;
  const tbody = document.getElementById('jointRows');
  tbody.innerHTML = '';
  for (const j of st.joints) {
    const val = st.live[j];
    const target = cur.target_deg[j];
    let deltaStr = '-';
    let checkHtml = '<span class="warn">-</span>';
    if (home) {
      const d = val - home[j + '.pos'];
      deltaStr = (d >= 0 ? '+' : '') + d.toFixed(1) + (j === 'gripper' ? '%' : '°');
      if (currentIdx === 0) {
        checkHtml = '<span class="ok">BASE</span>';
      } else if (Math.abs(target) > 1e-3) {
        const absD = Math.abs(d);
        if (j === 'gripper') {
          checkHtml = absD > 45
            ? '<span class="ok">OK</span>'
            : '<span class="warn">OPEN MORE</span>';
        } else if (absD >= 41.0 && absD <= 49.0) {
          checkHtml = '<span class="ok">OK (41-49°)</span>';
        } else {
          checkHtml = `<span class="bad">AIM 45° (${absD.toFixed(0)}°)</span>`;
        }
      } else {
        checkHtml = Math.abs(d) <= 4.0
          ? '<span class="ok">OK</span>'
          : `<span class="warn">KEEP 0° (${d.toFixed(0)}°)</span>`;
      }
    }
    const unit = j === 'gripper' ? '%' : '°';
    const tr = document.createElement('tr');
    tr.innerHTML = (
      `<td>${j}</td><td>${val.toFixed(1)}${unit}</td><td>${deltaStr}</td>` +
      `<td>${target.toFixed(1)}${unit}</td><td>${checkHtml}</td>`
    );
    tbody.appendChild(tr);
  }
}

async function samplePose() {
  const res = await fetch(`/sample?idx=${currentIdx}`, {method: 'POST'});
  const out = await res.json();
  document.getElementById('statusBox').textContent = out.message;
  if (out.ok && currentIdx < 6) {
    currentIdx += 1;
    document.getElementById('refImg').src = `/ref/${currentIdx}.jpg`;
  }
}

async function fitMap() {
  const res = await fetch('/fit', {method: 'POST'});
  const out = await res.json();
  document.getElementById('statusBox').textContent = out.message;
}

setInterval(loadState, 150);
loadState();
</script>
</body>
</html>
"""


SAMPLED_POSES_FILENAME = "sampled_poses.json"


def _parse_pose_index(raw: str | None) -> int:
    """Return a valid ``DEFAULT_REFERENCE_POSES`` index or raise ``ValueError``."""
    if raw is None or raw == "":
        raise ValueError("missing 'idx' query parameter")
    try:
        idx = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"idx must be an integer, got {raw!r}") from None
    if not 0 <= idx < len(DEFAULT_REFERENCE_POSES):
        raise ValueError(
            f"idx {idx} out of range; expected 0..{len(DEFAULT_REFERENCE_POSES) - 1}"
        )
    return idx


def sampled_poses_backup_path(out_dir: str | Path) -> Path:
    """Return the progressive ``sampled_poses.json`` backup path under ``out_dir``."""
    return Path(out_dir) / SAMPLED_POSES_FILENAME


def write_sampled_poses_backup(sampled_poses: dict[str, Any], out_dir: str | Path) -> Path:
    """Persist the sampled-poses dict so ``--restore`` can reload it after a crash."""
    dest = sampled_poses_backup_path(out_dir)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(sampled_poses, indent=2) + "\n", encoding="utf-8")
    return dest


def load_sampled_poses(path: str | Path) -> dict[str, Any]:
    """Load a sampled-poses JSON payload written by :func:`write_sampled_poses_backup`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("sampled-poses JSON must be an object keyed by pose name")
    return data


def fit_and_persist_joint_map(
    sampled_poses: dict[str, Any],
    *,
    out_dir: str | Path,
    robot_id: str,
    calibration_path: str | Path | None,
) -> tuple[dict[str, Any], Path]:
    """Fit and persist a joint map even when residuals are out of tolerance.

    ``write_joint_map`` persists out-of-tolerance maps via structure-only
    validation; the strict plan gate (:func:`validate_joint_map`) still refuses
    them on live hardware.
    """
    ordered = [
        sampled_poses[p.name] for p in DEFAULT_REFERENCE_POSES if p.name in sampled_poses
    ]
    jmap = fit_joint_map(ordered, robot_id=robot_id, calibration_path=calibration_path)
    out_path = default_joint_map_output_path(out_dir, robot_id=robot_id)
    write_joint_map(jmap, out_path)
    return jmap, out_path


def format_fit_message(jmap: dict[str, Any], out_path: Path) -> str:
    """Build the UI message, never labelling an out-of-tolerance write as PASS."""
    res = jmap["residuals"]
    within_tolerance = bool(res["within_tolerance"])
    if within_tolerance:
        header = f"PASS: saved {out_path}"
    else:
        header = f"OUT OF TOLERANCE: saved {out_path} (not usable for live --mode plan)"
    return (
        f"{header}\n"
        f"max_abs_residual_rad={res['max_abs_residual_rad']:.4f} "
        f"({math.degrees(res['max_abs_residual_rad']):.2f} deg)\n"
        f"within_tolerance={within_tolerance}"
    )


def _raise_keyboard_interrupt(signum: int, frame: object) -> None:
    raise KeyboardInterrupt


def main() -> int:
    ap = argparse.ArgumentParser(description="Live browser UI for SO-101 joint-map.")
    ap.add_argument("--port", default=DEFAULT_PORT)
    ap.add_argument("--robot-id", default="follower")
    ap.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION_PATH)
    ap.add_argument("--top-index", type=int, default=1)
    ap.add_argument("--http-port", type=int, default=8766)
    ap.add_argument("--out", type=Path, default=DEFAULT_JOINT_MAP_DIR)
    ap.add_argument("--stills-dir", type=Path, default=Path("results/real_joint_map/stills"))
    ap.add_argument(
        "--restore",
        type=Path,
        default=None,
        help=(
            "Reload sampled poses from a progressive backup JSON written by a previous "
            "session (e.g. <--out>/sampled_poses.json) after a crash."
        ),
    )
    args = ap.parse_args()

    ref_jpegs = render_reference_jpegs()
    cam = _CameraThread(args.top_index)
    poller: _RobotPoller | None = None
    server: ThreadingHTTPServer | None = None
    previous_sigterm: Any = None
    try:
        # Treat SIGTERM like Ctrl-C so server shutdown always runs the cleanup below.
        previous_sigterm = signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
        poller = _RobotPoller(args.port, args.robot_id, args.calibration)
        sampled_poses: dict[str, dict[str, Any]] = (
            load_sampled_poses(args.restore)
            if args.restore is not None and args.restore.is_file()
            else {}
        )

        poses_meta = [
            {
                "name": p.name,
                "description": p.description,
                "mjcf_target_rad": dict(p.mjcf_target_rad),
                "target_deg": {
                    j: (
                        (p.mjcf_target_rad[j] / (math.radians(100.0) / 100.0))
                        if j == "gripper"
                        else math.degrees(p.mjcf_target_rad[j])
                    )
                    for j in JOINT_NAMES
                },
            }
            for p in DEFAULT_REFERENCE_POSES
        ]

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path in ("/", "/index.html"):
                    self._send(200, "text/html; charset=utf-8", HTML_PAGE.encode("utf-8"))
                elif self.path.startswith("/ref/") and self.path.endswith(".jpg"):
                    idx = int(self.path.split("/")[-1].split(".")[0])
                    self._send(200, "image/jpeg", ref_jpegs[idx])
                elif self.path == "/state":
                    payload = json.dumps(
                        {
                            "joints": list(JOINT_NAMES),
                            "live": poller.latest,
                            "poses": poses_meta,
                            "sampled": sampled_poses,
                            "error": poller.last_error,
                        }
                    ).encode("utf-8")
                    self._send(200, "application/json; charset=utf-8", payload)
                elif self.path == "/stream/top":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    try:
                        while True:
                            with cam.lock:
                                data = cam.raw_jpeg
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

            def do_POST(self) -> None:
                if self.path.startswith("/sample"):
                    raw_idx = self.path.split("idx=", 1)[1] if "idx=" in self.path else None
                    try:
                        idx = _parse_pose_index(raw_idx)
                    except ValueError as exc:
                        body = json.dumps({"ok": False, "message": str(exc)}).encode()
                        self._send(400, "application/json", body)
                        return
                    spec = DEFAULT_REFERENCE_POSES[idx]
                    reading = poller.sample_mean(samples=5)
                    sampled_poses[spec.name] = {
                        "name": spec.name,
                        "description": spec.description,
                        "mjcf_target_rad": dict(spec.mjcf_target_rad),
                        "lerobot_reading": reading,
                        "num_samples": 5,
                    }
                    backup_path = write_sampled_poses_backup(sampled_poses, args.out)
                    args.stills_dir.mkdir(parents=True, exist_ok=True)
                    still_path = args.stills_dir / f"{idx+1}_{spec.name}.jpg"
                    with cam.lock:
                        jpg = cam.raw_jpeg
                    if jpg is not None:
                        still_path.write_bytes(jpg)
                    msg = (
                        f"Sampled [{idx+1}/7] {spec.name} & saved {still_path}\n"
                        f"samples backup: {backup_path}"
                    )
                    body = json.dumps({"ok": True, "message": msg}).encode()
                    self._send(200, "application/json", body)
                elif self.path == "/fit":
                    try:
                        jmap, out_path = fit_and_persist_joint_map(
                            sampled_poses,
                            out_dir=args.out,
                            robot_id=args.robot_id,
                            calibration_path=args.calibration,
                        )
                        body = json.dumps(
                            {"ok": True, "message": format_fit_message(jmap, out_path)}
                        ).encode()
                        self._send(200, "application/json", body)
                    except Exception as exc:
                        self._send(
                            200,
                            "application/json",
                            json.dumps({"ok": False, "message": f"ERROR: {exc}"}).encode(),
                        )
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

        server = ThreadingHTTPServer(("127.0.0.1", args.http_port), Handler)
        print(f"Open in browser: http://127.0.0.1:{args.http_port}", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        cam.stop()
        if poller is not None:
            poller.close()
        if server is not None:
            server.server_close()
        if previous_sigterm is not None:
            signal.signal(signal.SIGTERM, previous_sigterm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
