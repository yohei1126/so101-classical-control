# Hardware

The hardware setup consists of the following components:

- **SO-101 arm**: 5 DoF + gripper.
- **Top camera** (`top_cam`): Fixed to the `140 × 70 cm` desk in an eye-to-hand configuration (camera-to-base calibration), aligned to the Applied2 `2026-11-29` `layout39` overhead view (`pos (0.348, -0.085, 0.628)` m, `fovy 43.3 deg`, photo-fitted height and tilt), looking at the sponge, the paper, and the arm.
- **Wrist camera** (`wrist_cam`): Mounted on the arm in an eye-in-hand configuration (AX=XB calibration).
- **Marker frames**: `desk_marker` on the desk top surface, and `ee_marker` on the fixed gripper body. They are frames only; nothing detects them in an image yet.

The cameras, their simulated poses and field of view, the marker placement, and the axis convention are documented in [cameras.md](cameras.md).

## Real-Robot Driver and Status (`RealBackend`)

- **Driver**: LeRobot `SO101Follower` / `SO101FollowerConfig` (`lerobot.robots.so_follower`, `lerobot==0.6.1` in `~/work/lerobot-hw/.venv`), using `use_degrees=True` for the 5 arm joints (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`) and `MotorNormMode.RANGE_0_100` (`0–100`) for `gripper`.
- **Execution status**: `RealBackend` and `so101-real-dry-run` / `so101-real-run` are implemented, and `so101-real-dry-run` has been verified without writing to the motor bus. **No live motor commands have been sent to the physical SO-101 arm yet.**
- **Artifacts policy** (Issue #42): heavy rollout videos, raw logs, and model backups are stored in the private Hugging Face dataset (`yohei26`); `run-record/1` metadata and `so101-preflight compare` inputs stay in `eval`; code, summary tables, and reproduction steps stay in GitHub.
