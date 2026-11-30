# Real SO-101 Layout & Hardware Check (2026-11-29)

Physical `layout39` setup verification recorded prior to `#25` (Real-to-Sim) and `#42` (`RealBackend`).

## 1. Measured Object Dimensions & Applied2 Source of Truth

- **2026-11-29 ruler measurements** (live Applied2 source of truth in `src/so101_classical_control/eval/data/layout39_conditions.json`, `sot_id: "2026-11-29"`):
  - **Table**: `140.0 cm × 70.0 cm`
  - **Yellow sponge**: width `6.5 cm`, depth `10.5 cm`, height `3.0 cm` (portrait orientation; image-plane yaw `-9.2 deg` measured in `results/layout_check/layout_check_report.json` is omitted in the axis-aligned MuJoCo scene)
  - **White paper (goal)**: width `20.5 cm`, depth `30.0 cm` (portrait orientation; image-plane yaw `-14.8 deg` measured in `results/layout_check/layout_check_report.json` is omitted in the axis-aligned MuJoCo scene)
- **Photo-fitted simulation poses** (fitted against `layout39` `top_cam` frames because object XY and camera height/tilt were not directly measured on 2026-11-29; see `docs/real2sim.md`):
  - **Paper center**: `(0.393, 0.122) m` in robot base frame
  - **Sponge center**: `(0.427, -0.085) m` in robot base frame
  - **Top camera (`top_cam`)**: `(0.348, -0.085, 0.628) m` with `fovy = 43.3 deg` and photo-fitted `xyaxes` (height and tilt were not directly measured)
- **Historical Applied1 placement record (2026-10-26, different site; retained only in `layout_geometry.applied1_20261026_record`)**:
  - Paper center: `69 cm` from right, `27 cm` from front (`(27.0, 2.5) cm`); sponge center: `54 cm` from right, `44 cm` from front (`(44.0, -12.5) cm`); top camera clamp: right edge, `16 cm` from front (`(16.0, -66.5) cm`); follower base: `~68 cm` from left (`61 cm` from right). Not an Applied2 measurement.

## 2. Quantitative `top_cam` Alignment Check (`so101-layout-check`)

Checked `top_still_1.jpg` against the Applied1 `layout39` reference frame (`L2_step22500_n10_trial01_act_20261030_051425.mp4`, frame 0) after physical adjustment. Full JSON output is committed at `results/layout_check/layout_check_report.json`.

- **Status**: `PASS` (`passed=true`, `image_size=640x480`)
- **Tolerances (`LayoutTolerances` defaults)**:
  - `min_sponge_px=1500`, `min_paper_px=5000`, `border_margin_px=0`
  - Sponge: `max_sponge_shift_px=30.0`, `max_sponge_angle_diff_deg=12.0`, `min_sponge_iou=0.55`
  - Paper: `max_paper_shift_px=30.0`, `max_paper_angle_diff_deg=10.0`, `min_paper_iou=0.65`

| Object | Pixels | Centroid `(x, y)` | Angle (deg) | BBox `(x1, y1, x2, y2)` | Shift (px) | `(dx, dy)` (px) | Angle diff (deg) | IoU |
| --- | ---: | --- | ---: | --- | ---: | --- | ---: | ---: |
| Sponge | `4982` | `(432.6, 242.2)` | `-9.2` | `(385, 208, 480, 275)` | `16.9` | `(-14.8, +8.2)` | `8.1` | `0.600` |
| Paper | `34258` | `(392.4, 112.0)` | `-14.8` | `(268, 9, 519, 210)` | `28.4` | `(-27.0, +8.9)` | `2.3` | `0.744` |

Raw `top_still_1..3.jpg` and preview stills are archived on Hugging Face (`yohei26/utokyo-pai-applied1-backup`, private dataset) rather than committed to git.

## 3. Port, Cameras, and Read-Only Joint Readings

- **Serial port**: `/dev/tty.usbmodem5B8E1163071`
- **Cameras**: `wrist_cam` = OpenCV index `0` (`USB2.0_CAM1`), `top_cam` = OpenCV index `1` (`HD Pro Webcam C920`)
- **Read-only rest-pose `Present_Position`** (torque OFF, no motion):
  - `shoulder_pan`: `-0.40 deg` (`-0.0069 rad`)
  - `shoulder_lift`: `-69.36 deg` (`-1.2106 rad`)
  - `elbow_flex`: `+96.79 deg` (`+1.6893 rad`)
  - `wrist_flex`: `+71.96 deg` (`+1.2559 rad`)
  - `wrist_roll`: `+81.36 deg` (`+1.4200 rad`)
  - `gripper`: `+30.11 %` (`0-100%`)
