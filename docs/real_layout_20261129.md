# Real SO-101 Layout & Hardware Check (2026-11-29)

Physical `layout39` setup verification recorded prior to `#25` (Real-to-Sim) and `#42` (`RealBackend`).

## 1. Measured Object Dimensions

- **Yellow sponge**: width `6.5 cm`, depth `10.5 cm`, height `3.0 cm` (portrait orientation)
- **White paper (goal)**: width `20.5 cm`, depth `30.0 cm` (portrait orientation)
- **Table (`layout39`)**: `140 cm × 70 cm`
  - Follower base (`12V`): `~68 cm` from left (`61 cm` from right), front edge `(0.0, 0.0) cm`
  - Paper center: `69 cm` from right, `27 cm` from front (`(27.0, 2.5) cm` in follower frame)
  - Sponge center: `54 cm` from right, `44 cm` from front (`(44.0, -12.5) cm` in follower frame)
  - Top camera (`Logitech C920`): right edge, `16 cm` from front (`(16.0, -66.5) cm`)

## 2. Quantitative `top_cam` Alignment Check (`so101-layout-check`)

Checked `top_still_1.jpg` against the Applied1 `layout39` reference frame (`L2_step22500_n10_trial01_act_20261030_051425.mp4`, frame 0) after physical adjustment:

- **Status**: `PASS`
- **Sponge**: `px=4982`, `centroid=(432.6, 242.2)`, `angle=-9.2 deg`, `bbox=(385, 208, 480, 275)`
  - vs Applied1 ref: `shift=16.9 px` (`dx=-14.8, dy=+8.2`), `angle_diff=8.1 deg`, `IoU=0.600`
- **Paper**: `px=34258`, `centroid=(392.4, 112.0)`, `angle=-14.8 deg`, `bbox=(268, 9, 519, 210)`
  - vs Applied1 ref: `shift=28.4 px` (`dx=-27.0, dy=+8.9`), `angle_diff=2.3 deg`, `IoU=0.744`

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
