# Real-to-Sim Scene Alignment (`#25`)

Alignment of `src/so101_classical_control/sim/assets/sponge_paper_scene.xml` with the Applied2 `2026-11-29` `layout39` source of truth in `src/so101_classical_control/eval/data/layout39_conditions.json` (`sot_id: "2026-11-29"`), keeping the vendored SO-101 robot model, `wrist_cam`, marker sites, and physics parameters unchanged. Scene fitting and documentation were performed with Gemini 4 Hydrogen (`gemini-4-hydrogen`).

## 1. Source of Truth & Fitting Scope (`sot_id: "2026-11-29"`)

- **Ruler-measured dimensions** (`docs/real_layout_20261129.md`):
  - **Desk**: `140.0 cm × 70.0 cm` (top surface at `z = 0.000 m`)
  - **Yellow sponge**: `6.5 cm × 10.5 cm × 3.0 cm` (portrait orientation → MuJoCo half-extents `0.0525 0.0325 0.015 m`)
  - **White paper (goal)**: `20.5 cm × 30.0 cm` (portrait orientation → MuJoCo half-extents `0.15 0.1025 0.001 m`)
- **Omitted 2026-11-29 object yaw**: `results/layout_check/layout_check_report.json` measures image-plane yaw of `-9.2 deg` (sponge) and `-14.8 deg` (paper); both bodies remain axis-aligned (`0 deg` yaw) in the MuJoCo scene.
- **Photo-fitted poses**:
  - **Sponge XY**: `(0.427, -0.085) m` (fitted)
  - **Paper XY**: `(0.393, 0.122) m` (fitted)
  - **Overhead camera (`top_cam`)**: `pos = (0.348, -0.085, 0.628) m` and `xyaxes = 0.964568 -0.208547 -0.161604 0.220574 0.973508 0.060246` (XY, height `z`, and tilt `xyaxes` are photo-fitted; camera height and tilt were not directly measured).
  - **Intrinsics (`fovy`)**: `43.3°` for Logitech C920 at `640×480` (4:3 center crop of its native 16:9 `78°` diagonal FOV).
- **Historical Applied1 record (`2026-10-26`, different site)**: retained only as `layout_geometry.applied1_20261026_record` in `layout39_conditions.json`.
- **Real image sets**:
  - Committed comparison figures use 3 privacy-clean `640×480` `layout39` `top_cam` frames (`ep01`, `ep05`, `ep10`, frame 0; no people, hands, or personal items).
  - The 2026-11-29 physical stills (`top_still_1..3.jpg`, archived privately on Hugging Face) contain a hand/laptop at the far-left edge and are not committed; geometric reprojection against `top_still_1.jpg`'s recorded centroids (`results/layout_check/layout_check_report.json`) is reported in Section 4.

## 2. Scene XML Changes (`old -> new`)

Only `top_cam`, `desk`, `sponge`, and `paper` in `src/so101_classical_control/sim/assets/sponge_paper_scene.xml` were modified:

| Element | Attribute | Old (`main` `4e8dc59`) | New (`real2sim/25-layout39`) |
| --- | --- | --- | --- |
| `top_cam` | `pos` | `0.15 -0.35 0.60` | `0.348 -0.085 0.628` |
| `top_cam` | `xyaxes` | `0.919145 -0.393919 0.000000 0.332593 0.776050 0.535844` | `0.964568 -0.208547 -0.161604 0.220574 0.973508 0.060246` |
| `top_cam` | `fovy` | `52` | `43.3` |
| `desk` | `pos` | `0.15 0 -0.02` | `0.304 0.035 -0.02` |
| `desk` | `size` | `0.45 0.35 0.02` | `0.35 0.70 0.02` |
| `sponge` | `pos` | `0.30 0.08 0.015` | `0.427 -0.085 0.015` |
| `sponge` | `size` | `0.045 0.03 0.015` | `0.0525 0.0325 0.015` |
| `paper` | `pos` | `0.30 -0.08 0.001` | `0.393 0.122 0.001` |
| `paper` | `size` | `0.06 0.045 0.001` | `0.15 0.1025 0.001` |

Untouched: `robotstudio_so101/so101.xml`, `wrist_cam`, `desk_marker`, `ee_marker`, `<option>`, `<default>`, `mass`, `friction`, materials, and lights.

## 3. Side-by-Side Visual Comparisons

Each figure shows `[Real top_cam | Sim before (q=0) | Sim after (q=0) | Overlay (Real + Sim after + projected edges)]` with desk front edge (cyan), paper boundary (green), and sponge top/bottom edges (magenta).

### Set 1 (`ep01`, frame 0)
![Real-to-Sim comparison Set 1 (ep01)](images/real2sim_set1_ep01.png)

### Set 2 (`ep05`, frame 0)
![Real-to-Sim comparison Set 2 (ep05)](images/real2sim_set2_ep05.png)

### Set 3 (`ep10`, frame 0)
![Real-to-Sim comparison Set 3 (ep10)](images/real2sim_set3_ep10.png)

## 4. Pixel Reprojection Metrics (`640×480`)

Generated from `results/real2sim_pixel_metrics.json`:

| Real Frame | Paper Corner RMSE (px) | Paper Corners `(TL, BL, BR)` (px) | Sponge Center Error (px) | Desk Front-Edge RMSE (px) |
| --- | ---: | --- | ---: | ---: |
| `ep01 (frame 0)` | `10.41` | `(12.4, 9.8, 8.6)` | `24.55` | `2.34` |
| `ep05 (frame 0)` | `2.35` | `(1.7, 2.4, 2.8)` | `19.48` | `2.46` |
| `ep10 (frame 0)` | `10.88` | `(14.8, 9.4, 6.9)` | `6.76` | `2.91` |

**2026-11-29 `top_still_1.jpg` geometric projection vs. `results/layout_check/layout_check_report.json`**:
- **Sponge center**: sim `(498.89, 259.91)` vs. real `(432.62, 242.22)` → `68.58 px`
- **Paper center**: sim `(417.40, 73.46)` vs. real `(392.42, 112.01)` → `45.93 px`

## 5. Issue #9 Camera-to-Base Pose Diff & Solver Verification

- **Old vs. New `top_cam` pose**:
  - Position difference: `331.98 mm` (`Δpos = [+0.198, +0.265, +0.028] m`)
  - Geodesic rotation angle (`R_old^T R_new`): `33.01 deg` (`0.576134 rad`)
- **Updated scene Issue #9 solver verification** (24 configurations, 276 motion pairs):
  - `camera_to_base_per_pose` worst error: `6.674e-16 m` translation, `1.053e-16 rad` rotation
  - `solve_ax_xb` error: `2.834e-16 m` translation, `1.651e-16 rad` rotation
- **Issue #10 noise-robustness artifacts**: regenerated (`0/50` solver errors across all methods).

## 6. Observed Pick-and-Place & Condition Sync Facts (`#41` / `#45`)

- `goal.sim_success` in `eval/data/layout39_conditions.json`, `sim/l03_demo.py` (`SPONGE_HALF_EXTENTS`, `PAPER_HALF_EXTENTS`), and `control/runner.py` (`_PAPER_HALF_EXTENTS_M`) match the `2026-11-29` ruler half-extents `(0.0525, 0.0325)` (sponge) and `(0.15, 0.1025)` (paper).
- `goals.GRIPPER_OPEN_RAD` is `1.65 rad` (marked `保留` pending Issue `#42`; within the `[-0.174533, 1.7453292] rad` hinge range) and is shared with `planning/pick_and_place.py`.
- In MuJoCo at the `2026-11-29` Applied2 poses (`sponge (0.427, -0.085) m`, `6.5 cm` width; `paper (0.393, 0.122) m`), `plan_pick_and_place_trajectory` with `_WRIST_ROLL_ALIGN_RAD = -1.57`, `_GRASP_Z_OFFSET_M = -0.005`, `_PLACE_Y_OFFSET_M = 0.020`, `GRIPPER_OPEN_RAD = 1.65` (all `保留` pending `#42`), and `_FIXED_JAW_Y_OFFSET_M = 0.035` completes pick-and-place (`result.success is True`) across `jaw_y_offset_m` in `0.035–0.045 m` while passing soft joint limits and inverse-dynamics torque preflight.
