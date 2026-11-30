# Real-to-Sim Scene Alignment (`#25`)

Alignment of `src/so101_classical_control/sim/assets/sponge_paper_scene.xml` with the sourced `layout39` desk geometry in `src/so101_classical_control/eval/data/layout39_conditions.json` (`sot_id: "2026-10-26"`), keeping the vendored SO-101 robot model, `wrist_cam`, marker sites, and physics parameters unchanged.

## 1. Sourced Geometry & Camera Fitting Scope

- **Sourced `layout39` geometry (`layout39_conditions.json`, `sot_id: "2026-10-26"`)**:
  - **Desk**: `140.0 cm × 70.0 cm` (top surface at `z = 0.000 m`)
  - **Yellow sponge**: `6.0 cm × 11.0 cm × 3.0 cm` (portrait orientation → MuJoCo half-extents `0.055 0.03 0.015 m`) at `sim_frame_xy_m = (0.44, -0.125) m`
  - **White paper (goal)**: `20.0 cm × 30.0 cm` (portrait orientation → MuJoCo half-extents `0.15 0.10 0.001 m`) at `sim_frame_xy_m = (0.27, 0.025) m`
  - **Overhead camera (`top_cam`) XY**: held at the sourced `sim_frame_xy_m.top_camera = (0.16, -0.665) m` (right-edge clamp coordinate); height `z` and orientation `xyaxes` are fitted because they were never measured.
  - **Intrinsics (`fovy`)**: `43.3°` for Logitech C920 at `640×480` (4:3 center crop of its native 16:9 `78°` diagonal FOV).
- **Real image sets**:
  - Committed comparison figures use 3 privacy-clean `640×480` `layout39` `top_cam` frames (`ep01`, `ep05`, `ep10`, frame 0; no people, hands, or personal items).

## 2. Scene XML Changes (`old -> new`)

Only `top_cam`, `desk`, `sponge`, and `paper` in `src/so101_classical_control/sim/assets/sponge_paper_scene.xml` were modified:

| Element | Attribute | Old (`main` `4e8dc59`) | New (`real2sim/25-layout39`) |
| --- | --- | --- | --- |
| `top_cam` | `pos` | `0.15 -0.35 0.60` | `0.16 -0.665 0.555` |
| `top_cam` | `xyaxes` | `0.919145 -0.393919 0.000000 0.332593 0.776050 0.535844` | `0.995573 0.065717 0.067196 -0.093450 0.768565 0.632910` |
| `top_cam` | `fovy` | `52` | `43.3` |
| `desk` | `pos` | `0.15 0 -0.02` | `0.304 0.035 -0.02` |
| `desk` | `size` | `0.45 0.35 0.02` | `0.35 0.70 0.02` |
| `sponge` | `pos` | `0.30 0.08 0.015` | `0.44 -0.125 0.015` |
| `sponge` | `size` | `0.045 0.03 0.015` | `0.055 0.03 0.015` |
| `paper` | `pos` | `0.30 -0.08 0.001` | `0.27 0.025 0.001` |
| `paper` | `size` | `0.06 0.045 0.001` | `0.15 0.10 0.001` |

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

| Real Frame | Paper Corner RMSE (px) | Paper Corners `(TL, BL, BR)` (px) | Sponge Center Error (px) | Desk Front-Edge RMSE (px) |
| --- | ---: | --- | ---: | ---: |
| `ep01` (frame 0) | `69.94` | `(68.2, 52.6, 85.2)` | `73.18` | `144.00` |
| `ep05` (frame 0) | `69.60` | `(67.6, 45.3, 88.9)` | `93.32` | `143.85` |
| `ep10` (frame 0) | `72.30` | `(71.1, 37.7, 96.0)` | `72.18` | `143.67` |

**Empirical note**: Holding `top_cam` XY at the sourced clamp coordinate `(0.16, -0.665) m` while fitting only `z` and `xyaxes` leaves ~`70 px` paper-corner / sponge-center residual and ~`144 px` oblique desk-edge offset because the physical VIJIM LS08 boom arm cantilevers the camera head inward over the desk from its right-edge clamp.

## 5. Issue #9 Camera-to-Base Pose Diff & Solver Verification

- **Old vs. New `top_cam` pose**:
  - Position difference: `318.36 mm` (`Δpos = [+0.010, -0.315, -0.045] m`)
  - Geodesic rotation angle (`R_old^T R_new`): `28.33 deg` (`0.494436 rad`)
- **Updated scene Issue #9 solver verification** (24 configurations, 276 motion pairs):
  - `camera_to_base_per_pose` max error: `1.706e-15 m` translation, `1.508e-16 rad` rotation
  - `solve_ax_xb` error: `4.710e-16 m` translation, `2.366e-16 rad` rotation
- **Issue #10 noise-robustness artifacts**: regenerated to match the updated `top_cam` pose (`0/50` solver errors across all methods).

## 6. Classical Pick-and-Place Pipeline Alignment (`#41` / `#45`)

Moving `sponge` to the sourced `layout39` reach (`r = 0.457 m` at `(0.44, -0.125) m`) exposed two physical constraints in `planning/pick_and_place.py`:
1. The fixed `15°` downward approach tilt exceeded the 5-DoF kinematic envelope beyond `r ≈ 0.32 m`. `_tilted_radial_approach` now scales radial tilt smoothly from `15°` (`r ≤ 0.28 m`) to `65°` (`r ≥ 0.45 m`).
2. At `r = 0.457 m`, `wrist_roll = +1.57 rad` placed `camera_mount` underneath the gripper, contacting the desk before the jaws reached the sponge. Setting `_WRIST_ROLL_ALIGN_RAD = -1.57 rad` keeps `camera_mount` on top, and `_FIXED_JAW_Y_OFFSET_M = 0.035 m` (within the verified `0.030–0.045 m` straddle band, marked `保留` pending real-robot verification in `#42`) completes pick-and-place (`result.success is True`) while passing soft joint limits and inverse-dynamics torque preflight.

`goals.GRIPPER_OPEN_RAD` was updated to `1.4` (documented as required in MuJoCo for the `6.0 cm` sponge width, since `0.9 rad` does not clear it) and imported into `planning/pick_and_place.py` so both modules agree. `sim/l03_demo.py`, `control/runner.py`, and `eval/data/layout39_conditions.json` (`goal.sim_success`) were synced to the sourced half-extents (`sponge: (0.055, 0.03)`, `paper: (0.15, 0.10)`).
