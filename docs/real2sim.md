# Real-to-Sim Scene Alignment (`#25`)

Alignment of `src/so101_classical_control/sim/assets/sponge_paper_scene.xml` with the physical `layout39` desk setup (verified on 2026-11-29 in `docs/real_layout_20261129.md`), keeping the vendored SO-101 robot model, `wrist_cam`, marker sites, and physics parameters unchanged.

## 1. Measured Geometry & Image Sources

- **2026-11-29 ruler measurements** (`docs/real_layout_20261129.md`):
  - **Desk**: `140.0 cm × 70.0 cm` (top surface at `z = 0.000 m`)
  - **Yellow sponge**: `6.5 cm × 10.5 cm × 3.0 cm` (portrait orientation → MuJoCo half-extents `0.0525 0.0325 0.015 m`)
  - **White paper (goal)**: `20.5 cm × 30.0 cm` (portrait orientation → MuJoCo half-extents `0.15 0.1025 0.001 m`)
- **Overhead camera (`top_cam`)**: Logitech C920 at `640×480` (4:3 center crop of its native 16:9 `78°` diagonal FOV, yielding `fovy = 43.3°`).
- **Real image sets**:
  - Committed comparison figures use 3 privacy-clean `640×480` `layout39` `top_cam` frames (`ep01`, `ep05`, `ep10`, frame 0; no people, hands, or personal items).
  - The 2026-11-29 physical stills (`top_still_1..3.jpg`, archived privately on Hugging Face) contain a hand/laptop at the far-left edge and are not committed; geometric reprojection against `top_still_1.jpg`'s recorded centroids (`results/layout_check/layout_check_report.json`) is reported below.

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

| Real Frame | Paper Corner RMSE (px) | Paper Corners `(TL, BL, BR)` (px) | Sponge Center Error (px) | Desk Front-Edge RMSE (px) |
| --- | ---: | --- | ---: | ---: |
| `ep01` (frame 0) | `10.41` | `(12.4, 9.8, 8.6)` | `24.55` | `2.34` |
| `ep05` (frame 0) | `2.35` | `(1.7, 2.4, 2.8)` | `19.48` | `2.46` |
| `ep10` (frame 0) | `10.88` | `(14.8, 9.4, 6.9)` | `6.76` | `2.91` |

**Cross-check against 2026-11-29 `top_still_1.jpg`** (geometric projection of MuJoCo object centers vs. recorded HSV centroids in `results/layout_check/layout_check_report.json`):
- **Sponge center**: sim `(500.9, 259.5)` vs. real `(432.6, 242.2)` → `70.45 px`
- **Paper center**: sim `(417.4, 73.1)` vs. real `(392.4, 112.0)` → `46.20 px`
- Note: running HSV-based `so101-layout-check` directly on the MuJoCo render misclassifies the yellow simulated SO-101 arm as the yellow sponge (unlike the black physical arm), so geometric projection is used for sim-to-real evaluation.

## 5. Issue #9 Camera-to-Base Pose Diff & Solver Verification

- **Old vs. New `top_cam` pose**:
  - Position difference: `331.98 mm` (`Δpos = [+0.198, +0.265, +0.028] m`)
  - Geodesic rotation angle (`R_old^T R_new`): `33.01 deg` (`0.576134 rad`)
- **Updated scene Issue #9 solver verification** (24 configurations, 276 motion pairs):
  - `camera_to_base_per_pose` worst error: `6.674e-16 m` translation, `1.053e-16 rad` rotation
  - `solve_ax_xb` error: `2.834e-16 m` translation, `1.651e-16 rad` rotation
- **Issue #10 noise-robustness artifacts**: regenerated via `python -m so101_classical_control.eval.noise_robustness` and `--render-docs` (`0/50` solver errors across all methods).

## 6. Classical Pick-and-Place Pipeline Alignment (`#41` / `#45`)

Moving `sponge` and `paper` from `r = 0.31 m` to the physical `layout39` reach (`r = 0.41–0.44 m`) exposed two physical constraints in `planning/pick_and_place.py`:
1. The fixed `15°` downward approach tilt exceeded the 5-DoF kinematic envelope beyond `r ≈ 0.32 m`. `_tilted_radial_approach` now scales radial tilt smoothly from `15°` (`r ≤ 0.28 m`) to `65°` (`r ≥ 0.45 m`).
2. At extended reach, `wrist_roll = +1.57 rad` placed `camera_mount` underneath the gripper, contacting the desk before the jaws reached the sponge. Setting `_WRIST_ROLL_ALIGN_RAD = -1.57 rad` keeps `camera_mount` on top, and straddling the `6.5 cm` sponge with `_FIXED_JAW_Y_OFFSET_M = 0.035 m`, `_GRASP_Z_OFFSET_M = -0.005 m`, and `_GRIPPER_OPEN_RAD = 1.65 rad` completes pick-and-place (`result.success is True`) while passing soft joint limits and inverse-dynamics torque preflight.

`sim/l03_demo.py`, `control/runner.py`, and `eval/data/layout39_conditions.json` (`goal.sim_success`) were synced to the updated MuJoCo half-extents (`sponge: (0.0525, 0.0325)`, `paper: (0.15, 0.1025)`).
