"""Tests ensuring docs/real2sim.md pixel metrics match committed JSON."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
METRICS_JSON = REPO_ROOT / "results" / "real2sim_pixel_metrics.json"
REAL2SIM_DOC = REPO_ROOT / "docs" / "real2sim.md"


def _format_pixel_table(metrics: dict) -> str:
    lines = [
        "| Real Frame | Paper Corner RMSE (px) | Paper Corners `(TL, BL, BR)` (px) | "
        "Sponge Center Error (px) | Desk Front-Edge RMSE (px) |",
        "| --- | ---: | --- | ---: | ---: |",
    ]
    for row in metrics["frames"]:
        tl, bl, br = row["paper_corners_tl_bl_br_px"]
        lines.append(
            f"| `{row['frame']}` | `{row['paper_corner_rmse_px']:.2f}` | "
            f"`({tl:.1f}, {bl:.1f}, {br:.1f})` | "
            f"`{row['sponge_center_error_px']:.2f}` | "
            f"`{row['desk_front_edge_rmse_px']:.2f}` |"
        )
    return "\n".join(lines)


def test_real2sim_section4_table_matches_committed_json() -> None:
    metrics = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    expected_table = _format_pixel_table(metrics)
    doc_text = REAL2SIM_DOC.read_text(encoding="utf-8")
    assert expected_table in doc_text

    lc = metrics["layout_check_20261129"]
    assert f"`{lc['sponge_error_px']:.2f} px`" in doc_text
    assert f"`{lc['paper_error_px']:.2f} px`" in doc_text
