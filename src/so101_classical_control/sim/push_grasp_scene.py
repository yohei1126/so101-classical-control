"""Access to the push-then-grasp MuJoCo scene and its documented layout.

The scene (:data:`push_grasp_scene_xml_path`) is derived from the sponge-to-paper
scene: same arm, desk, ``top_cam``, and ``desk_marker``. It adds a raised board
whose ``+X`` edge is a reachable "desk edge" and a thin flat book lying on the
board.

All positions are metres in the MuJoCo world frame, which for this scene shares
the robot ``baseframe`` (the base site is at the origin with identity
orientation). See ``docs/push_grasp.md`` for the layout rationale.
"""

from pathlib import Path
from typing import Final

__all__ = [
    "BOARD_CENTER_XY_M",
    "BOARD_EDGE_X_M",
    "BOARD_HALF_EXTENTS_M",
    "BOARD_TOP_Z_M",
    "BOOK_HALF_EXTENTS_M",
    "BOOK_INITIAL_CENTER_M",
    "push_grasp_scene_xml_path",
]

#: Board centre in the world ``x, y`` plane.
BOARD_CENTER_XY_M: Final[tuple[float, float]] = (0.26, 0.0)

#: Board half extents ``(x, y, z)``; the top surface is ``BOARD_TOP_Z_M``.
BOARD_HALF_EXTENTS_M: Final[tuple[float, float, float]] = (0.10, 0.12, 0.01)

#: Board top surface height (``0.01`` centre + ``0.01`` half height).
BOARD_TOP_Z_M: Final[float] = 0.02

#: World ``x`` of the board's ``+X`` edge, the documented reachable desk edge.
BOARD_EDGE_X_M: Final[float] = BOARD_CENTER_XY_M[0] + BOARD_HALF_EXTENTS_M[0]

#: Book half extents ``(x, y, z)``: an 8 x 6 x 2 cm flat book.
BOOK_HALF_EXTENTS_M: Final[tuple[float, float, float]] = (0.04, 0.03, 0.010)

#: Book centre at the documented starting layout (lying flat on the board).
BOOK_INITIAL_CENTER_M: Final[tuple[float, float, float]] = (
    0.24,
    0.0,
    BOARD_TOP_Z_M + BOOK_HALF_EXTENTS_M[2],
)


def push_grasp_scene_xml_path() -> Path:
    """Return the path to the push-then-grasp MuJoCo scene."""
    return Path(__file__).resolve().parent / "assets" / "push_grasp_scene.xml"
