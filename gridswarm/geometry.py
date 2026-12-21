"""Grid geometry shared by the simulator and the bots.

Conventions
-----------
* A cell is ``(x, y)`` with x pointing east and y pointing north.
* Cell ``(i, j)`` is centred at ``(i * cell_size, j * cell_size)`` metres,
  so a point maps to a cell by rounding.
* Headings are line-following directions: 0=East, 1=North, 2=West, 3=South.
* Bearings are relative to the heading, counter-clockwise positive (radians).
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Iterator, Optional

Cell = tuple[int, int]

HEADING_VECTORS: dict[int, Cell] = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}
HEADING_NAMES = "ENWS"


class Action(Enum):
    WAIT = "wait"
    FORWARD = "forward"
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"


def heading_angle(heading: int) -> float:
    return heading * math.pi / 2


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def step(cell: Cell, heading: int) -> Cell:
    dx, dy = HEADING_VECTORS[heading]
    return (cell[0] + dx, cell[1] + dy)


def neighbors4(cell: Cell) -> Iterator[Cell]:
    for h in range(4):
        yield step(cell, h)


def manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def chebyshev(a: Cell, b: Cell) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def apply_turn(heading: int, action: Action) -> int:
    if action == Action.TURN_LEFT:
        return (heading + 1) % 4
    if action == Action.TURN_RIGHT:
        return (heading - 1) % 4
    return heading


def heading_between(a: Cell, b: Cell) -> Optional[int]:
    """Heading that moves from ``a`` to the 4-neighbour ``b``."""
    for h, (dx, dy) in HEADING_VECTORS.items():
        if (a[0] + dx, a[1] + dy) == b:
            return h
    return None


def turn_towards(heading: int, target: int) -> Action:
    diff = (target - heading) % 4
    if diff == 0:
        return Action.WAIT
    return Action.TURN_RIGHT if diff == 3 else Action.TURN_LEFT


def range_bearing(from_cell: Cell, heading: int, to_cell: Cell, cell_size: float) -> tuple[float, float]:
    """True range (m) and bearing (rad) from a bot to a cell centre."""
    dx = (to_cell[0] - from_cell[0]) * cell_size
    dy = (to_cell[1] - from_cell[1]) * cell_size
    return math.hypot(dx, dy), wrap_angle(math.atan2(dy, dx) - heading_angle(heading))


def measurement_to_cell(from_cell: Cell, heading: int, range_m: float, bearing_rad: float,
                        cell_size: float) -> Cell:
    """Turn a depth-camera measurement into a grid cell.

    "The box is 1.0 m away, 20 degrees to my left, each cell is 10 cm"
    -> walk 10 cells along that direction from my own cell and round.
    """
    theta = heading_angle(heading) + bearing_rad
    return (from_cell[0] + round(range_m * math.cos(theta) / cell_size),
            from_cell[1] + round(range_m * math.sin(theta) / cell_size))


def point_to_cell(x: float, y: float, cell_size: float) -> Cell:
    return (round(x / cell_size), round(y / cell_size))


def bresenham(a: Cell, b: Cell) -> list[Cell]:
    """Cells on the straight line from a to b, both ends included."""
    x0, y0 = a
    x1, y1 = b
    dx, dy = abs(x1 - x0), -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    cells = []
    while True:
        cells.append((x0, y0))
        if (x0, y0) == (x1, y1):
            return cells
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def turns_to_see(from_cell: Cell, heading: int, target: Cell, cell_size: float,
                 fov_deg: float, max_range_m: float, margin_deg: float = 3.0) -> Optional[tuple[int, int]]:
    """Fewest 90-degree turns that put ``target`` inside the camera FOV.

    Returns ``(turns, heading_after)`` or ``None`` if it is out of range.
    Line-of-sight is not checked here.
    """
    rng, _ = range_bearing(from_cell, heading, target, cell_size)
    if rng > max_range_m or target == from_cell:
        return None
    half = math.radians(fov_deg / 2 - margin_deg)
    for turns, h in ((0, heading), (1, (heading + 1) % 4), (1, (heading - 1) % 4), (2, (heading + 2) % 4)):
        _, bearing = range_bearing(from_cell, h, target, cell_size)
        if abs(bearing) <= half:
            return turns, h
    return None
