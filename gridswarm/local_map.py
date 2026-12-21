"""A bot's own occupancy map of the grid, built from its depth camera.

Each cell keeps an evidence score: a depth hit adds to it and a ray passing
through takes away from it. A single stray hit (a ray grazing a corner, a
noisy range) is cleared by the next few frames instead of becoming a
permanent phantom wall.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from .geometry import Cell, heading_angle, point_to_cell

UNKNOWN, FREE, OCCUPIED = -1, 0, 1

HIT = 2
MISS = 1
SCORE_MAX = 6
SCORE_MIN = -4


class LocalMap:
    def __init__(self, width: int, height: int, cell_size: float):
        self.width = width
        self.height = height
        self.cell_size = cell_size
        self.score = np.zeros((width, height), dtype=np.int8)
        self.seen = np.zeros((width, height), dtype=bool)

    def in_bounds(self, c: Cell) -> bool:
        return 0 <= c[0] < self.width and 0 <= c[1] < self.height

    def get(self, c: Cell) -> int:
        if not self.in_bounds(c):
            return OCCUPIED
        if not self.seen[c]:
            return UNKNOWN
        return OCCUPIED if self.score[c] > 0 else FREE

    def set(self, c: Cell, value: int) -> None:
        """Hard-set a cell (e.g. the cell I'm standing on, or one I bumped into)."""
        if self.in_bounds(c):
            self.seen[c] = True
            self.score[c] = SCORE_MAX if value == OCCUPIED else SCORE_MIN

    def _ray_cells(self, origin: Cell, theta: float, range_m: float, hit: bool) -> tuple[set[Cell], Cell | None]:
        cs = self.cell_size
        dx, dy = math.cos(theta), math.sin(theta)
        ox, oy = origin[0] * cs, origin[1] * cs
        free: set[Cell] = set()
        stepsize = cs / 5
        # Stop half a cell short of the surface so range noise can't clear a wall.
        limit = range_m - cs / 2 if hit else range_m
        d = stepsize
        while d <= limit:
            c = point_to_cell(ox + d * dx, oy + d * dy, cs)
            if c != origin and self.in_bounds(c):
                free.add(c)
            d += stepsize
        hit_cell = None
        if hit:
            # The surface is where the ray enters the cell; aim half a cell past it so
            # range noise in either direction usually still lands in the right cell.
            d_hit = range_m + 0.5 * cs
            hit_cell = point_to_cell(ox + d_hit * dx, oy + d_hit * dy, cs)
            if hit_cell == origin:
                hit_cell = None
        return free, hit_cell

    def integrate_frame(self, origin: Cell, heading: int, rays, skip_hits: Iterable[Cell] = ()) -> set[Cell]:
        """Fold one depth frame into the map. Returns cells seen as free in this frame."""
        skip = set(skip_hits)
        free_all: set[Cell] = set()
        hits: set[Cell] = set()
        for ray in rays:
            free, hit_cell = self._ray_cells(origin, heading_angle(heading) + ray.bearing_rad, ray.range_m, ray.hit)
            free_all |= free
            if hit_cell is not None and hit_cell not in skip and self.in_bounds(hit_cell):
                hits.add(hit_cell)
        free_all -= hits
        for c in free_all:
            self.seen[c] = True
            self.score[c] = max(SCORE_MIN, self.score[c] - MISS)
        for c in hits:
            self.seen[c] = True
            self.score[c] = min(SCORE_MAX, self.score[c] + HIT)
        return {c for c in free_all if self.score[c] <= 0}
