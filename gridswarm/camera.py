"""Depth camera model.

The camera returns what a real depth camera plus an object detector would:
* ``rays``: one depth reading per image column (range to the first surface)
* ``detections``: recognised objects (tagged boxes, other bots) with the range
  to their centre and their bearing

Everything is relative to the bot (range in metres, bearing in radians). The
bot has to do the maths to turn this into grid cells.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .config import CameraConfig
from .geometry import Cell, heading_angle, point_to_cell, range_bearing


@dataclass
class Detection:
    kind: str          # "box" or "bot"
    object_id: str
    range_m: float
    bearing_rad: float


@dataclass
class DepthRay:
    bearing_rad: float
    range_m: float     # distance to the first surface, or max range
    hit: bool          # False if nothing within max range


@dataclass
class DepthFrame:
    heading: int                       # heading the frame was taken at (for drawing only)
    rays: list[DepthRay] = field(default_factory=list)
    detections: list[Detection] = field(default_factory=list)


@dataclass
class Phantom:
    """A false detection this camera keeps producing (glare, reflection, bad model).

    Used to create disagreements on purpose.
    """
    object_id: str
    cell: Cell


class DepthCamera:
    def __init__(self, cfg: CameraConfig, rng: np.random.Generator,
                 phantoms: Optional[list[Phantom]] = None):
        self.cfg = cfg
        self.rng = rng
        self.phantoms = phantoms or []

    def _range_noise(self, r: float) -> float:
        sigma = self.cfg.range_sigma_m + self.cfg.range_sigma_quad * r * r
        return float(self.rng.normal(0.0, sigma)) if sigma > 0 else 0.0

    def _bearing_noise(self) -> float:
        s = math.radians(self.cfg.bearing_sigma_deg)
        return float(self.rng.normal(0.0, s)) if s > 0 else 0.0

    def _in_view(self, origin: Cell, heading: int, target: Cell, cs: float) -> Optional[tuple[float, float]]:
        r, b = range_bearing(origin, heading, target, cs)
        if r <= 0 or r > self.cfg.max_range_m or abs(b) > math.radians(self.cfg.fov_deg / 2):
            return None
        return r, b

    def capture(self, world, bot_id: str) -> DepthFrame:
        body = world.bodies[bot_id]
        origin, heading, cs = body.cell, body.heading, world.cell_size
        frame = DepthFrame(heading=heading)

        # Depth image: march each column's ray until it hits something.
        half = math.radians(self.cfg.fov_deg / 2)
        n = max(self.cfg.n_rays, 1)
        stepsize = cs / 10
        for k in range(n):
            bearing = 0.0 if n == 1 else -half + 2 * half * k / (n - 1)
            theta = heading_angle(heading) + bearing
            dx, dy = math.cos(theta), math.sin(theta)
            d, hit = stepsize, False
            while d <= self.cfg.max_range_m:
                c = point_to_cell(origin[0] * cs + d * dx, origin[1] * cs + d * dy, cs)
                if c != origin and world.blocks_sight(c, bot_id):
                    hit = True
                    break
                d += stepsize
            rng = min(d, self.cfg.max_range_m)
            if hit:
                rng = max(stepsize, rng + self._range_noise(rng))
            frame.rays.append(DepthRay(bearing, rng, hit))

        # Object detector on top of the depth image.
        targets = [("box", b.box_id, b.cell) for b in world.boxes.values()]
        targets += [("bot", o.bot_id, o.cell) for o in world.bodies.values() if o.bot_id != bot_id]
        for kind, oid, cell in targets:
            rb = self._in_view(origin, heading, cell, cs)
            if rb is None or not world.line_of_sight(origin, cell, bot_id):
                continue
            if self.rng.random() < self.cfg.miss_prob:
                continue
            r, b = rb
            frame.detections.append(Detection(kind, oid, max(0.0, r + self._range_noise(r)),
                                              b + self._bearing_noise()))

        for ph in self.phantoms:
            rb = self._in_view(origin, heading, ph.cell, cs)
            if rb is not None and world.line_of_sight(origin, ph.cell, bot_id):
                frame.detections.append(Detection("box", ph.object_id, rb[0], rb[1]))
        return frame
