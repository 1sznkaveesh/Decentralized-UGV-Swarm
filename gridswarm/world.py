"""Ground-truth grid world. Only the simulator and the camera model read this;
bots never do."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .geometry import Action, Cell, apply_turn, bresenham, step


@dataclass
class Box:
    box_id: str
    cell: Cell
    color: tuple[int, int, int] = (200, 60, 60)


@dataclass
class BotBody:
    bot_id: str
    cell: Cell
    heading: int


class GridWorld:
    def __init__(self, width: int, height: int, cell_size: float = 0.1):
        self.width = width
        self.height = height
        self.cell_size = cell_size
        self.obstacles: set[Cell] = set()
        self.boxes: dict[str, Box] = {}
        self.bodies: dict[str, BotBody] = {}
        self.bumps = 0

    # --- construction -------------------------------------------------
    def add_wall(self, a: Cell, b: Cell) -> None:
        for c in bresenham(a, b):
            self.obstacles.add(c)

    def add_box(self, box_id: str, cell: Cell, color=(200, 60, 60)) -> None:
        self.boxes[box_id] = Box(box_id, cell, color)

    def add_bot(self, bot_id: str, cell: Cell, heading: int) -> None:
        if not self.is_traversable(cell):
            raise ValueError(f"start cell {cell} for {bot_id} is blocked")
        self.bodies[bot_id] = BotBody(bot_id, cell, heading)

    # --- queries -------------------------------------------------------
    def in_bounds(self, cell: Cell) -> bool:
        return 0 <= cell[0] < self.width and 0 <= cell[1] < self.height

    def box_at(self, cell: Cell) -> Optional[Box]:
        for box in self.boxes.values():
            if box.cell == cell:
                return box
        return None

    def bot_at(self, cell: Cell) -> Optional[BotBody]:
        for body in self.bodies.values():
            if body.cell == cell:
                return body
        return None

    def blocks_sight(self, cell: Cell, observer: Optional[str] = None) -> bool:
        if not self.in_bounds(cell) or cell in self.obstacles or self.box_at(cell):
            return True
        body = self.bot_at(cell)
        return body is not None and body.bot_id != observer

    def is_traversable(self, cell: Cell) -> bool:
        return (self.in_bounds(cell) and cell not in self.obstacles
                and self.box_at(cell) is None and self.bot_at(cell) is None)

    def line_of_sight(self, a: Cell, b: Cell, observer: Optional[str] = None) -> bool:
        """True if nothing blocks the straight line strictly between a and b."""
        return not any(self.blocks_sight(c, observer) for c in bresenham(a, b)[1:-1])

    # --- dynamics ------------------------------------------------------
    def apply(self, bot_id: str, action: Action) -> bool:
        """Execute an action. Returns False if a forward move bumped into something."""
        body = self.bodies[bot_id]
        if action == Action.FORWARD:
            nxt = step(body.cell, body.heading)
            if not self.is_traversable(nxt):
                self.bumps += 1
                return False
            body.cell = nxt
        elif action in (Action.TURN_LEFT, Action.TURN_RIGHT):
            body.heading = apply_turn(body.heading, action)
        return True
