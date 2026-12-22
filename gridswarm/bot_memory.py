"""What a bot knows: its own camera, and what the other bots say on the radio."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .camera import DepthFrame, Detection
from .comms import Message, MsgType
from .geometry import Cell, measurement_to_cell
from .pushing import ArenaRules


@dataclass
class OtherBot:
    """Another bot, as last heard on the radio."""
    cell: Cell
    heading: int
    next_cell: Optional[Cell]       # cell it is moving into this tick
    tick: int                       # when it said so
    waiting_on: Optional[str]       # job someone else must finish before it can start
    reserve: set[Cell]              # cells its box will still be pushed through: keep out
    want: Optional[Cell]            # cell it is waiting to drive into (someone is standing there)
    job: Optional[str]              # job it is working on
    phase: Optional[str]            # "approach" | "push" | None
    facing: int                     # heading after this tick's action


class Memory:
    """Part of ``DeliveryBot`` (which sets up all the state in its ``__init__``).

    Every box position and route has a version number, and the newest version wins. Claims
    carry the sender's whole picture, so anything lost on the radio gets repaired.
    """

    # ---- radio
    def receive(self, messages: list[Message], tick: int) -> None:
        self.tick = tick
        for m in messages:
            p = m.payload
            if m.type == MsgType.POSE:
                self.others[m.sender] = OtherBot(tick=m.tick, **p)
            elif m.type == MsgType.CLAIMS:
                self.alloc.receive(m.sender, m.tick, p["claims"], p["done"], p["order"])
                for box, (cell, version, missing) in p["boxes"].items():
                    self._hear_box(m.sender, box, cell, version, missing)
                for box, (version, route) in p["routes"].items():
                    self._hear_route(box, version, route)
                new = p["unknown"] - self.unknown - set(self.box_cells.values())
                if new:
                    self.log(f"radio: {m.sender} says something unseen blocks {', '.join(map(str, sorted(new)))}")
                    self._set_unknown(self.unknown | new)
            elif m.type == MsgType.BOX_MOVED:
                self._hear_box(m.sender, p["box"], p["cell"], p["version"], p["why"] == "missing", p["why"] != "push")
            elif m.type == MsgType.ROUTE:
                self._hear_route(p["box"], p["version"], p["route"])

    def _whole_picture(self) -> dict:
        return {"claims": self.alloc.my_claims(), "done": sorted(self.alloc.done), "order": list(self.alloc.path),
                "boxes": {b: (c, self.box_version[b], b in self.missing) for b, c in self.box_cells.items()},
                "routes": {b: (v, self.routes[b]) for b, v in self.route_version.items()},
                "unknown": set(self.unknown)}

    def _hear_route(self, box: str, version: tuple[int, str], route: list) -> None:
        mine = self.route_version[box]
        if version[0] > mine[0] or (version[0] == mine[0] and version[1] < mine[1]):
            if version[0] > mine[0] and version[1] != self.id:
                self.log(f"radio: using {version[1]}'s new route for {box}")
            self.route_version[box], self.routes[box] = version, route
            self._cost_cache.clear()

    def _hear_box(self, sender: str, box: str, cell: Cell, version: int, missing: bool, announce: bool = False) -> None:
        if version < self.box_version[box] or (version == self.box_version[box] and sender >= self.id):
            return
        old, was_missing = self.box_cells[box], box in self.missing
        self.box_cells[box], self.box_version[box] = cell, version
        self._cost_cache.clear()
        if missing:
            self.missing.add(box)
            if self.current and self.current[0] == box:
                self._drop_job()
        else:
            self.missing.discard(box)
        if announce and missing and not was_missing:
            self.log(f"radio: {sender} says {box} is not at {cell}: help search")
        elif announce and was_missing and not missing:
            self.log(f"radio: {sender} found {box} at {cell}")
        elif announce and cell != old:
            self.log(f"radio: {sender} says {box} is at {cell}, not {old}")

    def _tell_box(self, box: str, cell: Cell, why: str) -> None:
        """Note where a box is and tell everyone. ``why``: push, accident, camera, found or missing."""
        self.box_cells[box] = cell
        self.box_version[box] += 1
        self._cost_cache.clear()
        self._send(MsgType.BOX_MOVED, {"box": box, "cell": cell, "version": self.box_version[box], "why": why})

    # ---- camera
    def perceive(self, frame: DepthFrame) -> None:
        """Correct the box positions the camera disagrees with.

        Messages arrive a tick late, so a box being pushed can look one cell off for a frame.
        A sighting only counts when two frames in a row agree.
        """
        self.last_frame = frame
        last, self._sightings = self._sightings, {}
        for d in frame.detections:
            box, cell = d.object_id, self._cell_of(d)
            if d.kind != "box" or (cell == self.box_cells[box] and box not in self.missing):
                continue
            self._sightings[box] = cell
            if last.get(box) != cell:
                continue
            found = box in self.missing
            self.log(f"camera: found {box} at {cell}" if found
                     else f"camera: {box} is at {cell}, not {self.box_cells[box]}")
            self.missing.discard(box)
            self._tell_box(box, cell, "found" if found else "camera")
            job = self.jobs().get(self.current)
            if job and job.box_id == box:
                self._abort(job, "camera says the box is elsewhere")
            else:
                self._replan(box, "camera correction")

    def _cell_of(self, d: Detection) -> Cell:
        return measurement_to_cell(self.cell, self.heading, d.range_m, d.bearing_rad, self.cfg.cell_size_m)

    def _sees(self, box: str, cell: Cell) -> bool:
        return any(d.object_id == box and self._cell_of(d) == cell for d in self.last_frame.detections)

    def _set_unknown(self, cells: set[Cell]) -> None:
        """Cells blocked by something nobody has identified yet count as obstacles."""
        self.unknown = cells
        self.rules = ArenaRules(self.rules.width, self.rules.height, self.base_obstacles | cells)
        self._cost_cache.clear()
