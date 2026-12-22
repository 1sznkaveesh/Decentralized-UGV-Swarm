"""Driving, and the traffic rules that keep bots out of each other's way."""

from __future__ import annotations

from typing import Callable, Optional

from .bot_memory import OtherBot
from .geometry import Action, Cell, apply_turn, step
from .pushing import Pose, plan_energy


class Driving:
    """Part of ``DeliveryBot``. Waiting costs no energy, so a bot prefers waiting to driving around."""

    def _drive_to(self, goal: Callable[[Pose], bool], goal_cell: Cell) -> Action:
        """Next move along the cheapest path. Wait for a bot in the way; after a while, go around it."""
        boxes, bots = set(self.box_cells.values()), self._bot_cells()
        action = self._first_move(goal, boxes, goal_cell)
        front = step(self.cell, self.heading)
        if action != Action.FORWARD or front not in bots:
            self._drive_blocked_since = None
            return action or Action.WAIT
        if self._drive_blocked_since is None:
            self._drive_blocked_since = self.tick
        self.want = front               # tell whoever stands there
        if self.tick - self._drive_blocked_since <= self.dcfg.wait_patience_ticks:
            return Action.WAIT
        return self._first_move(goal, boxes | bots, goal_cell) or Action.WAIT

    def _first_move(self, goal: Callable[[Pose], bool], blocked: set[Cell], goal_cell: Cell) -> Optional[Action]:
        path = plan_energy((self.cell, self.heading), goal, lambda c: self.rules.bot_may_enter(c, blocked),
                           self.energy, heuristic_cell=goal_cell)
        return path[1][0] if path and path[1] else None

    def _cell_after(self, actions: list[Action]) -> Cell:
        cell, heading = self.cell, self.heading
        for a in actions:
            if a == Action.FORWARD:
                cell = step(cell, heading)
            else:
                heading = apply_turn(heading, a)
        return cell

    # ---- where other bots are
    def _recent(self) -> dict[str, OtherBot]:
        """The other bots I have heard from lately."""
        return {i: o for i, o in self.others.items() if self.tick - o.tick <= self.dcfg.pose_stale_ticks}

    def _bot_cells(self, pushing: bool = False) -> set[Cell]:
        """Cells to keep out of: other bots, where they move next, and the lines they push along.

        Where two push lines cross, the lower id goes first, so a pushing bot ignores the
        push lines of bots with a higher id.
        """
        cells = set()
        for i, o in self._recent().items():
            cells |= {o.cell, o.next_cell or o.cell}
            if not (pushing and i > self.id):
                cells |= o.reserve
        return cells

    def _active_cells(self) -> set[Cell]:
        """Cells the jobs in progress will use, and goals still waiting for their box."""
        jobs = self.jobs()
        active = {g for b, g in self.goals.items() if not self.delivered(b)}
        for j in self._started_by_others() & jobs.keys():
            active |= {*jobs[j].cells(), jobs[j].stand[0]}
        return active

    # ---- who goes first
    @staticmethod
    def _rank(job: Optional[str], phase: Optional[str]) -> int:
        """Pushing (0) beats driving to a job (1), which beats having no job (2). Then the lower id wins."""
        return 0 if job and phase == "push" else 1 if job else 2

    def _make_way(self) -> Optional[Action]:
        """Step aside for a higher-ranked bot that wants my cell, to the cheapest cell off its way.

        The strict ranking means two bots never keep dodging each other: a bot that does
        not outrank me goes around me instead.
        """
        if self.phase == "push":
            return None
        if self.cell == self._yield_to:
            self._yield_to = None
        my_rank = (self._rank(self.current, self.phase), self.id)
        wanting = {i: o for i, o in self._recent().items()
                   if o.want == self.cell and (self._rank(o.job, o.phase), i) < my_rank}
        blocked = set(self.box_cells.values()) | self._bot_cells()
        if wanting:
            avoid = self._active_cells()
            for o in wanting.values():
                dx, dy = self.cell[0] - o.cell[0], self.cell[1] - o.cell[1]
                line = {(self.cell[0] + dx * k, self.cell[1] + dy * k) for k in range(5)}    # through me and beyond
                avoid |= o.reserve | {o.cell} | line
            path = plan_energy((self.cell, self.heading), lambda pose: pose[0] not in avoid,
                               lambda c: self.rules.bot_may_enter(c, blocked), self.energy, max_expansions=4000)
            if path is None or not path[1]:
                return None
            spot = self._cell_after(path[1])
            if spot != self._yield_to:
                self.log(f"making way for {min(wanting)}: moving to {spot}")
            self._yield_to = spot
        if self._yield_to is None:
            return None
        spot = self._yield_to
        action = self._first_move(lambda pose: pose[0] == spot, blocked, spot)
        if action is None:
            self._yield_to = None
        return action

    def _contested(self) -> bool:
        """Could a higher-ranked bot reach the cell I'm about to fill, this same tick?

        Poses are a tick old, so two bots can pick the same free cell at once. Both compare
        the ranks they last broadcast, so exactly one of them waits.
        """
        boxes = set(self.box_cells.values())

        def reach(cell: Cell, heading: int) -> set[Cell]:
            front = step(cell, heading)
            return {front, step(front, heading)} if front in boxes else {front}

        front = step(self.cell, self.heading)
        target = step(front, self.heading) if front in boxes else front
        for i, o in self._recent().items():
            standing = o.next_cell is None and self._contest_waits >= 3     # it isn't coming
            if (self._rank(o.job, o.phase), i) < self._sent_rank and not standing \
                    and target in reach(o.next_cell or o.cell, o.facing):
                return True
        return False

    def _blocked_in_view(self) -> bool:
        """Does my camera show something in the cell I'm about to fill?

        Driving: a box or bot in front. The straight-ahead depth reading counts too, because the
        object detector can miss a box. Pushing: a bot where the box is going.
        """
        front = step(self.cell, self.heading)
        seen = {(d.kind, self._cell_of(d)) for d in self.last_frame.detections}
        if self.phase == "push":
            return ("bot", step(front, self.heading)) in seen
        ahead = min(self.last_frame.rays, key=lambda r: abs(r.bearing_rad), default=None)
        return front in {cell for _, cell in seen} or \
            (ahead is not None and ahead.hit and ahead.range_m < self.cfg.cell_size_m)
