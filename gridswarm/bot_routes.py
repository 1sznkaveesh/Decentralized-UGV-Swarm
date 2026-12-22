"""The push routes, the jobs they are made of, and when a route must be planned again."""

from __future__ import annotations

from typing import Optional

from .allocation import LOCKED
from .comms import MsgType
from .geometry import Cell
from .pushing import (Pose, Segment, ancestors, job_cost, job_precedence, plan_all_routes, plan_route_avoiding,
                      swept_cells)


class Routes:
    """Part of ``DeliveryBot``. Every bot runs the same checks on the same data, so all plan the same routes."""

    # ---- jobs
    def remaining_routes(self) -> dict[str, list[Segment]]:
        return {b: [s for s in r if s.job_id not in self.alloc.done]
                for b, r in self.routes.items() if b not in self.missing and not self.delivered(b)}

    def jobs(self) -> dict[str, Segment]:
        return {s.job_id: s for r in self.remaining_routes().values() for s in r}

    def precedence(self) -> dict[str, set[str]]:
        """The "before" rules: for each job, the jobs that must be done before it."""
        routes = self.remaining_routes()
        if routes != self._rules_for:
            self._rules_for, self._before = routes, job_precedence(routes)[0]
            self._all_before = ancestors(self._before)
            self._cost_cache.clear()
        return self._before

    def _still_before(self, seg: Segment) -> set[str]:
        return self.precedence().get(seg.job_id, set()) - self.alloc.done

    def _available(self, seg: Segment) -> bool:
        """Can this job start now? Its box is there and every job before it is done."""
        return self.box_cells[seg.box_id] == seg.start and not self._still_before(seg)

    def _started_by_others(self) -> set[str]:
        """Jobs other bots are working on, from their claims and their every-tick pose."""
        return {j for _, claims in self.alloc.claims.values() for j, (bid, _) in claims.items() if bid == LOCKED} \
            | {o.job for o in self._recent().values() if o.job}

    def _moving_boxes(self) -> set[str]:
        """Boxes someone is working on right now: they will move, so wait for them."""
        started = self._started_by_others() | {self.current}
        next_jobs = {b: next((s.job_id for s in r if s.job_id not in self.alloc.done), None)
                     for b, r in self.routes.items()}
        return {b for b, job in next_jobs.items() if job and job in started}

    def _parked_box_cells(self, exclude: str) -> set[Cell]:
        moving = self._moving_boxes()
        return {c for b, c in self.box_cells.items() if b != exclude and b not in moving}

    def _job_cost(self, pose: Pose, seg: Segment) -> Optional[float]:
        if seg.job_id == self.current and self.phase == "push":
            return self.energy.push * (seg.length - self.pushes_done)
        key = (pose, seg.job_id)
        if key not in self._cost_cache:
            self._cost_cache[key] = job_cost(self.rules, self.energy, pose, seg, self.box_cells,
                                             self.remaining_routes(), self._all_before)
        return self._cost_cache[key]

    # ---- re-planning
    def _check_routes(self) -> None:
        """Re-plan every route that no longer fits what I know."""
        if not job_precedence(self.remaining_routes())[1] and self._is_new("all routes", self._knowledge()):
            self._replan_together()
            return
        moving = self._moving_boxes()
        for box in self.routes:
            if self.delivered(box) or box in self.missing or box in moving:
                continue
            cell, route = self.box_cells[box], self.remaining_routes()[box]
            if not route:
                if self._is_new(f"no route for {box}", self._knowledge()[:3]):
                    self._replan(box, "box is not on its goal")
                continue
            swept = set().union(*(swept_cells(s) for s in route))
            if cell != route[0].start:
                self._replan(box, f"box is at {cell}, route expects {route[0].start}")
            elif blocker := self._unexpected_blocker(box, route):
                self._replan(box, f"another box is in the way at {blocker}")
            elif self.unknown & swept:
                self._replan(box, f"something unseen blocks {min(self.unknown & swept)}")

    def _unexpected_blocker(self, box: str, route: list[Segment]) -> Optional[Cell]:
        """A parked box on this route that no "before" rule moves away first."""
        self.precedence()
        routes, moving = self.remaining_routes(), self._moving_boxes()
        for seg in route:
            for other, cell in self.box_cells.items():
                if other == box or other in moving or cell not in swept_cells(seg):
                    continue
                r = routes.get(other)
                if not (r and r[0].start == cell and r[0].job_id in self._all_before.get(seg.job_id, ())):
                    return cell
        return None

    def _knowledge(self, except_route: Optional[str] = None) -> tuple:
        return (dict(self.box_cells), set(self.alloc.done), set(self.unknown), set(self.missing),
                {b: r for b, r in self.remaining_routes().items() if b != except_route})

    def _is_new(self, question: str, known: tuple) -> bool:
        """Has anything changed since I last asked this? If not, planning again gives the same answer."""
        changed = self._asked.get(question) != known
        self._asked[question] = known
        return changed

    def _next_index(self, box: str) -> int:
        return 1 + max((s.index for s in self.routes[box]), default=-1)

    def _plan(self, box: str, routes: dict[str, list[Segment]]) -> Optional[list[Segment]]:
        others = {b: r for b, r in routes.items() if b != box}
        return plan_route_avoiding(self.rules, box, self.box_cells, self.goals, others, self.energy,
                                   self._next_index(box))

    def _replan(self, box: str, why: str) -> None:
        if self._is_new(f"route for {box}", self._knowledge(except_route=box)):
            route = self._plan(box, self.remaining_routes())
            if route is None:
                self.log(f"no push route for {box} from {self.box_cells[box]}")
            self._use_route(box, route or [], why)

    def _replan_together(self) -> None:
        """No order works for these routes any more: re-plan every box nobody is pushing."""
        moving = self._moving_boxes()
        routes = self.remaining_routes()
        free = sorted(b for b in routes if b not in moving)
        planned = {b: r for b, r in routes.items() if b in moving}
        for box in free + free:         # a boxed-in box gets a second try once the others have routes
            if not planned.get(box):
                planned[box] = self._plan(box, planned) or []
        for box in free:
            self._is_new(f"route for {box}", self._knowledge(except_route=box))
            self._use_route(box, planned[box], "routes were blocking each other")

    def _use_route(self, box: str, route: list[Segment], why: str) -> None:
        self.routes[box] = route
        self.route_version[box] = (self.route_version[box][0] + 1, self.id)
        self._cost_cache.clear()
        self._send(MsgType.ROUTE, {"box": box, "version": self.route_version[box], "route": route})
        self.log(f"re-planned {box} ({why}): " + ", ".join(s.job_id for s in route))

    # ---- traps
    def _other_boxes(self, box: str) -> tuple:
        return {b: c for b, c in self.box_cells.items() if b != box}, set(self.unknown), set(self.missing)

    def _push_would_trap(self, seg: Segment) -> bool:
        """Boxes that can only be pushed can lock each other in (two boxes and a pillar in a square).

        My push was planned with the box positions known when it began. If they turn out to
        be different, check that every box still has a route once this push is finished.
        """
        others = self._other_boxes(seg.box_id)
        if others == self._others_at_start:
            return False
        self._others_at_start = others
        after = {b: c for b, c in self.box_cells.items() if b not in self.missing} | {seg.box_id: seg.end}
        routes = plan_all_routes(self.rules, after, self.goals, self.energy)
        return any(not routes[b] and after[b] != self.goals[b] for b in after)
