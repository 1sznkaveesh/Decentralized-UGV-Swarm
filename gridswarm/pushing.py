"""Box-pushing geometry, energy-weighted path planning, box routes and job order.

A bot at cell p facing d pushes the box at p+d to p+2d by driving forward.

* ``ArenaRules``: arena size, fixed obstacles, and which cells a box may use
  (never the edge, never a corner made by obstacles).
* ``plan_energy`` / ``travel``: cheapest driving (energy-weighted A* over
  cell + heading).
* ``plan_box_route``: cheapest push route for one box, split at its turns into
  ``Segment`` jobs.
* ``job_precedence``: which jobs must be done before which, so that no box is
  pushed into a cell where another box is waiting.
* ``plan_all_routes``: routes for every box, the same on every bot.
* ``job_cost``: energy for a bot to drive to a job and do it.
"""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from typing import Callable, Iterable, Optional

from .energy import EnergyModel
from .geometry import HEADING_NAMES, HEADING_VECTORS, Action, Cell, apply_turn, manhattan, neighbors4, step

Pose = tuple[Cell, int]


def opposite(h: int) -> int:
    return (h + 2) % 4


def back(cell: Cell, heading: int) -> Cell:
    return step(cell, opposite(heading))


class ArenaRules:
    """Static rules of the arena that every bot knows: size and fixed obstacles."""

    def __init__(self, width: int, height: int, obstacles: Iterable[Cell] = ()):
        self.width = width
        self.height = height
        self.obstacles = frozenset(obstacles)

    def in_bounds(self, c: Cell) -> bool:
        return 0 <= c[0] < self.width and 0 <= c[1] < self.height

    def is_edge(self, c: Cell) -> bool:
        return c[0] in (0, self.width - 1) or c[1] in (0, self.height - 1)

    def _wall(self, c: Cell) -> bool:
        return not self.in_bounds(c) or c in self.obstacles

    def is_dead_for_box(self, c: Cell) -> bool:
        """A box here could get stuck: on the arena edge, or in a corner made by obstacles."""
        if self._wall(c) or self.is_edge(c):
            return True
        x, y = c
        horiz = self._wall((x - 1, y)) or self._wall((x + 1, y))
        vert = self._wall((x, y - 1)) or self._wall((x, y + 1))
        return horiz and vert

    def box_may_enter(self, c: Cell, goal: Cell, blocked: frozenset[Cell]) -> bool:
        if c in blocked or self._wall(c):
            return False
        return c == goal or not self.is_dead_for_box(c)

    def bot_may_enter(self, c: Cell, blocked: frozenset[Cell] | set[Cell]) -> bool:
        return self.in_bounds(c) and c not in self.obstacles and c not in blocked


# ---------------------------------------------------------------- bot paths
def plan_energy(start: Pose, goal: Callable[[Pose], bool], passable: Callable[[Cell], bool],
                energy: EnergyModel, heuristic_cell: Optional[Cell] = None,
                max_expansions: int = 60_000) -> Optional[tuple[float, list[Action]]]:
    """Cheapest (energy) action sequence for a bot driving without a box."""
    def h(c: Cell) -> float:
        return manhattan(c, heuristic_cell) * energy.drive if heuristic_cell else 0.0

    best = {start: 0.0}
    parent: dict = {}
    n = 0
    frontier = [(h(start[0]), 0.0, n, start)]
    while frontier and n < max_expansions:
        _, g, _, state = heapq.heappop(frontier)
        if g > best.get(state, float("inf")):
            continue
        if goal(state):
            acts = []
            while state in parent:
                state, a = parent[state]
                acts.append(a)
            return g, acts[::-1]
        cell, hd = state
        for a in (Action.FORWARD, Action.TURN_LEFT, Action.TURN_RIGHT):
            if a == Action.FORWARD:
                nc = step(cell, hd)
                if not passable(nc):
                    continue
                nxt, cost = (nc, hd), energy.drive
            else:
                nxt, cost = (cell, apply_turn(hd, a)), energy.turn
            ng = g + cost
            if ng < best.get(nxt, float("inf")) - 1e-9:
                best[nxt] = ng
                parent[nxt] = (state, a)
                n += 1
                heapq.heappush(frontier, (ng + h(nxt[0]), ng, n, nxt))
    return None


def travel(rules: ArenaRules, start: Pose, target: Pose, blocked: frozenset[Cell] | set[Cell],
           energy: EnergyModel) -> Optional[tuple[float, list[Action]]]:
    """Energy and actions to reach ``target`` (cell and heading)."""
    if not rules.bot_may_enter(target[0], blocked) and target[0] != start[0]:
        return None
    return plan_energy(start, lambda s: s == target, lambda c: rules.bot_may_enter(c, blocked),
                       energy, heuristic_cell=target[0])


# ---------------------------------------------------------------- box routes
@dataclass(frozen=True)
class Segment:
    """One job: stand behind the box at ``start`` facing ``heading``, push ``length`` cells."""
    box_id: str
    index: int
    start: Cell
    heading: int
    length: int

    @property
    def job_id(self) -> str:
        return f"{self.box_id}{self.index}"

    @property
    def end(self) -> Cell:
        dx, dy = HEADING_VECTORS[self.heading]
        return (self.start[0] + dx * self.length, self.start[1] + dy * self.length)

    @property
    def stand(self) -> Pose:
        """Where the pusher must be to start."""
        return back(self.start, self.heading), self.heading

    @property
    def finish(self) -> Pose:
        """Where the pusher is when done."""
        return back(self.end, self.heading), self.heading

    def cells(self) -> list[Cell]:
        """Cells the box passes through, start and end included."""
        dx, dy = HEADING_VECTORS[self.heading]
        return [(self.start[0] + dx * k, self.start[1] + dy * k) for k in range(self.length + 1)]

    def describe(self) -> str:
        return f"{self.job_id}: push {self.box_id} {self.length}x{HEADING_NAMES[self.heading]} {self.start}->{self.end}"


def plan_box_route(rules: ArenaRules, box_id: str, box_cell: Cell, goal: Cell, other_boxes: Iterable[Cell],
                   avoid: Iterable[Cell], energy: EnergyModel, first_index: int = 0) -> Optional[list[Segment]]:
    """Cheapest push route for one pusher, split into straight segments.

    Cost = pushes + walking around the box whenever the push direction changes.
    The approach to the first push is not included (it depends on who does it).
    ``other_boxes`` and ``avoid`` (for example other boxes' goals, where a box may
    be sitting later) are kept clear by both the box and its pusher.
    """
    if box_cell == goal:
        return []
    blocked = frozenset(other_boxes) | frozenset(avoid)

    @lru_cache(maxsize=None)
    def walk_around(c: Cell, from_h: int, to_h: int) -> Optional[float]:
        path = travel(rules, (back(c, from_h), from_h), (back(c, to_h), to_h), blocked | {c}, energy)
        return None if path is None else path[0]

    start = (box_cell, None)
    best = {start: 0.0}
    parent: dict = {}
    n = 0
    frontier = [(manhattan(box_cell, goal) * energy.push, 0.0, n, start)]
    end_state = None
    while frontier:
        _, g, _, state = heapq.heappop(frontier)
        if g > best.get(state, float("inf")):
            continue
        c, last = state
        if c == goal:
            end_state = state
            break
        for d in range(4):
            nb = step(c, d)
            if not (rules.box_may_enter(nb, goal, blocked) and rules.bot_may_enter(back(c, d), blocked)):
                continue
            cost = energy.push
            if last is not None and d != last:
                r = walk_around(c, last, d)
                if r is None:
                    continue
                cost += r
            nxt = (nb, d)
            ng = g + cost
            if ng < best.get(nxt, float("inf")) - 1e-9:
                best[nxt] = ng
                parent[nxt] = state
                n += 1
                heapq.heappush(frontier, (ng + manhattan(nb, goal) * energy.push, ng, n, nxt))
    if end_state is None:
        return None

    dirs: list[int] = []
    s = end_state
    while s in parent:
        dirs.append(s[1])
        s = parent[s]
    dirs.reverse()

    segments: list[Segment] = []
    for heading, pushes in groupby(dirs):
        start_cell = segments[-1].end if segments else box_cell
        segments.append(Segment(box_id, first_index + len(segments), start_cell, heading, len(list(pushes))))
    return segments


# ------------------------------------------------------------- job ordering
def swept_cells(seg: Segment) -> set[Cell]:
    """Cells a job newly occupies: where the pusher stands, and where the box goes."""
    return set(seg.cells()[1:]) | {seg.stand[0]}


def _is_ancestor(preds: dict[str, set[str]], a: str, b: str) -> bool:
    """True if ``a`` must (directly or indirectly) happen before ``b``."""
    seen, todo = set(), [b]
    while todo:
        for p in preds.get(todo.pop(), ()):
            if p == a:
                return True
            if p not in seen:
                seen.add(p)
                todo.append(p)
    return False


def job_precedence(routes: dict[str, list[Segment]]) -> tuple[dict[str, set[str]], bool]:
    """Which jobs must be finished before which ("before" rules), from the remaining routes.

    A box rests at its current cell, between its segments, and finally on its goal.
    If another box's job needs one of those cells, the two jobs must be ordered:

    * rest at the start   -> that box's first segment must go first (it moves away)
    * rest on the goal    -> the other job must go before that box's last segment
    * rest in between     -> the other job waits until the box has moved on, or,
                             if that would make a loop, goes before the box arrives

    Steps of one box are always in order. Returns ``(preds, ok)``: ``preds[j]`` are
    the jobs that must be done before ``j``; ``ok`` is False if some conflict could
    not be ordered (then the routes should be re-planned).
    Every bot computes this from the same routes, so all get the same rules.
    """
    preds: dict[str, set[str]] = {s.job_id: set() for r in routes.values() for s in r}
    for r in routes.values():
        for a, b in zip(r, r[1:]):
            preds[b.job_id].add(a.job_id)
    ok = True
    middle = []

    def add(a: str, b: str) -> bool:
        if a == b or _is_ancestor(preds, b, a):
            return False
        preds[b].add(a)
        return True

    for x_box, rx in sorted(routes.items()):
        for x in rx:
            w = swept_cells(x)
            for y_box, ry in sorted(routes.items()):
                if y_box == x_box or not ry:
                    continue
                rests = [ry[0].start] + [seg.end for seg in ry]
                for k, c in enumerate(rests):
                    if c not in w:
                        continue
                    if k == 0:
                        ok &= add(ry[0].job_id, x.job_id)
                    elif k == len(ry):
                        ok &= add(x.job_id, ry[-1].job_id)
                    else:
                        middle.append((x.job_id, ry[k - 1].job_id, ry[k].job_id))
    for x, arrives, leaves in middle:
        ok &= add(leaves, x) or add(x, arrives)
    return preds, ok


def has_loop(pairs: Iterable[tuple[str, str]]) -> bool:
    """Do these (earlier job, later job) pairs contradict each other by going round in a circle?"""
    after: dict[str, set[str]] = {}
    for a, b in pairs:
        after.setdefault(a, set()).add(b)
    path, clear = set(), set()

    def loop_from(job: str) -> bool:
        path.add(job)
        if any(n in path or (n not in clear and loop_from(n)) for n in after.get(job, ())):
            return True
        path.remove(job)
        clear.add(job)
        return False
    return any(loop_from(j) for j in after if j not in clear)


def ancestors(preds: dict[str, set[str]]) -> dict[str, set[str]]:
    """Every job that must come (directly or indirectly) before each job."""
    out: dict[str, set[str]] = {}

    def visit(j: str, stack: frozenset = frozenset()) -> set[str]:
        if j not in out:
            acc: set[str] = set()
            for p in preds.get(j, ()):
                if p in stack:
                    continue
                acc.add(p)
                acc |= visit(p, stack | {j})
            out[j] = acc
        return out[j]
    for j in preds:
        visit(j)
    return out


def job_cost(rules: ArenaRules, energy: EnergyModel, pose: Pose, seg: Segment, box_cells: dict[str, Cell],
             routes: dict[str, list[Segment]], before: dict[str, set[str]]) -> Optional[float]:
    """Energy to drive from ``pose`` to a job and do it. None = can't get there.

    Other boxes are in the way, except those that must move ``before`` this job starts.
    """
    first = before.get(seg.job_id, ())
    boxes = {c for b, c in box_cells.items()
             if b != seg.box_id and not (routes.get(b) and routes[b][0].job_id in first)}
    path = travel(rules, pose, seg.stand, boxes | {seg.start}, energy)
    return None if path is None else path[0] + energy.push * seg.length


# ---------------------------------------------------------------- routes
def plan_route_avoiding(rules: ArenaRules, box: str, box_cells: dict[str, Cell], goals: dict[str, Cell],
                        other_routes: dict[str, list[Segment]], energy: EnergyModel,
                        first_index: int = 0) -> Optional[list[Segment]]:
    """Route for one box, given the other boxes' remaining routes.

    Candidates, cheapest first within each try:

    1. other boxes are obstacles; keep off other boxes' goals
    2. also keep off every cell another box will rest at
    3. only keep off those resting cells
    4. anything (other boxes still obstacles)
    5. if the box is boxed in: boxes that will be pushed away anyway are not
       obstacles (the "before" rules then make them move first)

    The first candidate whose jobs can be ordered together with the other routes
    (see ``job_precedence``) is used; if none can, the first route found.
    """
    others = [c for o, c in box_cells.items() if o != box]
    staying = [c for o, c in box_cells.items() if o != box and not other_routes.get(o)]
    other_goals = {g for o, g in goals.items() if o != box}
    rests = {c for r in other_routes.values() for seg in r for c in (seg.start, seg.end)}
    first = None
    tries = [(others, other_goals), (others, other_goals | rests), (others, rests), (others, set()),
             (staying, other_goals), (staying, set())]
    for obstacles, avoid in tries:
        route = plan_box_route(rules, box, box_cells[box], goals[box], obstacles, avoid, energy, first_index)
        if route is None:
            continue
        if first is None:
            first = route
        if job_precedence({**other_routes, box: route})[1]:
            return route
    return first


def plan_all_routes(rules: ArenaRules, box_cells: dict[str, Cell], goals: dict[str, Cell],
                    energy: EnergyModel) -> dict[str, list[Segment]]:
    """Routes for every box, planned in a fixed order so all bots get the same answer.

    A box that is boxed in gets a second try once the others have routes (it may
    then go through cells that other boxes will leave).
    """
    routes: dict[str, list[Segment]] = {}
    for b in sorted(box_cells):
        if box_cells[b] == goals[b]:
            routes[b] = []
            continue
        routes[b] = plan_route_avoiding(rules, b, box_cells, goals, routes, energy) or []
    for b in sorted(box_cells):
        if not routes[b] and box_cells[b] != goals[b]:
            others = {o: r for o, r in routes.items() if o != b}
            routes[b] = plan_route_avoiding(rules, b, box_cells, goals, others, energy) or []
    return routes


def nearest_matching(start: Cell, blocked: Callable[[Cell], bool], match: Callable[[Cell], bool],
                     max_cells: int = 20_000) -> Optional[Cell]:
    """Breadth-first search for the closest reachable cell satisfying ``match``."""
    seen = {start}
    q = deque([start])
    while q and len(seen) < max_cells:
        c = q.popleft()
        if c != start and match(c):
            return c
        for n in neighbors4(c):
            if n not in seen and not blocked(n):
                seen.add(n)
                q.append(n)
    return None
