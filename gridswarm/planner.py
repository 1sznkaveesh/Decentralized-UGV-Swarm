"""Line-following path planning: A* over (cell, heading).

Forward and each 90-degree turn take one tick, so the plan minimises ticks,
not just distance.
"""

from __future__ import annotations

import heapq
from collections import deque
from typing import Callable, Optional

from .geometry import Action, Cell, apply_turn, manhattan, neighbors4, step

Blocked = Callable[[Cell], bool]


def plan(start: Cell, heading: int, goals: set[Cell], blocked: Blocked,
         max_expansions: int = 50_000) -> Optional[list[Action]]:
    """Shortest action sequence from (start, heading) to any goal cell. None if unreachable."""
    if not goals:
        return None
    if start in goals:
        return []

    def h(c: Cell) -> int:
        return min(manhattan(c, g) for g in goals)

    start_state = (start, heading)
    g_cost = {start_state: 0}
    parent: dict = {}
    counter = 0
    frontier = [(h(start), counter, start_state)]
    expansions = 0
    while frontier and expansions < max_expansions:
        _, _, state = heapq.heappop(frontier)
        expansions += 1
        cell, hd = state
        if cell in goals:
            actions = []
            while state in parent:
                state, act = parent[state]
                actions.append(act)
            return actions[::-1]
        for act in (Action.FORWARD, Action.TURN_LEFT, Action.TURN_RIGHT):
            if act == Action.FORWARD:
                nxt = (step(cell, hd), hd)
                if blocked(nxt[0]):
                    continue
            else:
                nxt = (cell, apply_turn(hd, act))
            ng = g_cost[state] + 1
            if ng < g_cost.get(nxt, 1 << 30):
                g_cost[nxt] = ng
                parent[nxt] = (state, act)
                counter += 1
                heapq.heappush(frontier, (ng + h(nxt[0]), counter, nxt))
    return None


def nearest_matching(start: Cell, blocked: Blocked, match: Callable[[Cell], bool],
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
