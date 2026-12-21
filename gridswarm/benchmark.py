"""Outside benchmark for box delivery. The bots never use this.

Uses the same jobs (route segments) and the same energy estimate as the bots,
and compares:

* **optimal**: central brute force over every way to split the jobs among the
  bots and order them. This is the best any allocation of these jobs can do,
  by the bots' own estimate. Waiting is free and collisions are ignored, so it
  is a lower bound.
* **one box per bot**: like last semester's centralized system, each bot
  delivers exactly one whole box (no handovers, no chaining), with the best
  matching chosen centrally (Hungarian-style, by brute force over matchings).
* **bidding**: the decentralized auction, run in the simulator.

Each plan can also be *executed* in the simulator, so waiting, detours and
re-planning are counted too.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable, Optional

from .energy import EnergyModel
from .pushing import ArenaRules, Pose, Segment, ancestors, job_precedence, plan_all_routes, travel

INF = float("inf")


@dataclass
class PlanResult:
    name: str
    estimate: float                          # energy by the bots' own estimate
    plan: dict[str, list[str]]               # bot -> job ids in order
    executed: Optional[float] = None         # energy measured in the simulator
    ticks: Optional[int] = None
    delivered: Optional[bool] = None
    handovers: Optional[int] = None


class JobCosts:
    """Estimated energy for a bot to do a job from a pose (same model the bots use)."""

    def __init__(self, rules: ArenaRules, energy: EnergyModel, box_cells: dict[str, tuple[int, int]],
                 routes: dict[str, list[Segment]], anc: dict[str, set[str]]):
        self.rules, self.energy, self.box_cells = rules, energy, box_cells
        self.routes, self.anc = routes, anc
        self._cache: dict = {}

    def __call__(self, pose: Pose, seg: Segment) -> float:
        key = (pose, seg.job_id)
        if key not in self._cache:
            # Boxes that must move before this job don't block the way to it.
            anc = self.anc.get(seg.job_id, set())
            blocked = {c for b, c in self.box_cells.items()
                       if b != seg.box_id and not (self.routes.get(b) and self.routes[b][0].job_id in anc)}
            blocked.add(seg.start)
            r = travel(self.rules, pose, seg.stand, blocked, self.energy)
            self._cache[key] = INF if r is None else r[0] + self.energy.push * seg.length
        return self._cache[key]


def _best_orders(start: Pose, segs: list[Segment], cost: JobCosts,
                 anc: dict[str, set[str]]) -> tuple[list[float], list[list[int]]]:
    """For every subset of jobs, the cheapest order for one bot (DP over subsets).

    The "before" rules (``anc``: every job that must come before a job) are kept.
    """
    n = len(segs)
    full = 1 << n
    dp = [[INF] * n for _ in range(full)]
    parent: list[list[Optional[int]]] = [[None] * n for _ in range(full)]
    later = [0] * n   # segments that must come after segment i
    for i, s in enumerate(segs):
        for k, t in enumerate(segs):
            if s.job_id in anc.get(t.job_id, ()):
                later[i] |= 1 << k
    for i in range(n):
        dp[1 << i][i] = cost(start, segs[i])
    for mask in range(full):
        for last in range(n):
            if dp[mask][last] == INF:
                continue
            for nxt in range(n):
                if mask & (1 << nxt) or mask & later[nxt]:
                    continue  # already done, or a job that must come after it is already done
                c = dp[mask][last] + cost(segs[last].finish, segs[nxt])
                m2 = mask | (1 << nxt)
                if c < dp[m2][nxt]:
                    dp[m2][nxt] = c
                    parent[m2][nxt] = last
    best = [0.0] + [INF] * (full - 1)
    order: list[list[int]] = [[] for _ in range(full)]
    for mask in range(1, full):
        for last in range(n):
            if dp[mask][last] < best[mask]:
                best[mask] = dp[mask][last]
                order[mask] = _unwind(mask, last, parent)
    return best, order


def _unwind(mask: int, last: int, parent) -> list[int]:
    seq = []
    while last is not None:
        seq.append(last)
        prev = parent[mask][last]
        mask &= ~(1 << last)
        last = prev
    return seq[::-1]


def _chains_feasible(plan: dict[str, list[Segment]], preds: dict[str, set[str]]) -> bool:
    """No circular waiting: each bot's order plus the "before" rules must form no cycle."""
    nodes = [s.job_id for seq in plan.values() for s in seq]
    edges: dict[str, set[str]] = {n: set() for n in nodes}
    for seq in plan.values():
        for a, b in zip(seq, seq[1:]):
            edges[a.job_id].add(b.job_id)
    for b, ps in preds.items():
        for a in ps:
            if a in edges and b in edges:
                edges[a].add(b)
    state: dict[str, int] = {}

    def dfs(u) -> bool:
        state[u] = 1
        for v in edges[u]:
            if state.get(v) == 1 or (v not in state and not dfs(v)):
                return False
        state[u] = 2
        return True
    return all(dfs(n) for n in nodes if n not in state)


def optimal_plan(rules: ArenaRules, energy: EnergyModel, bots: dict[str, Pose],
                 box_cells: dict[str, tuple[int, int]], goals: dict[str, tuple[int, int]]) -> PlanResult:
    routes = plan_all_routes(rules, box_cells, goals, energy)
    segs = [s for b in sorted(routes) for s in routes[b]]
    preds = job_precedence(routes)[0]
    anc = ancestors(preds)
    cost = JobCosts(rules, energy, box_cells, routes, anc)
    ids = sorted(bots)
    tables = {b: _best_orders(bots[b], segs, cost, anc) for b in ids}
    n = len(segs)
    full = (1 << n) - 1
    best = (INF, None)

    def split(remaining: int, k: int, acc: float, chosen: list):
        nonlocal best
        if acc >= best[0]:
            return
        if k == len(ids) - 1:
            c = tables[ids[k]][0][remaining]
            if acc + c < best[0]:
                plan = {ids[i]: [segs[j] for j in tables[ids[i]][1][m]] for i, m in enumerate(chosen + [remaining])}
                if _chains_feasible(plan, preds):
                    best = (acc + c, plan)
            return
        sub = remaining
        while True:
            c = tables[ids[k]][0][sub]
            if c < INF:
                split(remaining & ~sub, k + 1, acc + c, chosen + [sub])
            if sub == 0:
                break
            sub = (sub - 1) & remaining

    split(full, 0, 0.0, [])
    plan = {b: [s.job_id for s in seq] for b, seq in (best[1] or {}).items()}
    return PlanResult("optimal (central, outside)", best[0], plan)


def one_box_per_bot_plan(rules: ArenaRules, energy: EnergyModel, bots: dict[str, Pose],
                         box_cells: dict[str, tuple[int, int]], goals: dict[str, tuple[int, int]]) -> PlanResult:
    """Last semester's style: each box is pushed all the way by one bot (no handovers).

    Boxes are spread as evenly as possible: one per bot when there are enough bots,
    otherwise some bots deliver two, one after the other. The cheapest such plan wins.
    """
    routes = plan_all_routes(rules, box_cells, goals, energy)
    preds = job_precedence(routes)[0]
    cost = JobCosts(rules, energy, box_cells, routes, ancestors(preds))
    ids, boxes = sorted(bots), sorted(routes)
    cap = -(-len(boxes) // len(ids))      # most boxes any one bot gets

    def chain(bot: str, order: tuple[str, ...]) -> float:
        pose, total = bots[bot], 0.0
        for box in order:
            for s in routes[box]:
                total += cost(pose, s)
                pose = s.finish
        return total

    best: tuple[float, Optional[dict[str, tuple[str, ...]]]] = (INF, None)
    for owners in itertools.product(ids, repeat=len(boxes)):
        if any(owners.count(b) > cap for b in ids):
            continue
        mine = {b: [x for x, o in zip(boxes, owners) if o == b] for b in ids}
        for orders in itertools.product(*(itertools.permutations(mine[b]) for b in ids)):
            assign = dict(zip(ids, orders))
            c = sum(chain(b, o) for b, o in assign.items())
            plan = {b: [s for x in o for s in routes[x]] for b, o in assign.items()}
            if c < best[0] and _chains_feasible(plan, preds):
                best = (c, assign)
    plan = {b: [s.job_id for x in o for s in routes[x]] for b, o in best[1].items()} if best[1] else {}
    return PlanResult("one box per bot (central, last semester)", best[0], plan)


def run_plan(make_sim: Callable, plan: Optional[dict[str, list[str]]], max_ticks: int = 600) -> dict:
    """Run a scenario in the simulator; with ``plan`` the bots follow it instead of bidding."""
    sim = make_sim()
    if plan is not None:
        everyone = {j for js in plan.values() for j in js}
        for bot in sim.bots:
            bot.alloc.assign_fixed(plan.get(bot.id, []), everyone)
    sim.run(max_ticks)
    handovers = sum("(handover)" in text for _, _, text in sim.events)
    bids_plan = {b.id: list(b.jobs_done_by_me) for b in sim.bots}
    return {"energy": sim.total_energy, "ticks": sim.tick, "delivered": sim.goals_reached(),
            "handovers": handovers, "plan": bids_plan, "bumps": sim.world.bumps,
            "violations": sim.world.dead_cell_violations, "messages": len(sim.bus.log)}
