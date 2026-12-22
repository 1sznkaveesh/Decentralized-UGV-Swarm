"""How the bots share out the jobs: by trading, with no central planner.

A job is one straight push of one box. Each bot broadcasts the jobs it holds, the order it
will do them in, and where it is. All bots use the same energy model, so any bot can work
out what any other bot's plan costs. On its turn a bot does one of two things:

* claim a job nobody holds, if it is the cheapest bot for it (all bots get the same answer)
* take over a job, or all remaining jobs of a box, if that lowers the team's total energy

Every take-over lowers the total, so trading always stops. The newest claim on a job wins,
and a job someone has started (``LOCKED``) can't be taken.
"""

from __future__ import annotations

import itertools
from typing import Callable, Iterable, Optional

from .pushing import Pose, Segment, ancestors, has_loop

LOCKED = -1.0
INF = float("inf")

CostFn = Callable[[Pose, Segment], Optional[float]]     # energy to do a job from a pose; None = impossible
Claim = tuple[float, int]       # (bid, tick I took the job); bid = what dropping it saves me, or LOCKED
Plan = tuple[float, list[str]]  # (energy, jobs in order)


class Allocator:
    def __init__(self, me: str, min_gain: float = 0.5):
        self.me = me
        self.min_gain = min_gain
        self.pose_of: Callable[[str], Optional[Pose]] = lambda agent: None           # other bots' poses
        self.team: Callable[[], list[str]] = lambda: sorted({self.me, *self.claims})   # every bot I know of

        # The jobs left, my pose and the job costs, as of my last turn.
        self.jobs: dict[str, Segment] = {}
        self.pose: Optional[Pose] = None
        self.cost: CostFn = lambda pose, seg: None
        self.preds: dict[str, set[str]] = {}     # job -> jobs that must be done before it
        self.anc: dict[str, set[str]] = {}       # same, including indirect ones

        self.path: list[str] = []                # jobs I hold, in the order I'll do them
        self.bids: dict[str, float] = {}
        self.since: dict[str, int] = {}          # when I took each job
        self.locked: set[str] = set()
        self.done: set[str] = set()
        self.claims: dict[str, tuple[int, dict[str, Claim]]] = {}   # other bot -> (tick, its claims)
        self.orders: dict[str, list[str]] = {}   # other bot -> its order

        self.changed_tick = 0                    # last tick my plan changed
        self.heard_change_tick = 0               # last tick anyone else's plan changed
        self.unclaimed_since: dict[str, int] = {}
        self.committed = False                   # moving now: no more take-overs
        self.fixed = False                       # True: follow a plan given from outside (baselines)
        self.fixed_all: set[str] = set()         # every job in that plan (anyone's)
        self._order_cache: dict = {}

    # ---- messages
    def receive(self, agent: str, tick: int, claims: dict[str, Claim], done: Iterable[str], order: list[str]) -> None:
        old = self.claims.get(agent)
        if old is None or old[0] <= tick:
            if old is None or set(old[1]) != set(claims) or order != self.orders[agent]:
                self.heard_change_tick = tick
            self.claims[agent] = (tick, dict(claims))
            self.orders[agent] = list(order)
        self.done.update(done)

    def my_claims(self) -> dict[str, Claim]:
        return {j: (LOCKED if j in self.locked else round(self.bids.get(j, 0.0), 3), self.since.get(j, 0))
                for j in self.path}

    # ---- who holds what
    def owner(self, job: str) -> Optional[str]:
        """Whoever started the job, else the newest claim (same tick: lower id)."""
        claims = [(a, c[job]) for a, (_, c) in self.claims.items() if job in c]
        if job in self.path:
            claims.append((self.me, self.my_claims()[job]))
        started = [a for a, (bid, _) in claims if bid == LOCKED]
        if started:
            return min(started)
        return min(claims, key=lambda c: (-c[1][1], c[0]))[0] if claims else None

    def held_by(self, agent: str) -> list[str]:
        """A bot's jobs in its announced order (only those it still owns)."""
        order = self.path if agent == self.me else self.orders.get(agent, [])
        return [j for j in order if j in self.jobs and j not in self.done and self.owner(j) == agent]

    def started_by(self, agent: str) -> Optional[str]:
        if agent == self.me:
            return next((j for j in self.path if j in self.locked), None)
        claims = self.claims.get(agent, (0, {}))[1]
        return next((j for j, (bid, _) in claims.items() if bid == LOCKED and j not in self.done), None)

    # ---- what a plan costs
    def set_jobs(self, jobs: dict[str, Segment], pose: Pose, cost: CostFn,
                 preds: Optional[dict[str, set[str]]] = None) -> None:
        """The jobs left, and the "before" rules (default: only steps of the same box are ordered)."""
        if preds is None:
            preds = {j: {o.job_id for o in jobs.values() if o.box_id == s.box_id and o.index < s.index}
                     for j, s in jobs.items()}
        self.jobs, self.pose, self.cost = jobs, pose, cost
        self.preds = {j: {p for p in ps if p in jobs} for j, ps in preds.items() if j in jobs}
        self.anc = ancestors(self.preds)
        self._order_cache = {}

    def path_cost(self, path: list[str], pose: Optional[Pose] = None) -> Optional[float]:
        """Energy to do these jobs in this order, starting from ``pose`` (default: mine)."""
        total, pose = 0.0, pose or self.pose
        for j in path:
            c = self.cost(pose, self.jobs[j])
            if c is None:
                return None
            total += c
            pose = self.jobs[j].finish
        return total

    def _follows_rules(self, order: Iterable[str]) -> bool:
        return all(b not in self.anc.get(a, ()) for a, b in itertools.combinations(order, 2))

    def best_order(self, job_ids: list[str], agent: Optional[str] = None) -> Optional[Plan]:
        """Cheapest order for a bot (me by default) to do these jobs. A started job stays first."""
        agent = agent or self.me
        pose = self.pose if agent == self.me else self.pose_of(agent)
        if pose is None:
            return None
        first = self.started_by(agent)
        key = (frozenset(job_ids), pose, first)
        if key not in self._order_cache:
            head = [first] if first in job_ids else []
            self._order_cache[key] = self._solve_order(head, [j for j in job_ids if j not in head], pose)
        return self._order_cache[key]

    def _solve_order(self, head: list[str], rest: list[str], pose: Pose) -> Optional[Plan]:
        """Exact search over subsets (dynamic programming, as for the travelling salesman problem).

        ``best[(done, last)]`` is the least energy to finish the jobs in the bit set ``done``,
        ending with ``last``, together with the job before ``last``.
        """
        jobs, cost, n = self.jobs, self.cost, len(rest)
        if n > 9:               # too many to search: keep the given order
            c = self.path_cost(head + rest, pose)
            return None if c is None else (c, head + rest)
        base = 0.0
        if head:
            c = cost(pose, jobs[head[0]])
            if c is None:
                return None
            pose, base = jobs[head[0]].finish, c
        if n == 0:
            return base, head
        before = [sum(1 << k for k, b in enumerate(rest) if b in self.anc.get(a, ())) for a in rest]
        best: dict[tuple[int, int], tuple[float, Optional[int]]] = {}
        for i in range(n):
            c = cost(pose, jobs[rest[i]]) if before[i] == 0 else None
            if c is not None:
                best[(1 << i, i)] = (c, None)
        for done in range(1, 1 << n):
            for last in range(n):
                if (done, last) not in best:
                    continue
                so_far = best[(done, last)][0]
                for nxt in range(n):
                    if done & (1 << nxt) or before[nxt] & ~done:
                        continue
                    c = cost(jobs[rest[last]].finish, jobs[rest[nxt]])
                    key = (done | (1 << nxt), nxt)
                    if c is not None and so_far + c < best.get(key, (INF,))[0]:
                        best[key] = (so_far + c, last)
        done = (1 << n) - 1
        ends = [(best[(done, last)][0], last) for last in range(n) if (done, last) in best]
        if not ends:
            return None
        total, last = min(ends)
        order: list[str] = []
        while last is not None:
            order.append(rest[last])
            done, last = done & ~(1 << last), best[(done, last)][1]
        return base + total, head + order[::-1]

    # ---- waiting loops
    def creates_wait_loop(self, path: list[str], taking: Iterable[str] = ()) -> bool:
        """Would this order of mine leave bots waiting for each other forever?

        ``taking``: jobs I'm about to take from others (left out of their orders).
        """
        orders = [[j for j in self.held_by(a) if j not in taking] for a in self.orders] + [path]
        pairs = [pair for order in orders for pair in zip(order, order[1:])]
        pairs += [(a, b) for b, ps in self.preds.items() for a in ps]
        live = self.jobs.keys() - self.done
        return has_loop((a, b) for a, b in pairs if a in live and b in live)

    def loop_free_order(self, job_ids: list[str], taking: Iterable[str] = ()) -> Optional[Plan]:
        """My cheapest order for these jobs that makes no waiting loop."""
        best = self.best_order(job_ids)
        if best is None or not self.creates_wait_loop(best[1], taking):
            return best
        first = self.started_by(self.me)
        head = [first] if first in job_ids else []
        rest = [j for j in job_ids if j not in head]
        if len(rest) > 7:
            return None         # too many orders to try
        orders = [head + list(p) for p in itertools.permutations(rest) if self._follows_rules(p)]
        priced = sorted((c, order) for order in orders if (c := self.path_cost(order)) is not None)
        return next((plan for plan in priced if not self.creates_wait_loop(plan[1], taking)), None)

    # ---- my turn
    def update(self, jobs: dict[str, Segment], pose: Pose, cost: CostFn, tick: int,
               preds: Optional[dict[str, set[str]]] = None) -> None:
        """One turn: drop jobs others took, then claim and trade until nothing helps any more."""
        before = list(self.path)
        self.set_jobs(jobs, pose, cost, preds)
        for j in list(self.path):
            if j not in jobs or j in self.done or self.owner(j) != self.me:
                self.drop(j)
        if self.fixed:
            self._pick_up_new_jobs()
        else:
            self._refresh()
            while move := self._best_move(tick):
                taken, self.path = move
                self.since.update({j: tick for j in taken})
                self._refresh()
        if before != self.path:
            self.changed_tick = tick

    def _refresh(self) -> None:
        """Pick my order, then set each bid to what dropping that job would save me.

        I keep my current order unless a strictly cheaper loop-free one exists, so bots
        that adapt to each other's orders don't flip back and forth.
        """
        first = self.started_by(self.me)
        ok = (first is None or self.path[:1] == [first]) and self._follows_rules(self.path) \
            and not self.creates_wait_loop(self.path)
        current = self.path_cost(self.path) if ok else None
        plan = self.loop_free_order(self.path)
        if plan is None and current is None:
            plan = self.best_order(self.path)
        if plan is not None and (current is None or plan[0] < current - 1e-9):
            self.path = plan[1]
        full = self.best_order(self.path)
        for j in self.path:
            if j not in self.locked:
                without = self.best_order([k for k in self.path if k != j])
                self.bids[j] = full[0] - without[0] if full and without else INF

    def _best_move(self, tick: int) -> Optional[tuple[list[str], list[str]]]:
        """The best thing to do now, as (jobs I take, my new order)."""
        base = self.path_cost(self.path)
        if base is None:
            return None
        return self._claim_free_job(base, tick) or (None if self.committed else self._best_trade(base))

    def _claim_free_job(self, base: float, tick: int) -> Optional[tuple[list[str], list[str]]]:
        for j in sorted(self.jobs, key=lambda j: (self.jobs[j].box_id, self.jobs[j].index)):
            if j in self.done or self.owner(j) is not None:
                self.unclaimed_since.pop(j, None)
                continue
            first_seen = self.unclaimed_since.setdefault(j, tick)
            mine = self.loop_free_order(self.path + [j], taking=[j])
            if mine is None:
                continue
            offers = [(self._change(a, add=[j]), a) for a in self.team() if a != self.me]
            offers = [(c, a) for c, a in offers if c is not None] + [(mine[0] - base, self.me)]
            # If the cheapest bot doesn't claim it within two rounds, anyone may.
            if min(offers)[1] == self.me or tick - first_seen > 2 * len(self.team()):
                return [j], mine[1]
        return None

    def _best_trade(self, base: float) -> Optional[tuple[list[str], list[str]]]:
        others = [j for j in sorted(self.jobs) if j not in self.path and j not in self.done]
        boxes = sorted({s.box_id for s in self.jobs.values()})
        by_box = [[j for j in others if self.jobs[j].box_id == b] for b in boxes]
        best_gain, best = self.min_gain, None
        for want in [[j] for j in others] + [js for js in by_box if len(js) >= 2]:
            owners = {j: self.owner(j) for j in want}
            if any(o is None or o == self.me or self.started_by(o) == j for j, o in owners.items()):
                continue
            mine = self.loop_free_order(self.path + want, taking=want)
            changes = [self._change(o, remove=[j for j in want if owners[j] == o])
                       for o in sorted(set(owners.values()))]
            if mine is None or None in changes:
                continue
            gain = -sum(changes) - (mine[0] - base)
            if gain > best_gain + (1e-9 if best else 0):
                best_gain, best = gain, (want, mine[1])
        return best

    def _change(self, agent: str, add: Iterable[str] = (), remove: Iterable[str] = ()) -> Optional[float]:
        """Energy change for a bot if it gains and loses these jobs."""
        held = self.held_by(agent)
        now = self.best_order(held, agent)
        then = self.best_order([j for j in held if j not in remove] + [j for j in add if j not in held], agent)
        return then[0] - now[0] if now and then else None

    def _pick_up_new_jobs(self) -> None:
        """Following a plan from outside: still add jobs nobody holds (e.g. after a re-plan)."""
        for j in sorted(self.jobs):
            if j not in self.path and j not in self.done and j not in self.fixed_all and self.owner(j) is None \
                    and self.best_order(self.path + [j]) is not None:
                self.path.append(j)
        self.bids = {j: 0.0 for j in self.path}

    # ---- life of a job
    def commit(self) -> None:
        """Stop trading: from now on only unclaimed jobs are picked up."""
        self.committed = True
        for j in list(self.path):
            if j not in self.locked and self.owner(j) != self.me:
                self.drop(j)

    def assign_fixed(self, path: list[str], everyone: set[str]) -> None:
        """Follow a plan handed in from outside (for the baselines); no trading."""
        self.fixed, self.fixed_all, self.path = True, everyone, list(path)
        self.bids = {j: 0.0 for j in path}

    def lock(self, job: str, tick: int) -> None:
        """I've started this job: nobody can take it now."""
        self.locked.add(job)
        self.since.setdefault(job, tick)
        if job in self.path:
            self.path.remove(job)
            self.path.insert(0, job)

    def complete(self, job: str) -> None:
        self.done.add(job)
        self.drop(job)

    def drop(self, job: str) -> None:
        if job in self.path:
            self.path.remove(job)
        self.bids.pop(job, None)
        self.since.pop(job, None)
        self.locked.discard(job)
