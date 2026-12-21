"""Decentralized job allocation by trading.

Jobs are box-route segments. Each bot holds an ordered plan of jobs and
broadcasts it: the jobs it claims, the order it will do them in, and where it is.

All bots use the same energy model, so any bot can work out what any other bot's
plan costs. That makes every trade exact:

* **unclaimed job**: the bot that can add it most cheaply takes it (every bot
  computes the same answer, so only that bot claims it).
* **take-over**: on my turn I take a job, or every remaining step of one box,
  from whoever holds it, if the team's total energy then drops by more than
  ``min_gain`` (my extra cost < what the holders save).

Every take-over lowers the team total, so trading must stop. Ownership is simple:
the newest claim on a job wins (same tick: the lower id), and a job someone has
started (``LOCKED``) can't be taken. Bots take turns (``DeliveryBot._my_turn``),
so each turn sees the others' latest claims.

Some jobs must wait for others (the "before" rules from
``pushing.job_precedence``). A bot's order always respects them, and since bots
share their orders, a bot never picks an order that makes bots wait on each other
in a loop. This is the "task trading" idea from market-based multi-robot
coordination (e.g. Dias & Stentz, TraderBots), with exact team costs.
"""

from __future__ import annotations

import itertools
from typing import Callable, Iterable, Optional

from .pushing import Pose, Segment, ancestors

LOCKED = -1.0

CostFn = Callable[[Pose, Segment], Optional[float]]
Claim = tuple[float, int]   # (bid, tick I took the job); bid = what dropping it saves me, or LOCKED


class Allocator:
    def __init__(self, me: str, min_gain: float = 0.5):
        self.me = me
        self.min_gain = min_gain
        self.pose_of: Callable[[str], Optional[Pose]] = lambda agent: None   # other bots' poses
        self.team: Callable[[], list[str]] = lambda: sorted({self.me, *self.claims})   # every bot I know of
        self.path: list[str] = []                # jobs I hold, in the order I'll do them
        self.bids: dict[str, float] = {}
        self.since: dict[str, int] = {}          # when I took each job
        self.locked: set[str] = set()
        self.done: set[str] = set()
        self.claims: dict[str, tuple[int, dict[str, Claim]]] = {}   # agent -> (tick, claims)
        self.orders: dict[str, list[str]] = {}   # agent -> announced order
        self.preds: dict[str, set[str]] = {}     # job -> jobs that must be done before it
        self.anc: dict[str, set[str]] = {}       # same, including indirect ones
        self.changed_tick = 0                    # last tick my plan changed
        self.heard_change_tick = 0               # last tick anyone else's plan changed
        self.unclaimed_since: dict[str, int] = {}
        self.fixed = False                       # True: plan was given from outside, no trading
        self.fixed_all: set[str] = set()         # every job in the outside plan (anyone's)
        self.committed = False                   # moving now: no more take-overs
        self._order_cache: dict = {}

    # ------------------------------------------------------------ messages
    def receive(self, agent: str, tick: int, claims: dict[str, Claim], done: list[str],
                order: Optional[list[str]] = None) -> None:
        old = self.claims.get(agent)
        if old is None or old[0] <= tick:
            claims = {j: (float(c[0]), int(c[1])) for j, c in claims.items()}
            if old is None or set(old[1]) != set(claims) or (order is not None and order != self.orders.get(agent)):
                self.heard_change_tick = tick
            self.claims[agent] = (tick, claims)
            if order is not None:
                self.orders[agent] = list(order)
        self.done.update(done)

    def my_claims(self) -> dict[str, Claim]:
        return {j: (LOCKED if j in self.locked else round(self.bids.get(j, 0.0), 3), self.since.get(j, 0))
                for j in self.path}

    # ----------------------------------------------------------- ownership
    def _all_claims(self, job: str) -> list[tuple[str, Claim]]:
        out = [(a, c[job]) for a, (_, c) in self.claims.items() if a != self.me and job in c]
        if job in self.path:
            out.append((self.me, (LOCKED if job in self.locked else self.bids.get(job, 0.0), self.since.get(job, 0))))
        return out

    def owner(self, job: str) -> Optional[str]:
        """Who holds a job: whoever started it, else the newest claim (same tick: lower id)."""
        claims = self._all_claims(job)
        if not claims:
            return None
        started = sorted(a for a, (bid, _) in claims if bid == LOCKED)
        if started:
            return started[0]
        return min(claims, key=lambda ac: (-ac[1][1], ac[0]))[0]

    def held_by(self, agent: str, jobs: dict[str, Segment]) -> list[str]:
        """An agent's jobs in its announced order (only those it still owns)."""
        order = self.path if agent == self.me else self.orders.get(agent, [])
        return [j for j in order if j in jobs and j not in self.done and self.owner(j) == agent]

    def started_by(self, agent: str) -> Optional[str]:
        if agent == self.me:
            return next((j for j in self.path if j in self.locked), None)
        claims = self.claims.get(agent, (0, {}))[1]
        return next((j for j, (bid, _) in claims.items() if bid == LOCKED and j not in self.done), None)

    # --------------------------------------------------------------- rules
    def set_precedence(self, jobs: dict[str, Segment], preds: Optional[dict[str, set[str]]] = None) -> None:
        """The "before" rules. Without them, only steps of the same box are ordered."""
        if preds is None:
            preds = {j: {o.job_id for o in jobs.values() if o.box_id == s.box_id and o.index < s.index}
                     for j, s in jobs.items()}
        live = {j: {p for p in ps if p in jobs} for j, ps in preds.items() if j in jobs}
        if live != self.preds:
            self.preds = live
            self.anc = ancestors(live)
            self._order_cache = {}

    # --------------------------------------------------------------- costs
    @staticmethod
    def path_cost(path: list[str], jobs: dict[str, Segment], start: Pose, cost: CostFn) -> Optional[float]:
        total, pose = 0.0, start
        for j in path:
            c = cost(pose, jobs[j])
            if c is None:
                return None
            total += c
            pose = jobs[j].finish
        return total

    def best_order(self, job_ids: list[str], jobs: dict[str, Segment], start: Pose, cost: CostFn,
                   first: Optional[str] = None) -> Optional[tuple[float, list[str]]]:
        """Cheapest order for one bot's set of jobs (exact, by DP over subsets).

        ``first`` (a job already started) stays first; the "before" rules hold among
        the jobs. Falls back to the given order for large sets.
        """
        key = (frozenset(job_ids), start, first)
        if key in self._order_cache:
            return self._order_cache[key]
        head = [first] if first in job_ids else []
        rest = [j for j in job_ids if j not in head]
        result = self._solve_order(head, rest, jobs, start, cost)
        self._order_cache[key] = result
        return result

    def _solve_order(self, head: list[str], rest: list[str], jobs: dict[str, Segment], start: Pose,
                     cost: CostFn) -> Optional[tuple[float, list[str]]]:
        if len(rest) > 9:
            c = self.path_cost(head + rest, jobs, start, cost)
            return None if c is None else (c, head + rest)
        pose0, base = start, 0.0
        if head:
            c0 = cost(start, jobs[head[0]])
            if c0 is None:
                return None
            pose0, base = jobs[head[0]].finish, c0
        n = len(rest)
        if n == 0:
            return base, head
        before = [0] * n   # jobs in the set that must come earlier
        for i, a in enumerate(rest):
            for k, b in enumerate(rest):
                if b in self.anc.get(a, ()):
                    before[i] |= 1 << k
        inf = float("inf")
        dp: dict[tuple[int, int], tuple[float, Optional[int]]] = {}
        for i in range(n):
            if before[i] == 0:
                c = cost(pose0, jobs[rest[i]])
                if c is not None:
                    dp[(1 << i, i)] = (c, None)
        for mask in range(1, 1 << n):
            for last in range(n):
                cur = dp.get((mask, last))
                if cur is None:
                    continue
                for nxt in range(n):
                    if mask & (1 << nxt) or (before[nxt] & ~mask):
                        continue
                    c = cost(jobs[rest[last]].finish, jobs[rest[nxt]])
                    if c is None:
                        continue
                    k2 = (mask | (1 << nxt), nxt)
                    if cur[0] + c < dp.get(k2, (inf,))[0]:
                        dp[k2] = (cur[0] + c, last)
        full = (1 << n) - 1
        ends = [(dp[(full, last)][0], last) for last in range(n) if (full, last) in dp]
        if not ends:
            return None
        total, last = min(ends)
        order, mask = [], full
        while last is not None:
            order.append(rest[last])
            prev = dp[(mask, last)][1]
            mask &= ~(1 << last)
            last = prev
        return base + total, head + order[::-1]

    def plan_of(self, agent: str, job_ids: list[str], jobs: dict[str, Segment], my_pose: Pose,
                cost: CostFn) -> Optional[tuple[float, list[str]]]:
        """Best order and cost of a job set for any bot (me or another, by the shared model)."""
        pose = my_pose if agent == self.me else self.pose_of(agent)
        if pose is None:
            return None
        return self.best_order(job_ids, jobs, pose, cost, self.started_by(agent))

    def change(self, agent: str, add: list[str], remove: list[str], jobs: dict[str, Segment],
               my_pose: Pose, cost: CostFn) -> Optional[float]:
        """Energy change for ``agent`` if it gains ``add`` and loses ``remove``."""
        held = self.held_by(agent, jobs)
        new = [j for j in held if j not in remove] + [j for j in add if j not in held]
        a = self.plan_of(agent, held, jobs, my_pose, cost)
        b = self.plan_of(agent, new, jobs, my_pose, cost)
        if a is None or b is None:
            return None
        return b[0] - a[0]

    def _valid_order(self, order: list[str], jobs: dict[str, Segment]) -> bool:
        first = self.started_by(self.me)
        if first is not None and order[:1] != [first]:
            return False
        return all(b not in self.anc.get(a, ()) for i, a in enumerate(order) for b in order[i + 1:])

    def _refresh(self, jobs: dict[str, Segment], start: Pose, cost: CostFn) -> None:
        """Pick my order, then set each bid to what dropping that job would save.

        The cheapest order is used unless it makes a waiting loop with the others'
        orders. I keep my current order unless a strictly cheaper loop-free one
        exists, so bots that adapt to each other's orders don't flip back and forth.
        """
        first = self.started_by(self.me)
        current_ok = self._valid_order(self.path, jobs) and not self.creates_wait_loop(self.path, jobs)
        current_cost = self.path_cost(self.path, jobs, start, cost) if current_ok else None
        if current_cost is None:
            current_ok = False
        plan = self.plan_for(self.path, jobs, start, cost)
        if plan is None and not current_ok:
            plan = self.best_order(self.path, jobs, start, cost, first)   # no loop-free order: cheapest
        if plan is not None and plan[1] != self.path and (not current_ok or plan[0] < current_cost - 1e-9):
            self.path = plan[1]
        full = self.best_order(self.path, jobs, start, cost, first)
        for j in self.path:
            if j in self.locked:
                continue
            without = self.best_order([k for k in self.path if k != j], jobs, start, cost, first)
            self.bids[j] = (full[0] - without[0]) if (full is not None and without is not None) else float("inf")

    # -------------------------------------------------------- waiting loops
    def creates_wait_loop(self, path: list[str], jobs: dict[str, Segment], taking: Iterable[str] = ()) -> bool:
        """Would my order, with the others' orders and the "before" rules, make a waiting loop?

        ``taking``: jobs I'm about to take from others (left out of their orders).
        """
        edges: dict[str, set[str]] = {}
        taking = set(taking)

        def add(a: str, b: str) -> None:
            if a in jobs and b in jobs and a not in self.done and b not in self.done:
                edges.setdefault(a, set()).add(b)
        orders = [[j for j in self.held_by(a, jobs) if j not in taking] for a in self.orders if a != self.me]
        orders.append(path)
        for order in orders:
            for a, b in zip(order, order[1:]):
                add(a, b)
        for b, ps in self.preds.items():
            for a in ps:
                add(a, b)
        state: dict[str, int] = {}

        def loop_from(u: str) -> bool:
            state[u] = 1
            for v in edges.get(u, ()):
                if state.get(v) == 1 or (v not in state and loop_from(v)):
                    return True
            state[u] = 2
            return False
        return any(loop_from(u) for u in list(edges) if u not in state)

    def plan_for(self, job_ids: list[str], jobs: dict[str, Segment], start: Pose, cost: CostFn,
                 taking: Iterable[str] = ()) -> Optional[tuple[float, list[str]]]:
        """My cheapest order for these jobs that makes no waiting loop with the others' orders."""
        best = self.best_order(job_ids, jobs, start, cost, self.started_by(self.me))
        if best is None or not self.creates_wait_loop(best[1], jobs, taking):
            return best
        first = self.started_by(self.me)
        head = [first] if first in job_ids else []
        rest = [j for j in job_ids if j not in head]
        if len(rest) > 7:
            return None
        options = []
        for perm in itertools.permutations(rest):
            if all(b not in self.anc.get(a, ()) for i, a in enumerate(perm) for b in perm[i + 1:]):
                c = self.path_cost(head + list(perm), jobs, start, cost)
                if c is not None:
                    options.append((c, head + list(perm)))
        for c, order in sorted(options):
            if not self.creates_wait_loop(order, jobs, taking):
                return c, order
        return None

    # --------------------------------------------------------------- update
    def _drop(self, job: str) -> None:
        if job in self.path:
            self.path.remove(job)
        self.bids.pop(job, None)
        self.since.pop(job, None)
        self.locked.discard(job)

    def update(self, jobs: dict[str, Segment], start: Pose, cost: CostFn, tick: int,
               preds: Optional[dict[str, set[str]]] = None) -> bool:
        """One turn: drop jobs others took, claim jobs, make trades. True if my plan changed."""
        before = list(self.path)
        self._order_cache = {}
        self.set_precedence(jobs, preds)

        for j in list(self.path):
            if j not in jobs or j in self.done or self.owner(j) != self.me:
                self._drop(j)

        if self.fixed:
            self._update_fixed(jobs, start, cost)
        else:
            self._refresh(jobs, start, cost)
            while True:
                move = self._best_move(jobs, start, cost, tick)
                if move is None:
                    break
                take, order = move
                self.path = order
                for j in take:
                    self.since[j] = tick
                self._refresh(jobs, start, cost)

        changed = before != self.path
        if changed:
            self.changed_tick = tick
        return changed

    def _update_fixed(self, jobs: dict[str, Segment], start: Pose, cost: CostFn) -> None:
        """Following a given plan; still pick up new jobs nobody holds (e.g. after a re-plan)."""
        for j in sorted(jobs):
            if j in self.path or j in self.done or j in self.fixed_all or self.owner(j) is not None:
                continue
            if self.best_order(self.path + [j], jobs, start, cost, self.started_by(self.me)) is not None:
                self.path.append(j)   # keep the given order; new jobs go last
        self.bids = {j: 0.0 for j in self.path}

    def _best_move(self, jobs: dict[str, Segment], start: Pose, cost: CostFn,
                   tick: int) -> Optional[tuple[list[str], list[str]]]:
        """The best thing to claim now: an unclaimed job, or a trade that lowers the team total."""
        base = self.path_cost(self.path, jobs, start, cost)
        if base is None:
            return None

        def my_extra(add: list[str]) -> Optional[tuple[float, list[str]]]:
            """Extra energy for me to add these jobs (in an order that makes no waiting loop)."""
            new = self.plan_for(self.path + add, jobs, start, cost, taking=add)
            return None if new is None else (new[0] - base, new[1])

        # 1. Unclaimed jobs: claim one if I'm the cheapest bot to add it.
        for j in sorted(jobs, key=lambda j: (jobs[j].box_id, jobs[j].index)):
            if j in self.done or self.owner(j) is not None:
                self.unclaimed_since.pop(j, None)
                continue
            first_seen = self.unclaimed_since.setdefault(j, tick)
            m = my_extra([j])
            if m is None:
                continue
            offers = [(m[0], self.me)]
            for a in self.team():
                if a != self.me:
                    c = self.change(a, [j], [], jobs, start, cost)
                    if c is not None:
                        offers.append((c, a))
            # If the cheapest bot doesn't claim it within two rounds, anyone may.
            if min(offers)[1] == self.me or tick - first_seen > 2 * len(self.team()):
                return [j], m[1]

        if self.committed:
            return None

        # 2. Take-overs: one job, or every remaining step of one box.
        candidates = [[j] for j in sorted(jobs) if j not in self.path and j not in self.done]
        by_box: dict[str, list[str]] = {}
        for j, seg in jobs.items():
            if j not in self.done and j not in self.path:
                by_box.setdefault(seg.box_id, []).append(j)
        candidates += [sorted(js) for _, js in sorted(by_box.items()) if len(js) >= 2]

        best = None
        for want in candidates:
            owners = [self.owner(j) for j in want]
            if any(o is None or o == self.me or self.started_by(o) == j for o, j in zip(owners, want)):
                continue
            m = my_extra(want)
            if m is None:
                continue
            saved: Optional[float] = 0.0
            for o in sorted(set(owners)):
                c = self.change(o, [], [j for j, oo in zip(want, owners) if oo == o], jobs, start, cost)
                if c is None:
                    saved = None
                    break
                saved -= c
            if saved is None:
                continue
            gain = saved - m[0]
            if gain > self.min_gain and (best is None or gain > best[0] + 1e-9):
                best = (gain, want, m[1])
        return None if best is None else (best[1], best[2])

    # ------------------------------------------------------------ lifecycle
    def commit(self) -> None:
        """Stop trading: from now on only unclaimed jobs are picked up."""
        self.committed = True
        for j in list(self.path):
            if j not in self.locked and self.owner(j) != self.me:
                self._drop(j)

    def assign_fixed(self, path: list[str], everyone: set[str] = frozenset()) -> None:
        """Use a plan handed in from outside (for baselines); no trading."""
        self.fixed = True
        self.fixed_all = set(everyone)
        self.path = list(path)
        self.bids = {j: 0.0 for j in path}

    def lock(self, job: str, tick: int = 0) -> None:
        """I've started this job: nobody can take it now."""
        self.locked.add(job)
        self.since.setdefault(job, tick)
        if job in self.path:
            self.path.remove(job)
            self.path.insert(0, job)

    def complete(self, job: str) -> None:
        self.done.add(job)
        self._drop(job)
