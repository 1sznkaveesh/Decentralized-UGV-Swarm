"""A bot that cooperates on box delivery without a central planner.

Each tick: receive messages -> look -> trade jobs (on my turn) -> act.

What a bot knows:
* where it is (line-following odometry)
* the arena size and fixed obstacles, the box and goal positions given at
  start-up, and the colour rule (box X goes to goal X)
* what its own camera sees, and what other bots broadcast

How the work gets done:
1. Every bot computes the same push route for every box (same data, same
   planner), split at its turns into jobs, plus the "before" rules between jobs
   of different boxes (``pushing.job_precedence``).
2. Bots trade jobs until nobody can lower the team's total energy
   (``allocation.Allocator``), then commit and start.
3. A bot starts a job when its box is in place and every job before it is done.
   Waiting is free; driving is not, so a bot waits for passing bots and asks a
   bot standing in its way to step aside ("make way").
4. Box positions, finished jobs and re-planned routes are broadcast with version
   numbers; a full copy goes out with every claims heartbeat, so lost messages
   get repaired. Cameras check the boxes nobody is pushing.
"""

from __future__ import annotations

from typing import Optional

from .allocation import LOCKED, Allocator
from .camera import DepthFrame
from .comms import Message, MsgType
from .config import SimConfig
from .geometry import HEADING_NAMES, Action, Cell, apply_turn, measurement_to_cell, step
from .planner import nearest_matching
from .pushing import (ArenaRules, Pose, Segment, ancestors, job_precedence, plan_all_routes, plan_energy,
                      plan_route_avoiding, swept_cells, travel)


class OtherBot:
    __slots__ = ("cell", "heading", "next_cell", "tick", "waiting_on", "reserve", "want", "job", "phase")

    def __init__(self, cell, heading, next_cell, tick, waiting_on=None, reserve=(), want=None, job=None,
                 phase=None):
        self.cell, self.heading, self.next_cell, self.tick = cell, heading, next_cell, tick
        self.waiting_on = waiting_on
        self.reserve = reserve      # cells its box will still be pushed through: keep out
        self.want = want            # cell it is waiting to drive into (someone is standing there)
        self.job = job              # job it is working on right now
        self.phase = phase          # "approach" | "push" | None


class DeliveryBot:
    def __init__(self, bot_id: str, start_cell: Cell, start_heading: int, rules: ArenaRules, cfg: SimConfig,
                 boxes: dict[str, Cell], goals: dict[str, Cell]):
        self.id = bot_id
        self.cell = start_cell
        self.heading = start_heading
        self.rules = rules
        self.cfg = cfg
        self.dcfg = cfg.delivery
        self.energy = cfg.energy
        self.cs = cfg.cell_size_m
        self.goal_id = None  # interface shared with the exploration Bot

        self.goals = dict(goals)
        self.box_cells: dict[str, Cell] = dict(boxes)
        self.box_version: dict[str, int] = {b: 0 for b in boxes}
        self.routes: dict[str, list[Segment]] = plan_all_routes(rules, self.box_cells, self.goals, self.energy)
        self.route_version: dict[str, tuple[int, str]] = {b: (0, "") for b in boxes}

        self.alloc = Allocator(bot_id, min_gain=self.dcfg.min_trade_gain)
        self.alloc.pose_of = lambda agent: ((self.others[agent].cell, self.others[agent].heading)
                                            if agent in self.others else None)
        self.alloc.team = lambda: sorted([self.id, *self.others])
        self.others: dict[str, OtherBot] = {}
        self.current: Optional[str] = None
        self.phase: Optional[str] = None      # "approach" | "push"
        self.pushes_done = 0
        self.waiting_since: Optional[int] = None
        self.waiting_on: Optional[str] = None   # job someone else must finish before I can start
        self._blocked_since: Optional[int] = None
        self._drive_blocked_since: Optional[int] = None
        self.want: Optional[Cell] = None          # cell I'm waiting to drive into
        self._yield_target: Optional[Cell] = None
        self._cost_cache: dict = {}
        self._prec_key: tuple = ()
        self._prec: dict[str, set[str]] = {}
        self._no_route_tried: dict[str, tuple] = {}
        self._anc_of: Optional[dict] = None
        self._anc: dict[str, set[str]] = {}
        self._last_claims_tick = -10**9
        self._last_claims_sent: dict = {}
        self._last_sightings: dict[str, Cell] = {}
        self._last_order_sent: list[str] = []
        self.jobs_done_by_me: list[str] = []

        self.tick = 0
        self.mode = "bidding"
        self.next_cell: Optional[Cell] = None
        self.last_frame: Optional[DepthFrame] = None
        self.outbox: list[Message] = []
        self.events: list[tuple[int, str, str]] = []
        self._send(MsgType.POSE, {"cell": self.cell, "heading": self.heading, "next": None})

    # ------------------------------------------------------------- basics
    def log(self, text: str) -> None:
        self.events.append((self.tick, self.id, text))

    def _send(self, mtype: MsgType, payload: dict, recipient: Optional[str] = None) -> None:
        self.outbox.append(Message(mtype, self.id, self.tick, payload, recipient))

    def drain_outbox(self) -> list[Message]:
        out, self.outbox = self.outbox, []
        return out

    @property
    def display_mode(self) -> str:
        if self.current:
            return f"{self.phase} {self.current}"
        return self.mode

    def describe(self) -> str:
        return f"{self.id} {self.cell} facing {HEADING_NAMES[self.heading]} [{self.display_mode}]"

    def delivered(self, box: str) -> bool:
        return self.box_cells[box] == self.goals[box]

    def finished(self) -> bool:
        return all(self.delivered(b) for b in self.box_cells)

    # ------------------------------------------------------------ routes / jobs
    def remaining_routes(self) -> dict[str, list[Segment]]:
        return {b: [s for s in r if s.job_id not in self.alloc.done] for b, r in self.routes.items()}

    def precedence(self) -> dict[str, set[str]]:
        """The "before" rules for the remaining jobs (same for every bot with the same routes)."""
        rem = self.remaining_routes()
        key = tuple(sorted((b, tuple(r)) for b, r in rem.items()))
        if key != self._prec_key:
            self._prec_key, self._prec = key, job_precedence(rem)[0]
        return self._prec

    def _plan_route(self, box: str, first_index: int) -> list[Segment]:
        others = {b: r for b, r in self.remaining_routes().items() if b != box}
        route = plan_route_avoiding(self.rules, box, self.box_cells, self.goals, others, self.energy, first_index)
        if route is None:
            self.log(f"no push route for {box} from {self.box_cells[box]}")
            return []
        return route

    def _replan(self, box: str, why: str) -> None:
        """Re-plan a box's route and tell everyone (newest version wins, ties to the lower id)."""
        next_index = 1 + max((s.index for s in self.routes[box]), default=-1)
        self.routes[box] = self._plan_route(box, next_index)
        self._cost_cache.clear()
        version = (self.route_version[box][0] + 1, self.id)
        self.route_version[box] = version
        self._send(MsgType.ROUTE, {"box": box, "version": version[0],
                                   "route": [(s.index, s.start, s.heading, s.length) for s in self.routes[box]]})
        self.log(f"re-planned {box} ({why}): " + ", ".join(s.job_id for s in self.routes[box]))

    def _moving_boxes(self) -> set[str]:
        """Boxes someone is working on right now (they will move; wait for them)."""
        locked = set(self._locked_by_others())
        if self.current:
            locked.add(self.current)
        out = set()
        for b, route in self.routes.items():
            rest = [s for s in route if s.job_id not in self.alloc.done]
            if rest and rest[0].job_id in locked:
                out.add(b)
        return out

    def _unexpected_blocker(self, b: str, rest: list[Segment]) -> Optional[Cell]:
        """A parked box on this route that no "before" rule says will move away first."""
        rem = self.remaining_routes()
        anc = self._ancestors()
        moving = self._moving_boxes()
        for x in rest:
            w = swept_cells(x)
            for y, cell in self.box_cells.items():
                if y == b or y in moving or cell not in w:
                    continue
                ry = rem.get(y) or []
                if not (ry and ry[0].start == cell and ry[0].job_id in anc.get(x.job_id, ())):
                    return cell
        return None

    def _parked_box_cells(self, exclude: str) -> set[Cell]:
        moving = self._moving_boxes()
        return {c for b, c in self.box_cells.items() if b != exclude and b not in moving}

    def _check_routes(self) -> None:
        """Every bot runs the same check on the same data, so they re-plan identically."""
        locked = set(self._locked_by_others())
        if self.current:
            locked.add(self.current)
        for b, route in self.routes.items():
            if self.delivered(b):
                continue
            rest = [s for s in route if s.job_id not in self.alloc.done]
            if not rest:
                # No route yet (boxed in). Try again only when something has changed.
                key = (tuple(sorted(self.box_cells.items())), tuple(sorted(self.alloc.done)))
                if self._no_route_tried.get(b) != key:
                    self._no_route_tried[b] = key
                    self._replan(b, "box is not on its goal")
                continue
            if rest[0].job_id in locked:
                continue  # its pusher is handling it
            if self.box_cells[b] != rest[0].start:
                self._replan(b, f"box is at {self.box_cells[b]}, route expects {rest[0].start}")
                continue
            blocker = self._unexpected_blocker(b, rest)
            if blocker is not None:
                self._replan(b, f"another box is in the way at {blocker}")

    def jobs(self) -> dict[str, Segment]:
        return {s.job_id: s for r in self.routes.values() for s in r if s.job_id not in self.alloc.done}

    def _available(self, seg: Segment) -> bool:
        """Can I start this job now? Its box is there and every job before it is done."""
        if self.box_cells[seg.box_id] != seg.start:
            return False
        return not (self.precedence().get(seg.job_id, set()) - self.alloc.done)

    def _job_cost(self, pose: Pose, seg: Segment) -> Optional[float]:
        if seg.job_id == self.current and self.phase == "push":
            return self.energy.push * (seg.length - self.pushes_done)
        key = (pose, seg.job_id)
        if key not in self._cost_cache:
            blocked = self._still_there(seg) | {seg.start}
            r = travel(self.rules, pose, seg.stand, blocked, self.energy)
            self._cost_cache[key] = None if r is None else r[0] + self.energy.push * seg.length
        return self._cost_cache[key]

    def _still_there(self, seg: Segment) -> set[Cell]:
        """Cells of other boxes that will still be there when ``seg`` starts.

        A box whose next push must happen before ``seg`` (a "before" rule) will have
        moved away by then, so it doesn't block the way to ``seg``.
        """
        anc = self._ancestors().get(seg.job_id, set())
        rem = self.remaining_routes()
        return {c for b, c in self.box_cells.items()
                if b != seg.box_id and not (rem.get(b) and rem[b][0].job_id in anc)}

    def _ancestors(self) -> dict[str, set[str]]:
        prec = self.precedence()
        if self._anc_of is not prec:
            self._anc_of, self._anc = prec, ancestors(prec)
            self._cost_cache.clear()
        return self._anc

    def _locked_by_others(self) -> dict[str, str]:
        """Jobs other bots are working on (from their claims, and from their every-tick pose)."""
        out = {}
        for agent, (_, claims) in self.alloc.claims.items():
            for j, bid in claims.items():
                if bid == LOCKED:
                    out[j] = agent
        for agent, o in self.others.items():
            if o.job and self._fresh(o):
                out[o.job] = agent
        return out

    # ------------------------------------------------------------- receive
    def receive(self, messages: list[Message], tick: int) -> None:
        self.tick = tick
        for m in messages:
            p = m.payload
            if m.type == MsgType.POSE:
                nxt = tuple(p["next"]) if p["next"] else None
                want = tuple(p["want"]) if p.get("want") else None
                self.others[m.sender] = OtherBot(tuple(p["cell"]), p["heading"], nxt, m.tick, p.get("waiting_on"),
                                                 frozenset(tuple(c) for c in p.get("reserve", ())), want,
                                                 p.get("job"), p.get("phase"))
            elif m.type == MsgType.CLAIMS:
                self.alloc.receive(m.sender, m.tick, p["claims"], p["done"], p.get("order"))
                # Heartbeats carry the sender's whole picture, so lost updates get repaired.
                for b, (cell, version) in p.get("boxes", {}).items():
                    self._on_box_moved(m.sender, {"box": b, "cell": cell, "version": version})
                for b, (version, planner, route) in p.get("routes", {}).items():
                    self._adopt_route(b, (version, planner), route)
            elif m.type == MsgType.BOX_MOVED:
                self._on_box_moved(m.sender, p)
            elif m.type == MsgType.ROUTE:
                self._adopt_route(p["box"], (p["version"], m.sender), p["route"])

    def _adopt_route(self, b: str, version: tuple[int, str], route: list) -> None:
        mine = self.route_version[b]
        if version[0] > mine[0] or (version[0] == mine[0] and version[1] < mine[1]):
            self.route_version[b] = version
            self.routes[b] = [Segment(b, i, tuple(c), h, n) for i, c, h, n in route]
            self._cost_cache.clear()

    def _state_payload(self) -> dict:
        """Claims plus my whole picture (box positions and routes, with versions)."""
        return {"claims": self.alloc.my_claims(), "done": sorted(self.alloc.done), "order": list(self.alloc.path),
                "boxes": {b: (c, self.box_version[b]) for b, c in self.box_cells.items()},
                "routes": {b: (v[0], v[1], [(s.index, s.start, s.heading, s.length) for s in self.routes[b]])
                           for b, v in self.route_version.items()}}

    def _on_box_moved(self, sender: str, p: dict) -> None:
        b, v = p["box"], p["version"]
        if v <= self.box_version[b] and not (v == self.box_version[b] and sender < self.id):
            return
        self.box_cells[b] = tuple(p["cell"])
        self.box_version[b] = v
        self._cost_cache.clear()

    # ------------------------------------------------------------- perceive
    def perceive(self, frame: DepthFrame) -> None:
        """Cameras keep checking boxes that nobody is pushing right now."""
        self.last_frame = frame
        sightings = {}
        for det in frame.detections:
            b = det.object_id
            if det.kind != "box" or b not in self.box_cells:
                continue
            seen = measurement_to_cell(self.cell, self.heading, det.range_m, det.bearing_rad, self.cs)
            if seen == self.box_cells[b]:
                continue
            # Messages arrive a tick late, so a box being pushed can look one cell off for a
            # frame. Only correct when two frames in a row agree.
            sightings[b] = seen
            if self._last_sightings.get(b) != seen:
                continue
            self.log(f"camera: {b} is at {seen}, not {self.box_cells[b]}")
            self.box_cells[b] = seen
            self.box_version[b] += 1
            self._cost_cache.clear()
            self._send(MsgType.BOX_MOVED, {"box": b, "cell": seen, "version": self.box_version[b]})
            if self.current and self.jobs().get(self.current) and self.jobs()[self.current].box_id == b:
                self._abort(self.jobs()[self.current], "camera says the box is elsewhere")
            else:
                self._replan(b, "camera correction")
        self._last_sightings = sightings

    # --------------------------------------------------------------- decide
    def decide(self) -> Action:
        self.want = None
        self._check_routes()
        jobs = self.jobs()
        if self.current and self.current not in jobs:
            self.current, self.phase = None, None
        if self._my_turn():
            self.alloc.update(jobs, (self.cell, self.heading), self._job_cost, self.tick, self.precedence())
        action = self._act(jobs)
        # Sent after acting, so a job I just started goes out as LOCKED this same tick.
        claims = self.alloc.my_claims()
        if claims != self._last_claims_sent or self.alloc.path != self._last_order_sent or \
                self.tick - self._last_claims_tick >= self.dcfg.claim_heartbeat_ticks:
            self._send(MsgType.CLAIMS, self._state_payload())
            self._last_claims_tick = self.tick
            self._last_claims_sent = claims
            self._last_order_sent = list(self.alloc.path)

        self.next_cell = step(self.cell, self.heading) if action == Action.FORWARD else None
        self._send(MsgType.POSE, {"cell": self.cell, "heading": self.heading, "next": self.next_cell,
                                  "waiting_on": self.waiting_on, "reserve": sorted(self._reserved_line()),
                                  "want": self.want, "job": self.current, "phase": self.phase})
        return action

    def _reserved_line(self) -> set[Cell]:
        """While I work a segment, the cells its box will still pass through."""
        seg = self.jobs().get(self.current) if self.current else None
        if seg is None or self.phase != "push":
            return set()
        return set(seg.cells()[self.pushes_done:])

    def _predecessor(self, seg: Segment) -> Optional[str]:
        """An unfinished job that must happen before ``seg`` (someone else's, if possible)."""
        waiting = sorted(self.precedence().get(seg.job_id, set()) - self.alloc.done)
        if not waiting:
            return None
        return next((j for j in waiting if j not in self.alloc.path), waiting[0])

    def _in_wait_cycle(self) -> Optional[list[str]]:
        """Follow 'X waits on a job held by Y' links; return the loop if it comes back to me."""
        chain, job = [self.id], self.waiting_on
        while job is not None:
            holder = self.alloc.owner(job)
            if holder is None or holder == self.id:
                return chain if holder == self.id else None
            if holder in chain:
                return None
            chain.append(holder)
            other = self.others.get(holder)
            job = other.waiting_on if other else None
        return None

    def _my_turn(self) -> bool:
        """Bots take turns updating bids (slot = position of my id, by tick).

        If everyone re-bid in the same tick on the same stale claims, they would
        all drop and grab the same jobs together forever. Taking turns means each
        update sees the latest claims of the others. Needs only a shared clock.
        """
        ids = sorted([self.id, *self.others])
        return self.tick % len(ids) == ids.index(self.id)

    def _settled(self) -> bool:
        """Start moving once nobody's claims have changed for a full round of turns."""
        heard_all = all(o in self.alloc.claims for o in self.others)
        quiet_for = self.tick - max(self.alloc.changed_tick, self.alloc.heard_change_tick)
        return heard_all and quiet_for >= max(self.dcfg.settle_ticks, len(self.others) + 2)

    def _act(self, jobs: dict[str, Segment]) -> Action:
        moved = self._make_way()
        if moved is not None:
            return moved
        if self.current is None:
            if self.finished():
                self.mode = "done"
                return Action.WAIT
            if not self.alloc.fixed and not self.alloc.committed:
                if not self._settled() and self.tick < self.dcfg.max_bidding_ticks:
                    self.mode = "bidding"
                    return Action.WAIT
                if not self._settled():
                    self.log(f"bidding did not settle in {self.dcfg.max_bidding_ticks} ticks: keeping my clear wins")
                self.alloc.commit()
                self.log("bidding settled: " + (" -> ".join(self.alloc.path) or "nothing for me"))
            if not self._pick_next(jobs):
                return self._idle(jobs)

        jobs = self.jobs()
        if self.current not in jobs:
            self.current, self.phase = None, None
            return Action.WAIT
        seg = jobs[self.current]
        if self.phase == "approach":
            if seg.stand[0] in {c for b, c in self.box_cells.items() if b != seg.box_id}:
                if seg.stand[0] in self._parked_box_cells(seg.box_id) and self._patience_over():
                    return self._abort(seg, f"a parked box is on my start cell {seg.stand[0]}")
                return Action.WAIT  # a box being pushed is passing through
            if self.box_cells[seg.box_id] != seg.start:
                # Not there yet. Fine while someone pushes it here; if it's parked elsewhere, re-plan.
                pushers = {jobs[j].box_id for j in self._locked_by_others() if j in jobs}
                if seg.box_id not in pushers and self._patience_over(scale=2):
                    return self._abort(seg, f"{seg.box_id} is parked at {self.box_cells[seg.box_id]}, not {seg.start}")
            else:
                self._blocked_since = None
            if (self.cell, self.heading) == seg.stand:
                if self.box_cells[seg.box_id] == seg.start:
                    self.phase = "push"
                else:
                    return Action.WAIT
            else:
                return self._drive_to(lambda s: s == seg.stand, seg.stand[0])

        # push phase
        if self.pushes_done >= seg.length:
            self._finish_job(seg)
            return self._act(self.jobs()) if self.current is None and self.jobs() else Action.WAIT
        front = step(self.cell, self.heading)
        if self.box_cells[seg.box_id] != front:
            return self._abort(seg, f"{seg.box_id} is not in front of me any more")
        beyond = step(front, self.heading)
        if beyond in {c for b, c in self.box_cells.items() if b != seg.box_id}:
            parked = beyond in self._parked_box_cells(seg.box_id)
            if self._patience_over(scale=1 if parked else 5):
                return self._abort(seg, f"another box blocks the push at {beyond}")
            return Action.WAIT
        self._blocked_since = None
        if beyond in self._bot_cells(push_priority=True):
            if any(o.cell == beyond for o in self._recent_others()):
                self.want = beyond          # a bot stands where the box must go: ask it to move
            return Action.WAIT
        return Action.FORWARD

    def _patience_over(self, scale: int = 1) -> bool:
        if self._blocked_since is None:
            self._blocked_since = self.tick
        return self.tick - self._blocked_since > self.dcfg.wait_patience_ticks * scale

    def _abort(self, seg: Segment, why: str) -> Action:
        """Give up the current segment; the box's route is re-planned from where it is now."""
        self.log(f"abandoning {seg.job_id}: {why}")
        self.alloc._drop(seg.job_id)
        self.current, self.phase, self._blocked_since = None, None, None
        self._replan(seg.box_id, why)
        self._send(MsgType.CLAIMS, self._state_payload())
        return Action.WAIT

    def _pick_next(self, jobs: dict[str, Segment]) -> bool:
        path = [j for j in self.alloc.path if j in jobs]
        if not path:
            return False
        first = jobs[path[0]]
        choice = first if self._available(first) else None
        if choice is None:
            # Waiting is free, so normally I wait for the job before mine to be done.
            # Trading never picks orders that wait in a loop, but messages can be lost or
            # late: as a safety net, a circular wait (A waits on B, B waits on A), or a very
            # long wait, is broken by doing a job I can start right now first.
            cycle = self._in_wait_cycle()
            stuck_long = self.waiting_since is not None and \
                self.tick - self.waiting_since > self.dcfg.wait_timeout_ticks
            if cycle or stuck_long:
                choice = next((jobs[j] for j in path if self._available(jobs[j])), None)
                if choice is not None:
                    self.log(f"breaking a circular wait {' -> '.join(cycle or ['timeout'])}: doing {choice.job_id} first")
        if choice is None:
            self.waiting_on = self._predecessor(first)
            return False
        self.waiting_since = None
        self.waiting_on = None
        self.current, self.phase, self.pushes_done = choice.job_id, "approach", 0
        self.alloc.lock(choice.job_id, self.tick)
        self.mode = "working"
        handover = choice.index > 0 and any(
            s.index == choice.index - 1 and s.job_id not in self.jobs_done_by_me for s in self.routes[choice.box_id])
        self.log(f"starting {choice.describe()}" + (" (handover)" if handover else ""))
        return True

    def _finish_job(self, seg: Segment) -> None:
        self.alloc.complete(seg.job_id)
        self.jobs_done_by_me.append(seg.job_id)
        self.current, self.phase = None, None
        self._send(MsgType.CLAIMS, self._state_payload())
        self._last_claims_tick = self.tick
        if self.delivered(seg.box_id):
            self.log(f"delivered {seg.box_id} to its goal {self.goals[seg.box_id]}")
        else:
            self.log(f"left {seg.box_id} at {seg.end} for the next segment")

    def _idle(self, jobs: dict[str, Segment]) -> Action:
        """Nothing to start now: go to my next job's start, or stay out of the way.

        Moving costs energy and waiting doesn't, so an idle bot only moves off cells
        a job in progress is about to use (or when another bot asks it to make way).
        """
        active = self._active_cells()
        path = [j for j in self.alloc.path if j in jobs]
        if path:
            self.mode = "waiting"
            if self.waiting_since is None:
                self.waiting_since = self.tick
            seg = jobs[path[0]]
            if seg.stand[0] not in active:
                if (self.cell, self.heading) == seg.stand:
                    return Action.WAIT
                return self._drive_to(lambda s: s == seg.stand, seg.stand[0])
        else:
            self.mode = "idle"
        if self.cell not in active:
            return Action.WAIT
        blocked = set(self.box_cells.values()) | self._bot_cells()
        spot = nearest_matching(self.cell, lambda c: not self.rules.bot_may_enter(c, blocked),
                                lambda c: c not in active)
        if spot is None:
            return Action.WAIT
        return self._drive_to(lambda s: s[0] == spot, spot)

    # -------------------------------------------------------------- motion
    def _fresh(self, o: OtherBot) -> bool:
        return self.tick - o.tick <= self.dcfg.pose_stale_ticks

    def _recent_others(self) -> list[OtherBot]:
        return [o for o in self.others.values() if self._fresh(o)]

    def _bot_cells(self, push_priority: bool = False) -> set[Cell]:
        """Cells to keep out of: other bots, where they move next, and the lines they are pushing along.

        With ``push_priority`` (I'm pushing too): where two push lines cross, the lower
        bot id goes first, so I ignore the push lines of bots with a higher id.
        """
        cells = set()
        for agent, o in self.others.items():
            if not self._fresh(o):
                continue
            cells.add(o.cell)
            if o.next_cell:
                cells.add(o.next_cell)
            if not (push_priority and agent > self.id):
                cells |= o.reserve
        return cells

    def _make_way(self) -> Optional[Action]:
        """If another bot is waiting to drive into my cell and I'm not mid-push, step aside.

        I only make way for a bot that outranks me: pushing beats driving to a job,
        which beats having no job; then the lower id wins. A strict order means two bots can
        never keep dodging each other. A bot that doesn't outrank me goes around
        (see ``_drive_to``). I go to the cheapest cell (by energy) that is off its
        way: off the line it is driving or pushing along, and off any push in progress.
        """
        if self.current is not None and self.phase == "push":
            return None
        my_rank = (self._rank(self.current, self.phase), self.id)
        wanters = [o for agent, o in self.others.items() if self._fresh(o) and o.want == self.cell
                   and (self._rank(o.job, o.phase), agent) < my_rank]
        if self._yield_target is not None and self.cell == self._yield_target:
            self._yield_target = None
        if not wanters and self._yield_target is None:
            return None
        boxes = set(self.box_cells.values())
        if wanters:
            danger = self._active_cells()
            for o in wanters:
                danger |= o.reserve | {o.cell}
                dx, dy = self.cell[0] - o.cell[0], self.cell[1] - o.cell[1]
                for k in range(0, 5):   # its line of travel, through me and beyond
                    danger.add((self.cell[0] + dx * k, self.cell[1] + dy * k))
            blocked = boxes | self._bot_cells()
            r = plan_energy((self.cell, self.heading), lambda st: st[0] not in danger,
                            lambda c: self.rules.bot_may_enter(c, blocked), self.energy, max_expansions=4000)
            if r is None or not r[1]:
                return None
            target = self._cell_after(r[1])
            if target != self._yield_target:
                who = sorted(k for k, o in self.others.items() if o in wanters)[0]
                self.log(f"making way for {who}: moving to {target}")
            self._yield_target = target
        target = self._yield_target
        r = plan_energy((self.cell, self.heading), lambda st: st[0] == target,
                        lambda c: self.rules.bot_may_enter(c, boxes | self._bot_cells()), self.energy,
                        heuristic_cell=target)
        if r is None or not r[1]:
            self._yield_target = None
            return None
        return r[1][0]

    @staticmethod
    def _rank(job: Optional[str], phase: Optional[str]) -> int:
        return 0 if job and phase == "push" else 1 if job else 2

    def _cell_after(self, actions: list[Action]) -> Cell:
        cell, heading = self.cell, self.heading
        for a in actions:
            if a == Action.FORWARD:
                cell = step(cell, heading)
            else:
                heading = apply_turn(heading, a)
        return cell

    def _active_cells(self) -> set[Cell]:
        """Cells jobs in progress will use, and goals still waiting for their box."""
        jobs = self.jobs()
        active: set[Cell] = set()
        for j in self._locked_by_others():
            if j in jobs:
                active.update(jobs[j].cells())
                active.add(jobs[j].stand[0])
        active.update(g for b, g in self.goals.items() if not self.delivered(b))
        return active

    def _drive_to(self, goal, goal_cell: Cell) -> Action:
        """Follow the cheapest path that ignores other bots; wait if one is in the way.

        Waiting costs no energy, so a bot or a box being pushed across my path is
        waited out. Only if the blockage lasts longer than my patience do I detour.
        """
        boxes = set(self.box_cells.values())
        bots = self._bot_cells()
        static = plan_energy((self.cell, self.heading), goal, lambda c: self.rules.bot_may_enter(c, boxes),
                             self.energy, heuristic_cell=goal_cell)
        if static is None or not static[1]:
            return Action.WAIT
        first = static[1][0]
        if first != Action.FORWARD or step(self.cell, self.heading) not in bots:
            self._drive_blocked_since = None
            return first
        if self._drive_blocked_since is None:
            self._drive_blocked_since = self.tick
        self.want = step(self.cell, self.heading)   # tell whoever stands there
        if self.tick - self._drive_blocked_since <= self.dcfg.wait_patience_ticks:
            return Action.WAIT
        detour = plan_energy((self.cell, self.heading), goal,
                             lambda c: self.rules.bot_may_enter(c, boxes | bots), self.energy,
                             heuristic_cell=goal_cell)
        return detour[1][0] if detour and detour[1] else Action.WAIT

    # ------------------------------------------------------------ odometry
    def on_action_result(self, action: Action, ok: bool) -> None:
        if not ok:
            self.log(f"bumped at {step(self.cell, self.heading)}")
            return
        if action == Action.FORWARD:
            front = step(self.cell, self.heading)
            pushed = next((b for b, c in self.box_cells.items() if c == front), None)
            if pushed is not None:
                intended = self.current is not None and self.phase == "push" and \
                    self.jobs().get(self.current) is not None and self.jobs()[self.current].box_id == pushed
                if not intended:
                    self.log(f"accidentally pushed {pushed}")
                new = step(front, self.heading)
                self.box_cells[pushed] = new
                self.box_version[pushed] += 1
                self._cost_cache.clear()
                self._send(MsgType.BOX_MOVED, {"box": pushed, "cell": new, "version": self.box_version[pushed]})
                if intended:
                    self.pushes_done += 1
                    seg = self.jobs()[self.current]
                    if self.pushes_done >= seg.length:
                        self.cell = front
                        self._finish_job(seg)
            self.cell = front
            self._blocked_since = None
        elif action in (Action.TURN_LEFT, Action.TURN_RIGHT):
            self.heading = apply_turn(self.heading, action)
