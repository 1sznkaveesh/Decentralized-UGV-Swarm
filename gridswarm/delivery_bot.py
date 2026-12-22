"""One bot. Every bot runs this same code, and there is no central planner.

Each tick a bot listens to the radio, looks through its camera, then decides on one move:

1. All bots compute the same push route for every box. Each straight piece is a job.
2. They trade jobs until no trade saves energy (``allocation.py``), then start moving.
3. A bot drives behind the box of its next job, waits until the job may start, and pushes.
4. Whatever it finds out (a box moved, is missing, or is stuck) goes out on the radio.

The class is split by topic: what a bot knows (``bot_memory.py``), its routes and jobs
(``bot_routes.py``), driving and traffic (``bot_driving.py``), and working on jobs (here).
"""

from __future__ import annotations

from typing import Optional

from .allocation import Allocator
from .bot_driving import Driving
from .bot_memory import Memory, OtherBot
from .bot_routes import Routes
from .camera import DepthFrame
from .comms import Message, MsgType
from .config import SimConfig
from .geometry import Action, Cell, apply_turn, manhattan, step
from .pushing import ArenaRules, Segment, nearest_matching, plan_all_routes


class DeliveryBot(Memory, Routes, Driving):
    def __init__(self, bot_id: str, start_cell: Cell, start_heading: int, rules: ArenaRules, cfg: SimConfig,
                 boxes: dict[str, Cell], goals: dict[str, Cell]):
        self.id = bot_id
        self.cell, self.heading = start_cell, start_heading     # from counting line crossings
        self.cfg, self.dcfg, self.energy = cfg, cfg.delivery, cfg.energy
        self.rules = rules                                      # arena size and obstacles
        self.tick = 0

        # What I know (bot_memory.py)
        self.goals = dict(goals)
        self.box_cells = dict(boxes)
        self.box_version = {b: 0 for b in boxes}
        self.missing: set[str] = set()          # boxes that are not where we thought
        self.unknown: set[Cell] = set()         # cells blocked by something nobody has identified yet
        self.base_obstacles = rules.obstacles
        self.others: dict[str, OtherBot] = {}
        self.last_frame: Optional[DepthFrame] = None
        self._sightings: dict[str, Cell] = {}   # boxes last frame showed somewhere unexpected

        # Routes and jobs (bot_routes.py)
        self.routes = plan_all_routes(rules, self.box_cells, self.goals, self.energy)
        self.route_version = {b: (0, "") for b in boxes}        # (number, who planned it)
        self.alloc = Allocator(bot_id, self.dcfg.min_trade_gain)
        self.alloc.pose_of = lambda i: (self.others[i].cell, self.others[i].heading) if i in self.others else None
        self.alloc.team = lambda: sorted([self.id, *self.others])
        self._cost_cache: dict = {}
        self._rules_for: Optional[dict] = None  # the routes these "before" rules belong to
        self._before: dict[str, set[str]] = {}
        self._all_before: dict[str, set[str]] = {}
        self._asked: dict[str, tuple] = {}      # planning question -> what I knew when I last asked it
        self._others_at_start: tuple = ()       # what I knew about the other boxes when my job began

        # The job I'm on
        self.current: Optional[str] = None
        self.phase: Optional[str] = None        # "approach" | "push"
        self.pushes_done = 0
        self.jobs_done_by_me: list[str] = []
        self.waiting_on: Optional[str] = None   # job someone else must finish before I can start
        self.waiting_since: Optional[int] = None
        self._blocked_since: Optional[int] = None
        self._unseen_frames = 0                 # frames in a row without seeing the box I'm about to push
        self._scan_turns = 0                    # turns done at this search spot
        self._searched: set[Cell] = set()

        # Driving (bot_driving.py)
        self.want: Optional[Cell] = None        # cell I'm waiting to drive into
        self._drive_blocked_since: Optional[int] = None
        self._yield_to: Optional[Cell] = None   # where I'm stepping aside to
        self._sent_rank = (2, bot_id)           # my priority as last broadcast
        self._contest_waits = 0

        # What others see of me
        self.mode = "bidding"
        self.events: list[tuple[int, str, str]] = []
        self.outbox: list[Message] = []
        self._sent_plan: tuple = ({}, [])
        self._sent_plan_tick = -10**9
        self._tell_pose(Action.WAIT)

    # ---- basics
    def log(self, text: str) -> None:
        self.events.append((self.tick, self.id, text))

    def _send(self, kind: MsgType, payload: dict) -> None:
        self.outbox.append(Message(kind, self.id, self.tick, payload))

    def drain_outbox(self) -> list[Message]:
        out, self.outbox = self.outbox, []
        return out

    @property
    def display_mode(self) -> str:
        return f"{self.phase} {self.current}" if self.current else self.mode

    def delivered(self, box: str) -> bool:
        return self.box_cells[box] == self.goals[box]

    # ---- one tick
    def decide(self) -> Action:
        self.want = None
        if self.unknown & set(self.box_cells.values()):
            self._set_unknown(self.unknown - set(self.box_cells.values()))      # it was a box after all
        self._check_routes()
        jobs = self.jobs()
        if self.current not in jobs:
            self.current = self.phase = None
        # Bots take turns to trade. All at once, on the same old claims, they would swap jobs forever.
        team = self.alloc.team()
        if self.tick % len(team) == team.index(self.id):
            self.alloc.update(jobs, (self.cell, self.heading), self._job_cost, self.tick, self.precedence())
        action = self._act(jobs)

        plan = (self.alloc.my_claims(), list(self.alloc.path))
        if plan != self._sent_plan or self.tick - self._sent_plan_tick >= self.dcfg.claim_heartbeat_ticks:
            self._send(MsgType.CLAIMS, self._whole_picture())
            self._sent_plan, self._sent_plan_tick = plan, self.tick

        if action == Action.FORWARD and self._blocked_in_view():
            action = Action.WAIT
        if action == Action.FORWARD and self._contested():
            action = Action.WAIT
            self._contest_waits += 1
        else:
            self._contest_waits = 0
        self._tell_pose(action)
        return action

    def _tell_pose(self, action: Action) -> None:
        self._sent_rank = (self._rank(self.current, self.phase), self.id)
        seg = self.jobs().get(self.current)
        self._send(MsgType.POSE, {
            "cell": self.cell, "heading": self.heading, "facing": apply_turn(self.heading, action),
            "next_cell": step(self.cell, self.heading) if action == Action.FORWARD else None,
            "reserve": set(seg.cells()[self.pushes_done:]) if seg and self.phase == "push" else set(),
            "waiting_on": self.waiting_on, "want": self.want, "job": self.current, "phase": self.phase})

    def _act(self, jobs: dict[str, Segment]) -> Action:
        """Choose a move: make way, else carry on with my job, else start the next one."""
        action = self._make_way()
        if action is not None:
            return action
        if self.current is None:
            if all(self.delivered(b) for b in self.box_cells):
                self.mode = "done"
                return Action.WAIT
            if not self._done_bidding():
                self.mode = "bidding"
                return Action.WAIT
            if not self._pick_next(jobs):
                return self._idle(jobs)
        seg = jobs[self.current]
        if self.phase == "approach":
            action = self._approach(seg, jobs)
            if action is not None:
                return action
            self.phase = "push"
        return self._push(seg)

    def _done_bidding(self) -> bool:
        """Start moving once nobody's plan has changed for a full round of turns."""
        if self.alloc.fixed or self.alloc.committed:
            return True
        heard_all = all(o in self.alloc.claims for o in self.others)
        quiet = self.tick - max(self.alloc.changed_tick, self.alloc.heard_change_tick)
        settled = heard_all and quiet >= max(self.dcfg.settle_ticks, len(self.others) + 2)
        if not settled:
            if self.tick < self.dcfg.max_bidding_ticks:
                return False
            self.log(f"bidding did not settle in {self.dcfg.max_bidding_ticks} ticks: keeping my clear wins")
        self.alloc.commit()
        self.log("bidding settled: " + (" -> ".join(self.alloc.path) or "nothing for me"))
        return True

    # ---- working on a job
    def _pick_next(self, jobs: dict[str, Segment]) -> bool:
        """Start my next job if it can start now."""
        mine = [jobs[j] for j in self.alloc.path if j in jobs]
        if not mine:
            return False
        seg = mine[0]
        if not self._available(seg):
            # Trading never leaves bots waiting in a circle, but messages can get lost. As a
            # safety net, a circular or very long wait is broken by any job I can start now.
            circle = self._wait_circle()
            too_long = self.waiting_since is not None and \
                self.tick - self.waiting_since > self.dcfg.wait_timeout_ticks
            ready = next((s for s in mine if self._available(s)), None) if circle or too_long else None
            if ready is None:
                waiting = sorted(self._still_before(seg))
                self.waiting_on = next((j for j in waiting if j not in self.alloc.path), next(iter(waiting), None))
                return False
            self.log(f"breaking a circular wait {' -> '.join(circle or ['timeout'])}: doing {ready.job_id} first")
            seg = ready
        self.waiting_since = self.waiting_on = None
        self.current, self.phase, self.pushes_done = seg.job_id, "approach", 0
        self.alloc.lock(seg.job_id, self.tick)
        self.mode = "working"
        self._others_at_start = self._other_boxes(seg.box_id)
        handover = any(s.index == seg.index - 1 and s.job_id not in self.jobs_done_by_me
                       for s in self.routes[seg.box_id])
        self.log(f"starting {seg.describe()}" + (" (handover)" if handover else ""))
        return True

    def _wait_circle(self) -> Optional[list[str]]:
        """Follow "waits for a job held by" from bot to bot; return the bots if it leads back to me."""
        chain, job = [self.id], self.waiting_on
        while job is not None:
            holder = self.alloc.owner(job)
            if holder == self.id:
                return chain
            if holder is None or holder in chain:
                return None
            chain.append(holder)
            job = self.others[holder].waiting_on if holder in self.others else None
        return None

    def _approach(self, seg: Segment, jobs: dict[str, Segment]) -> Optional[Action]:
        """Drive to where the push starts. None = I'm there and so is the box."""
        spot = seg.stand[0]
        if spot in self._cells_of_others(seg.box_id):
            if spot in self._parked_box_cells(seg.box_id) and self._patience_over():
                return self._abort(seg, f"a parked box is on my start cell {spot}")
            return Action.WAIT          # a box being pushed is passing through
        box_there = self.box_cells[seg.box_id] == seg.start
        if box_there:
            self._blocked_since = None
        elif seg.box_id not in {jobs[j].box_id for j in self._started_by_others() if j in jobs} \
                and self._patience_over(scale=2):
            return self._abort(seg, f"{seg.box_id} is parked at {self.box_cells[seg.box_id]}, not {seg.start}")
        if (self.cell, self.heading) != seg.stand:
            return self._drive_to(lambda pose: pose == seg.stand, spot)
        return None if box_there else Action.WAIT

    def _push(self, seg: Segment) -> Action:
        front = step(self.cell, self.heading)
        beyond = step(front, self.heading)
        if self.box_cells[seg.box_id] != front:
            return self._abort(seg, f"{seg.box_id} is not in front of me any more")
        if beyond in self._cells_of_others(seg.box_id):
            parked = beyond in self._parked_box_cells(seg.box_id)
            if self._patience_over(scale=1 if parked else 5):
                return self._abort(seg, f"another box blocks the push at {beyond}")
            return Action.WAIT
        self._blocked_since = None
        if not self._sees(seg.box_id, front):       # never push blind
            self._unseen_frames += 1
            if self._unseen_frames >= self.dcfg.missing_after_frames:
                self._report_missing(seg)
            return Action.WAIT
        self._unseen_frames = 0
        if self._push_would_trap(seg):
            return self._abort(seg, f"news about the other boxes: pushing {seg.box_id} on to {seg.end} "
                                    "would trap a box")
        if beyond in self._bot_cells(pushing=True):
            if any(o.cell == beyond for o in self._recent().values()):
                self.want = beyond                  # ask the bot standing there to move
            return Action.WAIT
        return Action.FORWARD

    def _cells_of_others(self, box: str) -> set[Cell]:
        return {c for b, c in self.box_cells.items() if b != box}

    def _patience_over(self, scale: int = 1) -> bool:
        if self._blocked_since is None:
            self._blocked_since = self.tick
        return self.tick - self._blocked_since > self.dcfg.wait_patience_ticks * scale

    def _drop_job(self) -> None:
        self.alloc.drop(self.current)
        self.current = self.phase = None

    def _abort(self, seg: Segment, why: str) -> Action:
        """Give up this job and plan the box's route again from where it is now."""
        self.log(f"abandoning {seg.job_id}: {why}")
        self._drop_job()
        self._blocked_since = None
        self._replan(seg.box_id, why)
        self._send(MsgType.CLAIMS, self._whole_picture())
        return Action.WAIT

    def _report_missing(self, seg: Segment) -> None:
        """The box I came to push is not there. Tell everyone; bots without a job look for it."""
        box = seg.box_id
        self.log(f"camera: {box} is not at {seg.start}: it is missing, asking everyone to look")
        self._drop_job()
        self._blocked_since, self._unseen_frames = None, 0
        self.missing.add(box)
        self._tell_box(box, self.box_cells[box], "missing")
        self._send(MsgType.CLAIMS, self._whole_picture())

    def _finish_job(self, seg: Segment) -> None:
        self.alloc.complete(seg.job_id)
        self.jobs_done_by_me.append(seg.job_id)
        self.current = self.phase = None
        self._send(MsgType.CLAIMS, self._whole_picture())
        self._sent_plan_tick = self.tick
        if self.delivered(seg.box_id):
            self.log(f"delivered {seg.box_id} to its goal {self.goals[seg.box_id]}")
        else:
            self.log(f"left {seg.box_id} at {seg.end} for the next segment")

    # ---- nothing to push right now
    def _idle(self, jobs: dict[str, Segment]) -> Action:
        """Wait at my next job's start. Without a job, search for a missing box or keep out of the way."""
        active = self._active_cells()
        seg = next((jobs[j] for j in self.alloc.path if j in jobs), None)
        if seg:
            self.mode = "waiting"
            if self.waiting_since is None:
                self.waiting_since = self.tick
            if seg.stand[0] not in active:
                if (self.cell, self.heading) == seg.stand:
                    return Action.WAIT
                return self._drive_to(lambda pose: pose == seg.stand, seg.stand[0])
        else:
            self.mode = "idle"
            if self.missing:
                return self._search()
            self._scan_turns, self._searched = 0, set()
        if self.cell not in active:
            return Action.WAIT
        blocked = set(self.box_cells.values()) | self._bot_cells()
        spot = nearest_matching(self.cell, lambda c: not self.rules.bot_may_enter(c, blocked),
                                lambda c: c not in active)
        return self._drive_to(lambda pose: pose[0] == spot, spot) if spot else Action.WAIT

    def _search(self) -> Action:
        """Look for a missing box: turn a full circle here, then go to the next lookout spot."""
        self.mode = "searching"
        if self._scan_turns < 4:
            self._scan_turns += 1
            return Action.TURN_LEFT
        self._searched.add(self.cell)
        w, h, boxes = self.rules.width, self.rules.height, set(self.box_cells.values())
        lookouts = [(w // 4, h // 4), (w // 4, 3 * h // 4), (3 * w // 4, h // 4), (3 * w // 4, 3 * h // 4),
                    (w // 2, h // 2)]
        lookouts = [c for c in lookouts if self.rules.bot_may_enter(c, boxes)]
        spots = [c for c in lookouts if c not in self._searched]
        if not spots:
            self._searched.clear()
            spots = [c for c in lookouts if c != self.cell] or [self.cell]
        # The nearest one, preferring spots far from other bots: they are looking there already.
        bots = [o.cell for o in self._recent().values()]
        spot = min(spots, key=lambda c: manhattan(c, self.cell) - min((manhattan(c, b) for b in bots), default=0))
        action = self._drive_to(lambda pose: pose[0] == spot, spot)
        if self._cell_after([action]) == spot:
            self._scan_turns = 0
        return action

    # ---- after the move
    def on_action_result(self, action: Action, ok: bool) -> None:
        """Keep count of where I am, and of the box I pushed."""
        front = step(self.cell, self.heading)
        seg = self.jobs().get(self.current) if self.phase == "push" else None
        if not ok:
            self.log(f"bumped at {front}")
            if seg:
                self._jammed(seg, step(front, self.heading))
        elif action == Action.FORWARD:
            box = next((b for b, c in self.box_cells.items() if c == front), None)
            if box:
                mine = seg is not None and seg.box_id == box
                if not mine:
                    self.log(f"accidentally pushed {box}")
                self._tell_box(box, step(front, self.heading), "push" if mine else "accident")
                if mine:
                    self.pushes_done += 1
                    if self.pushes_done == seg.length:
                        self._finish_job(seg)
            self.cell = front
            self._blocked_since = None
        else:
            self.heading = apply_turn(self.heading, action)

    def _jammed(self, seg: Segment, cell: Cell) -> None:
        """My push did not move the box: something hidden behind it is in the way."""
        bots = {c for o in self._recent().values() for c in (o.cell, o.next_cell)}
        if cell not in set(self.box_cells.values()) | bots | self.base_obstacles and self.rules.in_bounds(cell):
            self.log(f"push jammed: something I can't see is at {cell}")
            self._set_unknown(self.unknown | {cell})
            self._abort(seg, f"jammed at {cell}")
