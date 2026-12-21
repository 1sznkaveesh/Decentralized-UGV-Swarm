"""A single decentralized bot.

Each tick the simulator calls, in order:
    receive(messages, tick) -> perceive(depth_frame) -> decide() -> on_action_result(...)

The bot never reads the ground-truth world. It knows:
* its own cell/heading, by counting its own successful line-following moves
* what its depth camera returns (range + bearing)
* what other bots tell it over the radio
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from .camera import DepthFrame
from .comms import Message, MsgType
from .config import SimConfig
from .geometry import (Action, Cell, HEADING_NAMES, apply_turn, bresenham, chebyshev, heading_between,
                       manhattan, measurement_to_cell, neighbors4, step, turn_towards, turns_to_see)
from .knowledge import KnowledgeBase, ObjectBelief, Report, Status
from .local_map import FREE, LocalMap, OCCUPIED, UNKNOWN
from .planner import nearest_matching, plan


class Mode(Enum):
    IDLE = "idle"
    SCAN = "scan"                    # rotating to look around
    EXPLORE = "explore"              # goal unknown: drive towards unexplored cells
    AWAIT_VERIFY = "await_verify"    # goal reported by someone else, waiting for a second opinion
    CHECK_MYSELF = "check_myself"    # nobody else can confirm, driving over to look
    GO_TO_GOAL = "go_to_goal"
    DONE = "done"


@dataclass
class OtherBot:
    cell: Cell
    heading: int
    next_cell: Optional[Cell]
    tick: int


@dataclass
class VerifyRequest:
    request_id: str
    object_id: str
    cell: Cell
    sent_tick: int
    offers: list[tuple[int, str]] = field(default_factory=list)
    assigned_to: Optional[str] = None
    assigned_tick: int = 0


@dataclass
class VerifyJob:
    request_id: str
    requester: str
    object_id: str
    cell: Cell
    target_heading: int
    start_tick: int


class Bot:
    def __init__(self, bot_id: str, start_cell: Cell, start_heading: int, arena_size: tuple[int, int],
                 cfg: SimConfig, goal_id: Optional[str] = None):
        self.id = bot_id
        self.cell = start_cell
        self.heading = start_heading
        self.goal_id = goal_id
        self.cfg = cfg
        self.bcfg = cfg.bot
        self.cs = cfg.cell_size_m
        self.tol = cfg.bot.agree_tolerance_cells

        self.map = LocalMap(arena_size[0], arena_size[1], self.cs)
        self.kb = KnowledgeBase(bot_id, self.tol)
        self.others: dict[str, OtherBot] = {}

        self.mode = Mode.IDLE
        self.scan_turns_left = 3 if (goal_id and cfg.bot.initial_scan) else 0
        self.requests: dict[str, VerifyRequest] = {}
        self.tried: dict[str, set[str]] = defaultdict(set)
        self.self_check: set[str] = set()
        self.job: Optional[VerifyJob] = None
        self.announced: dict[str, Report] = {}
        self._status_seen: dict[str, Status] = {}
        self._req_counter = 0
        self._explore_target: Optional[Cell] = None
        self._unreachable: set[Cell] = set()
        self._wait_count = 0
        self._box_cells_cache: set[Cell] = set()
        self._bot_cells_cache: set[Cell] = set()

        self.tick = 0
        self.done_tick: Optional[int] = None
        self.next_cell: Optional[Cell] = None
        self.last_frame: Optional[DepthFrame] = None
        self.outbox: list[Message] = []
        self.events: list[tuple[int, str, str]] = []
        self._send(MsgType.POSE, {"cell": self.cell, "heading": self.heading, "next": None})

    # ------------------------------------------------------------------ utils
    def log(self, text: str) -> None:
        self.events.append((self.tick, self.id, text))

    def _send(self, mtype: MsgType, payload: dict, recipient: Optional[str] = None) -> None:
        self.outbox.append(Message(mtype, self.id, self.tick, payload, recipient))

    def drain_outbox(self) -> list[Message]:
        out, self.outbox = self.outbox, []
        return out

    @property
    def display_mode(self) -> str:
        return "verifying" if self.job else self.mode.value

    def _recent_others(self) -> list[OtherBot]:
        return [o for o in self.others.values() if self.tick - o.tick <= self.bcfg.pose_stale_ticks]

    def _bot_cells(self) -> set[Cell]:
        cells = set()
        for o in self._recent_others():
            cells.add(o.cell)
            if o.next_cell:
                cells.add(o.next_cell)
        return cells

    def _box_cells(self, exclude: Optional[str] = None) -> set[Cell]:
        cells = set()
        for oid in self.kb.known_objects():
            if oid == exclude:
                continue
            b = self.kb.belief(oid)
            if b.cell is not None and b.status not in (Status.REJECTED, Status.UNKNOWN):
                cells.add(b.cell)
        return cells

    def _blocked_static(self, c: Cell) -> bool:
        return not self.map.in_bounds(c) or self.map.get(c) == OCCUPIED or c in self._box_cells_cache

    def _blocked(self, c: Cell) -> bool:
        return self._blocked_static(c) or c in self._bot_cells_cache

    def _refresh_caches(self) -> None:
        self._box_cells_cache = self._box_cells()
        self._bot_cells_cache = self._bot_cells()

    def _note_status(self, oid: str) -> None:
        b = self.kb.belief(oid)
        prev = self._status_seen.get(oid)
        if prev != b.status:
            self._status_seen[oid] = b.status
            who = ""
            if b.supporters:
                who += f" yes:{','.join(b.supporters)}"
            if b.opponents:
                who += f" no:{','.join(b.opponents)}"
            self.log(f"belief {oid}: {b.status.value}{' @' + str(b.cell) if b.cell else ''}{who}")

    # --------------------------------------------------------------- receive
    def receive(self, messages: list[Message], tick: int) -> None:
        self.tick = tick
        for m in messages:
            p = m.payload
            if m.type == MsgType.POSE:
                nxt = tuple(p["next"]) if p["next"] else None
                self.others[m.sender] = OtherBot(tuple(p["cell"]), p["heading"], nxt, m.tick)
            elif m.type == MsgType.OBSERVATION:
                r = Report(p["object_id"], m.sender, p["present"], tuple(p["cell"]), p["tick"])
                if self.kb.add(r):
                    self._note_status(r.object_id)
            elif m.type == MsgType.VERIFY_REQUEST:
                self._on_verify_request(m)
            elif m.type == MsgType.VERIFY_OFFER:
                for req in self.requests.values():
                    if req.request_id == p["request_id"] and req.assigned_to is None:
                        req.offers.append((p["cost"], m.sender))
            elif m.type == MsgType.VERIFY_ASSIGN:
                self._on_verify_assign(m)
            elif m.type == MsgType.VERIFY_DONE:
                oid = p["object_id"]
                req = self.requests.get(oid)
                if req and req.request_id == p["request_id"]:
                    del self.requests[oid]
                self.tried[oid].add(m.sender)
                res = {True: "it IS there", False: "it is NOT there", None: "could not see it"}[p["result"]]
                self.log(f"{m.sender} checked {oid}: {res}")

    def _look_cost(self, target: Cell, object_id: str) -> Optional[tuple[int, int]]:
        """(turns, heading) to see ``target`` from here, if my map says the view is clear."""
        cam = self.cfg.camera
        t = turns_to_see(self.cell, self.heading, target, self.cs, cam.fov_deg, cam.max_range_m)
        if t is None:
            return None
        boxes = self._box_cells(exclude=object_id)
        for c in bresenham(self.cell, target)[1:-1]:
            if self.map.get(c) == OCCUPIED or c in boxes:
                return None
        return t

    def _on_verify_request(self, m: Message) -> None:
        p = m.payload
        if self.id in p["exclude"] or self.job is not None:
            return
        t = self._look_cost(tuple(p["cell"]), p["object_id"])
        if t is not None:
            self._send(MsgType.VERIFY_OFFER, {"request_id": p["request_id"], "cost": t[0]}, m.sender)

    def _on_verify_assign(self, m: Message) -> None:
        p = m.payload
        cell = tuple(p["cell"])
        t = self._look_cost(cell, p["object_id"]) if self.job is None else None
        if t is None:
            self._send(MsgType.VERIFY_DONE, {"request_id": p["request_id"], "object_id": p["object_id"],
                                             "result": None}, m.sender)
            return
        self.job = VerifyJob(p["request_id"], m.sender, p["object_id"], cell, t[1], self.tick)
        self.log(f"{m.sender} asked me to confirm {p['object_id']} @{cell}: turning {t[0]}x to look")

    # -------------------------------------------------------------- perceive
    def perceive(self, frame: DepthFrame) -> None:
        self.last_frame = frame
        skip = set()
        for c in self._bot_cells():
            skip.update((c[0] + dx, c[1] + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1))

        # Recognised boxes go into shared beliefs, not the wall map: a box I
        # wrongly "see" can then be voted away by the others.
        boxes: list[tuple[str, Cell, float]] = []
        for det in frame.detections:
            if det.kind == "box":
                cell = measurement_to_cell(self.cell, self.heading, det.range_m, det.bearing_rad, self.cs)
                boxes.append((det.object_id, cell, det.range_m))
                # Depth hits right next to a recognised box are rays grazing its corner.
                skip.update((cell[0] + dx, cell[1] + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                            if (dx, dy) != (0, 0))

        self.map.set(self.cell, FREE)  # I'm standing on it
        seen_free = self.map.integrate_frame(self.cell, self.heading, frame.rays, skip)

        detected = set()
        for oid, cell, rng in boxes:
            detected.add(oid)
            self._own_report(oid, True, cell, rng)

        # Negative evidence: I looked right at where it's supposed to be and saw empty floor.
        for oid in self.kb.known_objects():
            if oid in detected:
                continue
            b = self.kb.belief(oid)
            if b.cell is not None and b.cell in seen_free:
                self._own_report(oid, False, b.cell)

    def _own_report(self, oid: str, present: bool, cell: Cell, range_m: float = 0.0) -> None:
        r = Report(oid, self.id, present, cell, self.tick)
        self.kb.add(r)
        last = self.announced.get(oid)
        force = self.job is not None and self.job.object_id == oid
        if force or last is None or last.present != present or (present and chebyshev(last.cell, cell) > self.tol):
            self._send(MsgType.OBSERVATION, {"object_id": oid, "present": present, "cell": cell,
                                             "tick": self.tick})
            self.announced[oid] = r
            if last is None or last.present != present or (present and chebyshev(last.cell, cell) > self.tol):
                if present:
                    self.log(f"I see {oid}: {range_m:.2f} m away -> cell {cell}")
                else:
                    self.log(f"I looked at {cell}: {oid} is NOT there")
        self._note_status(oid)

    # ---------------------------------------------------------------- decide
    def decide(self) -> Action:
        self._refresh_caches()
        self._manage_requests()
        action = self._decide()
        self.next_cell = step(self.cell, self.heading) if action == Action.FORWARD else None
        self._send(MsgType.POSE, {"cell": self.cell, "heading": self.heading, "next": self.next_cell})
        return action

    def _decide(self) -> Action:
        if self.job is not None:
            a = self._do_job()
            if a is not None:
                return a

        if self.mode == Mode.DONE:
            return Action.WAIT

        if self.goal_id is None:
            if self.bcfg.explore_when_idle:
                return self._explore()
            self.mode = Mode.IDLE
            return Action.WAIT

        b = self.kb.belief(self.goal_id)
        if b.status == Status.CONFIRMED:
            self.self_check.discard(self.goal_id)
            return self._go_to_object(b, tentative=False)

        if b.status in (Status.REPORTED, Status.DISPUTED):
            if self.goal_id in self.self_check:
                return self._go_to_object(b, tentative=True)
            if self.goal_id not in self.requests and not self._request_verify(b):
                self.self_check.add(self.goal_id)
                self.log(f"nobody else can confirm {self.goal_id} -> driving over to check myself")
                return self._go_to_object(b, tentative=True)
            self.mode = Mode.AWAIT_VERIFY
            if self.scan_turns_left > 0:
                self.scan_turns_left -= 1
                return Action.TURN_LEFT
            return Action.WAIT

        # UNKNOWN or REJECTED: look around, then explore.
        self.self_check.discard(self.goal_id)
        if self.scan_turns_left > 0:
            self.mode = Mode.SCAN
            self.scan_turns_left -= 1
            return Action.TURN_LEFT
        return self._explore()

    # ---- verification (asking side)
    def _request_verify(self, b: ObjectBelief) -> bool:
        oid = b.object_id
        exclude = set(b.sources) | self.tried[oid] | {self.id}
        if not (set(self.others) - exclude):
            return False
        self._req_counter += 1
        rid = f"{self.id}#{self._req_counter}"
        self.requests[oid] = VerifyRequest(rid, oid, b.cell, self.tick)
        self._send(MsgType.VERIFY_REQUEST, {"request_id": rid, "object_id": oid, "cell": b.cell,
                                            "exclude": sorted(exclude)})
        why = "only " + ",".join(b.supporters) + " has seen it" if b.status == Status.REPORTED else "reports disagree"
        self.log(f"asking for a second look at {oid} @{b.cell} ({why})")
        return True

    def _manage_requests(self) -> None:
        for oid, req in list(self.requests.items()):
            status = self.kb.belief(oid).status
            if status in (Status.CONFIRMED, Status.REJECTED):
                del self.requests[oid]
            elif req.assigned_to is None and self.tick - req.sent_tick >= self.bcfg.offer_window_ticks:
                if req.offers:
                    cost, who = min(req.offers)
                    req.assigned_to, req.assigned_tick = who, self.tick
                    self._send(MsgType.VERIFY_ASSIGN, {"request_id": req.request_id, "object_id": oid,
                                                       "cell": req.cell}, who)
                    self.log(f"{who} can look at {oid} ({cost} turns) -> asked {who} to confirm")
                else:
                    del self.requests[oid]
                    self.tried[oid].add("*nobody*")
                    self.self_check.add(oid)
                    self.log(f"no one can see {oid} @{req.cell} from where they are -> I'll check myself")
            elif req.assigned_to and self.tick - req.assigned_tick > self.bcfg.verify_timeout_ticks:
                del self.requests[oid]
                self.tried[oid].add(req.assigned_to)
                self.log(f"{req.assigned_to} never answered about {oid}")

    # ---- verification (helping side)
    def _do_job(self) -> Optional[Action]:
        job = self.job
        if self.tick - job.start_tick > self.bcfg.verify_timeout_ticks:
            result = None
        elif self.heading != job.target_heading:
            return turn_towards(self.heading, job.target_heading)
        else:
            # Perception for this tick already ran at the new heading.
            r = self.kb.latest(job.object_id, self.id)
            result = r.present if (r is not None and r.tick == self.tick) else None
        self._send(MsgType.VERIFY_DONE, {"request_id": job.request_id, "object_id": job.object_id,
                                         "result": result}, job.requester)
        self.job = None
        return None

    # ---- movement
    def _go_to_object(self, b: ObjectBelief, tentative: bool) -> Action:
        self.mode = Mode.CHECK_MYSELF if tentative else Mode.GO_TO_GOAL
        box = b.cell
        if manhattan(self.cell, box) == 1:
            h = heading_between(self.cell, box)
            if self.heading != h:
                return turn_towards(self.heading, h)
            if b.status == Status.CONFIRMED and self.id in b.supporters:
                self.mode = Mode.DONE
                self.done_tick = self.tick
                self.log(f"reached {b.object_id} at {box}")
            return Action.WAIT
        goals = {n for n in neighbors4(box) if not self._blocked(n)}
        return self._follow(goals)

    def _follow(self, goals: set[Cell]) -> Action:
        actions = plan(self.cell, self.heading, goals, self._blocked)
        if actions is None:
            # Maybe only other bots are in the way: wait for them instead of giving up.
            actions = plan(self.cell, self.heading, goals, self._blocked_static)
            if actions is None:
                return Action.WAIT
            if actions and actions[0] == Action.FORWARD and step(self.cell, self.heading) in self._bot_cells_cache:
                self._wait_count += 1
                return Action.WAIT
        self._wait_count = 0
        return actions[0] if actions else Action.WAIT

    def _explore(self) -> Action:
        self.mode = Mode.EXPLORE
        t = self._explore_target
        if t is None or self.map.get(t) != UNKNOWN or t in self._unreachable:
            t = nearest_matching(self.cell, self._blocked_static,
                                 lambda c: self.map.get(c) == UNKNOWN and c not in self._unreachable)
            self._explore_target = t
        if t is None:
            self.mode = Mode.IDLE
            return Action.WAIT
        if plan(self.cell, self.heading, {t}, self._blocked_static) is None:
            self._unreachable.add(t)
            self._explore_target = None
            return Action.WAIT
        return self._follow({t})

    # ---------------------------------------------------------- odometry
    def on_action_result(self, action: Action, ok: bool) -> None:
        if not ok:
            target = step(self.cell, self.heading)
            near_bot = any(chebyshev(o.cell, target) <= 2 for o in self._recent_others())
            self.log(f"bumped into something at {target}")
            if not near_bot:
                self.map.set(target, OCCUPIED)
            return
        if action == Action.FORWARD:
            self.cell = step(self.cell, self.heading)
        elif action in (Action.TURN_LEFT, Action.TURN_RIGHT):
            self.heading = apply_turn(self.heading, action)

    def describe(self) -> str:
        return f"{self.id} {self.cell} facing {HEADING_NAMES[self.heading]} [{self.display_mode}]"
