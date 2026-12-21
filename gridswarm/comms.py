"""Broadcast radio shared by all bots (every bot can hear every other bot)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import numpy as np

from .config import CommsConfig


class MsgType(Enum):
    POSE = "pose"                        # where I am, where I'm moving next, which way I face (delivery: job, phase, push line)
    OBSERVATION = "observation"          # I saw object X at cell C / I looked at C and X isn't there
    VERIFY_REQUEST = "verify_request"    # can someone look at cell C and check X?
    VERIFY_OFFER = "verify_offer"        # I can, it costs me N turns
    VERIFY_ASSIGN = "verify_assign"      # you do it
    VERIFY_DONE = "verify_done"          # I looked; result is in my OBSERVATION
    CLAIMS = "claims"                    # jobs I hold (bid, since), my order, done jobs, boxes and routes
    BOX_MOVED = "box_moved"              # box is now at cell (versioned)
    ROUTE = "route"                      # new push route for a box (versioned)


@dataclass
class Message:
    type: MsgType
    sender: str
    tick: int
    payload: dict[str, Any] = field(default_factory=dict)
    recipient: Optional[str] = None      # None = everyone


class MessageBus:
    def __init__(self, cfg: CommsConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        self.members: list[str] = []
        self._pending: list[Message] = []
        self._inboxes: dict[str, list[Message]] = defaultdict(list)
        self.log: list[Message] = []        # every message sent (for the viewer)
        self.delivered_count = 0
        self.dropped_count = 0

    def register(self, bot_id: str) -> None:
        self.members.append(bot_id)

    def send(self, msg: Message) -> None:
        self._pending.append(msg)
        self.log.append(msg)

    def deliver(self, tick: int) -> None:
        still = []
        for msg in self._pending:
            if tick < msg.tick + self.cfg.latency_ticks:
                still.append(msg)
                continue
            targets = [msg.recipient] if msg.recipient else [m for m in self.members if m != msg.sender]
            for t in targets:
                if self.cfg.drop_prob and self.rng.random() < self.cfg.drop_prob:
                    self.dropped_count += 1
                    continue
                self._inboxes[t].append(msg)
                self.delivered_count += 1
        self._pending = still

    def inbox(self, bot_id: str) -> list[Message]:
        msgs = self._inboxes[bot_id]
        self._inboxes[bot_id] = []
        return msgs
