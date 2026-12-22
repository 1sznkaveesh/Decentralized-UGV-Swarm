"""Broadcast radio shared by all bots (every bot can hear every other bot)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from .config import CommsConfig


class MsgType(Enum):
    POSE = "pose"                # every tick: where I am, what I'm doing, where I'm going
    CLAIMS = "claims"            # my jobs in order, and my whole picture of the arena
    BOX_MOVED = "box_moved"      # news about a box
    ROUTE = "route"              # a new push route for a box


@dataclass
class Message:
    type: MsgType
    sender: str
    tick: int
    payload: dict[str, Any] = field(default_factory=dict)


class MessageBus:
    def __init__(self, cfg: CommsConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        self.members: list[str] = []
        self._pending: list[Message] = []
        self._inboxes: dict[str, list[Message]] = defaultdict(list)
        self.log: list[Message] = []        # every message sent (for the viewer)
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
            for t in (m for m in self.members if m != msg.sender):
                if self.cfg.drop_prob and self.rng.random() < self.cfg.drop_prob:
                    self.dropped_count += 1
                    continue
                self._inboxes[t].append(msg)
        self._pending = still

    def inbox(self, bot_id: str) -> list[Message]:
        msgs = self._inboxes[bot_id]
        self._inboxes[bot_id] = []
        return msgs
