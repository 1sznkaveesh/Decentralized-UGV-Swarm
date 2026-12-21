"""Simulation loop: ground-truth world, cameras, radio and bots."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .bot import Bot, Mode
from .camera import DepthCamera, DepthFrame, Phantom
from .comms import MessageBus
from .config import SimConfig
from .geometry import Action
from .world import GridWorld


class SwarmSim:
    def __init__(self, world: GridWorld, bots: list[Bot], cfg: SimConfig,
                 phantoms: Optional[dict[str, list[Phantom]]] = None):
        self.world = world
        self.bots = bots
        self.cfg = cfg
        phantoms = phantoms or {}
        self.bus = MessageBus(cfg.comms, np.random.default_rng(cfg.seed + 10_000))
        self.cameras = {b.id: DepthCamera(cfg.camera, np.random.default_rng(cfg.seed + i + 1), phantoms.get(b.id))
                        for i, b in enumerate(bots)}
        self.frames: dict[str, DepthFrame] = {}
        self.actions: dict[str, Action] = {}
        self.tick = 0
        for b in bots:
            self.bus.register(b.id)
        for b in bots:
            for m in b.drain_outbox():
                self.bus.send(m)

    def bot(self, bot_id: str) -> Bot:
        return next(b for b in self.bots if b.id == bot_id)

    def step(self) -> None:
        self.tick += 1
        self.bus.deliver(self.tick)
        for b in self.bots:
            b.receive(self.bus.inbox(b.id), self.tick)
            frame = self.cameras[b.id].capture(self.world, b.id)
            self.frames[b.id] = frame
            b.perceive(frame)
            self.actions[b.id] = b.decide()
        # Everyone decided at the same time; now the world executes the moves.
        for b in self.bots:
            ok = self.world.apply(b.id, self.actions[b.id])
            b.on_action_result(self.actions[b.id], ok)
        for b in self.bots:
            for m in b.drain_outbox():
                self.bus.send(m)

    def goals_reached(self) -> bool:
        if self.world.allow_push:
            return all(box.delivered for box in self.world.boxes.values() if box.goal is not None)
        return all(b.goal_id is None or b.mode == Mode.DONE for b in self.bots)

    @property
    def total_energy(self) -> float:
        return sum(self.world.energy.values())

    def run(self, max_ticks: int = 500, stop_when_done: bool = True) -> int:
        while self.tick < max_ticks:
            self.step()
            if stop_when_done and self.goals_reached():
                break
        return self.tick

    @property
    def events(self) -> list[tuple[int, str, str]]:
        return sorted((e for b in self.bots for e in b.events), key=lambda e: e[0])

    def odometry_ok(self) -> bool:
        """Line-following odometry should match the true pose exactly."""
        return all(self.world.bodies[b.id].cell == b.cell and self.world.bodies[b.id].heading == b.heading
                   for b in self.bots)
