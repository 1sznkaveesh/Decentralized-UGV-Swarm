"""Box-delivery scenarios on a 10 x 10 grid of 20 cm cells.

Coordinates are (x, y), x to the east, y to the north, both 0..9.
Boxes and goals are never on the edge (x or y equal to 0 or 9).
"""

from __future__ import annotations

from typing import Callable, Optional

from .config import SimConfig
from .delivery_bot import DeliveryBot
from .pushing import ArenaRules
from .sim import SwarmSim
from .world import GridWorld

E, N, W, S = 0, 1, 2, 3

COLORS = {"R": (215, 60, 60), "G": (60, 170, 80), "B": (60, 110, 220)}


def delivery_config(**overrides) -> SimConfig:
    cfg = SimConfig(cell_size_m=0.2)
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def make_delivery(cfg: SimConfig, bots: list[tuple[str, tuple[int, int], int]],
                  boxes: dict[str, tuple[tuple[int, int], tuple[int, int]]],
                  obstacles=(), size=(10, 10), actual_boxes: Optional[dict] = None) -> SwarmSim:
    """Build a delivery sim.

    ``boxes`` is what the bots are told: {box: (box_cell, goal_cell)}.
    ``actual_boxes`` lets the real position differ from what they were told,
    so the cameras have something to catch.
    """
    w, h = size
    world = GridWorld(w, h, cfg.cell_size_m, allow_push=True, energy=cfg.energy)
    for c in obstacles:
        world.obstacles.add(c)
    rules = ArenaRules(w, h, obstacles)
    for b, (cell, goal) in boxes.items():
        for what, c in (("box", cell), ("goal", goal)):
            if rules.is_edge(c):
                raise ValueError(f"{b} {what} at {c} is on the arena edge; boxes may never be on an edge")
        real = (actual_boxes or {}).get(b, cell)
        world.add_box(b, real, COLORS.get(b, (150, 150, 150)), goal)
    known = {b: cell for b, (cell, _) in boxes.items()}
    goals = {b: goal for b, (_, goal) in boxes.items()}
    agents = []
    for bot_id, cell, heading in bots:
        world.add_bot(bot_id, cell, heading)
        agents.append(DeliveryBot(bot_id, cell, heading, rules, cfg, known, goals))
    return SwarmSim(world, agents, cfg)


def relay(cfg: Optional[SimConfig] = None) -> SwarmSim:
    """Each box has to turn a corner. Bots waiting near the corners can take over."""
    return make_delivery(cfg or delivery_config(), [
        ("A", (1, 2), E),
        ("B", (8, 0), N),
        ("C", (0, 7), E),
    ], {
        "R": ((3, 2), (7, 6)),
        "G": ((2, 5), (5, 8)),
        "B": ((5, 4), (2, 1)),
    })


def cluster(cfg: Optional[SimConfig] = None) -> SwarmSim:
    """All boxes start near A; all goals are near C."""
    return make_delivery(cfg or delivery_config(), [
        ("A", (0, 4), E),
        ("B", (5, 0), N),
        ("C", (9, 5), W),
    ], {
        "R": ((2, 2), (6, 6)),
        "G": ((2, 4), (7, 4)),
        "B": ((2, 6), (6, 2)),
    })


def spread(cfg: Optional[SimConfig] = None) -> SwarmSim:
    """Boxes and goals scattered; a pillar in the middle."""
    return make_delivery(cfg or delivery_config(), [
        ("A", (0, 0), N),
        ("B", (9, 9), S),
        ("C", (0, 9), E),
    ], {
        "R": ((2, 3), (7, 7)),
        "G": ((7, 2), (2, 7)),
        "B": ((4, 7), (7, 4)),
    }, obstacles=[(4, 4), (5, 4), (4, 5), (5, 5)])


def misplaced(cfg: Optional[SimConfig] = None) -> SwarmSim:
    """The bots are told G is at (4,4), but it is really at (5,6). Cameras catch it."""
    return make_delivery(cfg or delivery_config(), [
        ("A", (1, 2), E),
        ("B", (8, 0), N),
        ("C", (0, 7), E),
    ], {
        "R": ((3, 2), (7, 6)),
        "G": ((4, 4), (2, 7)),
        "B": ((6, 3), (2, 2)),
    }, actual_boxes={"G": (5, 6)})


def random_layout(seed: int):
    """A random 3-bot layout: boxes and goals inside the edge, sometimes one pillar."""
    import random
    rng = random.Random(seed)
    interior = [(x, y) for x in range(1, 9) for y in range(1, 9)]
    obstacles = []
    if rng.random() < 0.4:
        obstacles = [rng.choice([(x, y) for x in range(3, 6) for y in range(3, 6)])]
    cells = rng.sample([c for c in interior if c not in obstacles], 6)
    boxes = {b: (cells[i], cells[i + 3]) for i, b in enumerate("RGB")}
    used = set(cells) | set(obstacles)
    free = [(x, y) for x in range(10) for y in range(10) if (x, y) not in used]
    bots = [(bid, c, rng.randrange(4)) for bid, c in zip("ABC", rng.sample(free, 3))]
    return bots, boxes, obstacles


def random_scenario(seed: int, cfg: Optional[SimConfig] = None) -> SwarmSim:
    bots, boxes, obstacles = random_layout(seed)
    cfg = cfg or delivery_config()
    return make_delivery(cfg, bots, boxes, obstacles)


DELIVERY_SCENARIOS: dict[str, Callable[..., SwarmSim]] = {
    "relay": relay,
    "cluster": cluster,
    "spread": spread,
    "misplaced": misplaced,
}
