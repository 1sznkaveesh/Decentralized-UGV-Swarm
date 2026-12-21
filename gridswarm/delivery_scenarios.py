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
    world = GridWorld(w, h, cfg.cell_size_m, energy=cfg.energy)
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


def lost_box(cfg: Optional[SimConfig] = None) -> SwarmSim:
    """The bots are told R is at (7,5); it is really at (4,2), where nobody is looking.

    The bot that goes to push R sees nothing in front of it, tells everyone R is
    missing, and the idle bots turn around to look until one of them finds it.
    """
    return make_delivery(cfg or delivery_config(), [
        ("A", (7, 9), S),
        ("B", (7, 4), S),
        ("C", (3, 3), N),
    ], {
        "R": ((7, 5), (8, 7)),
        "G": ((5, 7), (8, 8)),
        "B": ((2, 2), (1, 2)),
    }, obstacles=[(5, 4)], actual_boxes={"R": (4, 2)})


def hidden_box(cfg: Optional[SimConfig] = None) -> SwarmSim:
    """The bots are told R is at (1,4); it is really at (4,8), right beside B.

    Only B's camera can see it there; A and C learn where R really is from B's radio message.
    """
    return make_delivery(cfg or delivery_config(), [
        ("A", (5, 2), S),
        ("B", (4, 9), W),
        ("C", (0, 8), W),
    ], {
        "R": ((1, 4), (8, 2)),
        "G": ((7, 6), (1, 2)),
        "B": ((2, 7), (8, 1)),
    }, actual_boxes={"R": (4, 8)})


def jammed_box(cfg: Optional[SimConfig] = None) -> SwarmSim:
    """G is really right behind R, so R's box hides it from A's camera and A's first push jams.

    A tells everyone something unseen blocks (3,4); later it finds G missing from
    where it was told and spots G at (3,4), which explains the jam.
    """
    return make_delivery(cfg or delivery_config(), [
        ("A", (1, 4), E),
        ("B", (9, 9), E),
        ("C", (9, 0), E),
    ], {
        "R": ((2, 4), (7, 4)),
        "G": ((5, 7), (6, 7)),
    }, actual_boxes={"G": (3, 4)})


BOT_IDS = "ABCDEFGH"


def random_layout(seed: int, n_bots: int = 3):
    """A random layout: boxes and goals inside the edge, sometimes one pillar, ``n_bots`` bots."""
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
    bots = [(bid, c, rng.randrange(4)) for bid, c in zip(BOT_IDS[:n_bots], rng.sample(free, n_bots))]
    return bots, boxes, obstacles


def misplace_boxes(seed: int, boxes, obstacles, bots, count: int) -> dict:
    """Really put ``count`` boxes somewhere other than where the bots are told (never on an edge)."""
    import random
    rng = random.Random(seed * 7919 + count)
    used = {c for cell, goal in boxes.values() for c in (cell, goal)} | set(obstacles) | {c for _, c, _ in bots}
    free = [(x, y) for x in range(1, 9) for y in range(1, 9) if (x, y) not in used]
    moved = rng.sample(sorted(boxes), min(count, len(boxes)))
    return dict(zip(moved, rng.sample(free, len(moved))))


def random_scenario(seed: int, cfg: Optional[SimConfig] = None, misplace: int = 0, n_bots: int = 3) -> SwarmSim:
    """A random layout; with ``misplace`` > 0 that many boxes are not where the bots were told."""
    bots, boxes, obstacles = random_layout(seed, n_bots)
    cfg = cfg or delivery_config()
    actual = misplace_boxes(seed, boxes, obstacles, bots, misplace) if misplace else None
    return make_delivery(cfg, bots, boxes, obstacles, actual_boxes=actual)


DELIVERY_SCENARIOS: dict[str, Callable[..., SwarmSim]] = {
    "relay": relay,
    "cluster": cluster,
    "spread": spread,
    "misplaced": misplaced,
    "lost_box": lost_box,
    "hidden_box": hidden_box,
    "jammed_box": jammed_box,
}
