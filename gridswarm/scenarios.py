"""Ready-made scenarios.

Arena: 30 x 20 cells (3 m x 2 m at 10 cm per cell). A wall at x=15 runs from
the floor up to y=13, leaving a gap at the top (y=14..19).

    y=19 +------------------------------+
         |   blue             gap       |
    y=14 |  .              |   A(S)     |
         |                 |        B(N)|
         |                 |            |
         |                 |     red    |
    y=0  | C(E)            |            |
         +------------------------------+
        x=0             x=15          x=29
"""

from __future__ import annotations

from typing import Callable, Optional

from .bot import Bot
from .camera import Phantom
from .config import SimConfig
from .sim import SwarmSim
from .world import GridWorld

E, N, W, S = 0, 1, 2, 3

RED = (210, 60, 60)
BLUE = (60, 110, 220)
GREEN = (60, 170, 80)


def _base_world(cfg: SimConfig) -> GridWorld:
    world = GridWorld(30, 20, cfg.cell_size_m)
    world.add_wall((15, 0), (15, 13))
    world.add_box("blue", (6, 15), BLUE)
    return world


def _make(world: GridWorld, cfg: SimConfig, specs, phantoms=None) -> SwarmSim:
    bots = []
    for bot_id, cell, heading, goal in specs:
        world.add_bot(bot_id, cell, heading)
        bots.append(Bot(bot_id, cell, heading, (world.width, world.height), cfg, goal))
    return SwarmSim(world, bots, cfg, phantoms)


def hidden_goal(cfg: Optional[SimConfig] = None) -> SwarmSim:
    """C wants the red box but the wall hides it from C.

    A sees red straight away and tells everyone. C only has A's word, so it
    asks for a second opinion. B (facing away) offers, rotates, confirms. C now
    has two agreeing reports and drives around the wall to it.
    """
    cfg = cfg or SimConfig()
    world = _base_world(cfg)
    world.add_box("red", (22, 4), RED)
    return _make(world, cfg, [
        ("A", (20, 14), S, "blue"),
        ("B", (26, 12), N, None),
        ("C", (5, 3), E, "red"),
    ])


def phantom(cfg: Optional[SimConfig] = None) -> SwarmSim:
    """A's camera wrongly 'sees' a green box that does not exist.

    C wants green. B is asked to confirm and says it's not there (1 vs 1:
    disputed). Nobody else is left to ask, so C drives over and looks itself.
    Now 2 vs 1 says no: everyone (A included) rejects the phantom.
    """
    cfg = cfg or SimConfig()
    world = _base_world(cfg)
    world.add_box("red", (22, 4), RED)
    return _make(world, cfg, [
        ("A", (20, 14), S, "blue"),
        ("B", (26, 12), N, None),
        ("C", (5, 3), E, "green"),
    ], phantoms={"A": [Phantom("green", (24, 8))]})


SCENARIOS: dict[str, Callable[..., SwarmSim]] = {
    "hidden_goal": hidden_goal,
    "phantom": phantom,
}
