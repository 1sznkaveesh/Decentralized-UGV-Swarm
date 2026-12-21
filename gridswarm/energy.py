"""Energy cost of each action."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EnergyModel:
    drive: float = 1.0   # move one cell without a box
    push: float = 1.5    # move one cell while pushing a box
    turn: float = 0.5    # 90 degree turn in place
    wait: float = 0.0
