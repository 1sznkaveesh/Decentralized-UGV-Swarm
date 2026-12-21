"""Decentralized grid swarm with shared perception.

Bots line-follow on a grid, see with depth cameras, and share what they see so
that a bot can reach a goal it cannot see itself. Conflicting reports trigger
extra looks before anyone acts on them.
"""

from .bot import Bot, Mode
from .camera import DepthCamera, Phantom
from .config import BotConfig, CameraConfig, CommsConfig, SimConfig
from .knowledge import KnowledgeBase, Report, Status
from .scenarios import SCENARIOS
from .sim import SwarmSim
from .world import GridWorld

__all__ = ["Bot", "Mode", "DepthCamera", "Phantom", "BotConfig", "CameraConfig", "CommsConfig", "SimConfig",
           "KnowledgeBase", "Report", "Status", "SCENARIOS", "SwarmSim", "GridWorld"]
