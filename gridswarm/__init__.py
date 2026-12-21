"""Decentralized grid swarm: shared perception and collective box delivery.

Bots line-follow on a grid, see with depth cameras, and talk over a shared radio.
There is no central planner.

* Exploration (``Bot``): bots share what they see so that a bot can reach a goal it
  cannot see itself; conflicting reports trigger extra looks before anyone acts.
* Box delivery (``DeliveryBot``): bots push coloured boxes onto the goals of the
  same colour, trading the pushing jobs among themselves to use the least total
  energy (handovers and one bot doing several boxes included).
"""

from .allocation import Allocator
from .bot import Bot, Mode
from .camera import DepthCamera, Phantom
from .config import BotConfig, CameraConfig, CommsConfig, DeliveryConfig, SimConfig
from .delivery_bot import DeliveryBot
from .delivery_scenarios import DELIVERY_SCENARIOS, delivery_config, make_delivery, random_scenario
from .energy import EnergyModel
from .knowledge import KnowledgeBase, Report, Status
from .pushing import ArenaRules, Segment, job_precedence, plan_all_routes
from .scenarios import SCENARIOS
from .sim import SwarmSim
from .world import GridWorld

__all__ = ["Allocator", "ArenaRules", "Bot", "BotConfig", "CameraConfig", "CommsConfig", "DELIVERY_SCENARIOS",
           "DeliveryBot", "DeliveryConfig", "DepthCamera", "EnergyModel", "GridWorld", "KnowledgeBase", "Mode",
           "Phantom", "Report", "SCENARIOS", "Segment", "SimConfig", "Status", "SwarmSim", "delivery_config",
           "job_precedence", "make_delivery", "plan_all_routes", "random_scenario"]
