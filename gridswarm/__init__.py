"""Decentralized grid swarm: collective box delivery.

Bots line-follow on a grid, see with depth cameras, and talk over a shared radio.
There is no central planner. They push coloured boxes onto the goals of the same
colour, trading the pushing jobs among themselves to use the least total energy
(handovers and one bot doing several boxes included).
"""

from .config import CameraConfig, CommsConfig, DeliveryConfig, SimConfig
from .delivery_bot import DeliveryBot
from .delivery_scenarios import DELIVERY_SCENARIOS, delivery_config, make_delivery, random_scenario
from .energy import EnergyModel
from .geometry import Action
from .sim import SwarmSim
from .world import GridWorld

__all__ = ["Action", "CameraConfig", "CommsConfig", "DELIVERY_SCENARIOS", "DeliveryBot", "DeliveryConfig",
           "EnergyModel", "GridWorld", "SimConfig", "SwarmSim", "delivery_config", "make_delivery",
           "random_scenario"]
