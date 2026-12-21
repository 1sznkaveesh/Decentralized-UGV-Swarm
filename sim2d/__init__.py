"""
sim2d: 2D Decentralized UGV Swarm Simulation Engine

A lightweight, continuous 2D simulation platform for multi-robot research
with differential-drive kinematics, ray-casting sensors, local occupancy mapping,
and Gymnasium/PettingZoo compatible environments for MARL.
"""

__version__ = "0.1.0"
__author__ = "Swarm System Team"

# Import main components for easy access
from .config import get_config2d, ConfigLoader2D
from .arena import Arena2D, Obstacle2D, Wall2D
from .robot import Robot2D, RobotState2D
from .physics import PhysicsEngine2D, CollisionResult
from .sensors import Sensor2D, SensorReading
from .occupancy import LocalOccupancyGrid2D
from .multi_robot import MultiRobotSim2D
from .viewer import Viewer2D

__all__ = [
    "get_config2d",
    "ConfigLoader2D",
    "Arena2D",
    "Obstacle2D", 
    "Wall2D",
    "Robot2D",
    "RobotState2D",
    "PhysicsEngine2D",
    "CollisionResult",
    "Sensor2D",
    "SensorReading",
    "LocalOccupancyGrid2D",
    "MultiRobotSim2D",
    "Viewer2D",
]