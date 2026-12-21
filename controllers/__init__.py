"""
Decentralized robot controllers for multi-robot coordination.

Provides:
- Base controller interface
- Goal-directed navigation controller
- Reactive obstacle avoidance
- Combined navigation + avoidance
- Controller state management
"""

from .base import RobotController, ControllerState
from .goal_directed import GoalDirectedController
from .obstacle_avoidance import ReactiveObstacleAvoidance
from .combined import NavigationWithAvoidance
from .factory import create_controller

__all__ = [
    "RobotController",
    "ControllerState",
    "GoalDirectedController",
    "ReactiveObstacleAvoidance",
    "NavigationWithAvoidance",
    "create_controller",
]