"""
Controller factory for creating and managing robot controllers.
"""

from typing import Dict, Any, Optional, List, Tuple
import numpy as np
from numpy.typing import NDArray

from .base import RobotController, ControllerState, create_controller
from .goal_directed import GoalDirectedController, PurePursuitController
from .obstacle_avoidance import ReactiveObstacleAvoidance, VectorFieldHistogramController
from .combined import NavigationWithAvoidance, AdaptiveNavigationController


# Registry of available controller types
CONTROLLER_REGISTRY = {
    'goal_directed': GoalDirectedController,
    'pure_pursuit': PurePursuitController,
    'obstacle_avoidance': ReactiveObstacleAvoidance,
    'vector_field_histogram': VectorFieldHistogramController,
    'navigation_avoidance': NavigationWithAvoidance,
    'adaptive': AdaptiveNavigationController,
}


def create_controller(controller_type: str, robot_id: int, 
                      config: Optional[Dict[str, Any]] = None) -> RobotController:
    """Create a controller instance by type."""
    if controller_type not in CONTROLLER_REGISTRY:
        available = list(CONTROLLER_REGISTRY.keys())
        raise ValueError(f"Unknown controller type: {controller_type}. Available: {available}")
    return CONTROLLER_REGISTRY[controller_type](robot_id, config)


def create_controller_suite(controller_types: List[str], num_robots: int,
                            base_config: Optional[Dict[str, Any]] = None,
                            per_robot_configs: Optional[List[Dict[str, Any]]] = None
                            ) -> List[RobotController]:
    """
    Create a suite of controllers for multiple robots.
    
    Args:
        controller_types: List of controller type strings (one per robot or single for all)
        num_robots: Number of robots
        base_config: Base configuration shared by all controllers
        per_robot_configs: Optional list of per-robot config overrides
        
    Returns:
        List of controller instances (length = num_robots)
    """
    base_config = base_config or {}
    per_robot_configs = per_robot_configs or [{} for _ in range(num_robots)]
    
    # Expand controller types to match num_robots
    if len(controller_types) == 1:
        controller_types = controller_types * num_robots
    elif len(controller_types) != num_robots:
        raise ValueError(f"controller_types length ({len(controller_types)}) "
                        f"must be 1 or num_robots ({num_robots})")
    
    controllers = []
    for i in range(num_robots):
        # Merge configs
        merged_config = {**base_config, **per_robot_configs[i]}
        ctrl = create_controller(controller_types[i], i, merged_config)
        controllers.append(ctrl)
        
    return controllers


class ControllerManager:
    """
    Manages a collection of controllers for multi-robot simulation.
    
    Handles:
    - Controller creation and configuration
    - Goal assignment
    - Action computation for all robots
    - State aggregation for logging
    """
    
    def __init__(self, num_robots: int, controller_types: List[str],
                 base_config: Optional[Dict[str, Any]] = None,
                 per_robot_configs: Optional[List[Dict[str, Any]]] = None):
        self.controllers = create_controller_suite(
            controller_types, num_robots, base_config, per_robot_configs)
        self.num_robots = num_robots
        
    def set_goals(self, goals: List[NDArray], radius: float = 0.2):
        """Set goals for all robots."""
        for i, ctrl in enumerate(self.controllers):
            if i < len(goals):
                ctrl.set_goal(goals[i], radius)
                
    def compute_actions(self, observations: List[Dict[str, Any]]) -> List[Tuple[float, float]]:
        """Compute actions for all robots from their observations."""
        actions = []
        for i, ctrl in enumerate(self.controllers):
            if i < len(observations):
                action = ctrl.compute_action(observations[i])
                actions.append(action)
            else:
                actions.append((0.0, 0.0))
        return actions
    
    def get_states(self) -> List[ControllerState]:
        """Get states of all controllers."""
        return [ctrl.get_state() for ctrl in self.controllers]
    
    def reset(self):
        """Reset all controllers."""
        for ctrl in self.controllers:
            ctrl.reset()
            
    def get_mode_distribution(self) -> Dict[str, int]:
        """Get distribution of controller modes (for adaptive controllers)."""
        modes = {}
        for ctrl in self.controllers:
            if hasattr(ctrl, 'mode'):
                mode = ctrl.mode
                modes[mode] = modes.get(mode, 0) + 1
        return modes