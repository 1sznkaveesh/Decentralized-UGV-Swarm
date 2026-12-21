"""
Base controller interface for decentralized robot control.

Each robot has its own controller instance that receives local observations
and produces actions without accessing global state.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Tuple, List
import numpy as np
from numpy.typing import NDArray


@dataclass
class ControllerState:
    """Internal state of a controller."""
    # Robot ID this controller manages
    robot_id: int
    
    # Current goal (in world frame)
    goal_position: Optional[NDArray] = None
    goal_radius: float = 0.2
    
    # Controller-specific state
    internal_state: Dict[str, Any] = field(default_factory=dict)
    
    # Statistics
    steps_since_start: int = 0
    collisions: int = 0
    distance_traveled: float = 0.0
    last_position: Optional[NDArray] = None
    
    def reset(self):
        """Reset controller state."""
        self.internal_state.clear()
        self.steps_since_start = 0
        self.collisions = 0
        self.distance_traveled = 0.0
        self.last_position = None
        self.goal_position = None
        self.goal_radius = 0.2


class RobotController:
    """
    Base class for decentralized robot controllers.
    
    Each controller receives only local observations and produces actions
    for its assigned robot. No access to global state or other robots' data.
    
    Interface:
    - set_goal(goal_position): Set target goal in world frame
    - compute_action(observation): Compute action from local observation
    - get_state(): Get controller state for logging
    - reset(): Reset internal state
    """
    
    def __init__(self, robot_id: int, config: Optional[Dict[str, Any]] = None):
        self.robot_id = robot_id
        self.config = config or {}
        self.state = ControllerState(robot_id=robot_id)
        
        # Default parameters
        self.max_linear_vel = self.config.get('max_linear_vel', 0.5)
        self.max_angular_vel = self.config.get('max_angular_vel', 2.0)
        self.control_timestep = self.config.get('control_timestep', 0.05)
        
    def set_goal(self, goal_position: NDArray, goal_radius: float = 0.2):
        """Set target goal position in world frame."""
        self.state.goal_position = np.array(goal_position, dtype=np.float32)
        self.state.goal_radius = goal_radius
        
    def compute_action(self, observation: Dict[str, Any]) -> Tuple[float, float]:
        """
        Compute action from local observation.
        
        Args:
            observation: Dict with keys:
                - 'ranges': ray distances [num_rays]
                - 'angles': ray angles in robot frame [num_rays]
                - 'hit_types': list of 'wall', 'obstacle', 'robot', 'none'
                - 'occupancy': local occupancy grid [H, W]
                - 'pose': (x, y, theta) in world frame
                - 'velocity': (v, omega) in robot frame
                - 'wheel_velocities': (left, right) rad/s
                - 'wheel_positions': (left, right) rad
                - 'collision_count': int
        
        Returns:
            (linear_vel, angular_vel) normalized to [-1, 1]
        """
        raise NotImplementedError("Subclasses must implement compute_action")
    
    def get_state(self) -> ControllerState:
        """Get controller state for logging."""
        return self.state
    
    def reset(self):
        """Reset controller internal state."""
        self.state.reset()
        
    def update_stats(self, observation: Dict[str, Any]):
        """Update statistics from observation."""
        pose = observation.get('pose')
        if pose is not None:
            pos = np.array(pose[:2])
            if self.state.last_position is not None:
                dist = np.linalg.norm(pos - self.state.last_position)
                self.state.distance_traveled += dist
            self.state.last_position = pos
        
        collision_count = observation.get('collision_count', 0)
        if collision_count > self.state.collisions:
            self.state.collisions = collision_count
            
        self.state.steps_since_start += 1
    
    def is_at_goal(self, observation: Dict[str, Any]) -> bool:
        """Check if robot has reached its goal."""
        if self.state.goal_position is None:
            return False
        
        pose = observation.get('pose')
        if pose is None:
            return False
            
        pos = np.array(pose[:2])
        dist = np.linalg.norm(pos - self.state.goal_position)
        return dist <= self.state.goal_radius


def create_controller(controller_type: str, robot_id: int, 
                      config: Optional[Dict[str, Any]] = None) -> 'RobotController':
    """Factory function to create controllers by type."""
    from .goal_directed import GoalDirectedController
    from .obstacle_avoidance import ReactiveObstacleAvoidance
    from .combined import NavigationWithAvoidance
    
    controllers = {
        'goal_directed': GoalDirectedController,
        'obstacle_avoidance': ReactiveObstacleAvoidance,
        'navigation_avoidance': NavigationWithAvoidance,
    }
    
    if controller_type not in controllers:
        raise ValueError(f"Unknown controller type: {controller_type}. "
                        f"Available: {list(controllers.keys())}")
    
    return controllers[controller_type](robot_id, config)