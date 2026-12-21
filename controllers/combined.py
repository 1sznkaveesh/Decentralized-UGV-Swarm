"""
Combined navigation and obstacle avoidance controller.

Combines goal-directed navigation with reactive obstacle avoidance
for complete autonomous navigation in cluttered environments.
"""

from typing import Dict, Any, Optional, Tuple
import numpy as np
from numpy.typing import NDArray

from .base import RobotController
from .goal_directed import GoalDirectedController
from .obstacle_avoidance import ReactiveObstacleAvoidance


class NavigationWithAvoidance(RobotController):
    """
    Combined navigation and obstacle avoidance controller.
    
    Architecture:
    - GoalDirectedController provides base navigation toward goal
    - ReactiveObstacleAvoidance modifies trajectory to avoid obstacles
    - Blending weights adapt based on obstacle proximity
    """
    
    def __init__(self, robot_id: int, config: Optional[Dict[str, Any]] = None):
        super().__init__(robot_id, config)
        
        # Sub-controllers
        self.nav_controller = GoalDirectedController(robot_id, config)
        self.avoid_controller = ReactiveObstacleAvoidance(robot_id, config)
        
        # Blending parameters
        self.obstacle_threshold = self.config.get('obstacle_threshold', 1.0)
        self.avoidance_weight_max = self.config.get('avoidance_weight_max', 1.0)
        self.avoidance_weight_min = self.config.get('avoidance_weight_min', 0.0)
        
        # Emergency stop distance
        self.emergency_distance = self.config.get('emergency_distance', 0.25)
        
        # State
        self.last_avoidance_weight = 0.0
        
    def set_goal(self, goal_position: NDArray, goal_radius: float = 0.2):
        """Set goal for both sub-controllers."""
        super().set_goal(goal_position, goal_radius)
        self.nav_controller.set_goal(goal_position, goal_radius)
        self.avoid_controller.set_goal(goal_position, goal_radius)
        
    def compute_action(self, observation: Dict[str, Any]) -> Tuple[float, float]:
        """Compute blended navigation + avoidance action."""
        self.update_stats(observation)
        
        # Get base navigation action
        nav_linear, nav_angular = self.nav_controller.compute_action(observation)
        
        # Get avoidance action
        avoid_linear, avoid_angular = self.avoid_controller.compute_action(observation)
        
        # Compute avoidance weight based on nearest obstacle
        ranges = observation.get('ranges')
        if ranges is not None:
            min_range = np.min(ranges)
            # Weight increases as obstacle gets closer
            if min_range < self.obstacle_threshold:
                weight = self.avoidance_weight_max * (1.0 - min_range / self.obstacle_threshold)
                weight = np.clip(weight, self.avoidance_weight_min, self.avoidance_weight_max)
            else:
                weight = self.avoidance_weight_min
        else:
            weight = self.avoidance_weight_min
            
        self.last_avoidance_weight = weight
        
        # Emergency stop if too close
        if ranges is not None and np.min(ranges) < self.emergency_distance:
            return 0.0, 0.0
        
        # If no goal, don't move (don't wander or avoid obstacles unless emergency)
        has_goal = self.nav_controller.state.goal_position is not None
        if self.nav_controller.state.goal_position is None:
            # No goal - only emergency stop
            if ranges is not None and np.min(ranges) < self.emergency_distance:
                return 0.0, 0.0
            return 0.0, 0.0
        
        # Blend commands
        # For linear: use nav if clear, avoid if obstacles
        # For angular: blend based on weight
        linear_vel = (1 - weight) * nav_linear + weight * avoid_linear
        angular_vel = (1 - weight) * nav_angular + weight * avoid_angular
        
        return float(linear_vel), float(angular_vel)
    
    def set_goal(self, goal_position: NDArray, goal_radius: float = 0.2):
        super().set_goal(goal_position, goal_radius)
        self.nav_controller.set_goal(goal_position, goal_radius)
        self.avoid_controller.set_goal(goal_position, goal_radius)
        
    def reset(self):
        super().reset()
        self.nav_controller.reset()
        self.avoid_controller.reset()
        self.last_avoidance_weight = 0.0
        
    def get_avoidance_weight(self) -> float:
        """Get current avoidance blending weight."""
        return self.last_avoidance_weight


class AdaptiveNavigationController(RobotController):
    """
    Adaptive navigation that switches between modes based on environment.
    
    Modes:
    - EXPLORE: Move toward frontier/unexplored areas
    - NAVIGATE: Move toward specific goal
    - AVOID: Pure obstacle avoidance
    - WAIT: Stop and wait
    """
    
    MODE_EXPLORE = 'explore'
    MODE_NAVIGATE = 'navigate'
    MODE_AVOID = 'avoid'
    MODE_WAIT = 'wait'
    
    def __init__(self, robot_id: int, config: Optional[Dict[str, Any]] = None):
        super().__init__(robot_id, config)
        
        self.mode = self.MODE_NAVIGATE
        
        # Sub-controllers for each mode
        self.nav_controller = GoalDirectedController(robot_id, config)
        self.avoid_controller = ReactiveObstacleAvoidance(robot_id, config)
        
        # Mode switching thresholds
        self.obstacle_close_threshold = self.config.get('obstacle_close_threshold', 0.5)
        self.obstacle_clear_threshold = self.config.get('obstacle_clear_threshold', 1.5)
        self.goal_reached_threshold = self.config.get('goal_reached_threshold', 0.2)
        
        # Exploration parameters
        self.exploration_gain = self.config.get('exploration_gain', 1.0)
        self.frontier_detection_range = self.config.get('frontier_detection_range', 3.0)
        
    def compute_action(self, observation: Dict[str, Any]) -> Tuple[float, float]:
        self.update_stats(observation)
        
        # Update mode based on situation
        self._update_mode(observation)
        
        if self.mode == self.MODE_WAIT:
            return 0.0, 0.0
        elif self.mode == self.MODE_AVOID:
            return self.avoid_controller.compute_action(observation)
        elif self.mode == self.MODE_EXPLORE:
            return self._compute_explore_action(observation)
        else:  # NAVIGATE
            # Blend navigation with avoidance
            nav_linear, nav_angular = self.nav_controller.compute_action(observation)
            avoid_linear, avoid_angular = self.avoid_controller.compute_action(observation)
            
            ranges = observation.get('ranges')
            if ranges is not None:
                min_range = np.min(ranges)
                if min_range < self.obstacle_close_threshold:
                    weight = 1.0 - min_range / self.obstacle_close_threshold
                    weight = np.clip(weight, 0.0, 1.0)
                    linear = (1 - weight) * nav_linear + weight * avoid_linear
                    angular = (1 - weight) * nav_angular + weight * avoid_angular
                    return float(linear), float(angular)
            
            return nav_linear, nav_angular
    
    def _update_mode(self, observation: Dict[str, Any]):
        """Update controller mode based on sensor data."""
        ranges = observation.get('ranges')
        if ranges is None:
            return
            
        min_range = np.min(ranges)
        
        # Check if at goal
        if self.is_at_goal(observation):
            self.mode = self.MODE_WAIT
            return
            
        # Check for obstacles
        if min_range < self.obstacle_close_threshold:
            self.mode = self.MODE_AVOID
        elif min_range > self.obstacle_clear_threshold:
            if self.state.goal_position is not None:
                self.mode = self.MODE_NAVIGATE
            else:
                self.mode = self.MODE_EXPLORE
    
    def _compute_explore_action(self, observation: Dict[str, Any]) -> Tuple[float, float]:
        """Move toward frontier (boundary between known free and unknown)."""
        # Simplified: move in current direction with slight random perturbation
        # Real implementation would use occupancy grid to find frontiers
        ranges = observation.get('ranges')
        if ranges is None:
            return 0.0, 0.0
            
        # Find direction with most free space
        angles = observation.get('angles')
        best_idx = np.argmax(ranges)
        best_angle = angles[best_idx]
        
        pose = observation.get('pose')
        if pose is None:
            return 0.0, 0.0
        theta = pose[2]
        
        heading_error = best_angle
        heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))
        
        linear = 0.3
        angular = 2.0 * heading_error
        
        return float(linear), float(angular)
    
    def set_goal(self, goal_position: NDArray, goal_radius: float = 0.2):
        super().set_goal(goal_position, goal_radius)
        self.nav_controller.set_goal(goal_position, goal_radius)
        self.avoid_controller.set_goal(goal_position, goal_radius)
        self.mode = self.MODE_NAVIGATE
        
    def reset(self):
        super().reset()
        self.nav_controller.reset()
        self.avoid_controller.reset()
        self.mode = self.MODE_NAVIGATE