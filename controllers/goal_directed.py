"""
Goal-directed navigation controller.

Implements a simple proportional controller to navigate toward a goal
using only local state estimation (pose from odometry/sensors).
"""

from typing import Dict, Any, Optional, Tuple, List
import numpy as np
from numpy.typing import NDArray

from .base import RobotController


class GoalDirectedController(RobotController):
    """
    Proportional controller for goal-directed navigation.
    
    Uses robot's estimated pose (from odometry/sensors) to compute
    heading error toward goal and applies proportional control.
    
    Control law:
    - linear_vel = k_v * distance_to_goal (clipped)
    - angular_vel = k_omega * heading_error (clipped)
    """
    
    def __init__(self, robot_id: int, config: Optional[Dict[str, Any]] = None):
        super().__init__(robot_id, config)
        
        # Control gains
        self.k_v = self.config.get('k_v', 1.0)        # Linear velocity gain
        self.k_omega = self.config.get('k_omega', 3.0)  # Angular velocity gain
        
        # Velocity limits (normalized [-1, 1])
        self.min_linear_vel = self.config.get('min_linear_vel', 0.0)
        self.max_linear_vel = self.config.get('max_linear_vel', 1.0)
        self.max_angular_vel = self.config.get('max_angular_vel', 1.0)
        
        # Goal tolerance
        self.goal_tolerance = self.config.get('goal_tolerance', 0.2)
        self.angle_tolerance = self.config.get('angle_tolerance', 0.1)
        
        # Velocity smoothing
        self.vel_smoothing = self.config.get('vel_smoothing', 0.3)
        self.prev_linear = 0.0
        self.prev_angular = 0.0
        
    def compute_action(self, observation: Dict[str, Any]) -> Tuple[float, float]:
        """Compute proportional control action toward goal.
        
        Returns normalized velocities in [-1, 1] as per RobotController interface.
        """
        self.update_stats(observation)
        
        if self.state.goal_position is None:
            return 0.0, 0.0
        
        # Get robot pose from observation
        pose = observation.get('pose')
        if pose is None:
            return 0.0, 0.0
            
        x, y, theta = pose[0], pose[1], pose[2]
        
        # Vector to goal
        dx = self.state.goal_position[0] - x
        dy = self.state.goal_position[1] - y
        distance = np.hypot(dx, dy)
        
        # Check if at goal
        if distance <= self.goal_tolerance:
            return 0.0, 0.0
        
        # Desired heading
        desired_heading = np.arctan2(dy, dx)
        heading_error = desired_heading - theta
        
        # Normalize to [-pi, pi] - IMPORTANT: use atan2 for correct wrapping
        heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))
        
        # Only move forward when roughly pointing at goal (|error| < 90°)
        # This prevents spiraling when goal is behind robot
        heading_aligned = abs(heading_error) < np.pi / 2
        
        # Proportional control
        if heading_aligned:
            # Linear velocity decreases as we approach goal
            linear_vel = self.k_v * distance
            linear_vel = np.clip(linear_vel, self.min_linear_vel, self.max_linear_vel)
        else:
            # Turn in place - no forward motion
            linear_vel = 0.0
        
        # Angular velocity to correct heading
        angular_vel = self.k_omega * heading_error
        angular_vel = np.clip(angular_vel, -self.max_angular_vel, self.max_angular_vel)
        
        # DEBUG
        # print(f'  DBG: theta={np.degrees(theta):.1f}, desired={np.degrees(desired_heading):.1f}, error={np.degrees(heading_error):.1f}, ang_raw={angular_vel:.3f}')
        
        # Smooth velocity commands
        linear_vel = self.prev_linear * self.vel_smoothing + linear_vel * (1 - self.vel_smoothing)
        angular_vel = self.prev_angular * self.vel_smoothing + angular_vel * (1 - self.vel_smoothing)
        
        self.prev_linear = linear_vel
        self.prev_angular = angular_vel
        
        # Normalize to [-1, 1] for RobotController interface
        norm_linear = float(linear_vel / self.max_linear_vel) if self.max_linear_vel > 0 else 0.0
        norm_angular = float(angular_vel / self.max_angular_vel) if self.max_angular_vel > 0 else 0.0
        
        return np.clip(norm_linear, -1.0, 1.0), np.clip(norm_angular, -1.0, 1.0)
    
    def reset(self):
        super().reset()
        self.prev_linear = 0.0
        self.prev_angular = 0.0


class PurePursuitController(RobotController):
    """
    Pure pursuit path following controller.
    
    Tracks a path by steering toward a lookahead point.
    Requires a path (list of waypoints) to be set.
    """
    
    def __init__(self, robot_id: int, config: Optional[Dict[str, Any]] = None):
        super().__init__(robot_id, config)
        
        self.lookahead_distance = self.config.get('lookahead_distance', 0.5)
        self.k_omega = self.config.get('k_omega', 4.0)
        self.max_linear_vel = self.config.get('max_linear_vel', 0.8)
        self.max_angular_vel = self.config.get('max_angular_vel', 1.0)
        
        self.path: Optional[List[NDArray]] = None
        self.current_waypoint_idx = 0
        
    def set_path(self, waypoints: List[NDArray]):
        """Set path as list of waypoints in world frame."""
        self.path = [np.array(wp, dtype=np.float32) for wp in waypoints]
        self.current_waypoint_idx = 0
        
    def compute_action(self, observation: Dict[str, Any]) -> Tuple[float, float]:
        if self.path is None or len(self.path) == 0:
            return 0.0, 0.0
            
        self.update_stats(observation)
        pose = observation.get('pose')
        if pose is None:
            return 0.0, 0.0
            
        x, y, theta = pose[0], pose[1], pose[2]
        
        # Find lookahead point
        while (self.current_waypoint_idx < len(self.path) - 1):
            wp = self.path[self.current_waypoint_idx]
            dist = np.hypot(wp[0] - x, wp[1] - y)
            if dist < self.lookahead_distance:
                self.current_waypoint_idx += 1
            else:
                break
                
        target = self.path[self.current_waypoint_idx]
        
        # Check if at final goal
        if self.current_waypoint_idx >= len(self.path) - 1:
            final_dist = np.hypot(target[0] - x, target[1] - y)
            if final_dist <= 0.15:
                return 0.0, 0.0
        
        # Compute steering angle
        dx = target[0] - x
        dy = target[1] - y
        target_angle = np.arctan2(dy, dx)
        heading_error = target_angle - theta
        heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))
        
        linear_vel = self.max_linear_vel
        angular_vel = self.k_omega * heading_error
        angular_vel = np.clip(angular_vel, -self.max_angular_vel, self.max_angular_vel)
        
        return float(linear_vel), float(angular_vel)
    
    def reset(self):
        super().reset()
        self.current_waypoint_idx = 0