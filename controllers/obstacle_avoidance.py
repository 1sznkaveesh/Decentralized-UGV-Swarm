"""
Reactive obstacle avoidance controller.

Implements a potential-field / vector-field based obstacle avoidance
using only local range measurements.
"""

from typing import Dict, Any, Optional, Tuple, List
import numpy as np
from numpy.typing import NDArray

from .base import RobotController


class ReactiveObstacleAvoidance(RobotController):
    """
    Reactive obstacle avoidance using potential fields / vector field histogram.
    
    Uses range measurements to compute repulsive vectors from obstacles
    and combines with goal-directed attractive vector.
    
    The controller operates in two modes:
    1. Pure avoidance (no goal): Move away from nearest obstacles
    2. Goal-aware avoidance: Combine goal attraction with obstacle repulsion
    """
    
    def __init__(self, robot_id: int, config: Optional[Dict[str, Any]] = None):
        super().__init__(robot_id, config)
        
        # Avoidance parameters
        self.avoidance_gain = self.config.get('avoidance_gain', 2.0)
        self.max_avoidance_dist = self.config.get('max_avoidance_dist', 2.0)
        self.safety_distance = self.config.get('safety_distance', 0.3)
        
        # Goal attraction (when goal is set)
        self.goal_gain = self.config.get('goal_gain', 1.5)
        self.goal_tolerance = self.config.get('goal_tolerance', 0.2)
        
        # Velocity limits
        self.max_linear_vel = self.config.get('max_linear_vel', 0.5)
        self.max_angular_vel = self.config.get('max_angular_vel', 2.0)
        self.min_linear_vel = self.config.get('min_linear_vel', 0.0)
        
        # Smoothing
        self.vel_smoothing = self.config.get('vel_smoothing', 0.2)
        self.prev_linear = 0.0
        self.prev_angular = 0.0
        
    def compute_action(self, observation: Dict[str, Any]) -> Tuple[float, float]:
        """Compute avoidance + goal action from local sensor data."""
        self.update_stats(observation)
        
        ranges = observation.get('ranges')
        angles = observation.get('angles')
        hit_types = observation.get('hit_types')
        
        if ranges is None or angles is None:
            return 0.0, 0.0
            
        ranges = np.array(ranges)
        angles = np.array(angles)
        
        # Compute repulsive vectors from obstacles
        repulsion_vector = np.array([0.0, 0.0])
        obstacle_count = 0
        
        for i, (r, a) in enumerate(zip(ranges, angles)):
            # Only consider hits within avoidance range
            if r < self.max_avoidance_dist and hit_types[i] != 'none':
                # Repulsive force inversely proportional to distance^2
                # Direction: opposite to obstacle
                force_mag = self.avoidance_gain * (1.0 / (r**2 + 1e-6))
                force_mag = min(force_mag, 10.0)  # Cap
                
                fx = -force_mag * np.cos(a)
                fy = -force_mag * np.sin(a)
                
                repulsion_vector[0] += fx
                repulsion_vector[1] += fy
                obstacle_count += 1
        
        # Compute goal attraction vector
        goal_vector = np.array([0.0, 0.0])
        if self.state.goal_position is not None:
            pose = observation.get('pose')
            if pose is not None:
                x, y, theta = pose[0], pose[1], pose[2]
                dx = self.state.goal_position[0] - x
                dy = self.state.goal_position[1] - y
                dist = np.hypot(dx, dy)
                
                if dist > self.goal_tolerance:
                    goal_vector[0] = dx / max(dist, 0.1)
                    goal_vector[1] = dy / max(dist, 0.1)
                    goal_vector *= self.goal_gain
        
        # Combine vectors
        resultant = goal_vector + repulsion_vector
        
        # Convert to velocity commands
        if np.linalg.norm(resultant) < 1e-6:
            return 0.0, 0.0
            
        # Desired heading
        desired_heading = np.arctan2(resultant[1], resultant[0])
        
        pose = observation.get('pose')
        if pose is None:
            return 0.0, 0.0
        theta = pose[2]
        
        heading_error = desired_heading - theta
        heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))
        
        # Linear velocity based on resultant magnitude and alignment
        resultant_mag = np.linalg.norm(resultant)
        alignment = np.cos(heading_error)
        linear_vel = self.max_linear_vel * min(resultant_mag, 1.0) * max(alignment, 0.0)
        linear_vel = np.clip(linear_vel, self.min_linear_vel, self.max_linear_vel)
        
        # Stop if too close to obstacle in front
        front_ranges = ranges[25:35]  # ~90° cone in front
        min_front = np.min(front_ranges)
        if min_front < self.safety_distance:
            linear_vel = 0.0
            # Add stronger turn away
            repulsion_mag = np.linalg.norm(repulsion_vector)
            if repulsion_mag > 0:
                heading_error += np.sign(repulsion_vector[1]) * 0.5
        
        angular_vel = 3.0 * heading_error
        angular_vel = np.clip(angular_vel, -self.max_angular_vel, self.max_angular_vel)
        
        # Smooth
        linear_vel = self.prev_linear * self.vel_smoothing + linear_vel * (1 - self.vel_smoothing)
        angular_vel = self.prev_angular * self.vel_smoothing + angular_vel * (1 - self.vel_smoothing)
        
        self.prev_linear = linear_vel
        self.prev_angular = angular_vel
        
        return float(linear_vel), float(angular_vel)
    
    def reset(self):
        super().reset()
        self.prev_linear = 0.0
        self.prev_angular = 0.0


class VectorFieldHistogramController(RobotController):
    """
    Vector Field Histogram (VFH) based obstacle avoidance.
    
    Discretizes sensor readings into polar histogram,
    selects safest sector toward goal.
    """
    
    def __init__(self, robot_id: int, config: Optional[Dict[str, Any]] = None):
        super().__init__(robot_id, config)
        
        self.num_sectors = self.config.get('num_sectors', 36)  # 10° each
        self.sector_threshold = self.config.get('sector_threshold', 1.0)
        self.goal_gain = self.config.get('goal_gain', 2.0)
        self.max_linear_vel = self.config.get('max_linear_vel', 0.5)
        self.max_angular_vel = self.config.get('max_angular_vel', 2.0)
        self.vel_smoothing = self.config.get('vel_smoothing', 0.3)
        
        self.prev_linear = 0.0
        self.prev_angular = 0.0
        
    def compute_action(self, observation: Dict[str, Any]) -> Tuple[float, float]:
        self.update_stats(observation)
        
        ranges = observation.get('ranges')
        angles = observation.get('angles')
        
        if ranges is None or angles is None:
            return 0.0, 0.0
            
        ranges = np.array(ranges)
        angles = np.array(angles)
        
        # Build polar histogram
        num_sectors = self.num_sectors
        sector_size = 2 * np.pi / num_sectors
        histogram = np.zeros(num_sectors)
        
        for r, a in zip(ranges, angles):
            if r < self.sector_threshold:
                sector_idx = int((a + np.pi) / sector_size) % num_sectors
                # Weight by inverse distance
                histogram[sector_idx] += 1.0 / (r + 1e-6)
        
        # Find goal direction
        goal_sector = -1
        if self.state.goal_position is not None:
            pose = observation.get('pose')
            if pose is not None:
                x, y, theta = pose[0], pose[1], pose[2]
                dx = self.state.goal_position[0] - x
                dy = self.state.goal_position[1] - y
                desired_heading = np.arctan2(dy, dx)
                goal_sector = int((desired_heading + np.pi) / sector_size) % num_sectors
        
        # Select best sector: closest to goal with low obstacle density
        best_sector = goal_sector
        best_cost = float('inf')
        
        search_width = num_sectors // 4  # ±45°
        for offset in range(-search_width, search_width + 1):
            if goal_sector < 0:
                break
            sector = (goal_sector + offset) % num_sectors
            # Cost: obstacle density + distance from goal direction
            cost = histogram[sector] + abs(offset) * 0.1
            if cost < best_cost:
                best_cost = cost
                best_sector = sector
                
        if best_sector < 0:
            return 0.0, 0.0
            
        # Compute heading to best sector
        best_heading = best_sector * sector_size - np.pi
        heading_error = best_heading - theta if (pose := observation.get('pose')) else 0
        heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))
        
        # Linear velocity if path is clear
        path_clear = histogram[best_sector] < 0.5
        linear_vel = self.max_linear_vel if path_clear else 0.0
        
        angular_vel = 3.0 * heading_error
        angular_vel = np.clip(angular_vel, -self.max_angular_vel, self.max_angular_vel)
        
        # Smooth
        linear_vel = self.prev_linear * self.vel_smoothing + linear_vel * (1 - self.vel_smoothing)
        angular_vel = self.prev_angular * self.vel_smoothing + angular_vel * (1 - self.vel_smoothing)
        
        self.prev_linear = linear_vel
        self.prev_angular = angular_vel
        
        return float(linear_vel), float(angular_vel)
    
    def reset(self):
        super().reset()
        self.prev_linear = 0.0
        self.prev_angular = 0.0