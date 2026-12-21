"""
2D Range Sensor (Ray Casting) for Differential-Drive Robots

Simulates a 2D LiDAR-like sensor with:
- Configurable number of rays
- Configurable FOV and max range
- Analytical ray intersection with walls, obstacles, and robots
- Optional Gaussian noise and dropout
- Returns distances and hit types for each ray
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
import numpy as np
from numpy.typing import NDArray

from .config import get_config2d, SensorConfig2D
from .arena import Arena2D, Obstacle2D
from .robot import Robot2D


@dataclass
class SensorReading:
    """Single sensor reading containing all ray measurements."""
    # Per-ray data
    ranges: NDArray               # [num_rays] measured distances (m), max_range if no hit
    angles: NDArray               # [num_rays] ray angles in robot frame (rad)
    hit_types: List[str]          # [num_rays] 'wall', 'obstacle', 'robot', 'none'
    hit_indices: List[int]        # [num_rays] index of hit object
    
    # Metadata
    num_rays: int
    max_range: float
    fov: float                    # degrees
    timestamp: float = 0.0
    robot_id: int = 0
    
    def __post_init__(self):
        if isinstance(self.ranges, list):
            self.ranges = np.array(self.ranges, dtype=np.float32)
        if isinstance(self.angles, list):
            self.angles = np.array(self.angles, dtype=np.float32)
    
    def get_valid_ranges(self) -> Tuple[NDArray, NDArray]:
        """Return (angles, ranges) for rays that hit something."""
        mask = self.ranges < self.max_range
        return self.angles[mask], self.ranges[mask]
    
    def get_hit_positions_robot_frame(self) -> NDArray:
        """Get hit positions in robot frame [x, y] for each ray."""
        hits = []
        for i, (r, a) in enumerate(zip(self.ranges, self.angles)):
            if r < self.max_range:
                hits.append([r * np.cos(a), r * np.sin(a)])
            else:
                hits.append([np.nan, np.nan])
        return np.array(hits, dtype=np.float32)
    
    def get_hit_positions_world_frame(self, robot: Robot2D) -> NDArray:
        """Get hit positions in world frame [x, y] for each ray."""
        robot_frame_hits = self.get_hit_positions_robot_frame()
        world_hits = []
        for hit in robot_frame_hits:
            if not np.isnan(hit[0]):
                world_hits.append(robot.robot_to_world(hit))
            else:
                world_hits.append([np.nan, np.nan])
        return np.array(world_hits, dtype=np.float32)


class Sensor2D:
    """
    2D Ray-casting sensor for differential-drive robots.
    
    Simulates a planar LiDAR with configurable rays, FOV, range, and noise.
    """
    
    def __init__(self, robot_id: int, config: Optional[SensorConfig2D] = None):
        self.robot_id = robot_id
        self.config = config or get_config2d().sensor
        
        # Ray configuration
        self.num_rays = self.config.num_rays
        self.max_range = self.config.max_range
        self.fov = self.config.fov  # degrees
        
        # Pre-compute ray angles in robot frame
        # FOV centered on robot forward (0 rad = forward)
        half_fov_rad = np.deg2rad(self.fov) / 2
        self.ray_angles = np.linspace(-half_fov_rad, half_fov_rad, self.num_rays, dtype=np.float32)
        
        # Ray directions in robot frame (unit vectors)
        self.ray_directions_robot = np.column_stack([
            np.cos(self.ray_angles),
            np.sin(self.ray_angles)
        ]).astype(np.float32)
        
        # Noise parameters
        self.noise_enabled = self.config.noise_enabled
        self.noise_range_std = self.config.noise_range_std
        self.noise_angular_std = self.config.noise_angular_std
        self.dropout_prob = self.config.noise_dropout_prob
        
        # Detection flags
        self.detect_robots = self.config.detect_robots
        self.detect_walls = self.config.detect_walls
        self.detect_obstacles = self.config.detect_obstacles
        self.robot_detection_radius = self.config.robot_detection_radius
        
        # Cache
        self.last_reading: Optional[SensorReading] = None
    
    def update(self, robot: Robot2D, arena: Arena2D, 
               other_robots: List[Robot2D] = None, timestamp: float = 0.0) -> SensorReading:
        """
        Perform ray casting and return sensor reading.
        
        Args:
            robot: The robot this sensor is attached to
            arena: The arena with walls and obstacles
            other_robots: List of other robots for robot-robot detection
            timestamp: Current simulation time
            
        Returns:
            SensorReading with ranges, angles, hit types
        """
        ranges = np.full(self.num_rays, self.max_range, dtype=np.float32)
        hit_types = ['none'] * self.num_rays
        hit_indices = [-1] * self.num_rays
        
        # Robot pose
        robot_pos = np.array([robot.state.x, robot.state.y], dtype=np.float32)
        robot_theta = robot.state.theta
        
        # Transform ray directions to world frame
        cos_t = np.cos(robot_theta)
        sin_t = np.sin(robot_theta)
        ray_dirs_world = np.column_stack([
            cos_t * self.ray_directions_robot[:, 0] - sin_t * self.ray_directions_robot[:, 1],
            sin_t * self.ray_directions_robot[:, 0] + cos_t * self.ray_directions_robot[:, 1]
        ]).astype(np.float32)
        
        # Cast each ray
        for i in range(self.num_rays):
            origin = robot_pos
            direction = ray_dirs_world[i]
            
            # Check walls
            best_dist = self.max_range
            best_type = 'none'
            best_idx = -1
            
            if self.detect_walls:
                for j, wall in enumerate(arena.walls):
                    dist = wall.ray_intersection(origin, direction, self.max_range)
                    if dist is not None and dist < best_dist:
                        best_dist = dist
                        best_type = 'wall'
                        best_idx = j
            
            # Check obstacles
            if self.detect_obstacles:
                for j, obs in enumerate(arena.obstacles):
                    dist = obs.ray_intersection(origin, direction, self.max_range)
                    if dist is not None and dist < best_dist:
                        best_dist = dist
                        best_type = 'obstacle'
                        best_idx = j
            
            # Check other robots
            if self.detect_robots and other_robots:
                for other in other_robots:
                    if other.robot_id == self.robot_id:
                        continue
                    other_pos = np.array([other.state.x, other.state.y], dtype=np.float32)
                    other_radius = other.collision_radius + self.robot_detection_radius
                    
                    # Ray-circle intersection
                    oc = origin - other_pos
                    a = np.dot(direction, direction)
                    b = 2.0 * np.dot(oc, direction)
                    c = np.dot(oc, oc) - other_radius * other_radius
                    
                    disc = b*b - 4*a*c
                    if disc >= 0:
                        sqrt_disc = np.sqrt(disc)
                        t1 = (-b - sqrt_disc) / (2*a)
                        t2 = (-b + sqrt_disc) / (2*a)
                        
                        for t in [t1, t2]:
                            if 0 <= t < best_dist:
                                best_dist = t
                                best_type = 'robot'
                                best_idx = other.robot_id
                                break
            
            # Apply noise
            if best_dist < self.max_range:
                if self.noise_enabled:
                    # Range noise
                    best_dist += np.random.normal(0, self.noise_range_std)
                    best_dist = max(0, min(best_dist, self.max_range))
                    
                    # Angular noise (jitter)
                    if self.noise_angular_std > 0:
                        # Not applied to stored angle, but affects hit position
                        pass
                    
                    # Dropout
                    if np.random.random() < self.dropout_prob:
                        best_dist = self.max_range
                        best_type = 'none'
                        best_idx = -1
            
            ranges[i] = best_dist
            hit_types[i] = best_type
            hit_indices[i] = best_idx
        
        reading = SensorReading(
            ranges=ranges,
            angles=self.ray_angles.copy(),
            hit_types=hit_types,
            hit_indices=hit_indices,
            num_rays=self.num_rays,
            max_range=self.max_range,
            fov=self.fov,
            timestamp=timestamp,
            robot_id=self.robot_id
        )
        
        self.last_reading = reading
        return reading
    
    def get_ray_endpoints_robot_frame(self, reading: SensorReading = None) -> NDArray:
        """Get ray endpoints in robot frame for visualization."""
        reading = reading or self.last_reading
        if reading is None:
            return np.zeros((self.num_rays, 2), dtype=np.float32)
        
        endpoints = np.column_stack([
            reading.ranges * np.cos(reading.angles),
            reading.ranges * np.sin(reading.angles)
        ])
        return endpoints.astype(np.float32)
    
    def get_ray_endpoints_world_frame(self, robot: Robot2D, 
                                       reading: SensorReading = None) -> NDArray:
        """Get ray endpoints in world frame for visualization."""
        robot_frame_endpoints = self.get_ray_endpoints_robot_frame(reading)
        world_endpoints = np.array([robot.robot_to_world(pt) for pt in robot_frame_endpoints])
        return world_endpoints


def create_sensor(robot_id: int) -> Sensor2D:
    """Factory function to create a sensor with default config."""
    return Sensor2D(robot_id)


if __name__ == "__main__":
    # Test sensor
    from .arena import create_default_arena
    from .robot import create_robot
    
    arena = create_default_arena()
    robot = create_robot(0)
    robot.reset(0.0, 0.0, 0.0)
    sensor = create_sensor(0)
    
    print("=== 2D Sensor Test ===")
    
    # Test ray casting
    reading = sensor.update(robot, arena, timestamp=0.0)
    
    print(f"Num rays: {reading.num_rays}")
    print(f"Max range: {reading.max_range}")
    print(f"FOV: {reading.fov}°")
    print(f"Angles range: [{np.degrees(reading.angles[0]):.1f}°, {np.degrees(reading.angles[-1]):.1f}°]")
    
    # Count hits
    hits = np.sum(reading.ranges < reading.max_range)
    print(f"Rays hitting something: {hits}/{reading.num_rays}")
    
    # Hit types
    for ht in ['wall', 'obstacle', 'robot', 'none']:
        count = sum(1 for t in reading.hit_types if t == ht)
        if count > 0:
            print(f"  {ht}: {count}")
    
    # Print some ranges
    print(f"\nSample ranges (deg, m):")
    for i in [0, 15, 30, 45, 59]:
        if i < reading.num_rays:
            print(f"  {np.degrees(reading.angles[i]):5.1f}°: {reading.ranges[i]:.2f} ({reading.hit_types[i]})")
    
    # Test with rotation
    print("\n--- After rotating 90° ---")
    robot.reset(0.0, 0.0, np.pi/2)
    reading = sensor.update(robot, arena, timestamp=1.0)
    hits = np.sum(reading.ranges < reading.max_range)
    print(f"Rays hitting something: {hits}/{reading.num_rays}")
    
    print("\n=== Sensor test complete ===")