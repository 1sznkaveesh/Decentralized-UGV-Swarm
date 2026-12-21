"""
2D Arena with walls and obstacles for the decentralized UGV swarm.

Provides continuous 2D environment with:
- Rectangular arena boundaries (walls)
- Static obstacles (boxes and circles)
- Analytical collision detection
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np
from enum import Enum

from .config import get_config2d, ArenaConfig2D


class ObstacleType(Enum):
    BOX = "box"
    CIRCLE = "circle"


@dataclass
class Obstacle2D:
    """Static obstacle in the 2D arena."""
    type: ObstacleType
    position: np.ndarray          # [x, y] center position
    size: np.ndarray              # [width, height] for box, [radius] for circle
    color: Tuple[float, float, float] = (0.6, 0.3, 0.3)
    
    def __post_init__(self):
        if isinstance(self.position, (list, tuple)):
            self.position = np.array(self.position, dtype=np.float32)
        if isinstance(self.size, (list, tuple)):
            self.size = np.array(self.size, dtype=np.float32)
        if isinstance(self.type, str):
            self.type = ObstacleType(self.type)
    
    def contains_point(self, point: np.ndarray) -> bool:
        """Check if a point is inside this obstacle."""
        rel_pos = point - self.position
        if self.type == ObstacleType.BOX:
            half_w, half_h = self.size[0] / 2, self.size[1] / 2
            return (abs(rel_pos[0]) <= half_w) and (abs(rel_pos[1]) <= half_h)
        else:  # CIRCLE
            return np.linalg.norm(rel_pos) <= self.size[0]
    
    def distance_to_point(self, point: np.ndarray) -> float:
        """Compute shortest distance from point to obstacle boundary."""
        rel_pos = point - self.position
        if self.type == ObstacleType.BOX:
            half_w, half_h = self.size[0] / 2, self.size[1] / 2
            dx = max(abs(rel_pos[0]) - half_w, 0)
            dy = max(abs(rel_pos[1]) - half_h, 0)
            return np.sqrt(dx*dx + dy*dy)
        else:  # CIRCLE
            return max(np.linalg.norm(rel_pos) - self.size[0], 0)
    
    def ray_intersection(self, ray_origin: np.ndarray, ray_dir: np.ndarray, 
                         max_range: float) -> Optional[float]:
        """
        Compute intersection distance of ray with this obstacle.
        Returns distance along ray, or None if no intersection within max_range.
        """
        if self.type == ObstacleType.BOX:
            return self._ray_box_intersection(ray_origin, ray_dir, max_range)
        else:
            return self._ray_circle_intersection(ray_origin, ray_dir, max_range)
    
    def _ray_box_intersection(self, origin: np.ndarray, dir: np.ndarray, 
                               max_range: float) -> Optional[float]:
        """Ray-box intersection using slab method."""
        half_w, half_h = self.size[0] / 2, self.size[1] / 2
        
        # Box bounds in world coordinates
        min_x = self.position[0] - half_w
        max_x = self.position[0] + half_w
        min_y = self.position[1] - half_h
        max_y = self.position[1] + half_h
        
        # Slab method
        tmin = -np.inf
        tmax = np.inf
        
        # X slab
        if abs(dir[0]) > 1e-10:
            tx1 = (min_x - origin[0]) / dir[0]
            tx2 = (max_x - origin[0]) / dir[0]
            tmin = max(tmin, min(tx1, tx2))
            tmax = min(tmax, max(tx1, tx2))
        else:
            # Ray parallel to X slabs
            if origin[0] < min_x or origin[0] > max_x:
                return None
        
        # Y slab
        if abs(dir[1]) > 1e-10:
            ty1 = (min_y - origin[1]) / dir[1]
            ty2 = (max_y - origin[1]) / dir[1]
            tmin = max(tmin, min(ty1, ty2))
            tmax = min(tmax, max(ty1, ty2))
        else:
            # Ray parallel to Y slabs
            if origin[1] < min_y or origin[1] > max_y:
                return None
        
        if tmax >= tmin and tmax >= 0 and tmin <= max_range:
            # Return first intersection
            t = max(tmin, 0)
            return t if t <= max_range else None
        return None
    
    def _ray_circle_intersection(self, origin: np.ndarray, dir: np.ndarray, 
                                  max_range: float) -> Optional[float]:
        """Ray-circle intersection."""
        # Solve |origin + t*dir - center|^2 = r^2
        oc = origin - self.position
        r = self.size[0]
        
        a = np.dot(dir, dir)
        b = 2.0 * np.dot(oc, dir)
        c = np.dot(oc, oc) - r*r
        
        discriminant = b*b - 4*a*c
        if discriminant < 0:
            return None
        
        sqrt_disc = np.sqrt(discriminant)
        t1 = (-b - sqrt_disc) / (2*a)
        t2 = (-b + sqrt_disc) / (2*a)
        
        # Return smallest positive intersection
        candidates = [t for t in [t1, t2] if t >= 0 and t <= max_range]
        if candidates:
            return min(candidates)
        return None


@dataclass
class Wall2D:
    """Arena boundary wall."""
    # Wall is defined by line equation: normal dot (x - point) = 0
    # where normal points INWARD (into the arena)
    normal: np.ndarray            # [nx, ny] unit normal pointing inward
    point: np.ndarray             # [x, y] a point on the wall
    thickness: float = 0.1
    
    def __post_init__(self):
        if isinstance(self.normal, (list, tuple)):
            self.normal = np.array(self.normal, dtype=np.float32)
        if isinstance(self.point, (list, tuple)):
            self.point = np.array(self.point, dtype=np.float32)
        # Normalize normal
        norm = np.linalg.norm(self.normal)
        if norm > 0:
            self.normal = self.normal / norm
    
    def distance_to_point(self, point: np.ndarray) -> float:
        """Signed distance from point to wall (positive inside arena)."""
        return np.dot(self.normal, point - self.point)
    
    def ray_intersection(self, ray_origin: np.ndarray, ray_dir: np.ndarray, 
                         max_range: float) -> Optional[float]:
        """Compute intersection distance of ray with this wall."""
        denom = np.dot(ray_dir, self.normal)
        if abs(denom) < 1e-10:
            return None  # Ray parallel to wall
        
        t = np.dot(self.point - ray_origin, self.normal) / denom
        if 0 <= t <= max_range:
            return t
        return None


class Arena2D:
    """
    2D Arena containing walls and static obstacles.
    
    Provides analytical collision detection and ray casting.
    """
    
    def __init__(self, config: Optional[ArenaConfig2D] = None):
        self.config = config or get_config2d().arena
        
        # Arena dimensions
        self.width = self.config.width
        self.height = self.config.height
        self.half_width = self.width / 2
        self.half_height = self.height / 2
        
        # Walls (inward-pointing normals)
        self.walls: List[Wall2D] = []
        if self.config.walls_enabled:
            self._create_walls()
        
        # Obstacles
        self.obstacles: List[Obstacle2D] = []
        self._create_obstacles()
    
    def _create_walls(self):
        """Create four boundary walls."""
        t = self.config.walls_thickness
        
        # North wall (top, normal points down)
        self.walls.append(Wall2D(
            normal=np.array([0.0, -1.0]),
            point=np.array([0.0, self.half_height]),
            thickness=t
        ))
        # South wall (bottom, normal points up)
        self.walls.append(Wall2D(
            normal=np.array([0.0, 1.0]),
            point=np.array([0.0, -self.half_height]),
            thickness=t
        ))
        # East wall (right, normal points left)
        self.walls.append(Wall2D(
            normal=np.array([-1.0, 0.0]),
            point=np.array([self.half_width, 0.0]),
            thickness=t
        ))
        # West wall (left, normal points right)
        self.walls.append(Wall2D(
            normal=np.array([1.0, 0.0]),
            point=np.array([-self.half_width, 0.0]),
            thickness=t
        ))
    
    def _create_obstacles(self):
        """Create static obstacles from config."""
        for obs_data in self.config.obstacles_default_set:
            obs_type = ObstacleType(obs_data['type'])
            position = np.array(obs_data['position'], dtype=np.float32)
            size = np.array(obs_data['size'], dtype=np.float32)
            color = tuple(obs_data.get('color', [0.6, 0.3, 0.3]))
            
            self.obstacles.append(Obstacle2D(
                type=obs_type,
                position=position,
                size=size,
                color=color
            ))
    
    def add_obstacle(self, obs_type: ObstacleType, position: np.ndarray, 
                     size: np.ndarray, color: Tuple[float, float, float] = (0.6, 0.3, 0.3)):
        """Add a new obstacle to the arena."""
        self.obstacles.append(Obstacle2D(obs_type, position, size, color))
    
    def clear_obstacles(self):
        """Remove all obstacles."""
        self.obstacles.clear()
    
    def point_in_arena(self, point: np.ndarray, margin: float = 0.0) -> bool:
        """Check if point is inside arena bounds (with optional margin)."""
        return (-(self.half_width - margin) <= point[0] <= (self.half_width - margin) and
                -(self.half_height - margin) <= point[1] <= (self.half_height - margin))
    
    def point_in_obstacle(self, point: np.ndarray) -> bool:
        """Check if point is inside any obstacle."""
        for obs in self.obstacles:
            if obs.contains_point(point):
                return True
        return False
    
    def point_collision(self, point: np.ndarray, robot_radius: float = 0.0) -> bool:
        """Check if point (with robot radius) collides with walls or obstacles."""
        # Check walls
        for wall in self.walls:
            if wall.distance_to_point(point) < robot_radius:
                return True
        # Check obstacles
        for obs in self.obstacles:
            if obs.distance_to_point(point) < robot_radius:
                return True
        return False
    
    def closest_wall_distance(self, point: np.ndarray) -> float:
        """Distance to closest wall (positive inside)."""
        return min(w.distance_to_point(point) for w in self.walls)
    
    def closest_obstacle_distance(self, point: np.ndarray) -> float:
        """Distance to closest obstacle."""
        if not self.obstacles:
            return float('inf')
        return min(obs.distance_to_point(point) for obs in self.obstacles)
    
    def ray_cast(self, origin: np.ndarray, direction: np.ndarray, 
                 max_range: float, 
                 detect_walls: bool = True,
                 detect_obstacles: bool = True) -> Tuple[Optional[float], Optional[str], Optional[int]]:
        """
        Cast a ray and return first intersection.
        
        Returns:
            (distance, hit_type, hit_index) where hit_type is 'wall' or 'obstacle'
            Returns (None, None, None) if no hit within max_range.
        """
        best_dist = max_range
        best_type = None
        best_idx = None
        
        # Normalize direction
        dir_norm = np.linalg.norm(direction)
        if dir_norm == 0:
            return None, None, None
        direction = direction / dir_norm
        
        # Check walls
        if detect_walls:
            for i, wall in enumerate(self.walls):
                dist = wall.ray_intersection(origin, direction, max_range)
                if dist is not None and dist < best_dist:
                    best_dist = dist
                    best_type = 'wall'
                    best_idx = i
        
        # Check obstacles
        if detect_obstacles:
            for i, obs in enumerate(self.obstacles):
                dist = obs.ray_intersection(origin, direction, max_range)
                if dist is not None and dist < best_dist:
                    best_dist = dist
                    best_type = 'obstacle'
                    best_idx = i
        
        if best_type is None:
            return None, None, None
        return best_dist, best_type, best_idx
    
    def get_bounds(self) -> Tuple[float, float, float, float]:
        """Return arena bounds as (min_x, max_x, min_y, max_y)."""
        return (-self.half_width, self.half_width, -self.half_height, self.half_height)
    
    def random_free_position(self, robot_radius: float = 0.15, 
                             max_attempts: int = 1000) -> np.ndarray:
        """Find a random collision-free position in the arena."""
        for _ in range(max_attempts):
            x = np.random.uniform(-self.half_width + robot_radius, 
                                  self.half_width - robot_radius)
            y = np.random.uniform(-self.half_height + robot_radius, 
                                  self.half_height - robot_radius)
            pos = np.array([x, y], dtype=np.float32)
            if not self.point_collision(pos, robot_radius):
                return pos
        # Fallback to center
        return np.array([0.0, 0.0], dtype=np.float32)


def create_default_arena() -> Arena2D:
    """Create arena with default configuration."""
    return Arena2D()


if __name__ == "__main__":
    # Test arena
    arena = create_default_arena()
    print(f"Arena: {arena.width}x{arena.height}")
    print(f"Walls: {len(arena.walls)}")
    print(f"Obstacles: {len(arena.obstacles)}")
    
    # Test ray casting
    origin = np.array([0.0, 0.0])
    direction = np.array([1.0, 0.0])
    dist, hit_type, hit_idx = arena.ray_cast(origin, direction, 10.0)
    print(f"Ray cast right from center: dist={dist}, type={hit_type}, idx={hit_idx}")
    
    # Test collision
    print(f"Center collision: {arena.point_collision(np.array([0.0, 0.0]), 0.15)}")
    print(f"Wall collision: {arena.point_collision(np.array([4.9, 0.0]), 0.15)}")
    print(f"Obstacle collision: {arena.point_collision(np.array([2.0, 0.0]), 0.15)}")