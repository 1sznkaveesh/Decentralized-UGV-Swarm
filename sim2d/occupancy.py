"""
2D Local Occupancy Grid Mapping

Implements a robot-centric occupancy grid using Bayesian log-odds updates.
Each robot maintains its own local map updated from ray-casting sensor readings.

Features:
- Configurable resolution, size, origin (robot-frame)
- Log-odds Bayesian update (occupied/free)
- Ray-based free space + occupied endpoint updates
- Probability clamping
- Visualization support
"""

from dataclasses import dataclass
from typing import Tuple, Optional, List
import numpy as np
from numpy.typing import NDArray

from .config import get_config2d, SensorConfig2D
from .robot import Robot2D
from .sensors import SensorReading


@dataclass
class LocalOccupancyGrid2D:
    """
    Robot-centric local occupancy grid using log-odds representation.
    
    Grid coordinates:
    - Origin at (origin_x, origin_y) in robot frame
    - X forward, Y left (robot frame convention)
    - Grid indices: [row, col] where row=0 is bottom (negative Y), col=0 is left (negative X)
    """
    
    # Grid configuration
    resolution: float = 0.05                # m/cell
    grid_size: Tuple[int, int] = (64, 64)   # [width, height] in cells
    origin: Tuple[float, float] = (-1.6, -1.6)  # [x, y] bottom-left in robot frame
    
    # Log-odds parameters
    log_odds_occupied: float = 0.85         # Update when cell is observed occupied
    log_odds_free: float = -0.4             # Update when cell is observed free (ray path)
    log_odds_prior: float = 0.0             # Prior (0 = 0.5 probability)
    clamp_min: float = -5.0                 # Minimum log-odds
    clamp_max: float = 5.0                  # Maximum log-odds
    
    # Internal state
    log_odds_grid: NDArray = None           # [height, width] log-odds values
    robot_id: int = 0
    
    def __post_init__(self):
        if self.log_odds_grid is None:
            h, w = self.grid_size[1], self.grid_size[0]
            self.log_odds_grid = np.full((h, w), self.log_odds_prior, dtype=np.float32)
        
        # Pre-compute grid coordinate transforms
        self.width_cells, self.height_cells = self.grid_size
        self.origin_x, self.origin_y = self.origin
        
        # Cell centers in robot frame (for coordinate conversion)
        self.cell_centers_x = self.origin_x + (np.arange(self.width_cells) + 0.5) * self.resolution
        self.cell_centers_y = self.origin_y + (np.arange(self.height_cells) + 0.5) * self.resolution
    
    def reset(self):
        """Reset grid to prior."""
        self.log_odds_grid.fill(self.log_odds_prior)
    
    def world_to_grid(self, point: NDArray) -> Tuple[int, int]:
        """
        Convert robot-frame point to grid indices (row, col).
        
        Returns: (row, col) or (-1, -1) if out of bounds
        """
        col = int((point[0] - self.origin_x) / self.resolution)
        row = int((point[1] - self.origin_y) / self.resolution)
        
        if 0 <= row < self.height_cells and 0 <= col < self.width_cells:
            return row, col
        return -1, -1
    
    def grid_to_world(self, row: int, col: int) -> NDArray:
        """Convert grid indices to robot-frame point (cell center)."""
        x = self.origin_x + (col + 0.5) * self.resolution
        y = self.origin_y + (row + 0.5) * self.resolution
        return np.array([x, y], dtype=np.float32)
    
    def is_in_bounds(self, row: int, col: int) -> bool:
        """Check if grid indices are valid."""
        return 0 <= row < self.height_cells and 0 <= col < self.width_cells
    
    def update_from_sensor(self, robot: Robot2D, reading: SensorReading):
        """
        Update occupancy grid from sensor reading.
        
        Performs:
        1. Free space updates along each ray (Bresenham line)
        2. Occupied update at ray endpoint (if hit)
        """
        # Robot position in world frame (sensor origin)
        robot_pos_world = np.array([robot.state.x, robot.state.y])
        
        # Get hit positions in world frame
        hit_positions_world = reading.get_hit_positions_world_frame(robot)
        
        for i in range(reading.num_rays):
            hit_pos = hit_positions_world[i]
            ray_angle = reading.angles[i]
            hit_type = reading.hit_types[i]
            
            # Skip if hit position is invalid (NaN)
            if np.any(np.isnan(hit_pos)):
                continue
            
            if hit_type == 'none':
                # No hit - entire ray is free space up to max_range
                endpoint_world = robot_pos_world + np.array([
                    reading.max_range * np.cos(robot.state.theta + ray_angle),
                    reading.max_range * np.sin(robot.state.theta + ray_angle)
                ])
                self._trace_ray_free(robot, endpoint_world)
            else:
                # Hit - free space along ray, occupied at endpoint
                self._trace_ray_free(robot, hit_pos)
                self._update_occupied(robot, hit_pos)
    
    def _trace_ray_free(self, robot: Robot2D, endpoint_world: NDArray):
        """Mark cells along ray from robot to endpoint as free (Bresenham)."""
        robot_pos_world = np.array([robot.state.x, robot.state.y])
        
        # Convert to robot frame
        start_robot = np.array([0.0, 0.0])  # Robot center in robot frame
        end_robot = robot.world_to_robot(endpoint_world)
        
        # Clamp endpoint to grid bounds to avoid out-of-bounds
        # Use slightly smaller bounds to ensure grid indices are valid
        min_x, max_x, min_y, max_y = self.get_grid_extent()
        eps = self.resolution * 0.1  # 10% of cell size
        end_robot[0] = np.clip(end_robot[0], min_x + eps, max_x - eps)
        end_robot[1] = np.clip(end_robot[1], min_y + eps, max_y - eps)
        
        # Bresenham line algorithm in grid coordinates
        start_row, start_col = self.world_to_grid(start_robot)
        end_row, end_col = self.world_to_grid(end_robot)
        
        if start_row < 0 or end_row < 0:
            return  # Out of bounds
        
        # Bresenham
        dr = abs(end_row - start_row)
        dc = abs(end_col - start_col)
        sr = 1 if start_row < end_row else -1
        sc = 1 if start_col < end_col else -1
        err = dr - dc
        
        r, c = start_row, start_col
        max_steps = max(self.width_cells, self.height_cells) * 2  # Safety limit
        steps = 0
        
        while True:
            # Skip robot's own cell (center)
            if not (r == start_row and c == start_col):
                if self.is_in_bounds(r, c):
                    self.log_odds_grid[r, c] += self.log_odds_free
                    self.log_odds_grid[r, c] = max(self.log_odds_grid[r, c], self.clamp_min)
            
            if r == end_row and c == end_col:
                break
            
            e2 = 2 * err
            if e2 > -dc:
                err -= dc
                r += sr
            if e2 < dr:
                err += dr
                c += sc
            
            steps += 1
            if steps > max_steps:
                break  # Safety break
    
    def _update_occupied(self, robot: Robot2D, hit_pos_world: NDArray):
        """Mark cell at hit position as occupied."""
        hit_pos_robot = robot.world_to_robot(hit_pos_world)
        row, col = self.world_to_grid(hit_pos_robot)
        
        if self.is_in_bounds(row, col):
            self.log_odds_grid[row, col] += self.log_odds_occupied
            self.log_odds_grid[row, col] = min(self.log_odds_grid[row, col], self.clamp_max)
    
    def get_probability_grid(self) -> NDArray:
        """Convert log-odds to probabilities [0, 1]."""
        # p = 1 / (1 + exp(-log_odds))
        return 1.0 / (1.0 + np.exp(-self.log_odds_grid))
    
    def get_binary_grid(self, threshold: float = 0.5) -> NDArray:
        """Get binary occupancy grid (1=occupied, 0=free, -1=unknown)."""
        probs = self.get_probability_grid()
        binary = np.zeros_like(probs, dtype=np.int8)
        binary[probs > threshold] = 1
        binary[probs < (1 - threshold)] = 0
        # Values near 0.5 remain 0 (unknown) - or use -1 for unknown
        return binary
    
    def get_occupied_cells(self, threshold: float = 0.5) -> List[Tuple[int, int]]:
        """Get list of occupied cell coordinates (row, col)."""
        probs = self.get_probability_grid()
        rows, cols = np.where(probs > threshold)
        return list(zip(rows.tolist(), cols.tolist()))
    
    def get_free_cells(self, threshold: float = 0.5) -> List[Tuple[int, int]]:
        """Get list of free cell coordinates (row, col)."""
        probs = self.get_probability_grid()
        rows, cols = np.where(probs < (1 - threshold))
        return list(zip(rows.tolist(), cols.tolist()))
    
    def get_grid_extent(self) -> Tuple[float, float, float, float]:
        """Get grid extent in robot frame: (min_x, max_x, min_y, max_y)."""
        return (self.origin_x, 
                self.origin_x + self.width_cells * self.resolution,
                self.origin_y, 
                self.origin_y + self.height_cells * self.resolution)
    
    def get_visualization_image(self, scale: int = 4) -> NDArray:
        """
        Get RGB image for visualization.
        
        Returns: [H*scale, W*scale, 3] uint8 image
        Colors:
        - Unknown (near 0.5): gray
        - Free (low prob): white
        - Occupied (high prob): dark red
        - Robot position: blue dot at center
        """
        probs = self.get_probability_grid()
        h, w = probs.shape
        
        # Create RGB image
        img = np.zeros((h, w, 3), dtype=np.float32)
        
        # Unknown = gray (0.5)
        img[:, :] = [0.5, 0.5, 0.5]
        
        # Free = light blue
        free_mask = probs < 0.4
        img[free_mask] = [0.3, 0.6, 1.0]
        
        # Occupied = dark red
        occ_mask = probs > 0.6
        img[occ_mask] = [0.8, 0.2, 0.2]
        
        # Robot position at grid center (if in bounds)
        center_row = int((0.0 - self.origin_y) / self.resolution)
        center_col = int((0.0 - self.origin_x) / self.resolution)
        if self.is_in_bounds(center_row, center_col):
            img[center_row, center_col] = [0.0, 0.0, 1.0]  # Blue
        
        # Scale up for visibility
        if scale > 1:
            img = np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)
        
        return (img * 255).astype(np.uint8)


def create_occupancy_grid(robot_id: int, config: Optional[SensorConfig2D] = None) -> LocalOccupancyGrid2D:
    """Factory function to create occupancy grid with default config."""
    cfg = config or get_config2d().sensor
    return LocalOccupancyGrid2D(
        resolution=cfg.grid_resolution,
        grid_size=cfg.grid_size,
        origin=cfg.grid_origin,
        log_odds_occupied=cfg.log_odds_occupied,
        log_odds_free=cfg.log_odds_free,
        log_odds_prior=cfg.log_odds_prior,
        clamp_min=cfg.clamp_min,
        clamp_max=cfg.clamp_max,
        robot_id=robot_id
    )


if __name__ == "__main__":
    # Test occupancy grid
    from .arena import create_default_arena
    from .robot import create_robot
    from .sensors import create_sensor
    
    arena = create_default_arena()
    robot = create_robot(0)
    robot.reset(0.0, 0.0, 0.0)
    sensor = create_sensor(0)
    grid = create_occupancy_grid(0)
    
    print("=== Occupancy Grid Test ===")
    print(f"Grid size: {grid.grid_size}")
    print(f"Resolution: {grid.resolution}m")
    print(f"Origin: {grid.origin}")
    print(f"Extent: {grid.get_grid_extent()}")
    
    # Initial state
    print(f"\nInitial occupied cells: {len(grid.get_occupied_cells())}")
    print(f"Initial free cells: {len(grid.get_free_cells())}")
    
    # Update from sensor
    reading = sensor.update(robot, arena, timestamp=0.0)
    grid.update_from_sensor(robot, reading)
    
    print(f"\nAfter 1 update:")
    print(f"Occupied cells: {len(grid.get_occupied_cells())}")
    print(f"Free cells: {len(grid.get_free_cells())}")
    
    probs = grid.get_probability_grid()
    print(f"Probability range: [{probs.min():.3f}, {probs.max():.3f}]")
    print(f"Mean probability: {probs.mean():.3f}")
    
    # Multiple updates
    for i in range(5):
        robot.state.theta += 0.2  # Rotate slightly
        reading = sensor.update(robot, arena, timestamp=i+1)
        grid.update_from_sensor(robot, reading)
    
    print(f"\nAfter 6 updates (with rotation):")
    print(f"Occupied cells: {len(grid.get_occupied_cells())}")
    print(f"Free cells: {len(grid.get_free_cells())}")
    
    # Test visualization
    img = grid.get_visualization_image(scale=8)
    print(f"\nVisualization image shape: {img.shape}")
    
    print("\n=== Occupancy grid test complete ===")